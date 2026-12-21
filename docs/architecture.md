# PeopleFlow AI — System Architecture

## 1. Architectural Overview

PeopleFlow AI processes uploaded video streams sequentially frame-by-frame through a modular computer vision pipeline decoupled from its Streamlit presentation layer. Separating core computer vision and geometric counting logic (`src/peopleflow/{detection,tracking,counting,video}`) from the web UI (`src/peopleflow/ui`) ensures deterministic unit testing, clean state lifecycle management, and predictable CPU/accelerator performance.

```text
Uploaded Video File
        │
        ▼
┌───────────────────────┐
│  1. Video Ingestion   │  OpenCV (cv2.VideoCapture) — frame stream & metadata (FPS, W×H)
└───────────┬───────────┘
            │ BGR Frame
            ▼
┌───────────────────────┐
│ 2. Person Detection   │  Ultralytics YOLO (pretrained, class=[0] "person")
└───────────┬───────────┘
            │ Bounding Boxes + Confidence Scores
            ▼
┌───────────────────────┐
│  3. Person Tracking   │  ByteTrack (two-stage high/low confidence IoU + Kalman association)
└───────────┬───────────┘
            │ Persistent Track IDs + Reference Anchor Points
            ▼
┌───────────────────────┐
│ 4. Bidirectional      │  Signed line-segment crossing / hysteresis zone state machine
│    Crossing Counter   │  (Direction A / IN  <──>  Direction B / OUT)
└───────────┬───────────┘
            │ Updated Counts + Crossing Events + Frame Annotations
            ▼
┌───────────────────────┐
│ 5. Frame Annotation & │  OpenCV overlays + VideoWriter + Streamlit live progress/metrics
│    Output Delivery    │
└───────────────────────┘
```

---

## 2. Core Subsystem Design

### 2.1 Person Detection (`src/peopleflow/detection`)
- **Model**: Pretrained Ultralytics YOLO weights (defaulting to lightweight `yolo11n.pt` or `yolov8n.pt` for responsive CPU inference, with configurable model size if accuracy trade-offs require `s` variants).
- **Class Filtering**: Inference restricts predictions strictly to COCO class `0` (`person`), suppressing all non-pedestrian detections at the NMS stage (`classes=[0]`).
- **Device Selection**: Automatically selects hardware acceleration when available and stable (`mps` on Apple Silicon, `cuda` on NVIDIA GPUs) with deterministic fallback to `cpu`.
- **Configurable Thresholds**: Exposes detection confidence (`conf`) and NMS IoU (`iou`) parameters while preserving low-confidence candidates needed by ByteTrack's second-stage association when invoking integrated tracker mode.

### 2.2 Person Tracking (`src/peopleflow/tracking`)
- **Algorithm**: **ByteTrack** via Ultralytics' native `BYTETracker` (`ultralytics.trackers.BYTETracker`) configured from `bytetrack.yaml` and backed by `lap` linear assignment.
- **Decoupled Detection → Tracking Flow**: `PersonDetector.detect(frame)` remains completely stateless and produces `list[PersonDetection]`. `PersonTracker.update(detections, frame=frame)` converts eligible person detections into an Ultralytics `Boxes` container, updates `BYTETracker`, and returns confirmed `list[TrackedPerson]` objects (`track_id`, `bbox`, `confidence`, `class_id=0`, `class_name="person"`).
- **Why ByteTrack**: ByteTrack associates high-confidence boxes (`>= track_high_thresh`) first and matches lower-confidence boxes (`> track_low_thresh`) in a second stage against existing Kalman-predicted tracklets, reducing ID switches through partial occlusions while filtering single-frame unconfirmed false positives.
- **State Isolation**: `VideoProcessor.process_video()` explicitly resets `PersonTracker` before frame 0 of every video job (re-initializing `BYTETracker`, Kalman priors, track pools, and per-tracker ID counters) so track IDs and motion state never leak across separate videos.

### 2.3 Bidirectional Counting (`src/peopleflow/counting`)
- **Geometric Representation**:
  - Defines an oriented finite counting line segment `CountingLine(start=(x1, y1), end=(x2, y2))` in normalized `[0.0, 1.0]` coordinates so line definitions work identically across video resolutions.
  - Uses each tracked person's bounding-box **bottom-centre** `((bx1 + bx2) / 2.0, by2)` exclusively as the crossing reference point.
- **Directional Classification**:
  - Computes normalized signed perpendicular distance $d(P) = ((x_2 - x_1)(y - y_1) - (y_2 - y_1)(x - x_1)) / L$ from the oriented line `start -> end`.
  - Points with $d > +\text{deadband}$ lie on `LineSide.POSITIVE`; points with $d < -\text{deadband}$ lie on `LineSide.NEGATIVE`; points with $|d| \le \text{deadband}$ lie in `LineSide.ON_LINE`.
  - Moving from `POSITIVE` to `NEGATIVE` maps to `CrossingDirection.IN` by default; `NEGATIVE` to `POSITIVE` maps to `CrossingDirection.OUT` by default (configurable via `CountingConfig.positive_to_negative_direction`).
- **Completed Crossing Validation & Anti-Jitter Safeguards**:
  - **Deadband & Stable Residency**: Requires `min_stable_frames` (default `2`) consecutive observations outside the deadband (`0.015`) on both the starting side and the opposite side.
  - **Finite Segment Intersection**: Verifies that the continuous step trajectory actually intersects the finite counting segment `(start, end)`, ignoring movements that pass outside the segment endpoints.
  - **Track Maturity & Continuity**: Requires at least `min_track_observations` (default `3`) observations before confirming a crossing, bridges brief occlusions up to `max_gap_frames` (`15`), and refuses to invent crossings across longer disappearances or incomplete movements.
  - **Occlusion & Bounding-Box Integrity Quarantine**: Invalidates `stable_side` across gaps exceeding `max_gap_frames` and quarantines abrupt step-to-step bounding-box height changes (`max_height_change_ratio=0.20`), sustained lower-body bbox truncation (`min_height_ratio=0.72` against a rolling full-body EMA baseline), or unphysical single-step footpoint jumps (`max_foot_displacement=0.45`), requiring `reanchor_stable_frames` (`3`) consistent observations before re-anchoring.
- **Supported Camera Assumptions & Known Scene Limitations**:
  - **Fixed Camera & Stable Ground-Plane Projection**: Counting assumes a stationary camera where normalized image coordinates map consistently to a fixed physical ground plane. Forward-walking, panning, or handheld camera ego-motion sweeps fixed image-space lines across stationary or co-moving pedestrians and is not supported without camera motion compensation.
  - **Visible Lower-Body Reference Point**: Because crossings are anchored to the bounding-box bottom-centre (`y2`), elevated or angled CCTV viewpoints where feet remain visible yield the most reliable counts. In eye-level crowded street views, foreground pedestrians frequently occlude background pedestrians' legs near the horizon, causing `y2` to truncate toward waist height or merge across overlapping people.
  - **Two-Sided Line Placement**: The counting line must be positioned with sufficient visible floor margin on both sides so tracks accumulate `min_stable_frames` observations before and after crossing.
  - **No Appearance ReID**: ByteTrack associates detections via Kalman motion and IoU without appearance embeddings; severe multi-person overlaps or YOLO merged detections right on the counting line can cause missed crossings.

### 2.4 Video Processing (`src/peopleflow/video`)
- **Frame Ingestion**: Streaming generator over `cv2.VideoCapture` that validates file readability, frame dimensions, FPS, and total frame count without loading the entire video into RAM.
- **Frame Annotation**: Draws bounding boxes, persistent track IDs, short motion trails, the counting boundary line/zone, and a clean heads-up summary overlay (Direction A count, Direction B count, Net occupancy delta) using OpenCV primitives.
- **Output Encoding & Browser Playback Constraints**:
  - Standard OpenCV wheels (`mp4v` FourCC / MPEG-4 Part 2) write `.mp4` files that modern web browsers (HTML5 `<video>` used by `st.video()`) frequently cannot play natively (browsers expect H.264 / `avc1` or VP8/VP9 `.webm`).
  - The video writer subsystem must handle codec fallback gracefully (e.g., testing H.264/`avc1` or `vp80`/WebM availability, or streaming live annotated RGB frames directly to a Streamlit image placeholder `st.empty()` during processing while offering downloadable output).
- **Temporary Storage Lifecycle**: Uploaded bytes are written to isolated temporary files under `data/uploads/` (or Python `tempfile.TemporaryDirectory`) and cleaned up systematically to prevent disk exhaustion.

### 2.5 Web Interface (`src/peopleflow/ui` & `app.py`)
- **Framework**: **Streamlit** (`app.py` delegating to `peopleflow.ui.app.main` and decoupled pure-Python helpers in `peopleflow.ui.service`).
- **Upload Memory & Disk Lifecycle**:
  - Streamlit's Tornado server natively buffers an accepted upload into an in-memory `UploadedFile` (`BytesIO`) object (bounded by `max_upload_size=25` MB on `st.file_uploader`).
  - `stage_and_validate_upload()` copies that stream in `1 MiB` chunks into a per-session `tempfile.TemporaryDirectory` outside Git tracking (stopping immediately if `25 MB` is exceeded so no duplicate full-file buffer or oversized temp file is kept), and `VideoProcessor` subsequently decodes frames sequentially one frame at a time without holding all video frames in RAM.
- **User Workflow**:
  1. Upload an `.mp4` video validated strictly against assessment constraints (`<= 15 seconds`, `<= 1280×720 / 720p`, `<= 25 MB`) without starting inference automatically.
  2. Preview any frame of the uploaded video with presets or normalized endpoint sliders, rendering the counting line, deadband, and labeled perpendicular **IN** / **OUT** direction arrows directly on the frame.
  3. Click **Start Processing** to instantiate isolated per-job `PersonDetector` (`yolo11n.pt`, serialized internally with a `threading.Lock` and not shared across sessions), `PersonTracker`, and `BidirectionalCounter` instances through `VideoProcessor.process_video(..., progress_callback=...)`.
  4. Review completed `IN`, `OUT`, and `Total Crossings` metrics, processing duration/FPS, source metadata, confirmed crossing event table, and inline HTML5 H.264 (`avc1`) annotated video playback + MP4 download (or an explicit codec fallback notice + MP4 download if `avc1` encoding is unavailable on the host).
- **State & Error Isolation**: Uploading a new file clears previous results and cleans up temporary files immediately; model/tracker/video failures surface as structured UI error banners without crashing the application.

### 2.6 Testing Strategy (`tests/`)
- **Unit Tests (`tests/unit/`)** — *Fast, deterministic, zero model weights or real video files required*:
  - Line-segment intersection and signed cross-product side classification across horizontal, vertical, and diagonal boundaries.
  - Bidirectional crossing counter state machine: clean crossings in both directions, stationary oscillation/jitter on the line, parallel walking without crossing, disappeared/reappeared tracks, and cooldown enforcement.
  - Configuration validation and anchor-point calculation (`centroid` vs. `bottom_center`).
- **Integration Tests (`tests/integration/`)** — *Synthetic video fixtures*:
  - Programmatically generated OpenCV synthetic frames/videos (moving shapes or mocked detector outputs fed through tracker + counter + video writer) verifying end-to-end pipeline orchestration, file lifecycle cleanup, and deterministic counts without storing proprietary or assessment footage in Git.

---

## 3. Technical Constraints & Risk Mitigations

| Area | Constraint / Risk | Mitigation Strategy |
| :--- | :--- | :--- |
| **OpenCV Wheel Collision** | `ultralytics` depends on `opencv-python`. Installing `opencv-python-headless` alongside it causes binary conflicts in `cv2`. | Standardize on `opencv-python` locally; for headless Linux containers, install minimal system libs (`libgl1`, `libglib2.0-0`) rather than mixing wheels. |
| **ByteTrack Solver (`lap`)** | Ultralytics' ByteTrack imports `lap`. Missing `lap` triggers runtime `AutoInstall`, which fails in restricted or offline environments. | Declare `lap>=0.5.12` explicitly in `pyproject.toml` and `requirements.txt`. |
| **CPU Inference Latency** | High-resolution (1080p/4K) 30–60 FPS video on CPU can drop below real-time. | Default to nano (`yolo11n.pt`/`yolov8n.pt`) weights, resize inference input (`imgsz=640`), support Apple M-series `mps` locally, and decouple counting math onto original or normalized coordinates. |
| **Browser Video Codec** | OpenCV `mp4v` outputs fail to render in browser HTML5 `<video>` tags (`st.video`). | Stream live annotated frames via Streamlit image placeholder during processing and validate browser-compatible codec fallback / download delivery. |
| **Workspace Path Spaces** | Workspace directory name contains a space (`PeopleFlow AI`). | Quote all shell paths and use `pathlib.Path` exclusively in Python code—never string-concatenated shell invocations. |
| **Data Privacy & Git Hygiene** | Reference/assessment footage and `.pt` weights must never enter version control. | Enforce strict `.gitignore` patterns for all video extensions, weight extensions, `data/uploads/*`, and `data/outputs/*`. |
