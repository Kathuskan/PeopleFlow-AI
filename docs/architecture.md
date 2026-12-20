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
  - Defines a counting line segment $L = (P_1, P_2)$ in normalized `([0.0, 1.0])` or pixel coordinates across the Region of Interest.
  - Represents each tracked person by a consistent anchor point $A_t$ (typically bottom-center for ground-plane crossings or bounding-box centroid for overhead/angled cameras).
- **Directional Classification**:
  - Uses the 2D cross product sign of $(P_2 - P_1) \times (A_t - P_1)$ to classify which side of line $L$ a track occupies, paired with true segment intersection checks between consecutive anchor positions $(A_{t-1}, A_t)$ and $(P_1, P_2)$.
  - Transition from negative side to positive side increments **Direction A (e.g., In / Forward)**; transition from positive side to negative side increments **Direction B (e.g., Out / Reverse)**.
- **Anti-Jitter & Anti-Double-Counting Safeguards**:
  - **Hysteresis / Deadband Margin**: Requires a minimum perpendicular displacement or two-line buffer zone so bounding-box jitter right on the boundary line does not trigger rapid alternating counts.
  - **Minimum Track Maturity**: Requires a track to have been observed prior to crossing (at least 2 valid observations on distinct sides) so newly spawned tracks appearing beyond the line are not miscounted.
  - **Per-Track Cooldown / State Lock**: Records completed crossing state per `(track_id, direction)` with a configurable frame cooldown before the same `track_id` can register a reversal.

### 2.4 Video Processing (`src/peopleflow/video`)
- **Frame Ingestion**: Streaming generator over `cv2.VideoCapture` that validates file readability, frame dimensions, FPS, and total frame count without loading the entire video into RAM.
- **Frame Annotation**: Draws bounding boxes, persistent track IDs, short motion trails, the counting boundary line/zone, and a clean heads-up summary overlay (Direction A count, Direction B count, Net occupancy delta) using OpenCV primitives.
- **Output Encoding & Browser Playback Constraints**:
  - Standard OpenCV wheels (`mp4v` FourCC / MPEG-4 Part 2) write `.mp4` files that modern web browsers (HTML5 `<video>` used by `st.video()`) frequently cannot play natively (browsers expect H.264 / `avc1` or VP8/VP9 `.webm`).
  - The video writer subsystem must handle codec fallback gracefully (e.g., testing H.264/`avc1` or `vp80`/WebM availability, or streaming live annotated RGB frames directly to a Streamlit image placeholder `st.empty()` during processing while offering downloadable output).
- **Temporary Storage Lifecycle**: Uploaded bytes are written to isolated temporary files under `data/uploads/` (or Python `tempfile.TemporaryDirectory`) and cleaned up systematically to prevent disk exhaustion.

### 2.5 Web Interface (`src/peopleflow/ui`)
- **Framework**: **Streamlit**.
- **User Workflow**:
  1. Upload video file (`.mp4`, `.mov`, `.avi`, `.mkv`) within enforced size limits.
  2. Preview first frame and configure counting line coordinates/orientation and confidence threshold.
  3. Trigger processing with real-time progress bar (`st.progress`), live frame preview, and live directional KPI metric cards (`st.metric`).
  4. Display final bidirectional counts, crossing event summary table, and downloadable processed output.
- **Rerun Management**: Uses `st.session_state` carefully so widget interactions after processing inspect cached results rather than re-running heavy video inference unnecessarily.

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
