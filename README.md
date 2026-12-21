# PeopleFlow AI

PeopleFlow AI is a computer vision application developed for the **Webtezza AI Developer Intern** assessment. It detects people in uploaded video files, tracks individual trajectories across frames, and counts completed crossings in both directions across a configurable counting boundary.

## Project Objectives

1. **Person Detection**: Detect pedestrians/people (`person` COCO class) per video frame using a pretrained Ultralytics YOLO model.
2. **Multi-Object Tracking**: Maintain persistent track IDs across frames through occlusions and confidence fluctuations using ByteTrack.
3. **Bidirectional Crossing Counting**: Accurately count completed movements in both directions (e.g., Entry vs. Exit / Direction A vs. Direction B) without double-counting jittering tracks.
4. **Video Processing & Visualization**: Annotate processed frames with bounding boxes, track IDs, counting boundary overlays, and live directional totals.
5. **Interactive Web Interface**: Provide a clean Streamlit web interface for uploading videos, configuring counting parameters, monitoring progress, and reviewing counting metrics and annotated video output.

## Scope & Phase Status

- **Phase 0 — Project Initialization** *(Completed)*
  - Environment & workspace audit, packaging metadata, security exclusions, and architecture docs
- **Phase 1 — Person Detection Implementation** *(Completed)*
  - Pretrained Ultralytics `yolo11n.pt` person-only detector (`src/peopleflow/detection/detector.py`)
  - Bounding-box and confidence score frame annotator (`src/peopleflow/video/annotator.py`)
  - Sequential OpenCV MP4 video processor and processing summary metrics (`src/peopleflow/video/processor.py`)
- **Phase 2 — Person Tracking with ByteTrack** *(Completed)*
  - Stateful per-video ByteTrack wrapper (`src/peopleflow/tracking/tracker.py`) using Ultralytics native `BYTETracker` (`bytetrack.yaml`)
  - Persistent track ID frame overlays (`Person ID: <id> | <conf>`) while preserving detection-only labels
  - Automatic per-video tracker reset preventing ID/Kalman state leakage across jobs, plus extended tracking statistics
- **Phase 3 — Bidirectional Counting Engine** *(Completed)*
  - Normalized finite line-segment crossing engine (`src/peopleflow/counting/counter.py`) using bottom-centre footpoint anchors, signed distance hysteresis deadband, track maturity, stable residency checks, and occlusion/bbox-height integrity guards
  - Counting line and live `IN` / `OUT` HUD frame annotations (`src/peopleflow/video/annotator.py`)
  - Integrated `VideoProcessor` counting pipeline with per-video state reset and `ProcessingSummary` crossing metrics
- **Phase 4 — Streamlit Web Interface** *(Completed)*
  - Upload staging and assessment limit validator (`<= 15s`, `<= 720p`, `<= 25 MB` MP4) (`src/peopleflow/ui/service.py`)
  - Interactive counting-line presets, normalized coordinate controls, direction inversion, and visual `IN` / `OUT` arrow frame preview (`src/peopleflow/ui/app.py`, `app.py`)
  - Explicit **Start Processing** workflow with live frame progress, H.264 (`avc1`) browser-playable annotated MP4 output, metrics dashboard, error isolation, and camera limitation guidance

## Running the Web Interface

Activate the Python 3.12 virtual environment and launch Streamlit from the project root:

```bash
source ".venv/bin/activate"
streamlit run app.py
```

## Approved Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| Language | Python 3.12 (`>=3.11,<3.14`) | Core runtime |
| Object Detection | Ultralytics YOLO (pretrained) | Frame-level person detection |
| Multi-Object Tracking | ByteTrack (via Ultralytics + `lap`) | Persistent person ID assignment |
| Video & Image I/O | OpenCV (`opencv-python`) | Frame decoding, drawing overlays, video encoding |
| Web Interface | Streamlit | Video upload, parameter controls, results dashboard |
| Testing | Pytest | Unit and integration testing |
| Linting & Formatting | Ruff | Static analysis, import sorting, code formatting |

## Directory Structure

```text
PeopleFlow AI/
├── README.md
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── configs/                  # Tracker and application configuration files
├── data/
│   ├── uploads/              # Temporary uploaded videos (Git-ignored)
│   └── outputs/              # Temporary processed outputs (Git-ignored)
├── docs/
│   ├── architecture.md       # System design, pipeline flow, and risk analysis
│   └── development_workflow.md
├── models/                   # Local pretrained YOLO weights cache (Git-ignored)
├── src/
│   └── peopleflow/
│       ├── __init__.py
│       ├── detection/        # YOLO person detection wrapper
│       ├── tracking/         # ByteTrack state & trajectory management
│       ├── counting/         # Bidirectional line/zone crossing logic
│       ├── video/            # OpenCV reader, frame annotator, video writer
│       └── ui/               # Streamlit web application components
└── tests/
    ├── __init__.py
    ├── unit/                 # Deterministic geometry, state, and counting tests
    └── integration/          # End-to-end synthetic pipeline tests
```

## Security & Data Handling Policy

- **No Reference Footage in Git**: Raw, reference, or assessment videos (`*.mp4`, `*.mov`, `*.avi`, `*.mkv`, etc.) and contents of `data/` are strictly excluded from version control via `.gitignore`.
- **No Tracked Model Binaries**: Pretrained model weight files (`*.pt`, `*.onnx`, etc.) are excluded from Git tracking.
- **No Hardcoded Secrets**: Environment variables and Streamlit secret files (`.env*`, `.streamlit/secrets.toml`) are excluded from version control.

## Supported Camera Assumptions & Limitations

PeopleFlow AI is designed for **stationary elevated or angled surveillance/concourse cameras** rather than universal arbitrary footage:
- **Fixed Camera**: Moving, panning, or handheld walking cameras introduce ego-motion across fixed image-space lines and multi-scene video compilations break scene continuity across cuts/dissolves.
- **Stable Ground-Plane & Visible Lower Body**: Crossing detection uses the bounding-box bottom-centre (footpoint). Eye-level horizontal crowd shots compress distant pedestrians near the horizon where foreground walkers frequently occlude lower legs or cause YOLO to merge overlapping people.
- **Two-Sided Line Observation**: Counting lines must be placed where pedestrians are stably observable on both sides of the boundary.
- **Motion/IoU Tracking**: Native ByteTrack does not perform appearance-based re-identification; prolonged occlusions or dense overlaps on the counting line can cause ID switches and under-counting.

## Documentation

- [System Architecture](docs/architecture.md)
- [Development Workflow](docs/development_workflow.md)
