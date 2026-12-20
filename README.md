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
  - Automated unit, Phase 1 regression, and real multi-frame video ByteTrack integration tests (`tests/`)
- **Upcoming Phases** *(Not yet started — awaiting orchestrator authorization)*:
  - Phase 3: Bidirectional line-crossing counting state machine
  - Phase 4: Streamlit web interface integration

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

## Documentation

- [System Architecture](docs/architecture.md)
- [Development Workflow](docs/development_workflow.md)
