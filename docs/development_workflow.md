# PeopleFlow AI — Development Workflow

## 1. Environment Setup (Phase 1+ Prerequisite)

> **Note**: Do not use the macOS system Python (`/usr/bin/python3`, Python 3.9.6). Always use Python 3.12 (`/opt/homebrew/bin/python3.12`) inside an isolated virtual environment `.venv`.
> Because the project path (`PeopleFlow AI`) contains a space, always quote paths in terminal commands.

### Recommended Virtual Environment Initialization (via `uv` or `venv`)

Using `uv` (installed on host):
```bash
uv venv --python /opt/homebrew/bin/python3.12 .venv
source ".venv/bin/activate"
uv pip install -e ".[dev]"
```

Or using standard `venv` + `pip`:
```bash
/opt/homebrew/bin/python3.12 -m venv .venv
source ".venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

---

## 2. Phased Delivery Model

Development proceeds strictly in orchestrator-authorized phases:

1. **Phase 0 — Project Initialization** *(Completed)*
   - Environment audit, project structure, dependency specification, `.gitignore`, architecture & workflow docs.
2. **Phase 1 — Person Detection Implementation** *(Completed)*
   - Isolated Python 3.12 `.venv`, pretrained `yolo11n.pt` person detector, OpenCV frame annotator, sequential MP4 processor, and unit/smoke test suite.
3. **Phase 2 — Person Tracking with ByteTrack** *(Completed)*
   - Decoupled `PersonTracker` wrapping Ultralytics native `BYTETracker` (`bytetrack.yaml`), persistent `Person ID: <id> | <conf>` annotations, per-job state isolation, and tracking summary metrics.
4. **Phase 3 — Bidirectional Counting Engine** *(Completed)*
   - `BidirectionalCounter`, `CountingLine`, and `CountingConfig` validating completed finite-segment crossings via bottom-centre anchors, deadband hysteresis, track maturity, occlusion quarantine, and per-video reset.
5. **Phase 4 — Streamlit Web Interface** *(Completed)*
   - Decoupled UI service (`src/peopleflow/ui/service.py`) and Streamlit app (`src/peopleflow/ui/app.py`, `app.py`) enforcing assessment upload constraints (`<= 15s`, `<= 720p`, `<= 25 MB`), visual counting-line preview, explicit execution, H.264 browser video output, and `AppTest` verification.

### Launching the Application Locally
```bash
source ".venv/bin/activate"
streamlit run app.py
```

Do not advance across phases or introduce unapproved frameworks without explicit approval.

---

## 3. Code Quality & Testing Standards

### Static Analysis & Formatting (`ruff`)
All Python modules under `src/` and `tests/` must pass Ruff linting and formatting checks:

```bash
# Check lint rules and import sorting
ruff check src tests

# Verify formatting
ruff format --check src tests
```

### Automated Testing (`pytest`)
Run unit and integration tests via Pytest:

```bash
pytest
```

Key testing rules:
- Core counting and geometric modules must remain decoupled from Streamlit and heavy model weights so unit tests run in milliseconds.
- Never commit or rely on external assessment/reference video files in automated tests; generate synthetic trajectories or synthetic OpenCV frames in fixtures.
- Use `pathlib.Path` for all file operations to ensure cross-platform safety and resilience to spaces in directory paths.

---

## 4. Security & Repository Hygiene Rules

1. **Zero Video Commits**: Never stage or commit `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`, or any reference/assessment footage. Place local test uploads only in `data/uploads/` (which is Git-ignored).
2. **Zero Model Binary Commits**: Store local YOLO `.pt` weights in `models/` (Git-ignored); never commit weight binaries.
3. **Zero Credential Exposure**: Never hardcode API keys, tokens, or private URLs in source files or documentation.
4. **Controlled Git Operations**: Execute Git state-changing commands (`init`, `commit`, `push`, `merge`, `rebase`, `reset`, `stash`) only when explicitly authorized by the project orchestrator.
