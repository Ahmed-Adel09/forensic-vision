# Forensic Vision — Offline Digital Forensic Visual Triage Platform

A self-contained, strictly read-only offline digital forensic visual triage platform for weapon detection (`0: pistol`, `1: knife`), chain-of-custody cryptographic hashing, magic-byte disguised-file detection, in-memory archive inspection, video frame sampling, keyboard-driven analyst triage, and auditable forensic reporting.

## Repository Structure

```text
forensic-vision/
├── start.ps1                    # One-click launcher (starts backend + frontend, opens UI)
├── stop.ps1                     # Clean shutdown helper for running services
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app factory & lifespan manager
│   │   ├── config.py            # Environment-driven Settings (SCAN_WORKERS, queue bounds, CORS)
│   │   ├── api/                 # REST, WebSocket, and native folder picker routers
│   │   ├── db/                  # SQLite WAL engine & 4-table ORM schema
│   │   ├── engine/              # Hashing, magic-byte ingest, extractors, ONNX detector, producer-consumer pipeline
│   │   └── schemas/             # Pydantic v2 request/response models
│   ├── scripts/
│   │   └── benchmark_providers.py  # Latency, throughput, and RSS benchmark across ORT providers
│   ├── tests/
│   │   ├── fixtures/demo_images/
│   │   └── test_e2e_pipeline.py
│   └── requirements.txt
├── frontend/                    # Next.js (App Router) + TypeScript + Tailwind CSS dark workstation UI
├── models/
│   └── stage1/
│       ├── best.onnx            # Stage 1 2-class weapon detector (ONNX)
│       └── best.pt              # Stage 1 PyTorch checkpoint
├── ml/                          # Self-contained training & OpenVINO export scripts
│   ├── data.yaml
│   ├── download_and_prepare.py
│   ├── prepare_dataset.py
│   ├── train_and_eval.ipynb
│   └── export_openvino.py
└── cases/                       # Gitignored runtime SQLite storage, logs, and benchmarks
```

## Quick Start (Windows PowerShell)

### One-Click Workstation Launch (Recommended)
From the repository root, launch both the FastAPI backend (`http://127.0.0.1:8000`) and the Next.js triage workstation (`http://localhost:3000`):

```powershell
.\start.ps1
```

Press `Ctrl+C` in the launcher window to stop both processes cleanly, or run `.\stop.ps1` from another terminal (useful when starting with `.\start.ps1 -Detached`).

### Manual Side-by-Side Launch
- **Terminal 1 (FastAPI Backend):**
  ```powershell
  cd backend
  .\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
  ```
- **Terminal 2 (Next.js Frontend):**
  ```powershell
  cd frontend
  npm run dev
  ```

Open the workstation at `http://localhost:3000` (OpenAPI interactive docs at `http://127.0.0.1:8000/docs`).

## Pipeline Tuning & Optional OpenVINO Acceleration

- **Multi-Worker Ingestion:** Configure parallel file walking, SHA-256 hashing, and image decoding ahead of ONNX inference via environment variables (`SCAN_WORKERS`, default `3`; `SCAN_QUEUE_SIZE`, default `16`). SQLite writes remain serialized on the consumer thread to prevent write-lock contention.
- **Lazy OpenVINO Execution Provider (Optional):** `CPUExecutionProvider` is the default with zero extra startup overhead. If you install `onnxruntime-ep-openvino` (compatible with `onnxruntime>=1.23.0`), `OpenVINOExecutionProvider` is registered lazily only when requested and falls back cleanly to `CPUExecutionProvider` if unavailable.
- **Benchmark Available Providers:**
  ```powershell
  cd backend
  .\.venv\Scripts\python.exe scripts\benchmark_providers.py
  ```
  Saves latency (mean/median/P95), throughput (img/min), and peak RSS delta to `cases/benchmark_providers.json`.
- **Optional OpenVINO IR / INT8 Export:** Install `ultralytics[export-openvino]` (includes `openvino` and `nncf`) in a **separate ML virtual environment** so `backend/.venv` stays lightweight, then run `ml/export_openvino.py` (INT8 export requires a real weapon dataset YAML via `--data`).

## Running Verification Tests

```powershell
# Backend tests
cd backend
.\.venv\Scripts\pytest.exe -v

# Frontend typecheck & production build
cd frontend
npm run typecheck
npm run build
```
