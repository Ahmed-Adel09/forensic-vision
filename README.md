# Forensic Vision AI — Offline Digital Forensic Visual Triage Platform (`v1.0.0`)

[![CI](https://github.com/Ahmed-Adel09/forensic-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/Ahmed-Adel09/forensic-vision/actions/workflows/ci.yml)

A self-contained, strictly read-only, air-gap-friendly digital forensic visual triage platform for weapon detection, fine-grained sub-type classification, SHA-256 chain-of-custody hashing, magic-byte disguised-file detection, hardened in-memory container extraction, perceptual burst deduplication, keyboard-driven analyst triage, and auditable self-contained forensic reporting.

> [!IMPORTANT]
> **Human-in-the-Loop Forensic Triage Disclaimer:** Forensic Vision AI is an **assistive visual triage tool** designed to help digital forensic analysts prioritize large volumes of seized media. Model predictions (Stage 1 detections and Stage 2 sub-types/rejections) are probabilistic indicators and **must never be treated as standalone evidentiary proof**. To preserve full chain of custody, Stage 2 `reject_classes` are persisted and visually flagged for analyst review—Stage 1 detections are **never silently deleted**. Every flagged item requires independent human verification before investigative or legal action.

---

## Screenshots

![Forensic Vision Triage Grid](docs/screenshots/triage-grid.png)

| Detection Detail View | Exported Self-Contained HTML Report |
| :---: | :---: |
| ![Detection Detail View](docs/screenshots/evidence-detail.png) | ![Exported HTML Report](docs/screenshots/html-report.png) |

*Note: Per-detection latency values shown in UI and report screenshots reflect cold-start or contended demo-scan calls, whereas the [Model Cards](#model-cards--held-out-evaluation) below report warm CPU benchmarks.*

---

## Key Capabilities (`v1.0.0`)

- **Strictly Read-Only Ingestion & Chain of Custody:** Never modifies source evidence files or timestamps. Computes SHA-256 hashes for evidence files, archive containers, inner archive members, and active Stage 1 / Stage 2 ONNX model weights, persisting them across SQLite metadata, chronological `audit_logs`, and all exported reports.
- **Magic-Byte Disguised-File Detection:** Identifies true media/container types via file signatures (`filetype`) rather than trusting extensions, flagging disguised artifacts (e.g., a JPEG weapon photo renamed to `.txt`) with `extension_mismatch=true`.
- **Hardened In-Memory Extractors (Zero Temp Extraction):** Inspects images inside **ZIP**, **OOXML/Office** (`.docx`, `.pptx`, `.xlsx`, `.odt`, `.ods`, `.odp`, `.epub`), **TAR** (`.tar`, `.tar.gz`/`.tgz`, `.tar.bz2`, `.tar.xz`), and **7z** archives entirely in memory with zip-bomb caps (`ARCHIVE_MAX_*`) and path-traversal sanitization. Also supports deterministic **video frame sampling** (`frame_timestamp_ms`) and optional read-only **raw / E01 disk images** (`pytsk3`).
- **Alpha-Safe, EXIF-Oriented Decoding:** Applies EXIF orientation and composites transparent images (`RGBA`/`LA`/palette PNGs) onto neutral gray `(128, 128, 128)` before inference to avoid black-silhouette false positives, while extracting EXIF camera and GPS coordinates.
- **Perceptual dHash Burst Deduplication:** Groups near-duplicate photo bursts and sequential video frames using 64-bit difference hashes (configurable Hamming threshold, default `6`) with one-click cluster review.
- **Two-Stage Offline ONNX Runtime Pipeline:** Runs **Stage 1 v2 (`yolo26n`)** macro-class detection followed by **Stage 2 v2 (`yolo26n-cls`)** 6-class fine-grained classification & rejection gating exclusively on Stage 1 crops (zero Stage 2 cost on clean images). Supports crash-safe SQLite WAL checkpointing, pause/resume with zero duplicates, and cross-case SHA-256 hash intelligence.
- **Analyst Workstation & Offline Reports:** Dark Next.js workstation with live WebSocket telemetry, keyboard-driven review (`C`/`D`/`U`/arrows), on-the-fly annotated JPEG previews, and direct export of **self-contained HTML** (zero external CDN requests), **CSV**, and **JSON** forensic reports.

---

## Architecture & Pipeline Flow

```mermaid
flowchart TD
    SRC["Seized Media (Read-Only)<br/>Images · Videos · ZIP/OOXML/TAR/7z · E01/RAW"] --> INGEST["Magic-Byte Ingest & SHA-256 Hashing<br/>(Detects Disguised Extensions)"]
    INGEST --> EXTRACT["Hardened In-Memory Extractors<br/>ZIP / OOXML / TAR / 7z (Zip-Bomb Caps)<br/>Video Sampler · Optional pytsk3 Disk Adapter<br/>EXIF/GPS + Neutral-Gray Alpha-Safe Decode"]
    EXTRACT --> DEDUP["Perceptual dHash Burst Clustering<br/>(64-bit dHash, Hamming <= 6)"]
    DEDUP --> S1["Stage 1 Detector (ONNX Runtime)<br/>YOLO26n · 640x640 · conf=0.35<br/>handgun · long_gun (v1.1) · bladed_weapon"]
    S1 -->|Detected Crops + 10% Pad| S2["Stage 2 Classifier & Rejection Gate (ONNX)<br/>YOLO26n-cls · 224x224 · conf=0.85<br/>4 Weapon Sub-Types + 2 Reject Classes"]
    S1 -->|No Detections| DB
    S2 --> DB["SQLite WAL Database & Audit Logs<br/>Checkpointing · Pause/Resume · SHA-256 Custody"]
    DB --> API["FastAPI REST API & WebSocket Telemetry<br/>Cross-Case Hash Search · Annotated Previews"]
    API --> UI["Next.js Analyst Workstation<br/>Keyboard Triage · Burst Cluster Review"]
    API --> REP["Offline Forensic Reports<br/>Self-Contained HTML · CSV · JSON"]
```

---

## Model Cards & Held-Out Evaluation

Both ONNX models execute offline on `CPUExecutionProvider` by default (with optional lazy `OpenVINOExecutionProvider`). Each model's SHA-256 digest is verified at load time and recorded in `cases.model_sha256`, `cases.stage2_model_sha256`, `audit_logs`, and all exported reports.

### Stage 1 v2 — Macro-Class Weapon Detector (`models/stage1/best.onnx`)

- **Backbone / Input:** `yolo26n` (`640×640` letterbox, RGB `[0, 1]`, FP32 ONNX `9.40 MB`; calibrated OpenVINO INT8 IR included in `models/stage1/openvino_int8/`).
- **SHA-256 (`models/stage1/best.onnx`):** `b68c1edd320787bacafba5656eb9885ea86e51e189c67d7815d20d8bf6fd718d` ([model_manifest.json](models/stage1/model_manifest.json)).
- **Class Schema:** `0: handgun`, `1: long_gun` *(schema-reserved for v1.1; 0 training/test instances in v1.0.0)*, `2: bladed_weapon`.

| Metric | Value | Notes |
|---|---:|---|
| **Held-Out Test `mAP@50`** | **0.9170** | Evaluated on held-out Stage 1 v2 test split |
| **Held-Out Test `mAP@50-95`** | **0.6510** | — |
| **Precision / Recall** | **0.9450 / 0.8533** | — |
| **`handgun` AP50 (class `0`)** | **0.8947** | Active in v1.0.0 |
| **`bladed_weapon` AP50 (class `2`)** | **0.9393** | Active in v1.0.0\* |
| **`long_gun` AP50 (class `1`)** | **N/A** | 0 training samples; schema-reserved for v1.1 |
| **CPU Latency (`demo_images`, `conf=0.35`)** | **23.12 ms mean** | `21.68 ms` median, `29.16 ms` P95 (`10/10` weapon recall, `0/5` negative FPs) |

> \* **Manifest Transparency Note:** In the exported [models/stage1/model_manifest.json](models/stage1/model_manifest.json), the `"per_class_ap50"` entry labeled `"long_gun": 0.9393` actually corresponds to `bladed_weapon` (class `2`). It was emitted before `ml/train_stage1_v2.ipynb` was patched to index class names via `val_metrics.box.ap_class_index` rather than sequential position.

### Stage 2 v2 — 6-Class Sub-Type Classifier & Rejection Gate (`models/stage2/best.onnx`)

- **Backbone / Input:** `yolo26n-cls` (`224×224` RGB `[0, 1]`, `10%` symmetric crop padding, neutral-gray `(128, 128, 128)` alpha compositing, FP32 ONNX `5.90 MB`).
- **SHA-256 (`models/stage2/best.onnx`):** `fff42a0ed94b3f54f617aa3ca747fb5a53321d45e0bea7d0b18759db2bc4f628` ([labels.json](models/stage2/labels.json)).
- **Operating Threshold:** `confidence_threshold = 0.85`. When top-1 confidence is `< 0.85`, `OnnxStage2Classifier` **abstains** (`stage2_subtype = null`), preserving the Stage 1 detection cleanly without risking a false rejection.
- **Training Dataset (`10,079` crops, zero split leakage & zero overlap with `demo_images`):** DaSCI handgun/bladed crops (`5,579`), Open Images V7 + COCO `val2017` handheld hard negatives (`2,300`), and real Lucide/Bootstrap SVG icons + synthetic slide icons (`2,200`).
- **Classes (6):** Weapon sub-types `revolver`, `semi_auto_pistol`, `kitchen_knife`, `folding_tactical_knife`; Reject classes (`reject_classes`): `non_weapon_false_positive`, `graphic_icon`.

#### Held-Out Test Evaluation (`1,544` crops: 849 weapons, 695 rejects — `CPUExecutionProvider`)

| Thr | Weapon FRR | Revolver | Semi-Auto | Kitchen | Folding | Reject Rec. | Hard Neg. | Icon | Abstain |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.35` | 7.42% | 15.76% | 8.64% | 1.19% | 2.55% | 95.68% | 91.76% | 100.00% | 0.00% |
| **`0.85`**\* | **4.36%** | **9.09%** | **4.74%** | **1.19%** | **1.91%** | **90.07%** | **81.32%** | **99.70%** | **14.38%** |
| `0.90` | 3.30% | 7.88% | 3.06% | 1.19% | 1.27% | 87.91% | 77.20% | 99.70% | 17.62% |

\* *Promoted operating threshold (`conf = 0.85`) exact counts on 1,544 crops (849 weapons, 695 rejects): Weapon FRR `37/849` (Revolver `15/165`, Semi-Auto `17/359`, Kitchen `2/168`, Folding `3/157`), Reject Recall `626/695` (Hard Neg. `296/364`, Icon `330/331`), Abstentions `222/1,544` (`0.35` = un-thresholded argmax baseline).*

![Stage 2 v2 Confusion Matrix](docs/screenshots/stage2-v2-confusion-matrix.png)

*Evaluated at `conf = 0.35` (`argmax`, un-thresholded) on the 1,544-crop held-out test set; the promoted `0.85` threshold lowers revolver false rejections from 26/165 (15.76%) to 15/165 (9.09%).*

- **CPU Latency (`CPUExecutionProvider`, 1,544 crops):** **3.54 ms/crop** mean (`3.17 ms` median, `5.42 ms` P95) for preprocess + ONNX inference; **3.93 ms/crop** end-to-end `OnnxStage2Classifier.classify()`.
- **Unseen End-to-End Smoke Check (`backend/tests/fixtures/demo_images/`, 15 strictly unseen files):** `0/5` negative false positives, `0` weapon false rejections at promoted `conf = 0.85` (`10/11` detections accurately sub-typed above `0.79`; the lone `0.67` crop cleanly abstains).

---

## Repository Layout

```text
forensic-vision/
├── LICENSE                         # GNU AGPL-3.0 license
├── README.md
├── start.ps1                       # Windows one-click launcher (backend + frontend + browser)
├── stop.ps1                        # Clean process-tree shutdown helper
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI app factory & lifespan manager
│   │   ├── config.py               # Environment-driven Settings (pydantic-settings)
│   │   ├── api/                    # REST routers (cases, evidence, detections, reports, search, system, ws)
│   │   ├── db/                     # SQLite WAL engine, additive migrations & ORM models
│   │   ├── engine/
│   │   │   ├── hashing.py          # Streaming SHA-256 for evidence & model custody
│   │   │   ├── ingest.py           # Read-only walker & magic-byte MIME mismatch detection
│   │   │   ├── extractors.py       # EXIF/GPS, alpha-safe decode, ZIP/OOXML/TAR/7z (zip-bomb safe), video sampler
│   │   │   ├── disk_image.py       # Optional read-only raw/E01 disk image adapter (pytsk3)
│   │   │   ├── dedup.py            # Perceptual 64-bit dHash burst clustering
│   │   │   ├── detector.py         # Stage 1 ONNX detector + lazy OpenVINO plugin EP
│   │   │   ├── classifier.py       # Stage 2 ONNX 6-class classifier & rejection gate (+ NoOp fallback)
│   │   │   ├── pipeline.py         # Bounded producer-consumer scan worker, WAL checkpoints & WS telemetry
│   │   │   └── renderer.py         # Annotated JPEG previews & self-contained HTML/CSV/JSON report renderer
│   │   └── schemas/                # Pydantic v2 API request/response schemas
│   ├── scripts/
│   │   └── benchmark_providers.py  # ORT execution provider latency, throughput & RSS benchmark
│   ├── tests/
│   │   ├── fixtures/demo_images/   # 15 unseen demo images (5 handguns, 5 knives, 5 COCO negatives)
│   │   ├── test_e2e_pipeline.py
│   │   ├── test_ooxml_alpha_fixes.py
│   │   ├── test_phase3a.py
│   │   ├── test_phase3b.py
│   │   ├── test_phase3c.py
│   │   └── test_phase4_prep.py
│   └── requirements.txt
├── frontend/                       # Next.js 16 (App Router) + React 19 + TypeScript + Tailwind CSS v4
│   ├── .env.example                # Optional NEXT_PUBLIC_API_URL / NEXT_PUBLIC_WS_URL overrides
│   └── src/                        # Dashboard, CaseWorkspace, EvidenceInspectorPane, AuditLogPanel, API hooks
├── models/
│   ├── stage1/
│   │   ├── best.onnx               # Stage 1 v2 YOLO26n macro-3 detector (FP32 ONNX)
│   │   ├── best.pt                 # Stage 1 v2 PyTorch checkpoint
│   │   ├── data_stage1_v2.yaml
│   │   ├── model_manifest.json     # SHA-256 custody & test metrics manifest
│   │   └── openvino_int8/          # Calibrated OpenVINO INT8 IR (best.xml + best.bin)
│   └── stage2/
│       ├── best.onnx               # Stage 2 v2 YOLO26n-cls 6-class classifier (FP32 ONNX)
│       └── labels.json             # Class contract, normalization, conf=0.85, reject_classes & SHA-256
├── ml/                             # Reproducible dataset builders, eval scripts & Colab notebooks
│   ├── dataset_spec.md             # Taxonomy, alpha-compositing parity & split-leakage contract
│   ├── download_and_prepare.py     # DaSCI base dataset downloader
│   ├── prepare_dataset.py          # Stage 1 v1 dataset prep
│   ├── prepare_v2_dataset.py       # Stage 1 v2 dataset + COCO/icon hard-negative builder
│   ├── build_stage2_crops.py       # Leakage-free Stage 2 crop extractor
│   ├── build_real_icons.py         # Real Lucide + Bootstrap SVG icon pool builder
│   ├── build_hard_negatives_v2.py  # Open Images V7 + COCO v2 handheld hard-negative builder
│   ├── build_stage2_v2_dataset.py  # Unified Stage 2 v2 6-class dataset assembler
│   ├── eval_regression.py          # Baseline vs candidate regression harness
│   ├── export_openvino.py          # Calibrated OpenVINO IR / INT8 exporter
│   ├── stage2_v1_to_v2_map.json
│   ├── train_and_eval.ipynb        # Stage 1 v1 baseline notebook
│   ├── train_stage1_v2.ipynb       # Stage 1 v2 training & export notebook
│   ├── autolabel_stage2_subtypes.ipynb
│   └── train_stage2_cls.ipynb      # Stage 2 v2 training & evaluation notebook
└── cases/                          # Gitignored runtime SQLite databases, logs & benchmark outputs
```

---

## Fresh-Clone Setup & Launch

### Prerequisites
- **Python 3.12** (tested on 3.12.10)
- **Node.js 20 or 22** (with `npm`)
- **Git**
- *(Optional)* `pytsk3` for read-only raw / E01 forensic disk image parsing; `onnxruntime-ep-openvino` (with `onnxruntime>=1.23.0`) for lazy OpenVINO acceleration.

### 1. Clone & Install Dependencies

**Windows (PowerShell):**
```powershell
git clone <repo-url> forensic-vision
cd forensic-vision

# Backend virtual environment
Push-Location backend
python -m venv .venv
.\.venv\Scripts\pip.exe install --upgrade pip
.\.venv\Scripts\pip.exe install -r requirements.txt
Pop-Location

# Frontend dependencies (+ optional local env overrides)
Push-Location frontend
npm install
# Optional: Copy-Item .env.example .env.local
Pop-Location
```

**Linux / macOS (bash):**
```bash
git clone <repo-url> forensic-vision
cd forensic-vision

# Backend virtual environment
cd backend
python3.12 -m venv .venv
./.venv/bin/pip install --upgrade pip
./.venv/bin/pip install -r requirements.txt
cd ..

# Frontend dependencies (+ optional local env overrides)
cd frontend
npm install
# Optional: cp .env.example .env.local
cd ..
```

### 2. Launch the Workstation

#### Windows One-Click Launcher (Recommended)
```powershell
.\start.ps1
```
- Starts FastAPI on `http://127.0.0.1:8000` and Next.js on `http://localhost:3000`, then opens the workstation in your browser.
- Supports `-Detached` (background), `-NoBrowser`, `-BackendPort`, and `-FrontendPort`.
- Press `Ctrl+C` in the launcher window—or run `.\stop.ps1` from another terminal—to shut down both process trees cleanly.

#### Manual Side-by-Side Launch (Windows / Linux / macOS)
- **Terminal 1 — FastAPI Backend:**
  ```powershell
  # Windows PowerShell
  Push-Location backend
  .\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
  ```
  ```bash
  # Linux / macOS
  cd backend && ./.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
  ```
- **Terminal 2 — Next.js Frontend:**
  ```bash
  cd frontend && npm run dev
  ```

Open the analyst workstation at **`http://localhost:3000`** (interactive OpenAPI docs at **`http://127.0.0.1:8000/docs`**).

---

## Configuration Reference

All backend settings in [backend/app/config.py](backend/app/config.py) load from environment variables (or `backend/.env` with `FORENSIC_VISION_` prefix):

| Environment Variable | Default | Purpose |
|---|---|---|
| `FORENSIC_VISION_DEFAULT_PROVIDER` | `CPUExecutionProvider` | ONNX Runtime execution provider (`CPUExecutionProvider` or `OpenVINOExecutionProvider`) |
| `FORENSIC_VISION_DEFAULT_CONFIDENCE_THRESHOLD` | `0.35` | Default Stage 1 detection confidence threshold |
| `FORENSIC_VISION_DEFAULT_VIDEO_SAMPLE_FPS` | `1.0` | Video frame sampling rate (frames/sec) |
| `SCAN_WORKERS` | `3` | Producer threads for parallel file walking, hashing & decoding (`1–16`) |
| `SCAN_QUEUE_SIZE` | `16` | Bounded in-memory queue ahead of ONNX consumer (`2–256`) |
| `MIN_SCAN_DIMENSION` | `0` | Optional minimum image width/height (px) to skip tiny thumbnails (`0` = disabled) |
| `STAGE2_ENABLED` | `true` | Enable Stage 2 ONNX 6-class classifier & rejection gate |
| `STAGE2_MODEL_PATH` | `models/stage2/best.onnx` | Path to Stage 2 ONNX model |
| `STAGE2_LABELS_PATH` | `models/stage2/labels.json` | Path to Stage 2 manifest (`classes`, `confidence_threshold`, `reject_classes`) |
| `STAGE2_CROP_PADDING` | `0.10` | Symmetric crop expansion around Stage 1 bounding boxes |
| `DEDUP_ENABLED` | `true` | Enable 64-bit perceptual dHash burst clustering |
| `DEDUP_HAMMING_THRESHOLD` | `6` | Maximum dHash Hamming distance for same burst cluster (`0–64`) |
| `ARCHIVE_MAX_MEMBER_BYTES` | `52428800` (50 MB) | Max uncompressed size of a single archive member |
| `ARCHIVE_MAX_TOTAL_BYTES` | `524288000` (500 MB) | Max total uncompressed bytes read per archive container |
| `ARCHIVE_MAX_COMPRESSION_RATIO` | `100.0` | Zip-bomb compression ratio cutoff |
| `ARCHIVE_MAX_MEMBERS` | `5000` | Max members scanned per container |
| `ARCHIVE_MAX_DEPTH` | `2` | Max nested archive recursion depth |

### Provider Benchmarking & Optional OpenVINO Export
```powershell
# Benchmark CPU / OpenVINO latency, throughput & peak RSS delta (writes cases/benchmark_providers.json)
Push-Location backend
.\.venv\Scripts\python.exe scripts\benchmark_providers.py
Pop-Location
```
To re-export OpenVINO IR / INT8 models (`ml/export_openvino.py`), install `ultralytics[export-openvino]` in a **separate ML virtual environment** so `backend/.venv` remains lightweight; INT8 calibration strictly requires a populated weapon dataset YAML (`--data`).

---

## Running Verification Tests & Build

```powershell
# Backend test suite (27 tests: E2E, OOXML/alpha, Phase 3A/3B/3C, Phase 4 prep)
Push-Location backend
.\.venv\Scripts\python.exe -m pytest -v
Pop-Location

# Frontend TypeScript check & production build
Push-Location frontend
npm run typecheck
npm run build
Pop-Location
```

---

## Credits, Datasets & Licenses

This repository is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE), matching the licensing of the included Ultralytics YOLO weights and training notebooks.

| Component / Dataset | Role | License |
|---|---|---|
| **Ultralytics YOLO (`yolo26n`, `yolo26n-cls`)** | Stage 1 & Stage 2 model architectures, training & export | GNU AGPL-3.0 |
| **DaSCI Weapon Detection Dataset** (Univ. of Granada) | Base handgun & bladed-weapon training/test annotations | Academic / Research (DaSCI) |
| **COCO `val2017`** | Handheld confuser & cluttered-scene hard negatives (`knife` excluded) | CC BY 4.0 |
| **Open Images V7** | Stage 2 v2 weapon-shaped handheld tool/device hard negatives (weapons excluded) | CC BY 4.0 (annotations) / CC BY 2.0 (images) |
| **Lucide Icons** | Workstation UI icons & Stage 2 v2 real `graphic_icon` pool | ISC License |
| **Bootstrap Icons** | Stage 2 v2 real `graphic_icon` pool | MIT License |

---

## v1.1 Roadmap

- **`long_gun` Activation & Long-Gun Sub-Types:** Curate leakage-free rifle/shotgun training & evaluation sets to activate Stage 1 class `1` (`long_gun`) and expand Stage 2 with `rifle`, `shotgun`, and optional `replica_toy` classes.
- **Multi-Gun Revolver FRR Hardening:** Add targeted multi-gun/cluttered-frame augmentation and clean noisy upstream labels to push Stage 2 `revolver` FRR below 5%.
- **OpenVINO INT8 Acceleration for Stage 2:** Calibrate and benchmark INT8 OpenVINO IR for Stage 2 alongside Stage 1 INT8 inference.
- **Cross-Platform Launchers & Packaging:** Add native Linux/macOS `start.sh` / `stop.sh` helpers and streamlined offline workstation packaging.
