# Forensic Vision AI — Offline Digital Forensic Visual Triage Platform (`v1.1.0`)

[![CI](https://github.com/Ahmed-Adel09/forensic-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/Ahmed-Adel09/forensic-vision/actions/workflows/ci.yml)

A self-contained, strictly read-only, air-gap-friendly digital forensic visual triage platform for 3-family weapon detection (`handgun`, `long_gun`, `bladed_weapon`), 8-class fine-grained sub-type classification & rejection gating (`revolver`, `semi_auto_pistol`, `rifle`, `shotgun`, `kitchen_knife`, `folding_tactical_knife`, `non_weapon_false_positive`, `graphic_icon`), SHA-256 chain-of-custody hashing, magic-byte disguised-file detection, hardened in-memory container extraction, perceptual burst deduplication, keyboard-driven analyst triage, and auditable self-contained forensic reporting.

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

## Key Capabilities (`v1.1.0`)

- **Strictly Read-Only Ingestion & Chain of Custody:** Never modifies source evidence files or timestamps. Computes SHA-256 hashes for evidence files, archive containers, inner archive members, and active Stage 1 / Stage 2 ONNX model weights, persisting them across SQLite metadata, chronological `audit_logs`, and all exported reports.
- **Magic-Byte Disguised-File Detection:** Identifies true media/container types via file signatures (`filetype`) rather than trusting extensions, flagging disguised artifacts (e.g., a JPEG weapon photo renamed to `.txt`) with `extension_mismatch=true`.
- **Hardened In-Memory Extractors (Zero Temp Extraction):** Inspects images inside **ZIP**, **OOXML/Office** (`.docx`, `.pptx`, `.xlsx`, `.odt`, `.ods`, `.odp`, `.epub`), **TAR** (`.tar`, `.tar.gz`/`.tgz`, `.tar.bz2`, `.tar.xz`), and **7z** archives entirely in memory with zip-bomb caps (`ARCHIVE_MAX_*`) and path-traversal sanitization. Also supports deterministic **video frame sampling** (`frame_timestamp_ms`) and optional read-only **raw / E01 disk images** (`pytsk3`).
- **Alpha-Safe, EXIF-Oriented Decoding:** Applies EXIF orientation and composites transparent images (`RGBA`/`LA`/palette PNGs) onto neutral gray `(128, 128, 128)` before inference to avoid black-silhouette false positives, while extracting EXIF camera and GPS coordinates.
- **Perceptual dHash Burst Deduplication:** Groups near-duplicate photo bursts and sequential video frames using 64-bit difference hashes (configurable Hamming threshold, default `6`) with one-click cluster review.
- **Two-Stage Offline ONNX Runtime Pipeline (3 Families / 8 Classes):** Runs **Stage 1 v3 (`yolo26n`)** 3-class macro detection (`handgun`, `long_gun`, `bladed_weapon`) followed by **Stage 2 v3 (`yolo26n-cls`)** 8-class fine-grained classification & rejection gating (`conf = 0.85`) exclusively on Stage 1 crops (zero Stage 2 cost on clean images). Supports crash-safe SQLite WAL checkpointing, pause/resume with zero duplicates, and cross-case SHA-256 / dHash intelligence.
- **Analyst Workstation & Offline Reports:** Dark Next.js workstation with live WebSocket telemetry, dynamic Stage 1/Stage 2 filters, family-coded badges (`handgun` red, `long_gun` / `rifle` / `shotgun` purple, `bladed_weapon` orange, reject classes amber), keyboard-driven review (`C`/`F`/`Shift+C`/`Shift+F`/arrows), on-the-fly annotated JPEG previews, and direct export of **self-contained HTML** (zero external CDN requests), **CSV**, and **JSON** forensic reports.

---

## Architecture & Class Taxonomy

```mermaid
flowchart TD
    SRC["Seized Media (Read-Only)<br/>Images · Videos · ZIP/OOXML/TAR/7z · E01/RAW"] --> INGEST["Magic-Byte Ingest & SHA-256 Hashing<br/>(Detects Disguised Extensions)"]
    INGEST --> EXTRACT["Hardened In-Memory Extractors<br/>ZIP / OOXML / TAR / 7z (Zip-Bomb Caps)<br/>Video Sampler · Optional pytsk3 Disk Adapter<br/>EXIF/GPS + Neutral-Gray Alpha-Safe Decode"]
    EXTRACT --> DEDUP["Perceptual dHash Burst Clustering<br/>(64-bit dHash, Hamming <= 6)"]
    DEDUP --> S1["Stage 1 v3 Detector (ONNX Runtime)<br/>YOLO26n · 640x640 · conf=0.35<br/>3 Macro Classes: handgun · long_gun · bladed_weapon"]
    S1 -->|Detected Crops + 10% Pad| S2["Stage 2 v3 Classifier & Rejection Gate (ONNX)<br/>YOLO26n-cls · 224x224 · conf=0.85<br/>6 Weapon Sub-Types + 2 Reject Classes (8 Total)"]
    S1 -->|No Detections| DB
    S2 --> DB["SQLite WAL Database & Audit Logs<br/>Checkpointing · Pause/Resume · SHA-256 Custody"]
    DB --> API["FastAPI REST API & WebSocket Telemetry<br/>Cross-Case Hash Search · Annotated Previews"]
    API --> UI["Next.js Analyst Workstation<br/>Keyboard Triage · Burst Cluster Review"]
    API --> REP["Offline Forensic Reports<br/>Self-Contained HTML · CSV · JSON"]
```

### Active Class Schema (`v1.1.0`)

| Stage | ID | Class Name | Role / Family | Notes |
|---|---:|---|---|---|
| **Stage 1 v3** | `0` | `handgun` | Macro weapon family | Pistols, revolvers, compact handguns |
| **Stage 1 v3** | `1` | `long_gun` | Macro weapon family | Rifles, carbines, shotguns, tactical long firearms |
| **Stage 1 v3** | `2` | `bladed_weapon` | Macro weapon family | Kitchen knives, folding/tactical knives, fixed blades |
| **Stage 2 v3** | `0` | `folding_tactical_knife` | Weapon sub-type (`bladed_weapon`) | Folding, pocket, tactical, fixed-blade knives |
| **Stage 2 v3** | `1` | `graphic_icon` | **Reject class** (`reject_classes`) | Slide icons, SVG UI glyphs, clipart, logos |
| **Stage 2 v3** | `2` | `kitchen_knife` | Weapon sub-type (`bladed_weapon`) | Chef, paring, utility, and culinary knives |
| **Stage 2 v3** | `3` | `non_weapon_false_positive` | **Reject class** (`reject_classes`) | Handheld tools, phones, drills, everyday confusers |
| **Stage 2 v3** | `4` | `revolver` | Weapon sub-type (`handgun`) | Cylinder-fed handguns |
| **Stage 2 v3** | `5` | `rifle` | Weapon sub-type (`long_gun`) | Bolt-action, semi-auto, tactical rifles & carbines |
| **Stage 2 v3** | `6` | `semi_auto_pistol` | Weapon sub-type (`handgun`) | Slide-action / magazine-fed pistols |
| **Stage 2 v3** | `7` | `shotgun` | Weapon sub-type (`long_gun`) | Pump-action, break-action, semi-auto shotguns |

---

## Model Cards & Held-Out Evaluation

Both ONNX models execute offline on `CPUExecutionProvider` by default (with optional lazy `OpenVINOExecutionProvider`). Each model's SHA-256 digest is verified at load time and recorded in `cases.model_sha256`, `cases.stage2_model_sha256`, `audit_logs`, and all exported reports.

### Stage 1 v3 — 3-Class Macro Weapon Detector (`models/stage1/best.onnx`)

- **Backbone / Input:** `yolo26n` (`640×640` letterbox, RGB `[0, 1]`, FP32 ONNX `9.40 MB`; calibrated OpenVINO INT8 IR included in [models/stage1/openvino_int8/](models/stage1/openvino_int8/)).
- **SHA-256 (`models/stage1/best.onnx`):** `93b40201434343cc55fcd2299e0324008fab3a98cb69fc1e8e7c0549e051dbe5` ([model_manifest.json](models/stage1/model_manifest.json)).
- **Dataset (`12,570` images, 70/15/15 split; `34.38%` hard negatives per split):** `8,800` train (`6,978` boxes, `3,025` hard negatives), `1,885` val (`1,504` boxes, `648` hard negatives), `1,885` held-out test (`1,467` boxes: `507` `handgun`, `632` `long_gun`, `328` `bladed_weapon`, plus `648` hard negatives). Zero cross-split leakage and zero holdout overlap verified.

| Metric (Held-Out Test Set — `1,885` Images) | Value | Per-Class / Detail |
|---|---:|---|
| **Macro `mAP@50`** | **0.8791** | `handgun` **0.8878** · `long_gun` **0.8173** · `bladed_weapon` **0.9322** |
| **Macro `mAP@50-95`** | **0.6093** | `handgun` `0.6807` · `long_gun` `0.5228` · `bladed_weapon` `0.6244` |
| **Precision / Recall** | **0.9175 / 0.8026** | `handgun` `0.9102 / 0.8047` · `long_gun` `0.8979 / 0.7373` · `bladed_weapon` `0.9444 / 0.8659` |
| **Unseen `long_gun` Holdout Recall** (`10` imgs, `conf=0.35`) | **10/10 (100%)** | `12/13` (`92.31%`) GT box recall @ IoU 0.50 ([holdout_onnx_smoke_test.json](models/stage1/holdout_onnx_smoke_test.json)) |
| **CPU ONNX Latency (Holdout Smoke Test)** | **23.6 ms median** | `25.4 ms` mean (`CPUExecutionProvider`, `640×640`) |

![Stage 1 v3 Normalized Confusion Matrix](models/stage1/confusion_matrix_normalized.png)

*Stage 1 v3 held-out test normalized confusion matrix (`1,885` images; raw counts available in [models/stage1/confusion_matrix.png](models/stage1/confusion_matrix.png)). Note: Ultralytics validation confusion matrices aggregate low-confidence background proposals across the evaluation sweep; production triage operates at `conf = 0.35` paired with Stage 2 gating.*

### Stage 2 v3 — 8-Class Sub-Type Classifier & Rejection Gate (`models/stage2/best.onnx`)

- **Backbone / Input:** `yolo26n-cls` (`224×224` RGB `[0, 1]`, `10%` symmetric crop padding, neutral-gray `(128, 128, 128)` alpha compositing, FP32 ONNX `5.90 MB`).
- **SHA-256 (`models/stage2/best.onnx`):** `1f3f5a3887c4f6a1b578ca11ee9b7e576013e19335e633f336618285121d3f86` ([labels.json](models/stage2/labels.json) · [model_manifest.json](models/stage2/model_manifest.json)).
- **Operating Threshold:** `confidence_threshold = 0.85`. When top-1 probability is `< 0.85`, `OnnxStage2Classifier` **abstains** (`stage2_subtype = null`), preserving the Stage 1 detection cleanly without risking a false rejection.
- **Dataset (`14,161` crops, 70/15/15 split; `2.59×` max class imbalance):** `9,885` train / `2,135` val / `2,141` held-out test crops (`1,446` weapon crops across 6 sub-types + `695` reject crops across `non_weapon_false_positive` and `graphic_icon`). Zero crop SHA-256 leakage, zero source-image SHA-256 leakage, and zero holdout overlap verified.
- **ONNX / PyTorch Parity:** **100%** (`32/32` Top-1 agreement, max absolute probability diff `3.53e-06` using exact `classifier.py` preprocessing).

#### Held-Out Test Evaluation (`2,141` Crops: `1,446` Weapons, `695` Rejects)

| Operating Point | Selective Acc. | Coverage (Abstain) | Weapon FRR (Count) | Reject Recall | Per-Class Weapon FRR (`revolver` / `semi_auto` / `rifle` / `shotgun` / `kitchen` / `folding`) |
|---|---:|---:|---:|---:|---|
| Raw `argmax` (`0.00`) | **83.89%** Top-1 (`82.02%` Macro-F1) | 100.00% (0.00%) | 4.36% (63/1,446)\* | 88.78% (`graphic_icon`: **100.00%**) | — |
| `conf = 0.70` | 88.20% | 89.49% (10.51%) | 2.70% (39/1,446) | 85.18% | 4.85% / 4.74% / 2.22% / 2.54% / 0.00% / 0.00% |
| `conf = 0.80` | 89.82% | 85.33% (14.67%) | 2.14% (31/1,446) | 84.17% | 3.64% / 3.90% / 1.66% / 2.12% / 0.00% / 0.00% |
| **`conf = 0.85` (Promoted)** | **91.34%** | **81.97%** (18.03%) | **1.66%** (24/1,446) | **83.31%** | **3.64% / 3.06% / 0.83% / 1.69% / 0.00% / 0.00%** |
| `conf = 0.90` | 92.86% | 78.47% (21.53%) | 1.59% (23/1,446) | 82.30% | 3.03% / 3.06% / 0.83% / 1.69% / 0.00% / 0.00% |

\* *Promoted `conf = 0.85` cuts overall weapon false-rejection rate from `4.36%` (`v1.0.0`) to **`1.66%`** (`24/1,446` crops) and lowers `revolver` FRR from `9.09%` (`v1.0.0`) to **`3.64%`**, with **`0.00%` FRR** on both bladed-weapon sub-types. Full sweep data in [models/stage2/threshold_sweep.csv](models/stage2/threshold_sweep.csv) and [models/stage2/eval_metrics.json](models/stage2/eval_metrics.json).*

#### Stage 2 v3 Per-Class Held-Out Metrics (Raw `argmax`, `2,141` Test Crops)

| Stage 2 Class | Precision | Recall | F1 | Test Support |
|---|---:|---:|---:|---:|
| `graphic_icon` *(reject)* | 0.9881 | **1.0000** | 0.9940 | 331 |
| `semi_auto_pistol` | 0.8825 | 0.8579 | 0.8701 | 359 |
| `rifle` | 0.8311 | 0.8726 | 0.8514 | 361 |
| `non_weapon_false_positive` *(reject)* | 0.8437 | 0.7857 | 0.8137 | 364 |
| `kitchen_knife` | 0.7344 | 0.8393 | 0.7833 | 168 |
| `shotgun` | 0.7778 | 0.7415 | 0.7592 | 236 |
| `revolver` | 0.7412 | 0.7636 | 0.7522 | 165 |
| `folding_tactical_knife` | 0.7500 | 0.7261 | 0.7379 | 157 |

![Stage 2 v3 Normalized Confusion Matrix](models/stage2/confusion_matrix_normalized.png)

*Stage 2 v3 held-out test row-normalized confusion matrix (`2,141` crops; raw counts available in [models/stage2/confusion_matrix.png](models/stage2/confusion_matrix.png)).*

### End-to-End Unseen Fixture Verification & CPU Latency (`demo_images/`, `19` Files)

On the expanded `19`-image E2E fixture suite (`5` handguns, `4` unseen long guns [`2` rifles + `2` shotguns], `5` bladed weapons, `5` COCO negatives):
- **Detection & Classification:** **14/14 (100%)** weapon image recall across all 3 macro families, **0/5 (0%)** negative false positives, **0** weapon false rejections, and clean predictions across all **6 weapon sub-types** (`revolver`, `semi_auto_pistol`, `rifle`, `shotgun`, `kitchen_knife`, `folding_tactical_knife`) at `conf = 0.85` (1 secondary knife crop cleanly abstains), plus `1.00` `graphic_icon` rejection on alpha-composited flat icons.
- **Measured Warm CPU End-to-End Latency** *(Intel Xeon @ 2.00 GHz, 4 vCPUs, `CPUExecutionProvider`, 5 passes × 19 images = 95 image runs, 75 Stage 2 crops)*:
  - **Stage 1 (`640×640`):** `75.49 ms` mean / `79.70 ms` median / `105.84 ms` P95 per image
  - **Stage 2 (`224×224`):** `8.70 ms` mean / `9.21 ms` median / `11.43 ms` P95 per crop (`0.00 ms` on clean negative images)
  - **Combined End-to-End (Stage 1 + Stage 2):** **`82.38 ms/img` mean** / **`88.81 ms/img` median** / `116.04 ms/img` P95 (`91.26 ms` mean on flagged images; `57.54 ms` mean on clean negatives). On higher-clock desktop/Colab CPUs, Stage 1 v3 runs at **`23.6 ms` median** (`25.4 ms` mean).

---

## Leakage-Proof Data Pipeline (SHA-256 + dHash + SigLIP)

To prevent train/val/test contamination and resolve upstream label noise across multi-source firearm datasets, `v1.1.0` uses a three-stage curation pipeline implemented in `ml/`:

1. **Exact Cryptographic Deduplication (`SHA-256`):** Computes raw and EXIF-transposed neutral-gray `(128, 128, 128)` RGB SHA-256 digests across every source pool (`DaSCI`, `Open Images V7`, `COCO val2017`, `Roboflow` shotgun sets, and SVG icon pools). Enforces strict ImageID-aligned `70% train / 15% val / 15% test` splits shared identically between Stage 1 and Stage 2, with zero cross-split SHA-256 overlap and zero holdout/demo overlap verified programmatically.
2. **Perceptual Near-Duplicate Clustering (`64-bit dHash`, `Hamming ≤ 6`):** Collapses Roboflow `.rf.<hash>` augmented siblings to a single canonical source frame and removes cross-dataset and intra-dataset near-duplicates (e.g., pruning `440` near-duplicates from `Shotgun.v1i.yolov8`—including `190` overlaps with Open Images—and `70` from `Shotgun.v2i.yolov8`). Remaining visual clusters are assigned atomically to a single split so burst/re-encoded photos can never straddle train and test.
3. **Zero-Shot Sub-Type Verification (`SigLIP ViT-SO400M-14-384`, `webli`):** Raw Open Images V7 `Rifle` and `Shotgun` annotations heavily overlap (`67%–95%` of clean shotgun images also carry overlapping rifle boxes) and contain occasional non-firearm noise. All `10%`-padded neutral-gray crops are scored with a balanced 3-group multi-prompt SigLIP ensemble (`rifle`, `shotgun`, `non_long_gun_junk`) using a confidence margin threshold (`margin ≥ 0.08`) to filter out non-weapon junk and produce clean `rifle` vs. `shotgun` Stage 2 labels (with contact-sheet manual audits).

---

## Limitations & Error Analysis

- **Intra-Family Crop Ambiguity (Blades & Long Guns):** On tight `224×224` Stage 2 crops, most misclassifications occur *within* the same weapon family rather than across families or as false rejections: `folding_tactical_knife` ↔ `kitchen_knife` (`24.2%` / `15.5%` un-thresholded) and `shotgun` ↔ `rifle` (`11.4%` / `6.6%` un-thresholded—for example, tactical magazine-fed shotguns or wooden-stock rifles when receiver/barrel geometry is partially cropped). At the promoted `conf = 0.85` gate, rifle↔shotgun swaps drop from `51` (`8.5%`) to `26` (`11` rifle→shotgun, `15` shotgun→rifle) via safe abstention while preserving the Stage 1 `long_gun` flag.
- **CCTV Motion Blur & Low-Light Degradation:** Severe motion blur, low-bitrate surveillance re-encoding, and night-vision grain soften barrel, slide, and blade edges, lowering Stage 1 recall on distant `long_gun` frames (`0.7373` held-out test recall) and increasing Stage 2 abstentions.
- **Tiny or Heavily Occluded Grips & Blades:** Partially concealed firearms (hands covering grips/receivers, holstered pistols, weapons tucked behind clutter) or thin distant knife blades produce low-pixel crops that can fall below Stage 1 `conf = 0.35` or abstain in Stage 2.
- **Realistic Replicas, Airsoft, Paintball & Props:** Photorealistic airsoft firearms, paintball markers, theatrical props, and detailed toy replicas are visually indistinguishable from live weapons in 2D RGB imagery and are intentionally surfaced for human forensic verification rather than automatically discarded.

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
│   │   ├── main.py                 # FastAPI app factory, lifespan & /api/health (Stage 1 + Stage 2 classes)
│   │   ├── config.py               # Environment-driven Settings (pydantic-settings, v1.1.0)
│   │   ├── api/                    # REST routers (cases, evidence, detections, reports, search, system, ws)
│   │   ├── db/                     # SQLite WAL engine, additive migrations & ORM models
│   │   ├── engine/
│   │   │   ├── hashing.py          # Streaming SHA-256 for evidence & model custody
│   │   │   ├── ingest.py           # Read-only walker & magic-byte MIME mismatch detection
│   │   │   ├── extractors.py       # EXIF/GPS, alpha-safe decode, ZIP/OOXML/TAR/7z (zip-bomb safe), video sampler
│   │   │   ├── disk_image.py       # Optional read-only raw/E01 disk image adapter (pytsk3)
│   │   │   ├── dedup.py            # Perceptual 64-bit dHash burst clustering
│   │   │   ├── detector.py         # Stage 1 v3 ONNX 3-class detector + lazy OpenVINO plugin EP
│   │   │   ├── classifier.py       # Stage 2 v3 ONNX 8-class classifier & rejection gate (+ NoOp fallback)
│   │   │   ├── pipeline.py         # Bounded producer-consumer scan worker, WAL checkpoints & WS telemetry
│   │   │   └── renderer.py         # Annotated JPEG previews & self-contained HTML/CSV/JSON report renderer
│   │   └── schemas/                # Pydantic v2 API request/response schemas
│   ├── scripts/
│   │   └── benchmark_providers.py  # ORT execution provider latency, throughput & RSS benchmark
│   ├── tests/
│   │   ├── fixtures/demo_images/   # 19 unseen fixtures (5 handguns, 4 long guns [2 rifles + 2 shotguns], 5 knives, 5 COCO negatives)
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
│   │   ├── best.onnx               # Stage 1 v3 YOLO26n 3-class detector (FP32 ONNX)
│   │   ├── best.pt                 # Stage 1 v3 PyTorch checkpoint
│   │   ├── data_stage1_v3.yaml
│   │   ├── model_manifest.json     # SHA-256 custody & held-out test metrics manifest
│   │   ├── holdout_onnx_smoke_test.json
│   │   ├── confusion_matrix.png
│   │   ├── confusion_matrix_normalized.png
│   │   ├── results.csv
│   │   └── openvino_int8/          # Calibrated OpenVINO INT8 IR (best.xml + best.bin)
│   └── stage2/
│       ├── best.onnx               # Stage 2 v3 YOLO26n-cls 8-class classifier (FP32 ONNX)
│       ├── best.pt                 # Stage 2 v3 PyTorch checkpoint
│       ├── labels.json             # 8-class contract, normalization, conf=0.85, reject_classes & SHA-256
│       ├── model_manifest.json     # SHA-256 custody, dataset audit & held-out test metrics
│       ├── eval_metrics.json       # Full per-class metrics, confusion matrix & threshold sweep
│       ├── threshold_sweep.csv
│       ├── threshold_sweep.json
│       ├── confusion_matrix.png
│       └── confusion_matrix_normalized.png
├── ml/                             # Reproducible dataset builders, eval scripts & Colab notebooks
│   ├── dataset_spec.md             # Taxonomy, alpha-compositing parity & split-leakage contract
│   ├── download_and_prepare.py     # DaSCI base dataset downloader
│   ├── prepare_dataset.py          # Stage 1 v1 dataset prep
│   ├── prepare_v2_dataset.py       # Stage 1 v2/v3 dataset + COCO/icon hard-negative builder
│   ├── build_stage2_crops.py       # Leakage-free Stage 2 crop extractor
│   ├── build_real_icons.py         # Real Lucide + Bootstrap SVG icon pool builder
│   ├── build_hard_negatives_v2.py  # Open Images V7 + COCO v2 handheld hard-negative builder
│   ├── build_stage2_v2_dataset.py  # Stage 2 v2 6-class dataset assembler
│   ├── build_openimages_long_gun.ipynb  # v1.1 Open Images V7 long-gun downloader & holdout splitter
│   ├── autolabel_long_gun_subtypes.ipynb # v1.1 SigLIP rifle/shotgun zero-shot verifier & re-stratifier
│   ├── merge_extra_shotgun.ipynb   # v1.1 Roboflow shotgun dedup (SHA-256 + dHash) & SigLIP merger
│   ├── train_stage1_v3.ipynb       # Stage 1 v3 3-class YOLO26n training, eval & ONNX/INT8 export
│   ├── train_stage2_v3.ipynb       # Stage 2 v3 8-class YOLO26n-cls training, threshold sweep & ONNX export
│   ├── eval_regression.py          # Baseline vs candidate regression harness
│   └── export_openvino.py          # Calibrated OpenVINO IR / INT8 exporter
└── cases/                          # Gitignored runtime SQLite databases, logs & benchmark outputs
```

---

## Fresh-Clone Setup & Launch

### Prerequisites
- **Python 3.12** (tested on 3.12.10–3.12.16)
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
| `STAGE2_ENABLED` | `true` | Enable Stage 2 ONNX 8-class classifier & rejection gate |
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
# Backend test suite (29 tests: E2E 3-family/8-class, manifest SHA-256, OOXML/alpha, Phase 3A/3B/3C, Phase 4 prep)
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
| **DaSCI Weapon Detection Dataset** (Univ. of Granada) | Base `handgun` & `bladed_weapon` training/test annotations | Academic / Research (DaSCI) |
| **Open Images V7** | `long_gun` (`Rifle` `/m/06c54`, `Shotgun` `/m/06nrc`) positive images & Stage 2 weapon-shaped handheld tool/device hard negatives | CC BY 4.0 (annotations) / CC BY 2.0 (images) |
| **COCO `val2017`** | Handheld confuser & cluttered-scene hard negatives (`knife` excluded) | CC BY 4.0 |
| **Roboflow Universe — `Shotgun.v1i.yolov8`** (`ahmed-nk0ab/shotgun-9fiot-gd4fn` v1) | Supplemental `long_gun` / `shotgun` dataset (`289` deduped images, `231` SigLIP-verified Stage 2 crops) | CC BY 4.0 |
| **Roboflow Universe — `Shotgun.v2i.yolov8`** ([`learn-cm6gs/shotgun-yxlp3`](https://universe.roboflow.com/learn-cm6gs/shotgun-yxlp3) v2) | Supplemental `long_gun` / `shotgun` dataset (`791` deduped images, `942` SigLIP-verified Stage 2 crops) | MIT License |
| **Lucide Icons** | Workstation UI icons & Stage 2 real `graphic_icon` pool | ISC License |
| **Bootstrap Icons** | Stage 2 real `graphic_icon` pool | MIT License |
| **OpenCLIP / SigLIP (`ViT-SO400M-14-SigLIP-384`)** | Offline zero-shot sub-type auto-labeling & dataset audit (`ml/` Colab notebooks only) | MIT / Apache-2.0 |

---

## Roadmap (`v1.2+`)

- **OpenVINO INT8 Acceleration for Stage 2:** Calibrate and benchmark INT8 OpenVINO IR for Stage 2 alongside Stage 1 INT8 inference.
- **Cross-Platform Launchers & Packaging:** Add native Linux/macOS `start.sh` / `stop.sh` helpers and streamlined offline workstation packaging.
- **Optional Replica / Airsoft Flagging:** Curate a high-precision `replica_toy` / airsoft dataset as an analyst-visible advisory indicator without suppressing firearm review.
