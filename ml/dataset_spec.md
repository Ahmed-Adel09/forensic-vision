# Forensic Vision AI — Stage 1 v2 & Stage 2 Dataset Specification

This specification governs reproducible dataset preparation, hard-negative curation, split-leakage prevention, and model artifact contracts for the **Stage 1 v2** macro-detector and **Stage 2** fine-grained sub-type classifier.

---

## 1. Two-Stage Visual Triage Taxonomy

### Stage 1 v2 — Macro-Class Weapon Detector (`models/stage1/best.onnx`)
Stage 1 prioritizes **high recall** across full images, archive/Office members, and sampled video frames while suppressing everyday confusers and UI graphics.

| Class ID | Macro-Class | Scope & Included Sub-Types | Mapping from Stage 1 v1 |
| :---: | :--- | :--- | :--- |
| `0` | `handgun` | Semi-automatic pistols, revolvers, derringers, compact handguns | `0: pistol` → `0: handgun` |
| `1` | `long_gun` | Rifles, carbines, shotguns, submachine guns, tactical long firearms | *(new in v2)* |
| `2` | `bladed_weapon` | Kitchen knives, folding/tactical knives, fixed-blade knives, daggers, machetes | `1: knife` → `2: bladed_weapon` |

### Stage 2 — Fine-Grained Sub-Type Classifier (`models/stage2/best.onnx`)
Stage 2 runs **exclusively on Stage 1 cropped detections** (zero overhead on clean artifacts), refining weapon taxonomy and flagging probable false positives for analyst review.

| Class ID | Stage 2 Sub-Type | Category | In `reject_classes`? |
| :---: | :--- | :--- | :---: |
| `0` | `revolver` | Firearm (Handgun) | No |
| `1` | `semi_auto_pistol` | Firearm (Handgun) | No |
| `2` | `rifle` | Firearm (Long Gun) | No |
| `3` | `shotgun` | Firearm (Long Gun) | No |
| `4` | `kitchen_knife` | Bladed Weapon | No |
| `5` | `folding_tactical_knife` | Bladed Weapon | No |
| `6` | `replica_toy` | Non-lethal / Replica / Airsoft | Optional (analyst flag) |
| `7` | `graphic_icon` | Slide icons, clipart, UI badges, logos | **Yes** |
| `8` | `non_weapon_false_positive` | Handheld confusers & background FPs | **Yes** |

> **Forensic Custody Principle:** Stage 2 predictions in `reject_classes` are persisted verbatim in `detections.stage2_subtype` and visually flagged in the triage UI—Stage 1 detections are **never silently deleted** from the chain-of-custody database.

---

## 2. Hard-Negative Curation Buckets (Target: 20%–30% of Stage 1 v2 Images)

Stage 1 v1 trained with only ~2.3% negative images (121 / 5,185), making it susceptible to transparent presentation icons and handheld tool confusers. Stage 1 v2 mandates **three explicit hard-negative buckets** with empty YOLO `.txt` label files:

### Bucket A — UI / Slide Icons, Clipart & Office Graphics (~8%–10% of dataset)
- Transparent `RGBA` / `LA` / palette PNGs extracted from `.pptx`, `.docx`, `.xlsx`, `.pdf`, app icon packs, diagrams, flowcharts, and vector clipart.
- **Critical rule:** Decode all training/validation images with the exact same **neutral-gray `(128, 128, 128)` alpha compositing** used by `backend/app/engine/extractors.py` (`ALPHA_COMPOSITE_BG_RGB`).
- Also mine Stage 1 v1 false-positive crops from clean Office decks into Stage 2 class `graphic_icon`.

### Bucket B — Handheld Confusers (~8%–10% of dataset)
- Real photographs of objects frequently mistaken for pistols or knives in handheld poses:
  - Power tools: cordless drills, impact drivers, glue guns, heat guns, barcode scanners, hair dryers.
  - Everyday pocket items: smartphones, wallets, power banks, TV remotes, staplers, flashlights, cameras.
  - Non-weapon kitchen/desk tools: spatulas, spoons, forks, ladles, rulers, scissors, pens, paintbrushes.
- Mine any Stage 1 false-positive crops from Bucket B into Stage 2 class `non_weapon_false_positive`.

### Bucket C — Cluttered, Low-Light & Everyday Surveillance Scenes (~6%–10% of dataset)
- Indoor rooms, desks, garages, street/CCTV footage, dashcam frames, motion-blurred mobile photos, night/low-light scenes, and dense crowds without weapons.
- Ensures calibrated background rejection across real seized-drive media distributions.

---

## 3. Preprocessing & Splitting Parity Contract

To eliminate train/serve skew between Colab notebooks and the offline FastAPI backend:

1. **Alpha Compositing:** Composite `RGBA` / `LA` / `PA` / palette-transparent images onto solid neutral gray `#808080` (`(128, 128, 128)`) via `PIL.Image.alpha_composite` prior to 3-channel RGB conversion.
2. **Stage 1 Letterbox:** Square `640×640` letterbox with Ultralytics standard padding `(114, 114, 114)`, RGB channel order, `[0.0, 1.0]` float32 normalization, NCHW layout.
3. **Stage 2 Crop Padding:** Symmetric **`0.10` (`10%`)** bounding-box expansion (`STAGE2_CROP_PADDING=0.10`) clamped to `[0, width]` × `[0, height]` via `crop_detection_rgb()`.
4. **Zero Split Leakage (Mandatory):**
   - Deduplicate source images by **SHA-256** prior to splitting.
   - Split at the **source image level** (`70% train / 15% val / 15% test`, stratified by class bucket).
   - When building Stage 2 crops via `ml/build_stage2_crops.py`, **all crops originating from the same source image SHA-256 MUST reside in the exact same split**. Verify `set(train_shas) & set(val_shas) == set()`, `set(train_shas) & set(test_shas) == set()`, and `set(val_shas) & set(test_shas) == set()`.

---

## 4. `models/stage2/labels.json` Artifact Contract

`OnnxStage2Classifier` (`backend/app/engine/classifier.py`) expects `models/stage2/best.onnx` paired with `models/stage2/labels.json`:

```json
{
  "classes": [
    "revolver",
    "semi_auto_pistol",
    "rifle",
    "shotgun",
    "kitchen_knife",
    "folding_tactical_knife",
    "replica_toy",
    "graphic_icon",
    "non_weapon_false_positive"
  ],
  "input_size": 224,
  "mean": [0.0, 0.0, 0.0],
  "std": [1.0, 1.0, 1.0],
  "confidence_threshold": 0.35,
  "reject_classes": ["non_weapon_false_positive", "graphic_icon"],
  "crop_padding": 0.10,
  "alpha_composite_bg_rgb": [128, 128, 128]
}
```

- For **Ultralytics `yolo26n-cls`** exports: use `"mean": [0.0, 0.0, 0.0]` and `"std": [1.0, 1.0, 1.0]` (expects `[0, 1]` RGB).
- For **`timm` / torchvision (`ConvNeXt-Tiny`, `MobileNetV3`)** exports: use ImageNet normalization `"mean": [0.485, 0.456, 0.406]` and `"std": [0.229, 0.224, 0.225]`.
- `OnnxStage2Classifier` automatically applies softmax when model outputs are raw logits and passes through probability vectors when already softmax-normalized.
