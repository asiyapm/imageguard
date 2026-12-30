# IMAGEGUARD — Phase 1 ML Audit & Root-Cause Analysis (`docs/ML_AUDIT.md`)

**Date:** 2026-12-28  
**Scope:** Read-only audit of the training, evaluation, inference, Flask backend, and React frontend prediction pipeline. No existing code, models, or data were modified.  
**Model Audited:** `ml/saved_models/imageguard_model.keras`  
**SHA256:** `FA6B3FCEAC863D3FF575EAE42CEC28A0A69D8BE8CB4A3D853523F14B9E1D65F7`  
**Size:** 25,331,281 bytes (25.33 MB)

---

## 1. Executive Summary

IMAGEGUARD does **not** suffer from a reversed class mapping, wrong model file, double normalization, or broken singleton cache. Those core checks all passed.

Instead, the failure where many manipulated/face-swapped/AI-generated images are classified as `GENUINE PHOTO` with high confidence is caused by a **combination of empirically confirmed root causes**:

1. **CRITICAL — Severe Dataset-Source Shortcut Bias (`FF++` vs `Celeb-DF`):**  
   The training set is strongly imbalanced by dataset source (`FAKE` is 69.3% Celeb-DF / 30.7% FF++, whereas `REAL` is 47.3% Celeb-DF / 52.7% FF++). On a balanced held-out test sample (`n=600`), the model **misses 42.7% of FF++ fakes** (`mean score = 0.600`, `recall = 57.3%`) while flagging **32.0% of genuine Celeb-DF photos as fake** (`mean score = 0.955` for Celeb-DF fakes, `recall = 98.7%`).
2. **HIGH — Unvalidated Production-Only Haar Face ROI Cropping:**  
   Haar Cascade ROI cropping triggers on **0/200 (0.0%)** of the tightly cropped 299×299 test dataset images, so it was never evaluated during testing. On 109 local uploaded images, it triggered on **46/109 (42.2%)** and shifted the average score sharply toward `REAL` (**`0.263` → `0.143`, mean Δ = `-0.120`**, with **19/46 (41.3%)** shifting by more than `±0.20`).
3. **HIGH — Scope Limit, Domain Shift & Overconfident Out-of-Distribution Outputs:**  
   The model was trained *only* on 299×299 JPEG face-swap video frames from FF++ and Celeb-DF. It was never trained on fully AI-generated images, non-human images, or conventional photo edits. In `backend/instance/imageguard_dev.db` (67 scans), **47/67 (70.1%)** were predicted `REAL` (mean raw score `0.0985`, displayed confidence avg `90.15%`, up to `99.98%`), and only **4/67 (6.0%)** were predicted `FAKE`.
4. **HIGH — Misleading `UNCERTAIN` Confidence Formula & UI Labels:**  
   In `ml/scripts/inference.py:266`, `UNCERTAIN` confidence is calculated as `1 - 2 * |score - 0.5|`, which displays **`100%` confidence** at a 0.50 coin flip (observed DB average: `87.03%` for `UNCERTAIN`). In addition, the UI labels any score `< 0.35` as **`GENUINE PHOTO`** with a glowing green check mark.
5. **MEDIUM — Stale Documentation & Missing Input Eligibility Checks:**  
   `docs/MODEL.md`, `docs/DATASET.md`, `docs/EVALUATION.md`, `docs/ARCHITECTURE.md`, and `docs/DECISIONS.md` still describe the obsolete CIFAKE model. Failed face detection silently falls back to full-image resizing with no warning to the user.

---

## 2. Verified Environment & Hardware

Measured via `ml/diagnostics/phase1_audit.py`:

| Component | Verified Value |
|---|---|
| OS | Windows 11 (`Windows-11-10.0.26300-SP0`) |
| Python | `3.13.4` (`.venv\Scripts\python.exe`) |
| TensorFlow | `2.21.0` |
| Keras | `3.15.1` |
| NumPy | `2.2.6` |
| OpenCV | `4.11.0` |
| Pillow | `11.3.0` |
| scikit-learn | `1.6.1` |
| CPU | 8 logical processors |
| GPU (TF) | None (`[]` — native Windows TF ≥2.11 has no CUDA support; training must use Colab/Kaggle GPU) |
| Disk (`C:`) | 208.4 GB total, 157.9 GB used, **50.5 GB free** |

---

## 3. Pipeline Verification Summary

### 3.1 Model Artifact (Verified Clean)
- **File loaded by Flask:** `backend/app/config.py:37` defaults to `ml/saved_models/imageguard_model.keras`.
- **Ambiguity check:** Only one production `.keras` file exists in `ml/saved_models/`. (`.keras/models/` contains only the 9.4 MB ImageNet MobileNetV2 base weights `.h5`.)
- **Architecture:** `ImageGuard_MobileNetV2`
  - `[0] input_image` (`InputLayer`): `(None, 224, 224, 3)`, `float32`
  - `[1] mobilenetv2_1.00_224` (`Functional`, 154 layers): `(None, 7, 7, 1280)` — 44 trainable non-BN layers, 52 frozen `BatchNormalization` layers (`trainable BN: 0`), **no internal rescaling layer**
  - `[2] global_avg_pool` (`GlobalAveragePooling2D`): `(None, 1280)`
  - `[3] head_dropout` (`Dropout`, `rate=0.4`): `(None, 1280)`
  - `[4] prediction_sigmoid` (`Dense`, `activation='sigmoid'`): `(None, 1)`
- **Parameters:** Total `2,259,265` | Trainable `1,961,089` | Non-trainable `298,176`.
- **Singleton caching:** `get_classifier()` in `ml/scripts/inference.py:380` checks both `model_path` and `model_mtime`, so it reloads automatically if the model file is replaced on disk.
- **Note:** `dummy zeros` tensor yields `[[0.7124071]]` (bounded in `[0, 1]`, sigmoid confirmed).

### 3.2 Class Mapping (Verified Clean — No Inversion)
Traced end-to-end:
1. Dataset folders: `ml/data/faceswap/{train,val,test}/{REAL,FAKE}`
2. `data_pipeline.py:36`: `CLASS_NAMES = ["REAL", "FAKE"]` → `REAL = 0`, `FAKE = 1`
3. Kaggle training notebook (`ImageGuard_Kaggle_GPU.ipynb:123`): `CLASS_NAMES = ["REAL", "FAKE"]` → `REAL = 0`, `FAKE = 1`
4. Held-out test check (`n=100/class`): `mean(REAL) = 0.266`, `mean(FAKE) = 0.847` → **Confirmed NOT inverted.**
5. `inference.py:254`: `< 0.35` → `REAL` (`GENUINE PHOTO`), `> 0.65` → `FAKE` (`FACE-SWAPPED PHOTO`), `[0.35, 0.65]` → `UNCERTAIN`
6. `backend/app/routes/analysis.py:82`: passes `prediction`, `confidence`, `raw_score` unmodified to DB and JSON response.
7. `frontend/src/components/ConfidenceBadge.jsx:8-13`: maps `REAL` → green check (`GENUINE PHOTO`), `FAKE` → red cross (`FACE-SWAPPED PHOTO`), `UNCERTAIN` → amber (`UNCERTAIN`).
8. Grad-CAM (`inference.py:331`): `loss = logit[:, 0] if float(prob) >= 0.5 else -logit[:, 0]` — explains predicted class correctly using pre-sigmoid logits.

### 3.3 Preprocessing Parity (Minor Mismatch Found)
- Both `data_pipeline.py` and `inference.py` apply `mobilenet_v2.preprocess_input` **exactly once**, producing `float32` tensors in `[-1.0, 1.0]`. **No double normalization.**
- **Resize interpolation difference:** `tf.data` (`evaluate.py`) uses **bilinear** resize (`tf.image.resize`), whereas `inference.py:217` uses **Pillow Lanczos** (`Image.Resampling.LANCZOS`).
  - Measured across 20 held-out test images (10 REAL, 10 FAKE):
    - Max pixel diff: mean `0.0915`, max `0.3267` (on `[-1, 1]` scale)
    - Raw score diff (no ROI): mean `0.0187`, max `0.0775`
- **No EXIF correction in training/eval** (expected for FF++/Celeb-DF frames, appropriate for production phone uploads).

### 3.4 Face ROI Detection (`ml/scripts/inference.py:85-123`)
- On held-out test images (all 299×299 JPEG tight face crops): triggered on **0/200 (0.0%)** images (`crop_area >= 0.75 * img_area` always skips cropping).
- On 109 local uploaded images (aggregate check, anonymized): triggered on **46/109 (42.2%)**.
  - Full-image mean score on ROI-triggered subset: **`0.263`**
  - Cropped ROI mean score on ROI-triggered subset: **`0.143`**
  - Score delta (`ROI - Full`): mean **`-0.120`**, min **`-0.587`**, max **`+0.414`**, `|delta| > 0.20` on **19/46 (41.3%)**!
- **Impact:** The current Haar ROI step is unvalidated and strongly biases real-world predictions toward `REAL`, while silently failing to full-image resize when no face is found.

### 3.5 Test-Time Augmentation (Horizontal Flip)
Measured on `n=200` (100 REAL, 100 FAKE) test images:

| Config | Accuracy | Precision | Recall | ROC AUC | Mean (REAL) | Mean (FAKE) |
|---|---:|---:|---:|---:|---:|---:|
| No ROI, No TTA | 84.00% | 82.08% | 87.00% | 0.9247 | 0.267 | 0.845 |
| No ROI, Flip TTA | **86.00%** | **83.96%** | **89.00%** | **0.9298** | 0.266 | 0.847 |
| Haar ROI, No TTA | 84.00% | 82.08% | 87.00% | 0.9247 | 0.267 | 0.845 |
| Haar ROI, Flip TTA (PROD) | **86.00%** | **83.96%** | **89.00%** | **0.9298** | 0.266 | 0.847 |

**Finding:** Horizontal-flip TTA **helps** slightly on in-distribution test data (+2.0% accuracy, +0.0051 AUC) and is **not** a root cause of the failure.

### 3.6 Grad-CAM Explainability (`ml/scripts/inference.py:281-373`)
- Target layer: `out_relu` (final activation of `mobilenetv2_1.00_224`).
- Pre-sigmoid logit avoids vanishing gradients when sigmoid saturates near 0 or 1.
- Output verified on `celeb_fake_id0_id16_0004_f0.jpg`: shape `(299, 299, 3)`, `uint8`, min `0`, max `254`, mean `36.73`, non-zero `149,421 / 268,203`.
- Weights unchanged before/after: **`True`**.
- Latency: `1,100.6 ms` on CPU (single image).
- Minor warning: `UserWarning: The structure of inputs doesn't match the expected structure. Expected: ['input_layer_1']` because line 317 passes `inputs=[base_model.input]` as a list.
- Reminder: Grad-CAM highlights model attention, **not** proof or exact localization of tampering.

---

## 4. Dataset Source Composition & Shortcut Analysis

### 4.1 Verified Split Counts (`ml/data/faceswap/`)

| Split | REAL Total | REAL (`ffpp` / `celeb`) | FAKE Total | FAKE (`ffpp` / `celeb`) |
|---|---:|---|---:|---|
| Train | 12,196 | 6,425 (52.7%) / 5,771 (47.3%) | 12,199 | 3,741 (30.7%) / 8,458 (69.3%) |
| Val | 2,437 | 1,289 (52.9%) / 1,148 (47.1%) | 2,437 | 747 (30.7%) / 1,690 (69.3%) |
| Test | 1,636 | 865 (52.9%) / 771 (47.1%) | 1,635 | 505 (30.9%) / 1,130 (69.1%) |

All 200 sampled test images (`100 REAL`, `100 FAKE`) are **299×299, RGB, JPEG**.

### 4.2 Per-Source Test Performance (`ml/diagnostics/source_shortcut_check.py`, `n=600`)

| Subset | n | Accuracy | Precision | Recall | ROC AUC | FPR (REAL→FAKE) | FNR (FAKE→REAL) | Mean(REAL) | Mean(FAKE) | % Pred FAKE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ALL SAMPLED | 600 | 79.50% | 80.41% | 78.00% | 0.8779 | 19.0% | 22.0% | 0.291 | 0.778 | 48.5% |
| **FF++ only** | 300 | 75.67% | 90.53% | **57.33%** | 0.8345 | **6.0%** | **42.7%** | **0.221** | **0.600** | **31.7%** |
| **Celeb-DF only** | 300 | 83.33% | 75.51% | **98.67%** | 0.9594 | **32.0%** | **1.3%** | **0.360** | **0.955** | **65.3%** |

**Why the historical test metrics hid this:**  
The historical test set contained **1,130 Celeb-DF fakes** vs only **505 FF++ fakes**. Because the model flags almost every Celeb-DF image as fake (98.7% recall, 32.0% false positive rate), overall test metrics showed *more false positives (20.5%) than false negatives (14.2%)* — completely masking the **42.7% false-negative rate on FF++ fakes**!

---

## 5. Local App Database Evidence (Anonymized Aggregate Stats)

From `backend/instance/imageguard_dev.db`:

| Prediction | Count | Share | Mean `raw_score` | `raw_score` Range | Mean Displayed `confidence` |
|---|---:|---:|---:|---|---:|
| `REAL` | **47** | **70.1%** | `0.0985` | `[0.0002, 0.3409]` | **`90.15%`** |
| `UNCERTAIN` | 16 | 23.9% | `0.4750` | `[0.3540, 0.6251]` | **`87.03%`** |
| `FAKE` | 4 | 6.0% | `0.7244` | `[0.5826, 0.8063]` | `72.44%` |

*(Note: one historical `FAKE` row has `raw_score=0.5826` from before the threshold band was widened from `[0.45, 0.55]` to `[0.35, 0.65]`.)*

---

## 6. Confirmed Bugs vs Suspected Problems (Ranked by Severity)

### Confirmed Findings

| # | Severity | Finding | Evidence | Affected Files |
|---|---|---|---|---|
| C1 | **Critical** | **Dataset-source shortcut bias** (`FF++` vs `Celeb-DF`) causes **42.7% FNR on FF++ fakes** and **32.0% FPR on Celeb-DF reals** | Source counts + `source_shortcut_check.py` (`n=600`) | `ml/scripts/prepare_faceswap_dataset.py`, `ml/notebooks/ImageGuard_Kaggle_GPU.ipynb` |
| C2 | **High** | **Haar Face ROI crop shifts real-world scores strongly toward `REAL`** and was never triggered on test data (`0/200`) | `local uploads`: `46/109` triggered, mean Δ = `-0.120`, 19/46 shifted `> ±0.20` | `ml/scripts/inference.py:85-123, 209-214` |
| C3 | **High** | **Scope limit & overconfident OOD outputs**: face-swap model is uncalibrated on non-FF++/Celeb-DF photos, AI-generated images, and non-face edits; DB shows 70.1% `REAL` with avg 90.15% confidence (up to 99.98%) | `imageguard_dev.db` stats (`n=67`) | Model scope, `ml/scripts/inference.py` |
| C4 | **High** | **Misleading `UNCERTAIN` confidence formula** (`1 - 2*|score-0.5|`) reports ~87–100% "confidence" for coin-flip predictions | `inference.py:266`, DB avg `0.8703` | `ml/scripts/inference.py:266`, `ConfidenceBadge.jsx` |
| C5 | **High** | **Misleading UI label `GENUINE PHOTO`** implies verified authenticity even when no face was detected or input is out of scope | `inference.py:256`, `ConfidenceBadge.jsx:13`, `DashboardPage.jsx:59` | `ml/scripts/inference.py`, `frontend/src/components/ConfidenceBadge.jsx`, `frontend/src/pages/DashboardPage.jsx` |
| C6 | **Medium** | **No input eligibility/quality gate** (silent full-image fallback when Haar finds 0 faces) | `inference.py:209-214` | `ml/scripts/inference.py`, `backend/app/routes/analysis.py` |
| C7 | **Medium** | **Stale documentation** still describes CIFAKE 32×32 AI-image model | `docs/{MODEL,DATASET,EVALUATION,ARCHITECTURE,DECISIONS}.md` | `docs/*.md` |
| C8 | **Low–Med** | **Resize interpolation mismatch** (TF bilinear in eval vs Pillow Lanczos in inference) | `phase1_audit.py`: mean score diff `0.0187`, max `0.0775` | `ml/scripts/data_pipeline.py`, `ml/scripts/inference.py` |
| C9 | **Low** | **Grad-CAM Keras input warning** & redundant second `preprocess_image()` call per `/predict` request | `phase1_audit.py` log, `analysis.py:65,71` | `ml/scripts/inference.py:317`, `backend/app/routes/analysis.py:65-71` |

### Suspected / To Verify in Phases 2–3

| # | Suspect | Why Suspected | How to Verify |
|---|---|---|---|
| S1 | **Cross-split identity / duplicate leakage** in `prepare_faceswap_dataset.py` | Grouping uses only filename prefix regex (`_f\d+$`); same celebrity/identity could appear in both train and test videos | Phase 3: identity/perceptual-hash overlap audit |
| S2 | **Severe calibration error (overconfidence)** | Raw sigmoid outputs reach `0.0002` / `0.9998` on real-world uploads without temperature scaling | Phase 5: ECE, Brier, NLL, reliability diagram on val/test |
| S3 | **Compression / JPEG quality shortcut** between REAL and FAKE | Social media/phone uploads have different JPEG quantization and resolution than 299×299 video frames | Phase 3: JPEG quality & frequency/color distribution analysis |
| S4 | **Exact failure breakdown on user's real-world images** | Need ground-truth provenance labels (face-swap vs fully AI-generated vs Photoshop vs real) | Phase 2: user-supplied misclassified images + `ml/data/external_benchmark/` |

### Explicitly Ruled Out
- ❌ Reversed class mapping (`REAL=0, FAKE=1` verified end-to-end)
- ❌ Wrong or stale `.keras` model file loaded by Flask
- ❌ Double normalization or internal `Rescaling` layer
- ❌ Horizontal-flip TTA hurting test accuracy (it improved `84% → 86%` and AUC `0.9247 → 0.9298`)
- ❌ Grad-CAM mutating model weights or producing NaN/zero maps

---

## 7. Proposed Diagnostic Experiments & Prioritized Remediation Plan

| Priority | Phase | Action | Expected Outcome |
|---|---|---|---|
| 1 | **Phase 2** | Build `ml/data/external_benchmark/` (dev + locked holdout) with known provenance + include user's 5–10 misclassified examples; create `ml/scripts/benchmark.py` | Exact reproducible baseline per category (genuine, face-swap, AI-generated, edited, compressed, multi-face, no-face) |
| 2 | **Phase 3** | Full dataset audit: source balance, identity/video overlap, duplicate hashing, compression/color shortcuts, per-method eval | Confirm exact shortcuts before spending GPU time retraining |
| 3 | **Phase 4** | Fix preprocessing parity (canonical resize), test ROI alternatives (MTCNN/YuNet/MediaPipe vs Haar vs full-image), rebalance training sources (`FF++` vs `Celeb-DF`), add realistic JPEG/resize/blur augmentation, train versioned MobileNetV2 baseline (and controlled comparisons if needed) on Kaggle/Colab GPU | Measurably lower FF++ FNR and real-world false negatives without degrading Celeb-DF precision |
| 4 | **Phase 5** | Calibration (temperature/Platt scaling), ECE/Brier/NLL, empirical input eligibility gate (`SUPPORTED` / `LOW_QUALITY` / `OUT_OF_SCOPE` / `UNCERTAIN`), fix `UNCERTAIN` confidence display | Honest, calibrated reliability instead of `99.98%` overconfident errors |
| 5 | **Phase 6** | Design separate `SyntheticImageDetector` for fully AI-generated images (do not overload the face-swap model) | Actual coverage of AI-generated images |
| 6 | **Phase 7–9** | Assess tampering feasibility; integrate multi-detector contract; replace `GENUINE PHOTO` with `NO SUPPORTED MANIPULATION DETECTED`; update stale docs | Honest, maintainable end-to-end app |
| 7 | **Phase 10–11** | Regression tests (preprocessing parity, class mapping, ROI, OOD, calibration) + final untouched benchmark report | Verified, reproducible results |

---

## 8. Open Questions (User Input Needed)

1. Please share **5–10 misclassified images** (or their local paths + source/method: real photo, face-swap tool, AI generator like Midjourney/Gemini/Flux, or Photoshop edit) so we can include them in Phase 2 reproduction.
2. Do you have access to **Kaggle / Google Colab GPU** for Phase 4 retraining (since local Windows TF 2.21 has no GPU)?
3. Should we proceed to **Phase 2** (`ml/data/external_benchmark/` + `ml/scripts/benchmark.py`)?
