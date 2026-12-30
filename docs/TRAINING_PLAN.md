# IMAGEGUARD — Phase 4B Controlled Training Plan (`docs/TRAINING_PLAN.md`)

**Date:** 2026-12-28  
**Status:** Planned only — **NO training initiated.** Waiting for user approval before Phase 4B.

---

## 1. Controlled Experiment Matrix (`ml/configs/experiments_v2/`)

All MobileNetV2 runs share identical seed (`42`), input shape (`224×224×3`), canonical bilinear resize, `[-1, 1]` external normalization, optimizer schedules, and early-stopping criteria so each change's effect can be measured cleanly:

| Experiment | Config File | Manifest / Split | Source Weights | Robustness Aug | Purpose |
|---|---|---|---|---|---|
| **Exp A** | [exp_a_clean_split.json](file:///c:/Users/user/OneDrive/Desktop/Imageguard/ml/configs/experiments_v2/exp_a_clean_split.json) | `manifest_v2_splits.csv` (`v2_split`) | Off | Off | Clean leak-free baseline (measures how much of old `0.9102` AUC came from leakage!) |
| **Exp B** | [exp_b_source_balanced.json](file:///c:/Users/user/OneDrive/Desktop/Imageguard/ml/configs/experiments_v2/exp_b_source_balanced.json) | `manifest_v2_splits.csv` (`v2_split`) | **On** (`sample_weight_balanced`) | Off | Isolates effect of balancing `FF++` vs `Celeb-DF` inside each class |
| **Exp C** | [exp_c_robust_aug.json](file:///c:/Users/user/OneDrive/Desktop/Imageguard/ml/configs/experiments_v2/exp_c_robust_aug.json) | `manifest_v2_splits.csv` (`v2_split`) | **On** | **On** | Isolates effect of JPEG/blur/color/scale robustness augmentation |
| **Exp D** | [exp_d_unseen_dfd_holdout.json](file:///c:/Users/user/OneDrive/Desktop/Imageguard/ml/configs/experiments_v2/exp_d_unseen_dfd_holdout.json) | `manifest_v2_all.csv` (`v2_split_exp_d_no_dfd`) | **On** | **On** | **Unseen method test:** 100% of Google DFD (`2,000` frames) excluded from train & val |
| **Exp E** *(conditional)* | [exp_e_arch_comparison_template.json](file:///c:/Users/user/OneDrive/Desktop/Imageguard/ml/configs/experiments_v2/exp_e_arch_comparison_template.json) | `manifest_v2_splits.csv` (`v2_split`) | **On** | **On** | Run **only** if MobileNetV2 (Exp C/D) remains insufficient (`EfficientNetB0` / `Xception` / `ConvNeXtTiny`) |

---

## 2. Shared Training Parameters (Exp A–D)
- **Backbone:** `MobileNetV2` (`weights='imagenet'`, `include_top=False`)
- **Head:** `GlobalAveragePooling2D` → `Dropout(0.4)` → `Dense(1, activation='sigmoid')`
- **Stage 1 (frozen base):** `5` epochs, Adam `lr=1e-3`, `batch_size=32`
- **Stage 2 (fine-tuning):** up to `12` epochs, unfreeze top `65` non-BatchNorm layers (all 52 BN layers remain frozen), Adam `lr=3e-5`
- **Callbacks:** `EarlyStopping(patience=4, restore_best_weights=True)`, `ReduceLROnPlateau(factor=0.3, patience=2, min_lr=1e-6)`, `ModelCheckpoint(val_loss, save_best_only=True)`
- **Artifacts:** saved as versioned candidates under `ml/saved_models/candidates/` — **existing `imageguard_model.keras` is NEVER overwritten** until explicitly approved after full evaluation.

---

## 3. Training-Only Robustness Augmentation (`ml/scripts/preprocessing_v2.py`)
Applied identically to **both** classes and **both** sources during training **only** (disabled on val/test/inference):
- Horizontal flip (`p=0.5`)
- Random scale/crop jitter (`p=0.30`, min scale `0.85`)
- Mild brightness (`±15%`), contrast (`±15%`), and saturation (`±15%`)
- Mild Gaussian blur (`p=0.25`, radius `0.2–1.2`)
- Random JPEG recompression (`p=0.50`, quality `30–95`)

---

## 4. Standardized Evaluation Protocol
Every candidate model is evaluated on the exact same conditions:
- Accuracy, Precision, Recall, F1 (at threshold `0.5`)
- **ROC AUC** and **PR AUC**
- FPR, FNR, and **high-confidence errors** (`FP ≥ 0.85`, `FN ≤ 0.15`)
- Per-source breakdown (`FF++` vs `Celeb-DF`)
- Compression-stratified metrics (`orig`, `q=75`, `q=50`, `q=30`, `q=15`)
- Coverage (non-uncertain rate) and decided accuracy
- Unseen-method recall (`DFD` holdout in Exp D) and `external_benchmark/dev/` (once populated)

> **Important:** A *lower* accuracy on the leak-free v2 test split compared with the historical `82.60%` is **not necessarily a regression** — the historical split had `100%` Celeb-DF identity leakage and `60.1%` FF++ pair leakage.

---

## 5. Compute & Resource Estimate
- **Local machine:** 8 logical CPUs, **no CUDA GPU** on native Windows TF `2.21`. Local training is impractical (~4–8 hours per run).
- **Recommended:** **Kaggle GPU (T4 / P100)** or **Google Colab T4** (free tier):
  - ~15–25 min per MobileNetV2 experiment (`~60–100 min` total for Exp A–D).
  - Storage: `~0.5 GB` manifests + candidate checkpoints (`50.5 GB` free locally on `C:`).
  - Before transferring any dataset to a cloud GPU, **verify dataset licensing and obtain explicit user approval**. Never upload personal benchmark photos.
