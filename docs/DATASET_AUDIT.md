# IMAGEGUARD — Phase 3 Dataset Quality & Generalization Audit (`docs/DATASET_AUDIT.md`)

**Date:** 2026-12-28  
**Phase:** Phase 3 — Dataset Quality & Generalization Audit  
**Status:** Complete (strictly read-only; no datasets, production code, thresholds, or model weights modified; no retraining; locked external holdout untouched).  
**Raw Evidence:** [phase3_audit_results.json](file:///c:/Users/user/OneDrive/Desktop/Imageguard/ml/diagnostics/phase3_results/phase3_audit_results.json)  
**Audit Script:** [phase3_dataset_audit.py](file:///c:/Users/user/OneDrive/Desktop/Imageguard/ml/diagnostics/phase3_dataset_audit.py)

---

## 1. Executive Summary

Our audit of all **32,540** images in `ml/data/faceswap/` discovered **three major dataset quality issues** that directly affect reported accuracy and generalization:

1. **Identity & Pair Leakage (NOT Identity-Disjoint):**  
   Although exact clip/video IDs have **`0`** cross-split overlaps, the dataset is **not** identity-disjoint or pair-disjoint:
   - **`58 / 58` (100%)** of `celeb_fake` identities (`target` and `donor` IDs) appear in **both `train` and `test`**.
   - **`601 / 1,000` (60.1%)** of FF++ original `REAL` videos cross splits with at least one of their manipulated `FAKE` swaps (**`157`** direct `train`↔`test` target pairs, **`159`** direct `train`↔`test` donor pairs).
   - **14 exact SHA256 duplicate groups** exist across the dataset (**12** cross splits, **2** cross `REAL`/`FAKE` classes — conflicting labels on identical bytes).
   - **69 exact dHash (`dist=0`) near-duplicate groups** crossed splits in a 5,000-image sample.
2. **Severe Source-Domain Gap & Class-Source Imbalance:**  
   - In every split, **`FAKE` is ~69.3% Celeb-DF / ~30.7% FF++**, while **`REAL` is ~47.3% Celeb-DF / ~52.7% FF++**.
   - **Simple low-level pixel/metadata stats ALONE (no deep learning!) distinguish `FF++` from `Celeb-DF` with `0.8587` 5-fold CV ROC AUC.** Celeb-DF frames are **~4–5× blurrier** (`laplacian_var` `21.5–23.1` vs `86.3–117.6`), **~18 points darker**, and **more saturated** than FF++.
3. **Asymmetric JPEG Compression Fragility:**  
   Recompressing **identical** validation images causes **`REAL` images to shift toward `FAKE` ~3× harder than `FAKE` images**: at JPEG `q=15`, `mean(REAL)` jumps **`+0.405`** (vs `+0.126` for `FAKE`), dropping accuracy from **`83.1% → 61.3%`** and driving Celeb-DF false positives from **`22.5% → 85.0%`**.

> **Scientific note:** These findings are **strong empirical evidence** of shortcut learning and leakage-inflated test metrics, not a conclusive causal proof until controlled Phase 4 retraining experiments are run. Also, **both `FF++` and `Celeb-DF` were used in training** — neither represents a genuinely unseen cross-dataset evaluation.

---

## 2. Dataset Integrity & Composition

### 2.1 Exact Split Counts (`ml/data/faceswap/`)

| Split | `REAL` Total | `FAKE` Total | Exact `ffpp` / `celeb` Subsets (Parsed by Filename Prefix) |
|---|---:|---:|---|
| Train | 12,196 | 12,199 | `REAL`: 6,425 FF++ / 5,771 Celeb-DF · `FAKE`: 3,741 FF++ / 8,458 Celeb-DF |
| Val | 2,437 | 2,437 | `REAL`: 1,289 FF++ / 1,148 Celeb-DF · `FAKE`: 747 FF++ / 1,690 Celeb-DF |
| Test | 1,636 | 1,635 | `REAL`: 865 FF++ / 771 Celeb-DF · `FAKE`: 505 FF++ / 1,130 Celeb-DF |
| **Total** | **16,269** | **16,271** | **32,540 JPEG files (all 299×299 RGB in sampled inspection)** |

### 2.2 Hidden Sub-Dataset Naming Patterns Discovered
During filename parsing, we found two additional sub-formats beyond `ffpp_real_XXX` / `ffpp_fake_XXX_YYY` / `celeb_fake_idX_idY_ZZZZ` / `celeb_real_ZZZZZ`:
- **`celeb_real_idXX_YYYY_fZ.jpg`** — Celeb-DF celebrity real clips (carrying explicit person ID `idXX`, e.g., `id13`, `id16`, `id51`, `id57`).
- **`ffpp_fake_XX_YY__<scene>__<CODE>_fZ.jpg`** — Google **DeepFakeDetection (DFD)** clips bundled under `ffpp_fake` (e.g., `outside_talking_still_laughing`, `meeting_serious`, `kitchen_pan`).

> **Limitation:** Standard FF++ manipulation-method labels (`Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`, `FaceShifter`) are **not** preserved in filenames, so per-method evaluation across those FF++ sub-generators is not possible on the current files.

---

## 3. Leakage Investigation (All 32,540 Files)

| Check | Measured Value | Severity |
|---|---:|---|
| Unique `video_id`s (regex `_f\d+$` stripped) | 9,528 | — |
| Cross-split exact `video_id` overlap | **`0`** | Clean |
| `celeb_fake` target IDs crossing splits | **`58 / 58` (100%)** | **High** |
| `celeb_fake` target IDs in **both `train` and `test`** | **`57 / 58` (98.3%)** | **High** |
| `celeb_fake` any ID (target or donor) in **both `train` and `test`** | **`58 / 58` (100%)** | **High** |
| FF++ `REAL` video IDs whose `FAKE` target swap crosses splits | **`425 / 1,000` (42.5%)** | **High** |
| FF++ `REAL` in `train` ↔ `FAKE` target in `test` (or vice versa) | **`157` pairs** | **High** |
| FF++ `REAL` in `train` ↔ `FAKE` donor in `test` (or vice versa) | **`159` pairs** | **High** |
| FF++ `REAL` videos with **any** paired `FAKE` (target or donor) in another split | **`601 / 1,000` (60.1%)** | **High** |
| Exact SHA256 duplicate groups (all 32,540 files) | **`14` groups** | **Medium** |
| — Cross-split exact SHA256 duplicate groups | **`12` groups** | **Medium** |
| — Cross-class (`REAL` & `FAKE`) exact SHA256 groups | **`2` groups** | **High** (conflicting labels!) |
| — Within-split exact SHA256 duplicate groups | `2` groups | Low |
| Near-dup exact dHash (`dist=0`, `n=5,000` sample) crossing splits | **`69` groups** | **Medium** |
| Near-dup dHash `dist ≤ 4` (`test 500` × `train 500`) | **`48` pairs** (`31` same class, `17` opposite class) | **Medium** |

### Limitations of Identity Verification
- Filename-based checks cannot detect cross-dataset identity overlap (a celebrity appearing in both YouTube/FF++ and Celeb-DF) or `celeb_real_00001` YouTube-real identities without running a face-recognition embedding model (e.g., ArcFace/FaceNet).
- Even using filenames alone, **extensive identity and original/manipulated pair leakage is already confirmed**. Because of this, the historical test accuracy (`82.60%`, AUC `0.9102`) is **likely optimistic** compared to truly unseen identities and real-world photos.

---

## 4. Shortcut-Learning & Image Statistics Audit (`train` split, `n=800`)

Measured on `200` images per `(source, class)` group from `train/`:

| Feature | `FF++ REAL` | `FF++ FAKE` | `Celeb REAL` | `Celeb FAKE` | Observation |
|---|---:|---:|---:|---:|---|
| File size (bytes) | 15,858 | 15,522 | 13,576 | 13,613 | Source gap (~2 KB) |
| JPEG `q_luma_mean` | 11.5 | 11.5 | 11.5 | 11.5 | Uniform re-encoding across all groups |
| Brightness (luma) | **104.6** | **104.0** | **86.9** | **85.1** | Celeb-DF is ~18 pts darker |
| Contrast (std) | 51.0 | 50.8 | 45.2 | 42.7 | Celeb-DF lower contrast |
| Saturation (HSV S) | **98.4** | **90.9** | **111.0** | **111.7** | Celeb-DF more saturated |
| Sharpness (`laplacian_var`) | **86.3** | **117.6** | **23.1** | **21.5** | **Celeb-DF is ~4–5× blurrier!** |
| Border–center brightness diff | −32.7 | −23.5 | −35.7 | −36.9 | Notable FF++ REAL vs FAKE diff |
| Haar face detected (%) | 99.0% | 86.5% | 95.0% | 96.0% | FF++ FAKE harder to detect |
| Face area ratio | 0.491 | 0.421 | 0.451 | 0.439 | Slightly tighter crop on FF++ REAL |
| FFT high-freq ratio | 0.0005 | 0.0005 | 0.0004 | 0.0004 | Minimal difference |

### Low-Level Tabular Shortcut Probe (5-Fold CV ROC AUC, **No Neural Net / No Pixels!**)

| Prediction Task (Low-Level Stats Only) | 5-Fold CV ROC AUC | Interpretation |
|---|---:|---|
| `FF++` vs `Celeb-DF` | **`0.8587`** | **Trivially separable by basic brightness/blur/color stats!** |
| `REAL` vs `FAKE` (all combined) | `0.5659` | Weak alone, slightly above chance |
| `REAL` vs `FAKE` (within FF++) | `0.5883` | Slight signal (likely border/sharpness/crop) |
| `REAL` vs `FAKE` (within Celeb-DF) | `0.5466` | Very weak signal |

**Why this matters:** A CNN can effortlessly recognize **which dataset** an image came from (`AUC = 0.8587` from just 14 summary numbers!). Combined with `FAKE` being **69.3% Celeb-DF** and `REAL` being **52.7% FF++**, the dataset strongly rewards learning *"Celeb-DF style (blurry/dark/saturated) → FAKE, FF++ style (bright/sharp) → REAL"* instead of general face-swap manipulation artifacts.

---

## 5. Paired JPEG Compression Sensitivity (`val` split, `n=160`)

Identical `val` images (`40` per source × class) evaluated with production `ImageGuardClassifier` (flip TTA) at decreasing JPEG qualities:

| Quality | ALL Acc | ALL AUC | ALL FPR | ALL FNR | Δ Mean(`REAL`) | Δ Mean(`FAKE`) | FF++ FPR / FNR | Celeb FPR / FNR |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `orig` | 83.1% | 0.866 | 16.2% | 17.5% | `+0.000` | `+0.000` | 10.0% / 35.0% | 22.5% / 0.0% |
| `q=95` | 81.9% | 0.864 | 17.5% | 18.8% | `+0.006` | `+0.003` | 12.5% / 37.5% | 22.5% / 0.0% |
| `q=75` | 81.9% | 0.872 | 20.0% | 16.2% | `+0.029` | `+0.018` | 15.0% / 32.5% | 25.0% / 0.0% |
| `q=50` | 76.9% | 0.852 | **31.2%** | 15.0% | **`+0.124`** | `+0.046` | 25.0% / 30.0% | **37.5%** / 0.0% |
| `q=30` | 70.0% | 0.833 | **50.0%** | 10.0% | **`+0.246`** | `+0.097` | 37.5% / 20.0% | **62.5%** / 0.0% |
| `q=15` | **61.3%** | **0.774** | **72.5%** | 5.0% | **`+0.405`** | `+0.126` | **60.0%** / 10.0% | **85.0%** / 0.0% |

**Key observation:** JPEG compression **does NOT hurt `REAL` and `FAKE` equally.** Heavy compression blurs high-frequency detail and drives genuine photos **~3× more strongly toward `FAKE`** (`+0.405` vs `+0.126` at `q=15`), especially on Celeb-DF (`85.0%` false-positive rate!).

---

## 6. Confirmed Findings vs Unresolved Hypotheses

### Confirmed Findings
- **C1:** Dataset is **not** identity-disjoint (`58/58` `celeb_fake` identities cross `train`/`test`) and **not** pair-disjoint (`601/1,000` FF++ original videos cross splits with related `FAKE` swaps).
- **C2:** Exact SHA256 duplicates include **12 cross-split** and **2 cross-class** conflicting-label groups.
- **C3:** `FF++` and `Celeb-DF` differ drastically in sharpness (`4–5×`), brightness (`~18 pts`), saturation, and file size (`0.8587` tabular-only AUC), while `FAKE` is heavily skewed toward Celeb-DF (`69.3%`).
- **C4:** Paired JPEG compression asymmetrically pushes `REAL` photos toward `FAKE` (`+0.405` at `q=15` vs `+0.126` for `FAKE`).
- **C5:** All 32,540 images share identical JPEG `q_luma_mean = 11.5`, meaning original source compression differences are hidden behind uniform re-saving — not eliminated.
- **C6:** Existing `ml/data/faceswap/` filenames omit FF++ sub-method labels (`Deepfakes`/`Face2Face`/`FaceSwap`/`NeuralTextures`) and contain bundled DFD clips (`ffpp_fake_XX_YY__...`).

### Unresolved Hypotheses
- **H1:** How much of the model's test AUC (`0.9102`) comes from identity/pair leakage vs true manipulation cues vs source-style shortcuts? (Requires Phase 4 controlled re-split + retrain!)
- **H2:** How well does the model perform on genuinely **unseen** face-swap methods (e.g., SimSwap, InSwapper, Roop, FaceFusion) and real-world photos? (Requires populated `ml/data/external_benchmark/dev/`!)
- **H3:** Are there additional duplicate/identity leaks inside `celeb_real_00001` (YouTube-real) clips where filenames lack `idX`? (Would require face-embedding clustering.)

---

## 7. Prioritized Dataset Improvement Plan (For Phase 4)

| Priority | Action | Why |
|---|---|---|
| **P1** | **Source-balanced sampling within each class** (50% FF++ / 50% Celeb-DF inside *both* `REAL` and `FAKE`) | Removes the strong statistical incentive to use dataset style (`blur`/`brightness`/`color`) as a `FAKE` shortcut |
| **P2** | **Strict group-disjoint splitting** (group by `target_id`, `donor_id`, and original video ID together so no `REAL`/`FAKE` pair or celebrity ID crosses `train`/`val`/`test`) | Stops leakage-inflated test accuracy (`601/1,000` FF++ pairs + `58/58` Celeb-DF IDs) |
| **P3** | **Deduplicate** exact SHA256 duplicates (remove the 2 conflicting cross-class groups) and cross-split dHash duplicates | Eliminates label noise and train→test leakage |
| **P4** | **Compression & photometric augmentation during training** (random JPEG `q=30–95`, slight Gaussian blur, brightness/contrast/color jitter, resize jitter) | Forces the model to ignore blur/brightness/compression shortcuts and learn manipulation artifacts |
| **P5** | **Consistent face extraction & framing** (keep exact same face detector + crop margin across training and inference; test MTCNN/YuNet/MediaPipe vs Haar on labeled portraits) | Matches training and real-world portrait framing |
| **P6** | **Preserve manipulation-method metadata** & add a **truly unseen cross-dataset test** (e.g., hold out DFD completely from training, or add a small licensed external swap set) | Gives an honest measure of generalization to unseen swap methods |
| **P7** | **Populate `ml/data/external_benchmark/dev/`** with user-supplied misclassified images + small licensed diverse test set (never touch `holdout/` until final evaluation) | Measures real-world failure modes directly |

### Resource & Storage Estimate (Phase 4)
- **Dataset size:** Re-balancing & re-splitting existing `ml/data/faceswap/` takes **`~0.5 GB`** extra (actually *smaller* if stored as JSON split manifests pointing to existing files — **zero copy overhead**!).
- **Disk check:** `50.5 GB` free on `C:` — plenty of space.
- **Training compute:** Local Windows TF `2.21` has **no GPU**; CPU training of 24k images × 15 epochs would take many hours. Recommended: **Kaggle GPU T4/P100 or Google Colab T4** (~15–25 minutes per MobileNetV2 run, free tier!). Save checkpoints after each stage and keep the current `imageguard_model.keras` untouched for rollback.

---

## 8. Recommended Controlled Experiments for Phase 4

1. **Exp 4A (Control Baseline):** Current MobileNetV2 recipe re-run on the **leak-free, deduplicated, source-balanced** split manifest (measures how much of `0.9102` AUC was real vs leakage/shortcut!).
2. **Exp 4B (+ Robustness Augmentation):** Same as 4A + random JPEG (`q=30–95`), mild blur, color/brightness jitter, random scale/crop.
3. **Exp 4C (+ Cross-Method Holdout Test):** Hold out **all DFD clips** (`ffpp_fake_XX_YY__...`) from training and evaluate zero-shot recall on them to measure true unseen-method generalization!
4. **Exp 4D (Optional Architecture Comparison):** If MobileNetV2 remains insufficient on 4B/4C, compare `EfficientNetB0` or `Xception`/`ConvNeXt-Tiny` under identical split & augmentation conditions (on Kaggle/Colab GPU).
