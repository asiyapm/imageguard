# IMAGEGUARD — Phase 2 Baseline Benchmark Report (`docs/ML_BENCHMARK.md`)

**Date:** 2026-12-28  
**Phase:** Phase 2 — Reproduce Failures & Establish Reproducible Baseline  
**Status:** Complete (no production code, thresholds, datasets, or model weights modified; no retraining performed; no external datasets downloaded).

---

## 1. Scientific Scope & Clarifications

This report strictly applies the following evidence standards:
- **Dataset-source imbalance and per-source performance gaps** are *strong evidence* of shortcut learning, not conclusive proof of causation until controlled experiments run (Phase 3–4).
- **ROI score shifts** alone only show preprocessing inconsistency; accuracy impact must be measured on *labeled* images (done below via `padded_640`).
- **Historical `imageguard_dev.db` predictions** have no ground-truth labels and are *never* counted as confirmed classification errors.
- **Extreme sigmoid scores** alone do not establish calibration error (ECE/Brier/NLL and reliability diagrams belong in Phase 5).
- **Out-of-scope categories** (fully AI-generated people/non-human images, conventional edits, multi-face, no-face) are kept strictly separate from face-swap detection metrics.

---

## 2. Reproducibility & Provenance Metadata

| Field | Value |
|---|---|
| Model artifact | `ml/saved_models/imageguard_model.keras` |
| Model size | `25,331,281` bytes (`25.33 MB`) |
| Model SHA256 | `FA6B3FCEAC863D3FF575EAE42CEC28A0A69D8BE8CB4A3D853523F14B9E1D65F7` |
| Preprocessing | `mobilenet_v2` external (`[0, 255]` → `[-1.0, 1.0]`), `224×224×3` |
| Thresholds (current) | `REAL < 0.35`, `UNCERTAIN [0.35, 0.65]`, `FAKE > 0.65` |
| Class mapping | `REAL = 0`, `FAKE = 1` (sigmoid = `P(FAKE)`) |
| Random seed | `42` |
| Harness | `ml/scripts/benchmark.py` |
| External manifest | `ml/data/external_benchmark/manifest.json` |
| Saved raw outputs | `ml/diagnostics/benchmark_results/phase2_diagnostic_baseline.{json,csv}`, `api_parity_check/phase2_diagnostic_baseline.{json,csv}`, `external_dev_baseline.json` |

---

## 3. External Benchmark Infrastructure (`ml/data/external_benchmark/`)

Created with strict `dev` vs locked `holdout` separation and 9 categories:
- **`in_scope` (face-swap metrics only):** `genuine`, `face_swap`, `compressed_genuine`, `compressed_faceswap`
- **`out_of_scope` (reported separately):** `ai_generated_person`, `ai_generated_nonhuman`, `conventional_edit`, `multi_face`, `no_face`
- **Holdout lock verified:** running `benchmark.py --mode external --split holdout` without `--allow-holdout` exited with code **`2`** and refused to evaluate holdout data.
- **Current status of external images:** `0` items populated in `manifest.json` (awaiting user-supplied 5–10 misclassified examples and any approved external dataset downloads). No synthetic labels or unlabelled uploads were added.

---

## 4. End-to-End 4-Stage Pipeline Parity Check

Ran `ml/scripts/benchmark.py --mode diagnostic_baseline --n-per-source-class 4 --api-sample-count 16` (16 stratified images passed through all 4 stages with HTTP `200`, using an isolated in-memory SQLite DB and temp upload directory):

| Comparison | Result |
|---|---|
| Flask API HTTP status | **`16/16` HTTP `200`** |
| Standalone vs Flask API `raw_score` diff | **mean `0.00000`, max `0.00000`** |
| Standalone vs Flask API prediction match | **`16/16` identical** |
| Frontend mapping mismatches (`ConfidenceBadge.jsx` code-equivalent) | **`0/16`** |
| Direct eval (TF bilinear, no TTA) vs Standalone (Lanczos + TTA) `raw_score` diff | mean `0.02661`, max `0.15370` |
| Mean latency (CPU) | Standalone: **`278.3 ms`** / Full Flask API (incl. Grad-CAM + DB): **`1,237.5 ms`** |

**Conclusion:** There is **zero** discrepancy introduced by the Flask API or frontend label-mapping logic.

*(Note: Frontend verification used an exact code-equivalent check of `ConfidenceBadge.jsx`, not a live browser UI automation run.)*

---

## 5. Controlled Labeled Baseline (`ml/data/faceswap/test/`, `n=520` evaluations)

Because `ml/data/external_benchmark/` is awaiting user-supplied images, we ran a controlled baseline using known-provenance `ml/data/faceswap/test/` images with **in-memory variants** (no original dataset files modified):
- `original_299` (`n=160`: 40 per source × class)
- `padded_640` (`n=120`: 30 per source × class, labeled faces placed on a neutral 640×640 canvas to force Haar ROI detection to trigger)
- `compressed_q50` (`n=120`: 30 per source × class, JPEG quality 50)
- `compressed_q30` (`n=120`: 30 per source × class, JPEG quality 30)

### 5.1 Original 299×299 Tight Crops (`n=160`, Haar triggered `0.6%`)

| Config | Acc (0.5) | Prec | Rec | AUC | FPR | FNR | Mean(REAL) | Mean(FAKE) | Unc % | Decided Acc | HC-FP (≥0.85) | HC-FN (≤0.15) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct eval (TF bilinear) | 79.37% | 78.31% | 81.25% | 0.8925 | 22.5% | 18.8% | 0.320 | 0.800 | 15.6% | 85.93% | 4 | 2 |
| No ROI, No TTA | 78.75% | 78.05% | 80.00% | 0.8911 | 22.5% | 20.0% | 0.322 | 0.805 | 15.6% | 85.19% | 4 | 2 |
| No ROI, Flip TTA | 78.12% | 76.47% | 81.25% | 0.8905 | 25.0% | 18.8% | 0.329 | 0.810 | 18.1% | 87.02% | 6 | 2 |
| Haar ROI, No TTA | 78.75% | 78.05% | 80.00% | 0.8909 | 22.5% | 20.0% | 0.322 | 0.805 | 15.6% | 85.19% | 4 | 2 |
| **Haar ROI, Flip TTA (PROD)** | **78.12%** | **76.47%** | **81.25%** | **0.8898** | **25.0%** | **18.8%** | **0.329** | **0.810** | **18.1%** | **87.02%** | **6** | **2** |

### 5.2 Per-Source Breakdown on `original_299` (PROD config, `n=80` each)

| Source | Acc (0.5) | Prec | Rec | AUC | FPR | FNR | Mean(REAL) | Mean(FAKE) | Unc % | Decided Acc | HC-FP | HC-FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **FF++** | 77.50% | 84.38% | **67.50%** | 0.8731 | **12.5%** | **32.5%** | 0.251 | 0.685 | 22.5% | 88.71% | 0 | 2 |
| **Celeb-DF** | 78.75% | 71.70% | **95.00%** | 0.9487 | **37.5%** | **5.0%** | 0.407 | 0.934 | 13.8% | 85.51% | 6 | 0 |

### 5.3 Labeled Portrait ROI Experiment — `padded_640` (`n=120`, Haar triggered **`84.2%`**)

| Config | Acc (0.5) | Prec | Rec | AUC | FPR | FNR | Mean(REAL) | Mean(FAKE) | Unc % | Decided Acc | HC-FP | HC-FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct eval (no ROI) | 57.50% | 54.37% | 93.33% | 0.6989 | 78.3% | 6.7% | 0.686 | 0.817 | 17.5% | 60.61% | 16 | 0 |
| No ROI, No TTA | 57.50% | 54.74% | 86.67% | 0.6817 | 71.7% | 13.3% | 0.593 | 0.730 | 29.2% | 61.18% | 9 | 0 |
| No ROI, Flip TTA | 58.33% | 55.21% | 88.33% | 0.6975 | 71.7% | 11.7% | 0.584 | 0.728 | 29.2% | 62.35% | 5 | 0 |
| Haar ROI, No TTA | 75.83% | 73.85% | 80.00% | 0.8172 | 28.3% | 20.0% | 0.376 | 0.760 | 18.3% | 79.59% | 7 | 3 |
| **Haar ROI, Flip TTA (PROD)** | **77.50%** | **75.38%** | **81.67%** | **0.8236** | **26.7%** | **18.3%** | **0.372** | **0.760** | **18.3%** | **79.59%** | **6** | **3** |

> **Critical correction from Phase 1:** On labeled portrait-framed faces, **Haar ROI cropping substantially *improves* accuracy (`58.33% → 77.50%`, `+19.17 pp`) and AUC (`0.6975 → 0.8236`, `+0.1261`)**, cutting false positives from `71.7%` down to `26.7%`. Removing Haar ROI would severely degrade portrait performance. (Note: `padded_640` uses a synthetic gray canvas; real-world portrait backgrounds still need testing on the external benchmark.)

### 5.4 JPEG Compression Sensitivity (`n=120`, PROD config)

| Variant | Acc (0.5) | Prec | Rec | AUC | FPR | FNR | Mean(REAL) | Mean(FAKE) | Unc % | Decided Acc | HC-FP (≥0.85) | HC-FN (≤0.15) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original 299×299 (`n=160`) | 78.12% | 76.47% | 81.25% | 0.8898 | 25.0% | 18.8% | 0.329 | 0.810 | 18.1% | 87.02% | 6 | 2 |
| **JPEG `q=50`** (`n=120`) | **70.83%** | 66.67% | 83.33% | **0.8275** | **41.7%** | 16.7% | **0.463** | 0.810 | 25.8% | 77.53% | **11** | 2 |
| **JPEG `q=30`** (`n=120`) | **68.33%** | 62.50% | 91.67% | **0.8072** | **55.0%** | 8.3% | **0.542** | 0.858 | 20.8% | 73.68% | **17** | 2 |

> **Key finding:** Recompressing **genuine** faces with stronger JPEG compression pushes their scores sharply **upward toward `FAKE`** (FPR climbs from `25.0% → 41.7% → 55.0%`, high-confidence FP climbs from `6 → 11 → 17`). This demonstrates strong sensitivity to JPEG compression artifacts.

---

## 6. Confirmed Findings vs Remaining Hypotheses

### Confirmed Findings
1. **Zero backend/frontend parity bug:** Standalone, Flask API, and frontend code-equivalent mapping match `16/16` (`mean_abs_diff = 0.00000`).
2. **Haar ROI *helps* on labeled padded portraits:** `+19.17 pp` accuracy and `+0.1261` AUC over uncropped full-image inference on `padded_640`.
3. **Strong JPEG compression fragility:** Recompressing genuine faces (`q=50`, `q=30`) drops accuracy by `7.3–9.8 pp` and more than doubles false positives (`25% → 55%`).
4. **Reproducible per-source gap:** On `original_299`, FF++ FNR is `32.5%` (FPR `12.5%`) vs Celeb-DF FNR `5.0%` (FPR `37.5%`). (Consistent with Phase 1's `n=600` sample.)
5. **TTA has minor effect on tight crops / slight benefit on padded portraits:** On `original_299`, TTA changed AUC by `-0.0011` (`0.8909 → 0.8898`) and decided accuracy by `+1.83 pp` (`85.19% → 87.02%`). On `padded_640`, TTA improved accuracy by `+1.67 pp` (`75.83% → 77.50%`) and AUC by `+0.0064`.

### Remaining Hypotheses (To Test in Phase 3+)
1. **H1 — Source shortcut causation:** Does balancing `FF++` vs `Celeb-DF` inside each class eliminate the FPR/FNR asymmetry?
2. **H2 — Cross-split leakage & duplicates:** Are any same-identity or near-duplicate frames crossing `train`/`val`/`test`?
3. **H3 — Real-world external performance:** Still unmeasured on independently sourced real/face-swap/AI-generated/edited images until `ml/data/external_benchmark/dev/` is populated with user-supplied and approved licensed images.
4. **H4 — Calibration quality:** Requires ECE, Brier score, NLL, and reliability diagrams on labeled validation/test sets (Phase 5).
5. **H5 — Why real-world uploads skew low vs JPEG compression skewing high:** On `compressed_q30`, genuine images shifted *toward FAKE*, which is the **opposite** of high-resolution/uncompressed photos — strongly suggesting resolution/format/texture/background domain differences play a major role alongside source bias.

---

## 7. Recommendations for Phase 3

Proceed to **Phase 3: Dataset Quality & Generalization Audit** to measure:
1. Class & source balance across `train`, `val`, and `test` (and exact manipulation-method metadata if encoded in filenames).
2. Identity/video overlap and exact/near-duplicate frame checks (perceptual hashing) across splits.
3. Compression, resolution, brightness, color, and background statistical differences between `REAL` and `FAKE` (within and across `FF++` and `Celeb-DF`).
4. Cross-source generalization analysis (identifying what shortcuts exist before designing Phase 4 improvements).
5. Optionally: once you supply your 5–10 misclassified images (under `ml/data/external_benchmark/dev/`), run `benchmark.py --mode external --split dev` immediately to record real-world baseline failures.
