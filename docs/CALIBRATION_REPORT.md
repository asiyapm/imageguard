# IMAGEGUARD — Phase 5 Calibration, Reliability & Unseen WildDeepfake Evaluation (`docs/CALIBRATION_REPORT.md`)

**Date:** 2026-12-29  
**Candidate Model:** `ml/saved_models/candidates/exp_c_robust_aug/imageguard_v2_exp_c.keras`  
**Legacy Comparison Model:** `ml/saved_models/imageguard_model.keras` *(untouched)*  
**Calibration Fitting Set:** Strictly **`v2 val`** (`n=1,000`: 500 REAL + 500 FAKE, seed `42`). **Never fitted on WildDeepfake.**  
**Unseen External Evaluation Set:** **WildDeepfake** (`ml/data/external_benchmark/dev/{real,fake}/` — `6,768` images available, `224×224` RGB PNG; deterministic stratified sample `n=1,000`: 500 REAL + 500 FAKE, seed `42`).  
**Artifacts:** [calibration_phase5.json](file:///c:/Users/user/OneDrive/Desktop/Imageguard/ml/diagnostics/phase5_calibration/calibration_phase5.json), [reliability_diagram.png](file:///c:/Users/user/OneDrive/Desktop/Imageguard/ml/diagnostics/phase5_calibration/reliability_diagram.png), [wilddeepfake_score_hist.png](file:///c:/Users/user/OneDrive/Desktop/Imageguard/ml/diagnostics/phase5_calibration/wilddeepfake_score_hist.png)

---

## 1. Key Findings Summary

1. **`Exp C` meaningfully outperforms the legacy production model on genuinely unseen WildDeepfake (`n=1,000`):**
   - **ROC AUC:** `0.6561` → **`0.7042`** (**`+0.0481`**)
   - **Accuracy:** `60.00%` → **`62.90%`** (`+2.90 pp`; **`64.60%`** with Platt scaling)
   - **Precision:** `61.11%` → **`64.49%`** (`+3.38 pp`)
   - **Recall:** `55.00%` → **`57.40%`** (`+2.40 pp`; **`64.20%`** with Platt scaling)
   - **F1:** `0.5789` → **`0.6074`** (`+0.0285`; **`0.6446`** with Platt scaling)
   - **FPR / FNR:** `35.0% / 45.0%` → **`31.6% / 42.6%`**
2. **Temperature scaling (`T = 1.2861`, fitted strictly on `v2 val`) fixes overconfidence on ALL three sets:**
   - Because `T > 1.0`, the raw `Exp C` sigmoid outputs were **measurably overconfident**.
   - **`v2 val` ECE:** `0.0484 →` **`0.0327`** (`-32%`), NLL `0.4389 → 0.4302`, Brier `0.1421 → 0.1404`
   - **`v2 test` ECE:** `0.0617 →` **`0.0276`** (**`-55%`**), NLL `0.4672 → 0.4475`, Brier `0.1497 → 0.1463`
   - **`WildDeepfake` (unseen!) ECE:** `0.2119 →` **`0.1756`**, NLL **`0.8797 → 0.7703`**, Brier **`0.2698 → 0.2541`**, **HC-FP (≥0.85):** `86 →` **`67`**, **HC-FN (≤0.15):** `88 →` **`61`** (`-27` fewer extreme missed fakes!)
3. **Honest out-of-distribution reality:**  
   Even with `Exp C` + temperature scaling, WildDeepfake AUC (`0.7042`) is **`~17 pp` lower** than in-distribution `v2 test` (`0.8728`), and ECE remains `0.1756`. Calibration **reduces overconfidence** — it does **not** magically solve domain shift. Therefore, Phase 9 **must** replace `"GENUINE PHOTO"` with **`"NO SUPPORTED MANIPULATION DETECTED"`** and fix the misleading `UNCERTAIN` confidence display.

---

## 2. Full WildDeepfake Unseen External Results (`n=1,000`: 500 REAL, 500 FAKE)

| Model / Calibration | Acc | Prec | Rec | F1 | ROC AUC | PR AUC | FPR | FNR | ECE | Brier | NLL | HC-FP (≥0.85) | HC-FN (≤0.15) | Coverage | Decided Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Legacy Prod (raw) | 60.00% | 61.11% | 55.00% | 0.5789 | 0.6561 | 0.5893 | 35.0% | 45.0% | 0.1902 | 0.2738 | 0.8205 | 61 | 63 | 77.9% | 62.26% |
| Exp C (raw) | 62.90% | 64.49% | 57.40% | 0.6074 | **0.7042** | 0.6253 | 31.6% | 42.6% | 0.2119 | 0.2698 | 0.8797 | 86 | 88 | 85.6% | 65.07% |
| **Exp C + Temp (`T=1.2861`)** | 62.90% | 64.49% | 57.40% | 0.6074 | **0.7042** | 0.6253 | **31.6%** | 42.6% | **0.1756** | **0.2541** | **0.7703** | **67** | **61** | **79.6%** | **66.08%** |
| Exp C + Platt | **64.60%** | **64.72%** | **64.20%** | **0.6446** | **0.7042** | 0.6253 | 35.0% | **35.8%** | **0.1711** | **0.2495** | 0.7803 | 88 | **43** | 82.3% | **67.68%** |
| Exp C + Isotonic | 61.10% | 64.64% | 49.00% | 0.5575 | 0.7020 | 0.6266 | 26.8% | 51.0% | 0.2028 | 0.2544 | 1.0202 | 110 | 28 | 80.7% | 67.16% |

> **Recommended calibrator:** **Temperature scaling (`T = 1.2861`)**. It has only **1 parameter**, never distorts ranking/AUC, achieves the **lowest NLL (`0.7703`)** on unseen WildDeepfake, cuts extreme high-confidence errors symmetrically (`HC-FP 86→67`, `HC-FN 88→61`), and cuts in-distribution `v2 test` ECE by **`55%`** (`0.0617 → 0.0276`). Isotonic regression overfit the validation set (`NLL` jumped to `1.0202` on WildDeepfake).

---

## 3. Uncertainty Band Trade-Off (Temperature-Scaled `Exp C`)

| Uncertainty Band `[T_low, T_high]` | `v2 val` Coverage | `v2 val` Decided Acc | WildDeepfake Coverage | WildDeepfake Decided Acc |
|---|---:|---:|---:|---:|
| `[0.45, 0.55]` | 91.5% | 81.75% | 93.4% | 63.81% |
| `[0.40, 0.60]` | 85.3% | 84.76% | 87.4% | 64.99% |
| **`[0.35, 0.65]` (keep)** | **78.0%** | **86.15%** | **79.6%** | **66.08%** |
| `[0.30, 0.70]` | 70.9% | 87.45% | 72.5% | 67.86% |
| `[0.25, 0.75]` | 63.7% | 88.85% | 65.9% | 68.44% |

**Recommendation:** Keep **`[0.35, 0.65]`** on temperature-scaled probabilities (no artificial band widening to hide failures). It preserves **~80% coverage** with **86.15% decided accuracy on `v2 val`** and **66.08% on unseen WildDeepfake**.

---

## 4. Recommended Phase 5 Reliability & Confidence Rules (For Phase 9 Integration)
1. **Replace misleading `UNCERTAIN` confidence:** Current `1 - 2*|p - 0.5|` displays ~87–100% for coin flips. Replace with **model-score distance** (`max(p_cal, 1 - p_cal)`) and clearly show **`"Inconclusive"`** with the calibrated `P(FAKE)` score instead of pretending it's "90% confident".
2. **Input eligibility states** (to expose in API + UI):
   - `SUPPORTED`: single clear face detected (or tight crop ≥ 64×64) & decided score outside `[0.35, 0.65]`.
   - `UNCERTAIN`: calibrated score inside `[0.35, 0.65]`.
   - `LOW_QUALITY`: image dimensions `< 96×96` or extreme blur (very low Laplacian variance).
   - `OUT_OF_SCOPE`: no face detected on a full-frame photo (`min(w,h) > 350`) or multiple competing faces detected.
3. **Honest label wording:** Replace `"GENUINE PHOTO"` with **`"NO SUPPORTED MANIPULATION DETECTED"`** and never present raw/calibrated sigmoid scores as verified proof of authenticity.
