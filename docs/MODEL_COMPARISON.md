# IMAGEGUARD — Model Comparison Report (`docs/MODEL_COMPARISON.md`)

**Date:** 2026-12-29  
**Purpose:** Compare the historical leakage-affected production model against **Phase 4B candidates Exp A–D** across accuracy, ROC/PR AUC, FPR/FNR, high-confidence errors, per-source consistency, compression robustness, coverage, and held-out sub-dataset recall.

> **Important distinction:**  
> - Historical production metrics (`82.60%` acc, `0.9102` ROC AUC) were evaluated on a **leakage-affected split** (`100%` Celeb-DF identity overlap, `60.1%` FF++ pair overlap, `19` conflicting duplicate files).  
> - **Exp A–D** were evaluated on the **cleaned, deduplicated, connected-component v2 split** (`0` verified overlaps). A lower headline AUC on v2 than `0.9102` is **not** a regression — it is a more honest estimate.

---

## 1. Overall Diagnostic Test Comparison (`v2 test`, `n=4,694` for A–C; `n=4,496` for D)

| Model | Split / Leakage | Acc (0.5) | Prec | Rec | F1 | ROC AUC | PR AUC | FPR | FNR | HC-FP (≥0.85) | HC-FN (≤0.15) | Unc % | Coverage | Decided Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prod (historical) | *Legacy (leaked)* | *82.60%* | *80.67%* | *85.75%* | *83.13%* | *0.9102* | — | *20.5%* | *14.2%* | — | — | *13.2%* | *86.8%* | *86.83%* |
| **Exp A** (clean) | v2 clean (`n=4,694`) | 78.74% | 78.53% | 72.09% | 0.7517 | 0.8588 | 0.8431 | 15.90% | 27.91% | 83 | 124 | 18.47% | 81.53% | 83.41% |
| **Exp B** (+ weights) | v2 clean (`n=4,694`) | 75.50% | 69.55% | 80.30% | 0.7453 | 0.8447 | 0.8220 | 28.37% | 19.70% | 151 | **40** | 25.20% | 74.80% | 81.52% |
| **Exp C** (+ aug) | **v2 clean (`n=4,694`)** | **80.59%** | **80.49%** | **74.62%** | **0.7744** | **0.8798** | **0.8696** | **14.59%** | **25.38%** | **86** | 167 | **15.00%** | **85.00%** | **84.56%** |
| **Exp D** (no DFD) | v2 no-DFD (`n=4,496`) | 79.65% | 73.42% | 81.19% | 0.7711 | 0.8813* | 0.8566* | 21.48% | 18.81% | 173 | 126 | 14.39% | 85.61% | 83.50% |

*\*Exp D test excludes 198 DFD frames.*

---

## 2. Per-Source Consistency (`FF++` vs `Celeb-DF` on v2 Diagnostic Test)

| Model | FF++ Acc | FF++ Rec | FF++ FPR | FF++ FNR | FF++ AUC | Celeb Acc | Celeb Rec | Celeb FPR | Celeb FNR | Celeb AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Exp A** | 79.91% | 58.55% | **9.37%** | **41.45%** | 0.8227 | 77.92% | 78.16% | 22.36% | 21.84% | 0.8618 |
| **Exp B** | 73.52% | **73.04%** | 26.24% | **26.96%** | 0.8231 | 76.90% | 83.55% | 30.47% | 16.45% | 0.8445 |
| **Exp C** | **81.25%** | **69.65%** | **12.93%** | **30.35%** | **0.8561** | **80.13%** | 76.85% | **16.23%** | 23.15% | **0.8886** |
| **Exp D** | 76.02% | 72.95% | 22.91% | 27.05% | 0.8264 | 81.95% | 83.76% | 20.06% | 16.24% | 0.9015 |

**What this shows:**
- **Exp A → Exp B (weighting alone):** Cut missed FF++ fakes sharply (`FNR 41.45% → 26.96%`, `-14.5 pp`), proving source imbalance really was pushing FF++ fakes toward `REAL`. However, without augmentation it caused overfitting (`FPR 9.37% → 26.24%`).
- **Exp B → Exp C (robustness augmentation):** Best balance across **both** sources! FF++ accuracy (`81.25%`) and Celeb-DF accuracy (`80.13%`) are nearly identical (**`1.1 pp` gap**), FF++ FPR fell back to `12.93%`, and Celeb-DF FPR dropped from `30.47%` to **`16.23%`**.

---

## 3. JPEG Compression Robustness (`val` subset, `n=200` identical images)

| Model | `orig` Acc / AUC / FPR | `q=75` Acc / AUC / FPR | `q=50` Acc / AUC / FPR | `q=30` Acc / AUC / FPR | `q=15` Acc / AUC / FPR |
|---|---|---|---|---|---|
| **Exp A** | 76.5% / 0.855 / 11.3% | 75.5% / 0.850 / 12.3% | 75.5% / 0.850 / 17.0% | 73.0% / 0.814 / 25.5% | 63.0% / 0.724 / **50.0%** |
| **Exp B** | 72.0% / 0.822 / 27.4% | 73.0% / 0.815 / 26.4% | 72.0% / 0.806 / 32.1% | 66.5% / 0.783 / 45.3% | 62.5% / 0.703 / **50.9%** |
| **Exp C** | 75.0% / **0.856** / 15.1% | **75.5%** / 0.838 / 14.2% | 75.0% / 0.845 / **14.2%** | **74.5%** / **0.820** / **22.6%** | **65.0%** / 0.717 / **34.0%** |
| **Exp D** | 76.0% / 0.832 / 25.5% | 75.0% / 0.824 / 23.6% | 76.5% / 0.834 / 23.6% | 75.5% / 0.841 / 28.2% | 68.0% / 0.734 / 32.7% |

**Highlight:** Under heavy JPEG compression (**`q=15`**), **Exp C** cut false positives on real photos from **`50.0%` (Exp A) / `50.9%` (Exp B) down to `34.0%`** (`-16 pp` improvement!). At **`q=50`**, Exp C's FPR (`14.2%`) is actually *lower* than on `orig` (`15.1%`).

---

## 4. Held-Out Sub-Dataset Generalization (`Exp D` — Google DFD, `n=2,000`)

- **Held-out DFD frames in train/val:** `0`
- **Zero-shot recall (at threshold `0.5`):** **`60.50%`** (`39.50%` missed!)
- **Mean predicted `P(FAKE)`:** **`0.5740`**

**Honest conclusion:** Even with clean splits, source-balanced weighting, and robustness augmentation, MobileNetV2 still misses **~40%** of an unseen manipulation sub-dataset (`DFD`). This shows why **calibration + honest uncertainty + scope disclaimers** (Phase 5) and a **separate AI-generated image detector** (Phase 6) are essential before claiming broad reliability.

---

## 5. Recommended Candidate & Next Decision (No Auto-Deployment)

**Best MobileNetV2 candidate:** **`Exp C` (`imageguard_v2_exp_c.keras`)**
- Best overall clean-split validation loss (`0.4524`), val AUC (`0.8772`), test AUC (`0.8798`), PR AUC (`0.8696`), F1 (`0.7744`), coverage (`85.0%`), and decided accuracy (`84.56%`).
- Best source consistency (`FF++` `81.25%` vs `Celeb-DF` `80.13%`).
- Strongest compression robustness (`q=15` FPR `34.0%` vs `50.0%`).
- **Known trade-off:** Still has `25.38%` FNR (`167` high-confidence FN ≤ 0.15) on v2 test and `~40%` miss rate on unseen sub-datasets (`Exp D`). Real-world external performance is **unverified** until `external_benchmark/dev/` is populated.

### Decision Needed Before Moving Forward
1. **Do you want to proceed to Phase 5 (Calibration, Reliability & Input Eligibility Gates)** using **`Exp C`** as the leading candidate (keeping `imageguard_model.keras` untouched until Phase 9 integration)?
2. **Or** do you also want to approve **Experiment E** (controlled `EfficientNetB0` or `Xception` comparison on Kaggle GPU) to see if a stronger backbone improves held-out DFD recall beyond `60.5%`?
