# IMAGEGUARD — ML Audit & Hardening Progress (`docs/PROGRESS.md`)

This log tracks the multi-phase ML audit, root-cause analysis, model improvement, and hardening workflow.

## Phase 1: Root-Cause Audit — COMPLETE ✅
- **Date:** 2026-12-28
- **Deliverables:** `docs/ML_AUDIT.md`, `ml/diagnostics/phase1_audit.py`, `ml/diagnostics/source_shortcut_check.py`.

## Phase 2: Reproduce Failures & Baseline Benchmark — COMPLETE ✅
- **Date:** 2026-12-28
- **Deliverables:** `ml/data/external_benchmark/`, `ml/scripts/benchmark.py`, `docs/ML_BENCHMARK.md`, `ml/diagnostics/benchmark_results/`.

## Phase 3: Dataset Quality & Generalization Audit — COMPLETE ✅
- **Date:** 2026-12-28
- **Deliverables:** `ml/diagnostics/phase3_dataset_audit.py`, `ml/diagnostics/phase3_results/phase3_audit_results.json`, `docs/DATASET_AUDIT.md`.

## Phase 4A: Dataset Preparation & Controlled Retraining Planning — COMPLETE (Awaiting Approval for Phase 4B)
- **Date:** 2026-12-28
- **Status:** Complete (NO model training run, NO existing dataset/model/production code modified, locked external holdout untouched).
- **Deliverables created / updated:**
  - `ml/scripts/prepare_v2_manifests.py` & `ml/scripts/verify_v2_manifests.py`
  - `ml/data/manifests/v2/` (`manifest_v2_all.csv`, `manifest_v2_splits.csv`, `manifest_v2_summary.json`, `quarantine_conflicts.json`, `removed_exact_dups.json`)
  - `ml/scripts/preprocessing_v2.py` (canonical bilinear + `[-1, 1]` preprocessing & configurable training-only robustness augmentation; smoke test passed)
  - `ml/configs/experiments_v2/` (`exp_a` through `exp_e`)
  - `docs/DATASET_PREPARATION_REPORT.md`
  - `docs/TRAINING_PLAN.md`
  - Updated `docs/KNOWN_ISSUES.md` (marked CIFAKE `KI-001`/`KI-002` obsolete, corrected `KI-004`, added `KI-011` OneDrive privacy warning)
- **Key results:**
  - `32,540 / 32,540` filenames parsed (`0` unknown).
  - `2` conflicting `REAL`/`FAKE` SHA256 groups (`19` files) quarantined; `46` exact duplicates removed; `32,475` clean rows retained.
  - Whole connected-component assignment achieved **`0` wasted cross-partition swaps** and **`0` overlaps** across SHA256, `video_id`, and verified identity IDs: `train=23,332`, `val=4,449`, `test=4,694` (+ `2,000` held-out DFD rows in Exp D).
  - Source-balanced `train` weights computed (`ffpp_REAL=0.9718`, `celeb_REAL=1.1155`, `ffpp_FAKE=1.5472`, `celeb_FAKE=0.7002`).
  - Privacy warning flagged: workspace sits inside Microsoft OneDrive (`KI-011`).
- **Next:** Awaiting user approval to begin **Phase 4B: Controlled Model Retraining** (on Kaggle/Colab GPU).

## Phase 4B (Preflight Only): Verification & Local CPU Smoke Test — COMPLETE (Awaiting Training Environment Approval)
- **Date:** 2026-12-28
- **Status:** Preflight verification and tiny local CPU smoke test **PASSED**. No full training executed; no dataset uploaded to cloud; production model untouched.
- **Deliverables created:**
  - `ml/scripts/train_v2.py` (supports `--preflight-only` and `--skip-smoke`)
  - `ml/diagnostics/phase4b_preflight/preflight_report.json`
- **Verified checks:**
  - `verify_v2_manifests.py`: `0` overlaps across SHA256, cross-class conflicts, `video_id`, verified IDs, and Exp D DFD train/val (`32,475` clean rows).
  - Manifest SHA256 recorded: `manifest_v2_all.csv` (`0CF07B2E...39CAA`), `manifest_v2_splits.csv` (`77096A94...B663B`).
  - Exp D skipped all `65` quarantined/duplicate rows from `manifest_v2_all.csv`, holding out `2,000` DFD rows cleanly (`0` in train/val).
  - Independent recalculated train weights verified:
    - Exp A: `{}` (unweighted)
    - Exp B & C: `ffpp_REAL=0.9718`, `celeb_REAL=1.1155`, `ffpp_FAKE=1.5472`, `celeb_FAKE=0.7002`
    - Exp D: `ffpp_REAL=0.9020`, `celeb_REAL=1.0354`, `ffpp_FAKE=2.5855`, `celeb_FAKE=0.6499`
  - Tensor check: `x=(32, 224, 224, 3) float32 [-1.000, 1.000]`, `y=(32,)`, `w=(32,)` with all 4 distinct weights consumed.
  - Layer audit: Stage 1 (`base_trainable=0`, `bn_trainable=0`, `trainable_params=1,281`); Stage 2 (`base_trainable=43`, `bn_trainable=0`, `trainable_params=1,961,089`).
  - **Measured CPU extrapolation:** ~`36.6 min/epoch` (Stage 1), ~`40.3 min/epoch` (Stage 2), **`~11.1 hours` per 17-epoch run** (**`~44.4 hours` for Exp A–D**). Local CPU training is impractical; Kaggle/Colab GPU is strongly recommended.
- **Next:** Awaiting explicit user approval for cloud GPU environment (Kaggle vs Colab) and dataset licensing confirmation before starting full Phase 4B training.

## Phase 4B (Kaggle Package Ready): Reproducible Notebook & Setup Guide — READY FOR USER EXECUTION
- **Date:** 2026-12-28
- **Status:** Kaggle GPU notebook and beginner setup guide created and validated. Awaiting user to run Experiments A–D on Kaggle GPU and download `phase4b_outputs.zip`.
- **Deliverables created:**
  - `ml/notebooks/ImageGuard_Phase4B_Kaggle_v2.ipynb` (GPU check, full filename+SHA256 verification, 2-batch GPU smoke test, sequential Exp A–D with per-epoch checkpoints & resume support, full evaluation + `phase4b_outputs.zip`)
  - `docs/KAGGLE_PHASE4B_GUIDE.md` (step-by-step manual instructions, licensing/privacy rules, resume instructions)
- **Safety verified:** `manifest_v2_all.csv` is `8.34 MB` (metadata only — zero images, zero local paths, zero secrets). Existing `imageguard_model.keras`, production backend/frontend, thresholds, and locked external holdout are completely untouched.
- **Next:** User runs Kaggle notebook → extracts `phase4b_outputs.zip` into `ml/saved_models/candidates/` → we write `docs/TRAINING_RESULTS.md` and `docs/MODEL_COMPARISON.md`.

## Phase 4B (Controlled Training Complete): Exp A–D Verified & Compared — AWAITING USER DECISION
- **Date:** 2026-12-29
- **Status:** Complete. All 4 candidate models extracted into `ml/saved_models/candidates/`, SHA256-verified against `phase4b_summary.json`, and verified to load cleanly in local TF `2.21.0` / Keras `3.15.1` (`25.33 MB`, `~88–125 ms` CPU 1-img forward pass). Original `imageguard_model.keras` is **untouched** (`FA6B3FCE...D65F7`).
- **Deliverables created:**
  - `docs/TRAINING_RESULTS.md`
  - `docs/MODEL_COMPARISON.md`
  - Verified artifacts in `ml/saved_models/candidates/` (`exp_a` through `exp_d` + `phase4b_summary.json`)
- **Key findings (v2 clean diagnostic test):**
  - Historical `0.9102` AUC was inflated by leakage (`Exp A` on clean v2: **`0.8588` AUC**, `78.74%` acc, `FF++ FNR = 41.45%`).
  - `Exp B` (weights alone) cut `FF++ FNR` from `41.45% → 26.96%`, but increased `FPR` (`15.9% → 28.4%`) and overfit (`19.7 pp` train-val gap).
  - **`Exp C` (weights + robust aug — leading candidate):** best val loss (`0.4524`), val AUC (`0.8772`), test AUC (**`0.8798`**), PR AUC (**`0.8696`**), acc (**`80.59%`**), F1 (**`0.7744`**), decided acc (**`84.56%`** at **`85.0%` coverage**), balanced per-source acc (`FF++ 81.25%` vs `Celeb 80.13%`), and cut `q=15` JPEG FPR from `50.0% → 34.0%`.
  - **`Exp D` (100% Google DFD held out, `n=2,000`):** zero-shot recall **`60.50%`** (`mean_score = 0.5740`) — misses `39.5%` of an unseen sub-dataset.
  - External benchmark `dev/` remains empty (`0` images), so real-world performance is still unverified.
- **Next:** Awaiting user approval to proceed to **Phase 5 (Calibration & Reliability)** with `Exp C` (and/or whether to run conditional **Experiment E** architecture comparison).

## Phase 5: Calibration, Reliability & Unseen WildDeepfake Evaluation — COMPLETE (Awaiting Phase 9 Approval)
- **Date:** 2026-12-29
- **Status:** Complete (no production model, code, or thresholds modified yet).
- **Deliverables created:**
  - `ml/scripts/calibrate_phase5.py`
  - `ml/diagnostics/phase5_calibration/calibration_phase5.json`
  - `ml/diagnostics/phase5_calibration/reliability_diagram.png`
  - `ml/diagnostics/phase5_calibration/wilddeepfake_score_hist.png`
  - `docs/CALIBRATION_REPORT.md`
- **Key results (calibration fitted strictly on `v2 val`, `T = 1.2861`):**
  - **Unseen WildDeepfake (`n=1,000`):** `Exp C` beat Legacy Prod on ROC AUC (**`0.7042` vs `0.6561`, `+0.0481`**), Acc (**`62.90%` vs `60.00%`**), Prec (`64.49%` vs `61.11%`), Rec (`57.40%` vs `55.00%`), FPR (`31.6%` vs `35.0%`), FNR (`42.6%` vs `45.0%`).
  - **Temperature scaling (`T = 1.2861`) improved calibration everywhere:** `v2 val` ECE `0.0484→0.0327`; `v2 test` ECE `0.0617→0.0276` (`-55%`); `WildDeepfake` ECE `0.2119→0.1756`, NLL `0.8797→0.7703`, HC-FP `86→67`, HC-FN `88→61`.
  - **Recommended band:** Keep `[0.35, 0.65]` on temperature-scaled probabilities (`v2 val` 78.0% cov / 86.15% dec acc; WildDeepfake 79.6% cov / 66.08% dec acc).
- **Skipped per user request:** Phases 6, 7, 8, 10, 11.
- **Next:** Awaiting user approval to execute **Phase 9 (Backend & Frontend Integration)**: back up legacy `imageguard_model.keras`, deploy `Exp C` + `T=1.2861` + canonical preprocessing + eligibility states + fix `UNCERTAIN` confidence & `GENUINE PHOTO` → `NO SUPPORTED MANIPULATION DETECTED`, and verify tests/build.

## Phase 9: Backend & Frontend Integration — COMPLETE ✅
- **Date:** 2026-12-29
- **Status:** Complete and verified. All security controls, API compatibility, and analysis history preserved.
- **Model deployment & rollback safety:**
  - Legacy backup saved: `ml/saved_models/backups/imageguard_model_v1_legacy.keras` (SHA256 `FA6B3FCEAC863D3FF575EAE42CEC28A0A69D8BE8CB4A3D853523F14B9E1D65F7`).
  - Deployed `Exp C`: `ml/saved_models/imageguard_model.keras` (SHA256 `4247A4348B2D07D5CE0724D98633B02D8AF4B9644443251FDAD153546DBCB551`).
- **Code changes:**
  - `ml/saved_models/model_config.json`: version `v2_exp_c`, `resize_interpolation: "bilinear"`, temperature scaling (`T = 1.2861`), updated honest display labels, unsupported scope documented as Future Work.
  - `ml/scripts/inference.py`: canonical bilinear resize, logit-space temperature scaling (`T = 1.2861`), honest confidence (`max(p_cal, 1 - p_cal)`), eligibility/reliability states (`SUPPORTED`, `UNCERTAIN`, `LOW_QUALITY`, `OUT_OF_SCOPE`), `face_count` & `blur_score`, updated scope disclaimer, fixed Grad-CAM `inputs=base_model.input` warning.
  - `backend/app/routes/analysis.py`: exposed `model_version`, `calibrated_score`, `temperature`, `reliability_status`, `reliability_reason`, `face_count` (backward compatible, no DB schema change).
  - Frontend (`ConfidenceBadge.jsx`, `ScopeDisclaimer.jsx`, `UploadPage.jsx`, `DashboardPage.jsx`): replaced `GENUINE PHOTO` → `NO SUPPORTED MANIPULATION DETECTED`, `FACE-SWAPPED PHOTO` → `FACE-SWAP INDICATORS DETECTED`, `UNCERTAIN` → `INCONCLUSIVE`, added reliability alert banner + model version metadata, noted AI-generated images & general tampering as Future Work.
  - Updated test assertions in `backend/tests/test_analysis.py` and `frontend/src/__tests__/App.test.jsx`.
- **Verification results:**
  - Backend `pytest`: **`55 / 55 passed`** (`48.62s`).
  - Frontend `vitest`: **`7 / 7 passed`** (`2 / 2` files).
  - Frontend `vite build`: **succeeded** (`1,421` modules, `314.75 kB` gzip).
- **Workflow complete** (Phases 6, 7, 8, 10, 11 skipped per user request).
