# IMAGEGUARD — Phase 4B Controlled Training Results (`docs/TRAINING_RESULTS.md`)

**Date:** 2026-12-29  
**Environment:** Kaggle GPU (`ImageGuard_Phase4B_Kaggle_v2.ipynb`)  
**Dataset Verified:** `wish096/ff-andcelebdf-frame-dataset-by-wish` (`32,475` clean rows matched against `manifest_v2_all.csv` SHA256 `0CF07B2E2DF30E7F03E5D5D1A465B7F1DE46298F63473BCC1634ADF337039CAA`)  
**Status:** Complete — all 4 candidate models extracted, SHA256-verified, and tested for local TF `2.21.0` / Keras `3.15.1` compatibility. **No candidate model has been deployed**; `ml/saved_models/imageguard_model.keras` remains untouched.

---

## 1. Candidate Artifacts & Verified Checksums

| Experiment | Model File | Size | SHA256 (Verified Local = Kaggle) | Local Load | CPU 1-Img Latency | Train Time |
|---|---|---:|---|---:|---:|---:|
| Prod (Baseline) | `imageguard_model.keras` | 25.33 MB | `FA6B3FCEAC863D3FF575EAE42CEC28A0A69D8BE8CB4A3D853523F14B9E1D65F7` | 983.7 ms | 89.2 ms | Historical |
| **Exp A** | `candidates/exp_a_clean_split/imageguard_v2_exp_a.keras` | 25.33 MB | `7BAEFADBD5A8513A4E80D028672B1E77F6BA6AA6C5DA92D1FF556AE8DDB9788F` | 822.8 ms | 87.6 ms | 9.40 min |
| **Exp B** | `candidates/exp_b_source_balanced/imageguard_v2_exp_b.keras` | 25.33 MB | `581F55F61E4568765616A7FDCF779B81556EDF703E864195B3A464AEF2D11AAC` | 874.6 ms | 125.1 ms | 9.31 min |
| **Exp C** | `candidates/exp_c_robust_aug/imageguard_v2_exp_c.keras` | 25.33 MB | `4247A4348B2D07D5CE0724D98633B02D8AF4B9644443251FDAD153546DBCB551` | 1,004.6 ms | 111.9 ms | 24.92 min |
| **Exp D** | `candidates/exp_d_unseen_dfd_holdout/imageguard_v2_exp_d.keras` | 25.33 MB | `79934A339174F636148FE77CF54EECC91B7E199D9987B6295FB46D2F4472C1D6` | 923.6 ms | 109.9 ms | 25.17 min |

---

## 2. Training Convergence & Overfitting Analysis

Checkpoints were selected strictly by **minimum `val_loss`** (no test-set hyperparameter tuning):

| Experiment | Epochs Run | Best Epoch | Best `val_loss` | Best `val_acc` | Best `val_auc` | Final `train_loss` | Final `train_acc` | Train−Val Acc Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Exp A** (clean split) | 11 | 7 | `0.4813` | `77.84%` | `0.8547` | `0.1178` | `95.41%` | **17.6 pp** |
| **Exp B** (+ weights) | 11 | 7 | `0.5115` | `75.55%` | `0.8364` | `0.1372` | `95.29%` | **19.7 pp** |
| **Exp C** (+ weights + aug) | 15 | 11 | **`0.4524`** | **`79.95%`** | **`0.8772`** | `0.1959` | `92.76%` | **12.8 pp** |
| **Exp D** (DFD held out) | 16 | 12 | `0.4421`* | `80.82%`* | `0.8887`* | `0.2152` | `92.51%` | 11.7 pp |

*\*Exp D validation excludes 126 Google DFD frames (`n=4,323` vs `4,449` for Exp A–C), so its `val_loss` is not directly comparable on the exact same sample set.*

### Key Training Takeaways
- Without robustness augmentation (**Exp A & B**), MobileNetV2 rapidly overfits by epoch 7 (`train_acc ~95%`, `val_acc ~76–78%`, **`17.6–19.7 pp` gap**) and stops early at epoch 11.
- Adding **training-only robustness augmentation (Exp C)** cut overfitting substantially (`12.8 pp` gap), pushed the optimal checkpoint to epoch 11, and achieved the lowest validation loss (`0.4524`) and highest validation AUC (`0.8772`) on the full `n=4,449` validation set.
- Training curves are saved in each candidate folder:
  - [exp_a training_curves.png](file:///c:/Users/user/OneDrive/Desktop/Imageguard/ml/saved_models/candidates/exp_a_clean_split/training_curves.png)
  - [exp_b training_curves.png](file:///c:/Users/user/OneDrive/Desktop/Imageguard/ml/saved_models/candidates/exp_b_source_balanced/training_curves.png)
  - [exp_c training_curves.png](file:///c:/Users/user/OneDrive/Desktop/Imageguard/ml/saved_models/candidates/exp_c_robust_aug/training_curves.png)
  - [exp_d training_curves.png](file:///c:/Users/user/OneDrive/Desktop/Imageguard/ml/saved_models/candidates/exp_d_unseen_dfd_holdout/training_curves.png)
- Raw JSON metrics & histories: [phase4b_summary.json](file:///c:/Users/user/OneDrive/Desktop/Imageguard/ml/saved_models/candidates/phase4b_summary.json).

---

## 3. Recalculated Sample Weights Used (Per Experiment)

| Experiment | `ffpp_REAL` | `celeb_REAL` | `ffpp_FAKE` | `celeb_FAKE` |
|---|---:|---:|---:|---:|
| Exp A | `1.0000` (off) | `1.0000` (off) | `1.0000` (off) | `1.0000` (off) |
| Exp B | `0.9718` | `1.1155` | `1.5472` | `0.7002` |
| Exp C | `0.9718` | `1.1155` | `1.5472` | `0.7002` |
| Exp D | `0.9020` | `1.0354` | `2.5855` | `0.6499` |

---

## 4. Scientific Limitations & Unverified Items
1. **External benchmark (`ml/data/external_benchmark/dev/`) is still empty (`0` images):** Real-world generalization on independent camera photos, modern face-swap tools, and user-reported misclassifications remains **unverified**.
2. **Locked holdout untouched:** `ml/data/external_benchmark/holdout/` was never accessed.
3. **`celeb_df_youtube_real` (`2,604` frames):** Still `video_id`-disjoint only (no `idX` metadata in filenames).
4. **Google DFD sub-dataset (`2,000` frames):** Held out cleanly in Exp D (`0` in train/val), achieving only **`60.50%` recall** (`mean_score = 0.5740`) — proving significant room to improve cross-method generalization.
