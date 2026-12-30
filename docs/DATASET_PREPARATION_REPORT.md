# IMAGEGUARD — Phase 4A Dataset Preparation Report (`docs/DATASET_PREPARATION_REPORT.md`)

**Date:** 2026-12-28  
**Phase:** Phase 4A — Dataset Preparation & Controlled Retraining Planning (NO training run)  
**Status:** Complete — versioned v2 manifests generated and programmatically verified (`0` overlaps across all verified isolation checks). Existing `ml/data/faceswap/` files and `ml/saved_models/imageguard_model.keras` are untouched.

---

## 1. Deliverables Created
- Manifest generator: [prepare_v2_manifests.py](file:///c:/Users/user/OneDrive/Desktop/Imageguard/ml/scripts/prepare_v2_manifests.py)
- Isolation verifier: [verify_v2_manifests.py](file:///c:/Users/user/OneDrive/Desktop/Imageguard/ml/scripts/verify_v2_manifests.py)
- Versioned manifests (`ml/data/manifests/v2/`, `.gitignore`d):
  - `manifest_v2_all.csv` (`32,540` total rows)
  - `manifest_v2_splits.csv` (`32,475` clean active rows)
  - `manifest_v2_summary.json`
  - `quarantine_conflicts.json` (`2` conflicting `REAL`/`FAKE` groups, `19` files)
  - `removed_exact_dups.json` (`46` removed same-class duplicate files)
- Canonical preprocessing & augmentation: [preprocessing_v2.py](file:///c:/Users/user/OneDrive/Desktop/Imageguard/ml/scripts/preprocessing_v2.py)

---

## 2. Provenance & Deduplication Results (All 32,540 Files)

- **Filename parsing:** **`32,540 / 32,540` parsed (`0` unknown filenames!)**.
- **Sub-source breakdown:**
  - `ffpp_core_real`: `8,579`
  - `ffpp_core_fake`: `2,993` *(FF++ sub-method labels such as Deepfakes/Face2Face/FaceSwap/NeuralTextures are not preserved in filenames)*
  - `dfd` (Google DeepFakeDetection bundled in `ffpp_fake`): `2,000`
  - `celeb_df_celeb_real` (with `idXX` in filename): `5,086`
  - `celeb_df_youtube_real` (no `idX` in filename — `identity_verified=false`): `2,604`
  - `celeb_df_synth` (with `target_id` and `donor_id`): `11,278`
- **Conflicting `REAL`/`FAKE` exact SHA256 duplicates:** **`2` groups (`19` files) quarantined** (excluded from all splits).
- **Same-class exact SHA256 duplicates:** **`46` duplicate files removed** (first canonical copy kept).
- **Clean retained records:** **`32,475`**.

---

## 3. Connected-Component Grouping & Split Isolation

Using Union-Find connected components on `(target_id, donor_id)` pairs revealed a clean natural structure:

| Sub-Dataset | Connected Components | Top Component Sizes | Assignment Strategy | Wasted Cross-Partition Swaps |
|---|---:|---|---|---:|
| Celeb-DF (`idX`) | `4` | `[38, 10, 10, 1]` | `[38, 1]` → `train`, `[10]` → `val`, `[10]` → `test` | **`0`** |
| FF++ core | `500` | `[2, 2, 2, 2, 2]` | Whole 2-video pairs split `70/15/15` | **`0`** |
| Google DFD | `3` | `[18, 5, 5]` | `[18]` → `train`, `[5]` → `val`, `[5]` → `test` *(100% held out in Exp D!)* | **`0`** |
| Celeb-DF YouTube real | — | No `idX` metadata | Split by `video_id` `70/15/15` (`identity_verified=false`) | — |

### Actual v2 Split Counts (`manifest_v2_splits.csv`)

| Split | Total | `REAL` | `FAKE` | `ffpp_REAL` / `ffpp_FAKE` | `celeb_REAL` / `celeb_FAKE` | Unique Videos | Unique Verified IDs | Unverified YT-Real Frames |
|---|---:|---:|---:|---|---|---:|---:|---:|
| **Train** | `23,332` | `11,231` | `12,101` | `6,002` / `3,770` | `5,229` / `8,331` | `7,026` | `757` | `1,817` |
| **Val** | `4,449` | `2,437` | `2,012` | `1,285` / `574` | `1,152` / `1,438` | `1,222` | `165` | `380` |
| **Test** | `4,694` | `2,598` | `2,096` | `1,292` / `649` | `1,306` / `1,447` | `1,272` | `165` | `407` |

### Programmatic Verification (`verify_v2_manifests.py`) — ALL PASSED
- `cross_split_sha256_overlaps`: **`0`**
- `cross_class_sha256_conflicts`: **`0`**
- `cross_split_video_id_overlaps`: **`0`**
- `cross_split_verified_id_overlaps`: **`0`**
- `exp_d_dfd_rows_in_train_or_val`: **`0`** (`2,000` DFD frames held out cleanly in `unseen_method_test`!)

### Source Balancing Strategy
Instead of duplicating images (which causes overfitting) or discarding half the FF++ reals and Celeb-DF fakes (which wastes manipulation diversity), Experiment B uses **source-balanced sample weighting** on `train` only (target: 25% weight per source × class cell; zero duplication or reweighting on `val`/`test`):
- `ffpp_REAL`: **`0.9718`**
- `celeb_REAL`: **`1.1155`**
- `ffpp_FAKE`: **`1.5472`** *(upweights underrepresented FF++ fakes!)*
- `celeb_FAKE`: **`0.7002`** *(downweights overrepresented Celeb-DF fakes!)*

---

## 4. Remaining Leakage Risks & Limitations
1. **`celeb_df_youtube_real` (`2,604` frames):** Filenames lack person IDs (`identity_verified=false`), so we **do not claim** identity-disjointness for these clips — only `video_id`-disjointness.
2. **Cross-dataset identity overlap:** Filename checks cannot detect the same person appearing in both YouTube/FF++ and Celeb-DF without a face-recognition embedding model.
3. **Near-duplicates (dHash):** Not blindly deleted because perceptual hash collisions can represent distinct frames of the same static background. Should be visually inspected if needed before cloud upload.
4. **Tightly cropped frames vs portraits:** Existing `ml/data/faceswap/` contains pre-cropped 299×299 JPEG face frames; original full-frame source videos are not stored locally. Existing Haar ROI cropping is retained until labeled real-world portrait tests justify replacing it.
5. **Previously inspected test data:** `ml/data/faceswap/test/` samples were inspected diagnostically in Phases 1–3, so v2 `test` is an internal **diagnostic/comparative** test split, **not** a pristine external holdout.

---

## 5. Privacy, OneDrive & Dependency Security Notes
- **⚠️ CRITICAL PRIVACY FINDING:** This project directory (`c:\Users\user\OneDrive\Desktop\Imageguard`) is located inside **Microsoft OneDrive**. Any personal photographs placed inside `ml/data/external_benchmark/` or `backend/uploads/` may be synced to OneDrive cloud storage unless sync is paused/excluded or private photos are kept in a non-OneDrive local folder.
- **No cloud uploads:** Do **not** upload personal benchmark photographs or unverified datasets to Kaggle, Colab, GitHub, or external APIs. Verify FF++/Celeb-DF licensing before any cloud GPU upload, and request explicit user approval first.
- **Dependency check (installed versions):** `pillow 11.3.0`, `Flask 3.1.1`, `Werkzeug 3.1.9`, `Flask-Login 0.6.3`, `Flask-WTF 1.2.2`, `argon2-cffi 23.1.0`, `tensorflow 2.21.0`, `keras 3.15.1`. *(Offline sandbox prevented live `pip-audit` CVE fetch; magic-byte validation only rejects non-JPEG/PNG headers and does **not** eliminate parser vulnerabilities in Pillow/libjpeg/libpng — keeping Pillow patched and isolating/bounding image decoding dimensions remains important.)*
