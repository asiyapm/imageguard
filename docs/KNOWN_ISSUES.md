# ImageGuard — Known Issues

> Updated: 2026-12-29 (Phase 4B Complete)

## Open

### KI-001: CIFAKE 32×32 Resolution Mismatch *(OBSOLETE — Superseded by Face-Swap Model)*
**Severity:** N/A (Obsolete for current model)  
**Description:** Originally applied to the retired CIFAKE 32×32 AI-image model. The deployed model is trained on 299×299 JPEG face-swap frames from FaceForensics++ and Celeb-DF v2.  
**Status:** Superseded. See `KI-005` through `KI-011` for active face-swap model issues.

### KI-002: Single Generator Bias (CIFAKE / SD v1.4) *(OBSOLETE — Superseded by Face-Swap Model)*
**Severity:** N/A (Obsolete for current model)  
**Description:** Originally applied to Stable Diffusion v1.4 images in CIFAKE. For the current face-swap model, generator/source bias is tracked under `KI-006` (`FF++` vs `Celeb-DF`) and out-of-scope AI-image detection is planned for Phase 6.  
**Status:** Superseded.

### KI-003: No GPU for Local Training
**Severity:** Low  
**Description:** Dev machine has no NVIDIA GPU. Training must be done on Colab/Kaggle.  
**Impact:** Slower iteration cycle (upload script → run → download model).  
**Workaround:** Training script is designed to run in both environments.

### KI-004: Dependency Audit Vulnerabilities (Dev & Runtime Image Parser)
**Severity:** Medium  
**Description:** 
- `npm audit` flagged moderate/critical vulnerabilities in devDependencies (`@vitest/mocker` and `tinypool` via Vitest), excluded from the production frontend bundle.
- Earlier `pip-audit` flagged advisories for Pillow (currently `11.3.0`) and older Flask/pip dependencies. *(Offline sandbox prevented refreshing live CVEs in Phase 4A.)* **Important correction:** raw magic-byte validation (`\xff\xd8\xff` / `\x89PNG\r\n\x1a\n`) only blocks non-JPEG/PNG headers — it does **not** eliminate parser vulnerabilities in Pillow/libjpeg/libpng triggered by crafted valid-header images.
**Mitigation:** Plan a dedicated online `pip-audit` + compatibility-tested Pillow upgrade review alongside dimension/pixel-count limits before production deployment.

### KI-005: Identity & Original/Manipulated Pair Leakage Across Splits
**Severity:** High  
**Description:** While exact `video_id` overlap across `train`/`val`/`test` is `0`, Phase 3 (`docs/DATASET_AUDIT.md`) confirmed that `58/58` (100%) of `celeb_fake` identities appear in both `train` and `test`, and `601/1,000` (60.1%) of FF++ original `REAL` videos cross splits with related `FAKE` swaps (`157` direct `train`↔`test` target pairs, `159` donor pairs).  
**Impact:** Historical test metrics (`82.60%` Acc, `0.9102` AUC) are likely optimistic compared to truly unseen identities.  
**Mitigation:** Rebuild split manifests in Phase 4 grouped by identity and original/manipulated pair ID.

### KI-006: Dataset-Source Imbalance & Low-Level Domain Gap (`FF++` vs `Celeb-DF`)
**Severity:** Critical  
**Description:** `FAKE` is ~69.3% Celeb-DF / ~30.7% FF++ across all splits, while `REAL` is ~47.3% Celeb-DF / ~52.7% FF++. Low-level pixel/metadata stats alone separate `FF++` from `Celeb-DF` with `0.8587` 5-fold CV ROC AUC (Celeb-DF is `4–5×` blurrier, `~18 pts` darker, and more saturated).  
**Impact:** Strong evidence of shortcut learning; FF++ fakes show much higher false-negative rates (`32.5–42.7%`) while Celeb-DF reals show high false-positive rates (`32.0–37.5%`).  
**Mitigation:** Balance sources within each class and add blur/brightness/color/JPEG augmentation in Phase 4.

### KI-007: Asymmetric JPEG Compression Sensitivity
**Severity:** High  
**Description:** Paired compression tests on `val` (`n=160`) show heavy JPEG compression pushes genuine photos toward `FAKE` ~3× harder than fake photos (`q=15`: `ΔREAL = +0.405` vs `ΔFAKE = +0.126`; Celeb-DF FPR rises from `22.5%` to `85.0%`).  
**Impact:** Unreliable predictions on heavily compressed social-media or messaging-app photos.  
**Mitigation:** Add random JPEG quality augmentation (`q=30–95`) during Phase 4 training and report compression-stratified metrics.

### KI-008: Exact & Near-Duplicate Frames Across Splits
**Severity:** Medium  
**Description:** SHA256 audit of all 32,540 files found `14` duplicate groups (`12` cross-split, `2` conflicting cross-class `REAL`/`FAKE`). Perceptual hash (`dHash`) check on `5,000` images found `69` exact cross-split groups.  
**Impact:** Label noise and subtle train→test leakage.  
**Mitigation:** Deduplicate and remove conflicting cross-class copies in Phase 4 split manifests.

### KI-009: Misleading `UNCERTAIN` Confidence Formula & `GENUINE PHOTO` UI Label *(RESOLVED in Phase 9)*
**Severity:** High  
**Description:** Previously `ml/scripts/inference.py` computed `UNCERTAIN` confidence as `1 - 2 * |score - 0.5|` and displayed `GENUINE PHOTO` for scores `< 0.35`.  
**Resolution (2026-12-29):** Updated to honest `max(p_cal, 1 - p_cal)` after temperature scaling (`T = 1.2861`), added `reliability_status` eligibility notices (`SUPPORTED`/`UNCERTAIN`/`LOW_QUALITY`/`OUT_OF_SCOPE`), and replaced UI labels with `NO SUPPORTED MANIPULATION DETECTED`, `FACE-SWAP INDICATORS DETECTED`, and `INCONCLUSIVE`.

### KI-010: Stale Documentation & Unpopulated External Benchmark
**Severity:** Medium  
**Description:** `docs/{MODEL,DATASET,EVALUATION,ARCHITECTURE,DECISIONS}.md` still describe the obsolete CIFAKE 32×32 model. `ml/data/external_benchmark/dev/` currently has `0` external images (awaiting user-supplied misclassified examples and approved licensed datasets).  
**Mitigation:** Populate `dev/` benchmark and update docs in subsequent phases.

### KI-011: Workspace Located Inside Microsoft OneDrive (Privacy Risk)
**Severity:** Medium  
**Description:** The project directory (`c:\Users\user\OneDrive\Desktop\Imageguard`) is inside OneDrive, meaning personal benchmark photos or local `backend/uploads/` files stored here may automatically synchronize to Microsoft OneDrive cloud storage.  
**Mitigation:** Pause/exclude OneDrive sync for `ml/data/` and `backend/uploads/`, or store private benchmark photos outside OneDrive. Never commit or upload personal photos to GitHub, Colab, or Kaggle.

## Mitigated in v2 Manifests (Pending Phase 4B Retraining)
- `KI-005` (identity/pair leakage): resolved in `ml/data/manifests/v2/manifest_v2_splits.csv` (`0` overlaps verified by `verify_v2_manifests.py`; `celeb_df_youtube_real` remains `video_id`-disjoint only).
- `KI-008` (exact SHA256 duplicates): `2` conflicting groups (`19` files) quarantined and `46` exact duplicates removed in v2 manifests.

## Resolved
_(none yet)_
