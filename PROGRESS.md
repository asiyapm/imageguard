# ImageGuard — Progress Log

## Phase 0: Environment Check ✅
**Date:** 2026-11-26

### Environment Summary
| Component       | Version / Detail                            |
|-----------------|---------------------------------------------|
| OS              | Windows 11 (NT 10.0.26200)                  |
| Python (project)| 3.13.4 (64-bit) — `C:\Program Files\Python313\python.exe` |
| Python (system) | 3.14.5 — NOT used (TensorFlow incompatible) |
| pip             | 26.1.1                                      |
| Node.js         | 24.16.0                                     |
| npm             | 11.13.0                                     |
| Git             | 2.49.0                                      |
| NVIDIA GPU      | None — training on Google Colab / Kaggle     |
| TensorFlow      | 2.21.0 (pinned, compatible with Py 3.13)    |

### Key Decisions
- **Python 3.13** selected over 3.14 because TensorFlow 2.21 does not ship wheels for Python 3.14 yet.
- **Training** will happen on Google Colab / Kaggle (free GPU). The training script/notebook is designed to run in both environments and locally (CPU, slower).
- **npm** used as package manager (pnpm not installed).
- All versions pinned in `backend/requirements.txt` and `ml/requirements-training.txt`.

---

## Phase 1: Architecture (no code) ✅
**Date:** 2026-11-26

- Functional & non-functional requirements documented.
- Folder structure created.
- DB schema (User, AnalysisHistory) designed.
- API spec defined in `docs/API.md`.
- ML pipeline designed.
- Security design documented.
- Risks and mitigations listed.
- Architecture documents: `docs/API.md`, `docs/DECISIONS.md`, `docs/KNOWN_ISSUES.md`.

---

## Phase 2: ML Fundamentals ✅
**Date:** 2026-11-26

- 15 ML concepts taught in order with analogies, ImageGuard links, tiny examples, and exercises.
- Topics: AI/ML/DL, supervised learning, image classification, neural networks, CNNs, transfer learning, MobileNetV2, train/val/test, preprocessing, augmentation, epochs/batches/LR, overfitting, accuracy/precision/recall/F1, confusion matrix, inference.
- Document: `docs/ML_FUNDAMENTALS.md`
- Awaiting student confirmation of understanding before training.
## Phase 3: Dataset ✅
**Date:** 2026-11-26

- Verified CIFAKE: MIT license, Kaggle source (birdy654 / jordan-bird), 120,000 images, 32×32 RGB JPEG.
- Real verification results from `inspect_dataset.py`:
  - `train/REAL`: 50,000 images (32×32, RGB, JPEG, 0 corrupt)
  - `train/FAKE`: 50,000 images (32×32, RGB, JPEG, 0 corrupt)
  - `test/REAL`: 10,000 images (32×32, RGB, JPEG, 0 corrupt)
  - `test/FAKE`: 10,000 images (32×32, RGB, JPEG, 0 corrupt)
  - Total: 120,000 images verified, 0 corrupt, balance ratio 1.00 (perfect balance).
- Created `ml/scripts/download_cifake.py` (updated to support both modern Kaggle API tokens and legacy tokens).
- Created `ml/scripts/inspect_dataset.py` and generated sample grid (`ml/data/cifake_sample_grid.png`).
- Created `ml/scripts/data_pipeline.py`:
  - 80/20 validation split from train (seed=42)
  - Label flip (REAL=0, FAKE=1)
  - MobileNetV2 preprocessing (scaled to [-1, 1])
  - Data augmentation on training only (flip, rotate, zoom, brightness)
  - Independent test set loader
- Identified GenImage as independent test set for generalization.
- Documented in `docs/DATASET.md`.
## Phase 4: Model ✅
**Date:** 2026-11-26

- Designed MobileNetV2 architecture in `ml/scripts/model.py`:
  - Base: Pre-trained on ImageNet, frozen (2,257,984 non-trainable params).
  - Head: GlobalAveragePooling2D -> Dropout(0.5) -> Dense(1, sigmoid) (1,281 trainable params).
  - Fine-tuning function: `unfreeze_for_finetuning()` allowing top 20 layers unfreezing with 1e-5 learning rate.
- Created `ml/scripts/train.py`:
  - Seeds set for Python, NumPy, TensorFlow (SEED=42).
  - Callbacks configured: ModelCheckpoint (`val_loss`), EarlyStopping (`patience=5`), ReduceLROnPlateau (`patience=2`).
  - Training curves plotting and JSON history logging.
  - Preprocessing configuration export (`model_config.json`).
- Created Jupyter Notebook `ml/notebooks/ImageGuard_Training.ipynb` configured for Google Colab (free GPU) and Kaggle.
- Ran live smoke test:
  - Verified total parameters (2,259,265) and trainable parameters (1,281).
  - Verified dummy batch forward pass shape: `(2, 1)` with outputs bounded in `[0.0, 1.0]`.
  - Verified fine-tuning unfreezing: 1,196,161 trainable parameters.
- Created `docs/MODEL.md`.
## Phase 5: Evaluation ✅
**Date:** 2026-11-26

- Built `ml/scripts/evaluate.py`:
  - Evaluated on CIFAKE test set: 68.44% Accuracy, 76.15% Precision, 52.53% Recall, 62.17% F1, 0.7950 ROC AUC.
  - Tuned UNCERTAIN thresholds on validation data: REAL < 0.45, UNCERTAIN [0.45, 0.55], FAKE > 0.55.
  - Generated visual charts: `confusion_matrix.png`, `roc_curve.png`, `score_distribution.png`.
  - Exported complete JSON report: `ml/saved_models/evaluation_metrics.json`.
- Built `ml/scripts/setup_independent_test.py`:
  - Created 512×512 resolution independent test set (100 samples).
  - Measured empirical generalization gap: 23% Accuracy on out-of-distribution high-res images, demonstrating KI-001 (resolution mismatch) and KI-002 (single-generator bias).
- Built `ml/scripts/inference.py`:
  - Production `ImageGuardClassifier` singleton with model caching.
  - Exact training preprocessing pipeline (Pillow -> EXIF fix -> RGB -> 224×224 -> `preprocess_input`).
  - Strict missing model handling: raises `ModelUnavailableError` (mapped to HTTP 503).
  - Integrated Grad-CAM explainability heatmap generator.
  - Verified live single-image prediction and missing-model exception handling.
- Documented in `docs/EVALUATION.md`.
## Phase 6: Flask Foundation ✅
**Date:** 2026-11-26

- Installed backend production and testing dependencies (`Flask`, `Flask-SQLAlchemy`, `Flask-Migrate`, `Flask-Login`, `Flask-Limiter`, `Flask-CORS`, `Flask-WTF`, `marshmallow`, `argon2-cffi`, `python-dotenv`, `waitress`, `pytest`, `pytest-cov`, `pip-audit`).
- Implemented application factory pattern in `backend/app/__init__.py` supporting `development`, `testing`, and `production` configurations.
- Implemented environment-specific settings in `backend/app/config.py`:
  - Enforced 10 MB maximum payload limit (`MAX_CONTENT_LENGTH = 10 * 1024 * 1024`).
  - Session cookie security (`SESSION_COOKIE_HTTPONLY=True`, `SESSION_COOKIE_SAMESITE='Lax'`, `SESSION_COOKIE_SECURE` in production).
  - Explicit single allowed origin CORS configuration (`http://localhost:5173`).
- Registered core extensions in `backend/app/extensions.py` (`db`, `migrate`, `login_manager`, `csrf`, `limiter`, `cors`).
- Standardized API envelope response helpers in `backend/app/utils/responses.py` (`{"status": "success"|"error", "data": ..., "message": ...}`).
- Centralized JSON error handlers in `create_app()` for 400, 401, 403, 404, 405, 413, 429, 500, and `ModelUnavailableError` (HTTP 503).
- Implemented system health check route `GET /api/health` validating SQLite connection and ML model engine availability.
- Created application entrypoint `backend/run.py`.
- Developed automated test suite `backend/tests/test_foundation.py` (6 tests covering config loading, health check, 404/405 envelopes, 503 model missing handler, and CORS headers). All 6 passed in 2.16s.

## Phase 7: Database & Auth — PENDING
## Phase 8: Prediction API — PENDING
## Phase 9: React Frontend — PENDING
## Phase 10: Security Pass — PENDING
## Phase 11: Full Testing — PENDING
## Phase 12: Deployment Prep — PENDING
## Phase 13: MCA Documentation — PENDING
