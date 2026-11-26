# ImageGuard — Phase Checklist

## Phase 0: Environment Check
- [x] Inspect workspace — empty, clean start
- [x] Check OS — Windows 11 (NT 10.0.26200)
- [x] Check Python versions — 3.14.5 (default), 3.13.4 (available)
- [x] Verify TensorFlow/Python compatibility — TF 2.21 needs Py ≤3.13
- [x] Select Python 3.13 for the project
- [x] Check Node.js — v24.16.0
- [x] Check npm — 11.13.0
- [x] Check Git — 2.49.0
- [x] Confirm no NVIDIA GPU — training on Colab/Kaggle
- [x] Pin all versions in requirements files
- [x] Create `.env.example` with placeholders only
- [x] Create `.gitignore`

## Phase 1: Architecture
- [x] Functional requirements documented
- [x] Non-functional requirements documented
- [x] Folder structure created on disk
- [x] DB schema designed (User, AnalysisHistory)
- [x] API spec written (`docs/API.md`)
- [x] ML pipeline designed
- [x] Security design documented
- [x] Risks & mitigations listed
- [x] `docs/DECISIONS.md` created
- [x] `docs/KNOWN_ISSUES.md` created
- [x] `PROGRESS.md` created
- [x] `CHECKLIST.md` created
- [x] Git initialized and Phase 0+1 committed

## Phase 2: ML Fundamentals
- [x] AI/ML/DL explained with analogy and exercise
- [x] Supervised learning explained
- [x] Image classification explained
- [x] Neural networks (neurons, weights, bias, activation) explained
- [x] CNNs (convolution, pooling, feature hierarchy) explained
- [x] Transfer learning explained
- [x] MobileNetV2 architecture and rationale explained
- [x] Train/validation/test splits explained
- [x] Preprocessing (resize, RGB, normalize) explained
- [x] Data augmentation explained
- [x] Epochs, batches, learning rate explained
- [x] Overfitting and prevention (dropout, early stopping) explained
- [x] Accuracy, precision, recall, F1 explained with worked example
- [x] Confusion matrix explained with worked example
- [x] Inference pipeline explained
- [x] Summary table for viva reference created
- [ ] Student confirms understanding (exercises answered)
## Phase 3: Dataset
- [x] Verified CIFAKE official source (Kaggle, jordan-bird)
- [x] Verified CIFAKE license (MIT)
- [x] Documented dataset structure (train/test, REAL/FAKE)
- [x] Created download script (ml/scripts/download_cifake.py)
- [x] Created inspection script (ml/scripts/inspect_dataset.py)
- [x] Created data pipeline module (ml/scripts/data_pipeline.py)
- [x] Validation carved from train (20%, seed=42)
- [x] Label mapping documented (REAL=0, FAKE=1)
- [x] Augmentation: training only (flip, rotate, zoom, brightness)
- [x] Identified independent test set (GenImage)
- [x] CIFAKE limitations documented (32×32, single generator, CIFAR-10 categories)
- [x] Dataset provenance recorded in docs/DATASET.md
- [x] Large data excluded from git (.gitignore)
- [x] CIFAKE downloaded and extracted locally (120,000 images verified)
- [x] Inspection script executed with 0 corrupt images and perfect 1.00 balance
- [ ] Prepare independent test set subset (Phase 5 evaluation)
## Phase 4: Model
- [x] Defined MobileNetV2 with ImageNet weights and frozen base (ml/scripts/model.py)
- [x] Custom classification head added: GlobalAveragePooling2D -> Dropout(0.5) -> Dense(1, sigmoid)
- [x] Single sigmoid neuron output with Binary Cross-Entropy loss
- [x] Consistent label mapping (REAL=0, FAKE=1)
- [x] Early stopping (patience=5, restore_best_weights=True)
- [x] ModelCheckpoint saving best val_loss (.keras)
- [x] ReduceLROnPlateau (factor=0.2, patience=2)
- [x] Deterministic random seeds fixed (42) across Python, NumPy, TensorFlow
- [x] Optional fine-tuning module implemented (unfreeze top 20 layers, LR=1e-5)
- [x] Training curves plot generator and JSON history saver
- [x] Colab / Kaggle training notebook created (ml/notebooks/ImageGuard_Training.ipynb)
- [x] Smoke test executed: verified model instantiation, layer freezing, forward pass bounds
- [x] Documented in docs/MODEL.md and committed to git
## Phase 5: Evaluation
- [x] Evaluated on untouched CIFAKE test set (Accuracy, Precision, Recall, F1, ROC AUC)
- [x] Evaluated on independent test set to measure empirical generalization gap
- [x] Computed and plotted annotated confusion matrix (ml/saved_models/confusion_matrix.png)
- [x] Computed and plotted ROC curve (ml/saved_models/roc_curve.png)
- [x] Plotted score distribution with UNCERTAIN threshold band (ml/saved_models/score_distribution.png)
- [x] Tuned UNCERTAIN threshold band [0.45, 0.55] using validation data
- [x] Saved model metrics and thresholds to ml/saved_models/evaluation_metrics.json
- [x] Built reusable inference module (ml/scripts/inference.py) with model caching
- [x] Implemented exact training preprocessing in inference (EXIF fix, RGB, 224x224, preprocess_input)
- [x] Built Grad-CAM heatmap visualization function
- [x] Verified missing model raises ModelUnavailableError (HTTP 503 contract)
- [x] Documented honest discussion of generalization failure and false alarms in docs/EVALUATION.md
## Phase 6: Flask Foundation
- [x] Application factory pattern (`create_app`) with environment profiles (dev, test, prod)
- [x] Pinned backend dependencies installed and verified
- [x] Core extensions initialized (`db`, `migrate`, `login_manager`, `csrf`, `limiter`, `cors`)
- [x] Standardized API JSON response envelope (`status`, `data`, `message`)
- [x] Centralized error handlers for 400, 401, 403, 404, 405, 413, 429, 500, and 503 (ModelUnavailableError)
- [x] System health endpoint `GET /api/health` checking DB and ML engine
- [x] Server entry point `backend/run.py`
- [x] Comprehensive foundation test suite executed (6/6 tests passing)

## Phase 7: Database & Auth
- [x] SQLAlchemy entities created (`User` and `AnalysisHistory`) with 1:N cascade delete
- [x] Secure password hashing using Argon2id (`argon2-cffi`)
- [x] Marshmallow schemas for registration, login, and user profile serialization
- [x] Authentication routes implemented (`/register`, `/login`, `/logout`, `/me`, `/csrf-token`)
- [x] Flask-Login session management with JSON-based `unauthorized_handler` (HTTP 401)
- [x] SameSite Lax and HttpOnly session cookies
- [x] Rate limiting applied to sensitive auth endpoints
- [x] Comprehensive authentication test suite passing (21/21 auth tests, 27/27 total tests)

## Phase 8: Prediction API
- [x] Multi-layer image validation (magic bytes, Pillow structural verify, max 10MB limit)
- [x] Cryptographic UUID storage for uploaded files preventing directory traversal
- [x] End-to-end MobileNetV2 prediction pipeline with tuned UNCERTAIN thresholds
- [x] Grad-CAM explainability heatmap generation and storage
- [x] Official scope disclaimer included in every prediction response
- [x] Missing model weights properly mapped to HTTP 503 Service Unavailable
- [x] User history listing with page/per_page pagination and strict user isolation
- [x] Detail view and deletion with object-level authorization (403 for non-owners)
- [x] Secure authenticated image serving endpoint
- [x] Dashboard summary metrics (total, real, fake, uncertain, recent 5)
- [x] User profile retrieval and username update endpoints
- [x] Full automated test suite passing (46/46 tests passing across all backend modules)

## Phase 9: React Frontend
- [x] Vite + React 19 single-page app scaffolded with cybersecurity dark theme
- [x] Vite development proxy configured to route `/api` to Flask backend
- [x] Centralized Axios client with `withCredentials: true` and automatic CSRF header injection
- [x] Global `AuthContext` managing session lifecycle, login, registration, and logout
- [x] Mandatory scope disclaimer rendered across landing, dashboard, and prediction views
- [x] Drag-and-drop image upload zone with client-side JPEG/PNG and 10MB limits
- [x] Interactive Grad-CAM heatmap viewer (side-by-side & adjustable opacity overlay)
- [x] Dashboard with summary metrics and Recharts classification breakdown chart
- [x] Paginated forensic audit history table with detail modal and delete actions
- [x] Account profile page with dynamic username updating
- [x] Full production build verified (`npm run build` passing)
- [x] Automated frontend unit and component tests passing (7/7 Vitest tests passing)

## Phase 10: Security Pass
- [x] Run `pip-audit` on Python dependencies and document findings (KI-004)
- [x] Run `npm audit` on frontend packages and verify production bundle immunity
- [x] Implement defense-in-depth security headers in Flask (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Content-Security-Policy`)
- [x] Create automated security test suite (`backend/tests/test_security.py`)
- [x] Verify CSRF token rejection and acceptance contracts
- [x] Verify single-origin CORS enforcement and malicious origin rejection
- [x] Verify rate limiter triggers HTTP 429 when threshold exceeded
- [x] Verify full backend test suite passes with zero regressions (53/53 tests passing)
- [x] Update `docs/KNOWN_ISSUES.md` and `docs/DECISIONS.md` (D-009, D-010, KI-004)

## Phase 11: Full Testing
- [x] Run full backend test suite with Pytest (53/53 tests passing)
- [x] Measure backend code coverage (93% total statement coverage)
- [x] Run full frontend test suite with Vitest (7/7 tests passing)
- [x] Verify frontend production build (`npm run build` succeeds)
- [x] Validate model failure contract (HTTP 503 on missing weights)
- [x] Validate image format and magic-byte security rejection contracts
- [x] Validate user isolation and object-level permission enforcement (HTTP 403)
- [x] Validate presence of mandatory scope disclaimer across stack

## Phase 12: Deployment Prep — PENDING
## Phase 13: MCA Documentation — PENDING
