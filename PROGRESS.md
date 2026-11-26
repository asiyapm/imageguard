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

## Phase 7: Database & Authentication ✅
**Date:** 2026-11-26

- Designed and implemented SQLAlchemy entity models in `backend/app/models/`:
  - `User`: Primary key, unique username, unique email, Argon2id `password_hash`, timestamps (`created_at`, `updated_at`), Flask-Login `UserMixin` compliance, safe `to_dict()`, and cascade delete relation with `AnalysisHistory`.
  - `AnalysisHistory`: Primary key, `user_id` foreign key with cascade, prediction (`REAL`/`FAKE`/`UNCERTAIN`), confidence score, raw score, metadata (`format`, `dimensions`, `file_size_bytes`, `mode`, `has_exif`), Grad-CAM path, processing time, and timestamp.
- Integrated Argon2id password hashing via `argon2-cffi` (`PasswordHasher` with salt and memory-hard parameterization).
- Implemented input validation and serialization schemas in `backend/app/schemas/auth.py` with Marshmallow:
  - `RegisterSchema`: username (alphanumeric with underscores, 3-50 chars), email (standard format), password (complexity rules: min 8 chars, >=1 uppercase, >=1 lowercase, >=1 digit, >=1 special character).
  - `LoginSchema`: identifier (`email` or `username`), password.
  - `UserResponseSchema`: serialization excluding sensitive password hashes.
- Built authentication endpoints in `backend/app/routes/auth.py` (`auth_bp` mounted on `/api/auth`):
  - `POST /api/auth/register`: validates input, returns 409 on duplicate email/username, creates user with Argon2id hash, starts session, returns 201 with user profile.
  - `POST /api/auth/login`: authenticates against email or username via Argon2id, starts session, rate-limited to 10 per minute.
  - `POST /api/auth/logout`: revokes session, clears Flask session, and deletes session cookies.
  - `GET /api/auth/me`: `@login_required` endpoint returning current authenticated user profile.
  - `GET /api/auth/csrf-token`: returns a valid CSRF token (`X-CSRFToken`) for SPA consumption.
- Integrated Flask-Login:
  - `user_loader` callback with modern SQLAlchemy `db.session.get(User, int(user_id))`.
  - Custom `unauthorized_handler` returning JSON 401 envelope rather than HTML redirects.
- Built automated test suite `backend/tests/test_auth.py` covering 21 test scenarios:
  - Argon2id hashing/verification unit test.
  - Registration success, duplicate email conflict (409), duplicate username conflict (409).
  - 8 parameterized validation failure test cases (length, characters, email format, complexity rules).
  - Login with email and username, invalid password rejection (401), unknown user rejection (401).
  - Session verification (`/api/auth/me`) for authenticated and unauthenticated states.
  - Logout and subsequent session invalidation.
  - CSRF token retrieval endpoint.
  - Relational cascade delete between `User` and `AnalysisHistory`.
- All 27 tests across foundation and authentication suites passing (`pytest backend/tests/test_auth.py backend/tests/test_foundation.py`).

## Phase 8: Prediction API ✅
**Date:** 2026-11-26

- Implemented multi-layer image upload security and verification in `backend/app/utils/image_validator.py`:
  - 10 MB maximum payload enforcement (`ImageValidationError` -> HTTP 413).
  - Strict magic byte signature verification (JPEG: `\xff\xd8\xff`, PNG: `\x89PNG\r\n\x1a\n`) rejecting disguised executables or text scripts.
  - Structural integrity verification using Pillow (`verify()` and EXIF orientation safe extraction).
- Developed analysis blueprint in `backend/app/routes/analysis.py` (`/api/analysis`):
  - `POST /api/analysis/predict`: Accepts `multipart/form-data` image, executes multi-layer validation, saves file under collision-resistant UUID filename in `UPLOAD_FOLDER`, executes `ImageGuardClassifier` MobileNetV2 inference, generates Grad-CAM heatmap overlay, records duration, commits `AnalysisHistory` record, and returns standard envelope with official scope disclaimer.
  - `GET /api/analysis/history`: Paginated list of user's past scans (`page`, `per_page`, `total`, `pages`).
  - `GET /api/analysis/history/<id>`: Retrieves full forensic scan details, strictly verifying user ownership (returns 403 Forbidden for non-owners).
  - `DELETE /api/analysis/history/<id>`: Removes database record and safely unlinks associated stored image and Grad-CAM files on disk (owner only).
  - `GET /api/analysis/image/<filename>`: Secure authenticated image serving validating that the requesting user owns the analysis record.
- Developed dashboard and profile blueprint in `backend/app/routes/dashboard.py` (`/api`):
  - `GET /api/dashboard/summary`: Computes aggregate forensic statistics (`total_analyses`, `real_count`, `fake_count`, `uncertain_count`) and latest 5 scans for the user.
  - `GET /api/profile`: Returns user information and total scan count.
  - `PUT /api/profile`: Validates and updates username with uniqueness and schema checks.
- Handled model unavailability:
  - If trained model weights are missing or unreadable, `ImageGuardClassifier` raises `ModelUnavailableError`, caught by centralized error handler returning HTTP 503 Service Unavailable.
- Developed automated tests across `backend/tests/test_analysis.py` and `backend/tests/test_dashboard.py`:
  - Tested JPEG and PNG inference with real TensorFlow forward pass.
  - Tested validation failures (missing file, empty filename, corrupt bytes, disguised non-image files).
  - Tested 503 Service Unavailable error mapping on missing model file.
  - Tested pagination, strict multi-user history isolation, and object-level permission enforcement (403 on foreign GET/DELETE/Image access).
  - Tested dashboard metric aggregations and profile updates.
- Full backend suite now passes 46/46 tests (`pytest backend/tests/ -v` in 18.69s).

## Phase 9: React Frontend ✅
**Date:** 2026-11-26

- Initialized modern single-page application using React 19 and Vite (`frontend/`).
- Configured cybersecurity-themed dark mode aesthetic in `frontend/src/theme.js` (deep navy `#0a0f1d`, paper `#11192e`, cyber cyan `#00e5ff`, authentic green `#00e676`, synthetic red `#ff1744`, uncertain amber `#ffab00`).
- Configured Vite development reverse proxy to forward `/api` requests to Flask backend at `http://localhost:5000`.
- Built modular API communication layer (`frontend/src/api/`):
  - `client.js`: Axios instance with `withCredentials: true` and request interceptor attaching `X-CSRFToken`.
  - `auth.js`: Registration, login, logout, me, and CSRF token bootstrap endpoints.
  - `analysis.js`: Image upload predict, history pagination, detail view, deletion, and image serving URL helper.
  - `dashboard.js`: Summary statistics, user profile, and username update service.
- Implemented global session management with React Context in `frontend/src/context/AuthContext.jsx`:
  - Automatically verifies active sessions on mount via `/api/auth/me` and bootstraps CSRF tokens.
  - Manages `user`, `loading`, `isAuthenticated`, `login`, `register`, and `logout`.
- Built reusable forensic UI components (`frontend/src/components/`):
  - `Navbar.jsx`: Responsive app bar with brand identity, authenticated navigation, and user avatar dropdown menu.
  - `ProtectedRoute.jsx`: Client-side route guard redirecting unauthenticated users to `/login`.
  - `ScopeDisclaimer.jsx`: Prominently renders the non-negotiable system scope notice:
    *"The model detects patterns learned from its training data. It is an estimate, not proof of authenticity. It targets AI-generated images, not face-swap video deepfakes."*
  - `ConfidenceBadge.jsx`: Color-coded chip and calibrated confidence progress meter.
  - `GradCamViewer.jsx`: Dual-mode viewer providing both side-by-side comparison and opacity-adjustable overlay for Grad-CAM explainability heatmaps.
- Built all primary application pages (`frontend/src/pages/`):
  - `LandingPage.jsx`: Project overview, scope disclaimer, and technical architecture highlights.
  - `LoginPage.jsx`: Authentication form with validation and session creation.
  - `RegisterPage.jsx`: Account registration with live password complexity requirement checklist.
  - `DashboardPage.jsx`: 4 metric cards, Recharts classification breakdown distribution chart, and recent scan list.
  - `UploadPage.jsx`: Drag-and-drop file upload zone, client-side format/size validation, real-time scanning progress, metadata breakdown, and interactive Grad-CAM heatmap viewer.
  - `HistoryPage.jsx`: Paginated audit table with record detail modal and secure deletion.
  - `ProfilePage.jsx`: Account information and username update form with conflict handling.
  - `NotFoundPage.jsx`: Cyber-themed 404 error page.
- Created Vitest + React Testing Library test suite (`frontend/src/__tests__/`):
  - 7/7 tests passing across core components and authentication pages.
- Successfully compiled production bundle with Vite (`npm run build`: 1,421 modules transformed, 1.05 MB bundle, gzip 314 kB).

## Phase 10: Security Pass ✅
**Date:** 2026-11-26

- Executed dependency security audits:
  - `pip-audit`: Identified known advisories across development/build packages. Documented in `docs/KNOWN_ISSUES.md` (KI-004). Defense-in-depth measures in place: raw magic-byte verification, size validation, and isolated file processing.
  - `npm audit`: Audited frontend dependencies; verified production bundle is clean (vulnerabilities isolated strictly to development test harness `tinypool`/`@vitest/mocker`).
- Injected defense-in-depth HTTP security headers on all Flask responses via `@app.after_request`:
  - `X-Content-Type-Options: nosniff` (prevents MIME type sniffing).
  - `X-Frame-Options: DENY` (prevents clickjacking via iframes).
  - `Referrer-Policy: strict-origin-when-cross-origin` (prevents URL leakage).
  - `Content-Security-Policy: default-src 'self' ...` (restricts script/style/image execution origins).
- Implemented comprehensive security verification test suite in `backend/tests/test_security.py`:
  - Verified presence of all security headers on both 200 OK and 404/error responses.
  - Verified CSRF protection rejection on POST when `WTF_CSRF_ENABLED = True` and missing token (HTTP 400).
  - Verified CSRF protection acceptance on POST with valid `X-CSRFToken` header (HTTP 201).
  - Verified CORS origin enforcement (`http://localhost:5173` allowed; unauthorized origins stripped).
  - Verified rate limiting enforcement (exceeding limit properly returns HTTP 429).
- All 53 backend tests passing (`pytest backend/tests/ -v`).

## Phase 11: Full Testing ✅
**Date:** 2026-11-26

- Executed comprehensive backend test suite with Pytest & Coverage (`pytest backend/tests/ --cov=backend/app --cov-report=term-missing -v`):
  - **53 / 53 unit & integration tests passing** in 21.26s.
  - **93% overall backend code coverage** (503 / 541 statements covered).
  - 100% coverage across core extensions, configurations, response utilities, and schemas.
  - 94% coverage on analysis and user entities.
- Executed full frontend component & page test suite (`vitest run --run`):
  - **7 / 7 tests passing** (Navbar, LandingPage, ProtectedRoute, ScopeDisclaimer, LoginPage, RegisterPage, NotFoundPage).
- Executed production frontend bundle compilation (`npm run build`):
  - 1,421 modules transformed into production assets (`dist/`).
  - Minified bundle verified (1.05 MB, gzip 314 kB).
- Verified full system contracts:
  - Missing model weights contract properly triggers HTTP 503 (`ModelUnavailableError`).
  - Non-image files and disguised binaries cleanly rejected by raw magic byte sniffer.
  - Strict user history isolation and 403 Forbidden enforcement on non-owned records.
  - Mandatory scope disclaimer rendered in API responses and frontend views.

## Phase 12: Deployment Prep — PENDING
## Phase 13: MCA Documentation — PENDING
