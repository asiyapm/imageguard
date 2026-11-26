# ImageGuard — Architecture Document

> **Scope:** The model detects patterns learned from its training data. It is an estimate, not proof of authenticity. It targets AI-generated images, not face-swap video deepfakes.

---

## 1. Functional Requirements

| ID   | Requirement                                                                 |
|------|-----------------------------------------------------------------------------|
| FR-1 | User can register with username, email, password                           |
| FR-2 | User can log in / log out                                                  |
| FR-3 | Authenticated user can upload an image (JPEG/PNG, ≤10 MB)                  |
| FR-4 | System returns REAL / FAKE / UNCERTAIN with confidence score               |
| FR-5 | System extracts and displays image metadata (format, dimensions, size, mode, EXIF presence) |
| FR-6 | User can view analysis history (paginated list)                            |
| FR-7 | User can view details of a single past analysis                            |
| FR-8 | User can delete their own analysis records                                 |
| FR-9 | Dashboard shows aggregated stats (total, real/fake/uncertain counts, recent) |
| FR-10| User can view and update their profile (username)                          |
| FR-11| UI displays disclaimer about confidence being an estimate                  |

## 2. Non-Functional Requirements

| ID    | Requirement                                                               |
|-------|---------------------------------------------------------------------------|
| NFR-1 | Inference latency < 5 seconds on CPU for a single image                  |
| NFR-2 | Passwords hashed with Argon2id                                           |
| NFR-3 | Session cookies: HTTP-only, SameSite=Lax, Secure in production           |
| NFR-4 | CSRF protection on all state-changing endpoints                          |
| NFR-5 | Rate limiting: 100 req/hr default, 20 req/min for prediction             |
| NFR-6 | CORS restricted to single allowed origin                                 |
| NFR-7 | Uploaded files validated by content type (magic bytes), not extension     |
| NFR-8 | Uploads stored with random filenames outside web-accessible paths        |
| NFR-9 | No secrets in code or git; `.env.example` with placeholders only         |
| NFR-10| Responsive UI, accessible (ARIA labels, keyboard nav)                    |
| NFR-11| All errors return consistent JSON; no stack traces in production         |

---

## 3. Architecture Overview

```
┌─────────────────┐       HTTP (proxy in dev)       ┌──────────────────┐
│                 │  ───────────────────────────────▶│                  │
│  React (Vite)   │        /api/* requests          │  Flask Backend   │
│  Port 5173      │  ◀───────────────────────────── │  Port 5000       │
│                 │        JSON responses           │                  │
└─────────────────┘                                 └──────┬───────────┘
                                                           │
                                                    ┌──────▼───────────┐
                                                    │  SQLite (file)   │
                                                    │  instance/       │
                                                    │  imageguard.db   │
                                                    └──────────────────┘
                                                           │
                                                    ┌──────▼───────────┐
                                                    │  ML Inference    │
                                                    │  TensorFlow      │
                                                    │  MobileNetV2     │
                                                    │  .keras model    │
                                                    └──────────────────┘
```

**Data flow for prediction:**
1. User drags image onto upload area in React
2. React validates file client-side (type, size) and sends `POST /api/analysis/predict` with `multipart/form-data`
3. Flask validates session cookie + CSRF token
4. Flask validates file server-side (magic bytes, size limit)
5. Inference service loads model (once, at startup), preprocesses image (resize 224×224, MobileNetV2 preprocessing), runs prediction
6. If confidence is in the uncertain range → UNCERTAIN; else REAL or FAKE
7. Metadata extracted (Pillow): format, dimensions, file size, mode, EXIF presence
8. Result + metadata saved to `AnalysisHistory` table (tied to user)
9. Upload saved with UUID filename in `backend/uploads/`
10. JSON response returned to React → displayed on result page

---

## 4. Folder Structure

```
Imageguard/
├── backend/
│   ├── app/
│   │   ├── __init__.py          # App factory (create_app)
│   │   ├── config.py            # Config classes (Dev/Prod/Test)
│   │   ├── extensions.py        # db, migrate, login_manager, csrf, limiter
│   │   ├── models/
│   │   │   ├── __init__.py
│   │   │   ├── user.py          # User model
│   │   │   └── analysis.py      # AnalysisHistory model
│   │   ├── routes/
│   │   │   ├── __init__.py
│   │   │   ├── auth.py          # /api/auth/*
│   │   │   ├── analysis.py      # /api/analysis/*
│   │   │   ├── dashboard.py     # /api/dashboard/*
│   │   │   └── profile.py       # /api/profile
│   │   ├── schemas/
│   │   │   ├── __init__.py
│   │   │   ├── auth.py          # Registration/login schemas
│   │   │   └── analysis.py      # Analysis response schemas
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   ├── auth_service.py  # Registration, login logic
│   │   │   ├── ml_service.py    # Model loading, inference
│   │   │   └── image_service.py # Validation, metadata, file storage
│   │   └── utils/
│   │       ├── __init__.py
│   │       └── responses.py     # success_response(), error_response()
│   ├── tests/
│   │   ├── conftest.py          # Fixtures (app, client, auth)
│   │   ├── test_auth.py
│   │   ├── test_analysis.py
│   │   └── test_dashboard.py
│   ├── migrations/              # Flask-Migrate (Alembic)
│   ├── uploads/                 # Uploaded images (gitignored)
│   ├── requirements.txt
│   ├── .env.example
│   └── run.py                   # Entry point
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── api/                 # Axios instance + service modules
│   │   ├── components/          # Reusable UI components
│   │   ├── context/             # AuthContext (Context API)
│   │   ├── pages/               # Route-level page components
│   │   ├── hooks/               # Custom hooks
│   │   ├── utils/               # Helpers, constants
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   └── theme.js             # MUI theme (cybersecurity look)
│   ├── tests/                   # Vitest + RTL
│   ├── index.html
│   ├── vite.config.js
│   └── package.json
│
├── ml/
│   ├── notebooks/               # Colab/Kaggle training notebooks
│   ├── scripts/
│   │   ├── train.py             # Training script (runs anywhere)
│   │   ├── evaluate.py          # Evaluation on test + independent set
│   │   └── inference.py         # Reusable inference module
│   ├── saved_models/            # Final model (.keras) + metadata
│   ├── data/                    # Dataset (gitignored)
│   └── requirements-training.txt
│
├── docs/
│   ├── API.md                   # Full API specification
│   ├── DECISIONS.md             # Architecture decisions with rationale
│   └── KNOWN_ISSUES.md          # Known issues and limitations
│
├── PROGRESS.md                  # Phase-by-phase progress log
├── CHECKLIST.md                 # Phase checklists
├── .gitignore
├── .env.example
└── README.md                    # (Phase 12)
```

---

## 5. Database Schema

### User
| Column         | Type         | Constraints                     |
|----------------|--------------|---------------------------------|
| id             | Integer      | PK, auto-increment              |
| username       | String(50)   | NOT NULL, unique                 |
| email          | String(120)  | NOT NULL, unique, indexed        |
| password_hash  | String(256)  | NOT NULL (Argon2id)              |
| created_at     | DateTime     | NOT NULL, default=utcnow         |
| updated_at     | DateTime     | NOT NULL, default=utcnow, onupdate=utcnow |

### AnalysisHistory
| Column           | Type         | Constraints                     |
|------------------|--------------|---------------------------------|
| id               | Integer      | PK, auto-increment              |
| user_id          | Integer      | FK → User.id, NOT NULL, indexed |
| prediction       | String(20)   | NOT NULL (REAL/FAKE/UNCERTAIN)  |
| confidence       | Float        | NOT NULL (0.0–1.0)              |
| filename_display | String(255)  | NOT NULL (original filename)     |
| filename_stored  | String(255)  | NOT NULL (UUID filename on disk) |
| file_size_bytes  | Integer      | NOT NULL                         |
| image_format     | String(10)   | NOT NULL (JPEG/PNG)              |
| image_width      | Integer      | NOT NULL                         |
| image_height     | Integer      | NOT NULL                         |
| image_mode       | String(10)   | NOT NULL (RGB/RGBA/L)            |
| has_exif         | Boolean      | NOT NULL, default=False          |
| created_at       | DateTime     | NOT NULL, default=utcnow         |

**Relationship:** `User` 1:N `AnalysisHistory` (cascade delete)

```
┌───────────┐       1:N       ┌─────────────────┐
│   User    │────────────────▶│ AnalysisHistory  │
│           │                 │                  │
│ id (PK)   │                 │ id (PK)          │
│ username  │                 │ user_id (FK)     │
│ email     │                 │ prediction       │
│ pass_hash │                 │ confidence       │
│ created_at│                 │ filename_display │
│ updated_at│                 │ filename_stored  │
└───────────┘                 │ file_size_bytes  │
                              │ image_format     │
                              │ image_width      │
                              │ image_height     │
                              │ image_mode       │
                              │ has_exif         │
                              │ created_at       │
                              └─────────────────┘
```

---

## 6. ML Pipeline

```
Training (Colab/Kaggle)                    Inference (Flask backend)
─────────────────────────                  ─────────────────────────
1. Load CIFAKE dataset                     1. Load saved .keras model (once at startup)
2. Carve validation from train (seed=42)   2. Receive uploaded image
3. Resize 32×32 → 224×224                  3. Open with Pillow, fix EXIF orientation
4. MobileNetV2 preprocess_input()          4. Convert to RGB
5. Augment TRAINING only (flip, rotate,    5. Resize to 224×224
   zoom, brightness)                       6. MobileNetV2 preprocess_input()
6. Load MobileNetV2 (ImageNet, no top)     7. Model.predict() → sigmoid output
7. Freeze base layers                      8. Apply threshold → REAL/FAKE/UNCERTAIN
8. Add: GlobalAvgPool → Dropout →          9. Return result + confidence
   Dense(1, sigmoid)
9. Compile: Adam, binary_crossentropy
10. Train with EarlyStopping + 
    ModelCheckpoint
11. (Optional) Unfreeze top layers, 
    fine-tune with lower LR
12. Save .keras + class map + 
    preprocessing config + metrics
```

**Key invariant:** The preprocessing in inference MUST exactly match training preprocessing. This is enforced by saving the preprocessing config alongside the model and loading it in the inference module.

---

## 7. Security Design

| Layer          | Measure                                                    |
|----------------|------------------------------------------------------------|
| Authentication | Argon2id hashing, session cookies (HTTP-only, SameSite)    |
| Authorization  | Per-resource ownership check (user_id == current_user.id)  |
| CSRF           | Flask-WTF token required on POST/PUT/DELETE via header     |
| Input (API)    | Marshmallow schema validation, type/length checks          |
| Input (files)  | Magic-byte validation (not extension), size limit, safe decode |
| Storage        | UUID filenames, uploads outside public paths               |
| Rate limiting  | Flask-Limiter (100/hr default, 20/min predict)             |
| CORS           | Single allowed origin (`CORS_ORIGIN` env var)              |
| Errors         | Consistent JSON, no stack traces in production             |
| Secrets        | python-dotenv, `.env.example` only, no secrets in code     |
| Dependencies   | pip-audit + npm audit in CI / Phase 10                     |
| SQL injection  | SQLAlchemy ORM (parameterized queries)                     |
| XSS            | React auto-escapes, no dangerouslySetInnerHTML             |
| Sessions       | Server-side (Flask default), no JWT in localStorage        |

---

## 8. Risks and Mitigations

| Risk                                        | Likelihood | Impact | Mitigation                                             |
|---------------------------------------------|------------|--------|--------------------------------------------------------|
| Model doesn't generalize beyond CIFAKE      | High       | High   | Test on independent set, document limitations honestly |
| User trusts prediction as proof             | Medium     | High   | Disclaimer on every result, in API response message    |
| File upload exploits (path traversal, RCE)  | Medium     | High   | Validate content type, UUID filenames, no execution    |
| SQLite concurrency issues under load        | Low        | Medium | SQLite WAL mode, acceptable for student project scale  |
| TF model file too large for git             | Low        | Low    | MobileNetV2 is ~14 MB, fine for git; use LFS if needed |
| Session fixation                            | Low        | Medium | Regenerate session on login (Flask-Login default)      |
| Dependency vulnerabilities                  | Medium     | Medium | pip-audit + npm audit in Phase 10                      |

---

## 9. Defaults for Unspecified Items

| Item                       | Default                                           |
|----------------------------|---------------------------------------------------|
| Image input size (model)   | 224 × 224 × 3 (MobileNetV2 standard)              |
| Max upload size            | 10 MB                                              |
| Accepted file types        | JPEG, PNG                                          |
| Pagination default         | 20 items per page, max 100                         |
| Session lifetime           | Browser session (cookie expires on browser close)  |
| Password rules             | Min 8 chars, 1 upper, 1 lower, 1 digit, 1 special |
| UNCERTAIN threshold        | Tuned on validation set (starting guess: 0.3–0.7)  |
| Training validation split  | 20% of training data, seed=42                      |
| Training augmentation      | Horizontal flip, ±15° rotation, ±10% zoom, ±20% brightness |
| Optimizer                  | Adam, initial LR=0.001, reduced on fine-tune       |
| Early stopping patience    | 5 epochs, monitoring val_loss                      |
| Dropout rate               | 0.5 (in custom head)                               |
