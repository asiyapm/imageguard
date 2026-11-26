# ImageGuard — Architecture Decisions

Each entry records WHY a decision was made, so you can explain it in your viva.

---

## D-001: Python 3.13 over 3.14
**Context:** System default is Python 3.14.5, but TensorFlow 2.21 only ships wheels for Python ≤3.13.  
**Decision:** Use Python 3.13.4 (`py -3.13`) for the project virtual environment.  
**Consequence:** Must always activate the venv or use `py -3.13` to avoid accidentally using 3.14.

## D-002: TensorFlow 2.21 (CPU) for Inference, Colab/Kaggle for Training
**Context:** No NVIDIA GPU on dev machine. TensorFlow GPU needs CUDA-capable hardware.  
**Decision:** Train on Google Colab or Kaggle (free GPU). Run inference locally on CPU (acceptable for single-image prediction, ~1-3 seconds).  
**Consequence:** Training script must be a portable `.py` / notebook that works in both environments. Model file (`.keras`) is committed to git for reproducibility.

## D-003: MobileNetV2 with Transfer Learning
**Context:** We need a lightweight, proven architecture. Training from scratch requires massive data and compute we don't have.  
**Decision:** MobileNetV2 pre-trained on ImageNet. Freeze base layers, add a custom classification head.  
**Why MobileNetV2:** Small model size (~14 MB), fast inference, well-documented, designed for mobile/edge — perfect for a student project running on CPU.  
**Consequence:** Input images must be resized to 224×224 and preprocessed with MobileNetV2's specific preprocessing function.

## D-004: Single Sigmoid + Binary Cross-Entropy
**Context:** We have two classes: REAL (0) and FAKE (1).  
**Decision:** Single output neuron with sigmoid activation, trained with binary cross-entropy loss.  
**Why not softmax with 2 neurons:** Sigmoid for binary is simpler, standard, and mathematically equivalent. One fewer parameter, clearer confidence interpretation ("probability of being FAKE").  
**Consequence:** Output is a float 0.0–1.0. High = likely FAKE, Low = likely REAL.

## D-005: Three-Class Output (REAL / FAKE / UNCERTAIN) via Thresholding
**Context:** A model is never 100% sure. We should not mislead users.  
**Decision:** Apply two thresholds on the sigmoid output:
- confidence < lower_threshold → REAL
- confidence > upper_threshold → FAKE
- in between → UNCERTAIN

Thresholds are tuned on validation data (not test data) to balance precision vs. recall.  
**Consequence:** UNCERTAIN is not a third class the model learns — it's our safety net for low-confidence predictions.

## D-006: SQLite (not PostgreSQL)
**Context:** Student project, single-server deployment, no concurrent write-heavy workload.  
**Decision:** SQLite via Flask-SQLAlchemy. Database file stored in `instance/` folder.  
**Consequence:** Not suitable for high-traffic production. Migration to PostgreSQL is straightforward (change `DATABASE_URL`).

## D-007: Session Cookies (not JWT in localStorage)
**Context:** Need to authenticate API calls from the React frontend.  
**Decision:** HTTP-only, SameSite=Lax, Secure (in prod) session cookies managed by Flask-Login.  
**Why not JWT in localStorage:** localStorage is accessible to any JavaScript on the page (XSS vulnerability). HTTP-only cookies cannot be read by JS, making them inherently safer.  
**Consequence:** Must handle CSRF (since cookies are sent automatically). Use Flask-WTF's CSRF protection with a token in the `X-CSRFToken` header.

## D-008: Argon2 Password Hashing
**Context:** Need robust cryptographic password protection.  
**Decision:** Argon2id via `argon2-cffi`. Winner of the Password Hashing Competition; resistant to GPU-based cracking.  
**Consequence:** Passwords hashed with high memory/time hardness.

## D-009: Defense-in-Depth HTTP Security Headers
**Context:** Need protection against clickjacking, MIME sniffing, and cross-site data leakage.  
**Decision:** Inject `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and `Content-Security-Policy` via `@app.after_request` in Flask app factory.  
**Consequence:** Every response (successful or error) consistently carries standard browser security protections.

## D-010: Multi-Tiered CSRF and CORS Controls
**Context:** Frontend runs on `http://localhost:5173` and backend on `http://localhost:5000` with session cookies.  
**Decision:** Strict CORS origin lockdown to single frontend URL (`CORS_ORIGIN`), with Flask-WTF token protection enforced on all mutating HTTP methods (POST, PUT, DELETE).  
**Consequence:** Prevents unauthorized cross-origin requests from executing state-changing operations even if cookies are present.
**Context:** Need to store passwords securely.  
**Decision:** Argon2id via `argon2-cffi`. Argon2 won the Password Hashing Competition (2015) and is the current best practice.  
**Why not bcrypt:** Argon2 is newer and resistant to GPU-based attacks because it's memory-hard (requires lots of RAM to crack, not just CPU/GPU speed).  
**Consequence:** Slightly more memory usage during hashing — negligible for our scale.

## D-009: Vite Dev Proxy (not direct CORS in dev)
**Context:** React (port 5173) needs to call Flask (port 5000). Cross-origin requests cause cookie problems.  
**Decision:** Configure Vite's `server.proxy` to forward `/api/*` to Flask. In dev, the browser sees only one origin.  
**Why:** Cookies with `SameSite=Lax` require same-origin. A proxy avoids the whole problem. CORS is still configured as a defense-in-depth layer with a single allowed origin.  
**Consequence:** In production, a reverse proxy (Nginx, Caddy) or serving React's built files from Flask handles this.

## D-010: Uploads Stored Outside Public Paths
**Context:** User-uploaded images must not be directly accessible via URL (prevents directory traversal, hotlinking, serving malicious files).  
**Decision:** Store uploads in `backend/uploads/` (outside `static/`), with randomized filenames (UUID). Serve only through authenticated Flask routes if needed.  
**Consequence:** A `GET /api/analysis/image/<id>` endpoint would be needed if we ever want to show stored images (not in v1 scope).

## D-011: Scope Statement
**Decision:** The following scope statement is used in the UI and documentation:  
> "The model detects patterns learned from its training data. It is an estimate, not proof of authenticity. It targets AI-generated images, not face-swap video deepfakes."  
**Consequence:** UI must display this disclaimer on the result page.

## D-012: CIFAKE Dataset with Known Limitations
**Context:** Need a labeled real/fake image dataset.  
**Decision:** Use CIFAKE (based on CIFAR-10 real images + AI-generated fakes).  
**Known Limitations:**
- Images are 32×32 pixels (very low resolution — real-world images are much larger).
- Fakes are from a single generator (not representative of all AI tools).
- Model may not generalize well to high-res images or other generators.  
**Mitigation:** Test on an independent dataset. Document limitations honestly.

## D-013: npm (not pnpm/yarn)
**Context:** pnpm is not installed on the dev machine.  
**Decision:** Use npm 11.13.0 (bundled with Node.js 24.16.0).  
**Consequence:** `package-lock.json` used for deterministic installs.
