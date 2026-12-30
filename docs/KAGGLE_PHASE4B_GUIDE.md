# IMAGEGUARD — Kaggle GPU Training Guide (Phase 4B, Beginner-Friendly)

This guide explains **exactly what to do manually on Kaggle** to run Experiments **A–D** safely and reproducibly using [ImageGuard_Phase4B_Kaggle_v2.ipynb](file:///c:/Users/user/OneDrive/Desktop/Imageguard/ml/notebooks/ImageGuard_Phase4B_Kaggle_v2.ipynb).

---

## 1. Licensing, Provenance & Privacy Check (Read First)

- **Dataset used:** `ff-andcelebdf-frame-dataset-by-wish` (already hosted on Kaggle).
  - It bundles frames from **FaceForensics++** (plus Google **DFD**) and **Celeb-DF v2**, which are **non-commercial academic research benchmarks**. Verify the dataset's current license notice on its Kaggle page before clicking Run.
- **What you upload:** **ONLY** `ml/data/manifests/v2/manifest_v2_all.csv` (`8.34 MB` text CSV containing filenames, SHA256 hashes, split tags, and provenance metadata).
- **What you must NEVER upload:**
  - ❌ Personal photographs or external benchmark images
  - ❌ `backend/uploads/` or `*.db` SQLite databases
  - ❌ `.env`, passwords, API keys, or secrets
  - ❌ Existing `imageguard_model.keras`
- **Automatic verification:** Cell 2 of the notebook checks **every single mounted Kaggle image filename AND SHA256 hash** against `manifest_v2_all.csv` before training starts, and immediately stops if anything doesn't match.

---

## 2. Step-by-Step Kaggle Setup

### Step 1: Verify Your Kaggle Account for GPU
1. Sign in at `https://www.kaggle.com`.
2. Go to **Settings → Account → Phone Verification** (required once to unlock free weekly GPU quota).

### Step 2: Upload ONLY `manifest_v2_all.csv` as a Private Dataset
1. Click **+ Create → New Dataset**.
2. Drag and drop **only** this file from your PC:
   `c:\Users\user\OneDrive\Desktop\Imageguard\ml\data\manifests\v2\manifest_v2_all.csv`
3. Set visibility to **Private**.
4. Name it `imageguard-v2-manifest` and click **Create**.

### Step 3: Import the Notebook
1. Click **+ Create → New Notebook**.
2. Menu: **File → Import Notebook**.
3. Upload:
   `c:\Users\user\OneDrive\Desktop\Imageguard\ml\notebooks\ImageGuard_Phase4B_Kaggle_v2.ipynb`

### Step 4: Attach Both Inputs
In the right sidebar under **Input → + Add Input**:
1. Search **`ff-andcelebdf-frame-dataset-by-wish`** → click **+**.
2. Search **`imageguard-v2-manifest`** (your private dataset from Step 2) → click **+**.

### Step 5: Enable GPU & Internet
In the right sidebar under **Notebook options**:
- **Accelerator:** Select **`GPU T4 x2`** or **`GPU P100`**.
- **Internet:** Toggle **On** *(needed to download ImageNet MobileNetV2 starting weights)*.

### Step 6: Run the Notebook
1. Click **Run All** (or run Cells 1 → 6 one by one so you can watch each check pass):
   - **Cell 1:** Verifies GPU is active (`GPU Devices: [...]`).
   - **Cell 2:** Checks manifest SHA256 + **all 32,475 image filenames and SHA256 hashes** (takes ~2–4 min).
   - **Cell 3:** Loads canonical preprocessing, augmentation, and model helpers.
   - **Cell 4:** Runs a tiny **2-batch GPU smoke test** before committing to full training.
   - **Cell 5:** Defines evaluation metrics (ROC AUC, PR AUC, per-source, compression `q=75/50/30/15`, coverage, high-confidence errors).
   - **Cell 6:** Trains **Experiments A, B, C, and D** sequentially (~15–25 min each, **~60–100 min total**) and zips all results into `/kaggle/working/phase4b_outputs.zip`.

*(Tip: Use **Save Version → Save & Run All (Commit)** so Kaggle keeps running even if you close your browser tab!)*

---

## 3. Resuming If the Kaggle Session Disconnects
Each experiment writes `exp_<x>_last.keras` after **every epoch** in `/kaggle/working/phase4b/exp_<id>/`.
1. Download whichever experiment folder finished (or the latest `exp_<x>_last.keras`).
2. Upload that `.keras` file as a private Kaggle input.
3. In **Cell 1**, change:
   ```python
   RUN_EXPERIMENTS = ["C", "D"]  # Only remaining experiments
   RESUME_FROM = {"C": "/kaggle/input/<your-upload>/exp_c_last.keras"}
   ```
4. Re-run Cells 1–6.

---

## 4. Downloading & Handing Off Results Locally
1. In Kaggle, open the **Output** tab → download **`phase4b_outputs.zip`**.
2. Extract it into:
   `c:\Users\user\OneDrive\Desktop\Imageguard\ml\saved_models\candidates\`
3. **Do NOT overwrite** `ml/saved_models/imageguard_model.keras`!
4. Come back here and tell me the download is extracted — I will verify all checksums, write `docs/TRAINING_RESULTS.md` and `docs/MODEL_COMPARISON.md`, compare Exp A–D against the original model, and stop for your approval before any deployment or Phase 5 work.