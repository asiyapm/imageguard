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
## Phase 3: Dataset — PENDING
## Phase 4: Model — PENDING
## Phase 5: Evaluation — PENDING
## Phase 6: Flask Foundation — PENDING
## Phase 7: Database & Auth — PENDING
## Phase 8: Prediction API — PENDING
## Phase 9: React Frontend — PENDING
## Phase 10: Security Pass — PENDING
## Phase 11: Full Testing — PENDING
## Phase 12: Deployment Prep — PENDING
## Phase 13: MCA Documentation — PENDING
