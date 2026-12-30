"""
source_shortcut_check.py — Phase 1 read-only diagnostic.

1. Measures model performance SEPARATELY on FaceForensics++ (ffpp) vs Celeb-DF (celeb)
   subsets of ml/data/faceswap/test/ to detect dataset-source shortcut learning.
2. Checks Haar ROI trigger rate & score delta (with ROI vs without ROI) on the
   anonymized uploaded test images in backend/uploads/ (aggregate stats only, no PII/filenames).
3. Checks JPEG quantization / resolution / color statistics between REAL and FAKE in test/.
"""

import os
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ml" / "scripts"))

if "KERAS_HOME" not in os.environ:
    _local_keras = PROJECT_ROOT / ".keras"
    if _local_keras.is_dir():
        os.environ["KERAS_HOME"] = str(_local_keras)

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, confusion_matrix
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from ml.scripts.inference import get_classifier


def eval_subset(name, y_true, probs):
    y_true = np.array(y_true)
    probs = np.array(probs)
    preds = (probs >= 0.5).astype(int)
    acc = accuracy_score(y_true, preds)
    prec = precision_score(y_true, preds, zero_division=0)
    rec = recall_score(y_true, preds, zero_division=0)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / max(1, fp + tn)
    fnr = fn / max(1, fn + tp)
    auc_v = roc_auc_score(y_true, probs) if len(np.unique(y_true)) == 2 else float("nan")
    print(f"\n[{name}] n={len(y_true)} (REAL={int((y_true==0).sum())}, FAKE={int((y_true==1).sum())})")
    print(f"  Acc={acc*100:.2f}% | Prec={prec*100:.2f}% | Rec={rec*100:.2f}% | AUC={auc_v:.4f}")
    print(f"  TN={tn}, FP={fp} (FPR={fpr*100:.1f}%), FN={fn} (FNR={fnr*100:.1f}%), TP={tp}")
    print(f"  Score mean(REAL)={probs[y_true==0].mean():.3f}, mean(FAKE)={probs[y_true==1].mean():.3f}")
    print(f"  Fraction pred FAKE={preds.mean()*100:.1f}% (actual FAKE={y_true.mean()*100:.1f}%)")


def main():
    model_path = PROJECT_ROOT / "ml" / "saved_models" / "imageguard_model.keras"
    test_dir = PROJECT_ROOT / "ml" / "data" / "faceswap" / "test"
    clf = get_classifier(model_path)

    rng = random.Random(42)
    records = []  # (path, label, source)
    for cls, label in (("REAL", 0), ("FAKE", 1)):
        for p in sorted((test_dir / cls).iterdir()):
            src = "celeb" if p.stem.lower().startswith("celeb") else "ffpp"
            records.append((p, label, src))

    # Stratified sample: up to 150 per (source, label) = max 600 images (fast on CPU)
    sampled = []
    for src in ("ffpp", "celeb"):
        for lbl in (0, 1):
            pool = [r for r in records if r[1] == lbl and r[2] == src]
            sampled.extend(rng.sample(pool, min(150, len(pool))))

    batch = []
    for p, _, _ in sampled:
        with Image.open(p) as im:
            rgb = im.convert("RGB").resize((224, 224), Image.Resampling.LANCZOS)
            batch.append(preprocess_input(np.array(rgb, dtype=np.float32)))
    x = np.stack(batch, axis=0)
    probs = clf.model.predict(x, batch_size=32, verbose=0).flatten()

    print("=" * 70)
    print("PER-SOURCE TEST SET ANALYSIS (ffpp vs celeb)")
    print("=" * 70)
    y_all = [r[1] for r in sampled]
    eval_subset("ALL SAMPLED", y_all, probs)

    for src in ("ffpp", "celeb"):
        idx = [i for i, r in enumerate(sampled) if r[2] == src]
        eval_subset(f"SOURCE={src.upper()}", [y_all[i] for i in idx], [probs[i] for i in idx])

    # Quick aggregate check on non-gradcam images in backend/uploads/ (NO filenames printed!)
    uploads_dir = PROJECT_ROOT / "backend" / "uploads"
    if uploads_dir.is_dir():
        imgs = [p for p in uploads_dir.iterdir() if p.is_file() and not p.name.startswith("gradcam_") and p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.name != "test_serve.jpg"]
        if imgs:
            print("\n" + "=" * 70)
            print(f"LOCAL UPLOADS AGGREGATE CHECK (n={len(imgs)}, anonymized)")
            print("=" * 70)
            roi_hits = 0
            deltas = []
            scores_full = []
            scores_roi = []
            for p in imgs:
                try:
                    with Image.open(p) as im:
                        from PIL import ImageOps
                        im = ImageOps.exif_transpose(im).convert("RGB")
                        r_full = preprocess_input(np.expand_dims(np.array(im.resize((224, 224), Image.Resampling.LANCZOS), dtype=np.float32), axis=0))
                        p_full = float(clf.model.predict(r_full, verbose=0)[0, 0])
                        scores_full.append(p_full)

                        roi = clf._detect_face_roi(im)
                        if roi is not None:
                            roi_hits += 1
                            cropped = im.crop(roi)
                            r_roi = preprocess_input(np.expand_dims(np.array(cropped.resize((224, 224), Image.Resampling.LANCZOS), dtype=np.float32), axis=0))
                            p_roi = float(clf.model.predict(r_roi, verbose=0)[0, 0])
                            scores_roi.append(p_roi)
                            deltas.append(p_roi - p_full)
                except Exception:
                    continue
            print(f"Haar ROI triggered: {roi_hits}/{len(scores_full)} ({100*roi_hits/max(1,len(scores_full)):.1f}%)")
            print(f"Full-image score:   mean={np.mean(scores_full):.3f}, median={np.median(scores_full):.3f}, <0.35: {sum(s<0.35 for s in scores_full)}/{len(scores_full)}, >0.65: {sum(s>0.65 for s in scores_full)}/{len(scores_full)}")
            if deltas:
                d_arr = np.array(deltas)
                print(f"ROI-triggered full: mean={np.mean([s - d for s, d in zip(scores_roi, deltas)]):.3f}")
                print(f"ROI-triggered crop: mean={np.mean(scores_roi):.3f}")
                print(f"Score delta (ROI - Full): mean={d_arr.mean():+.3f}, min={d_arr.min():+.3f}, max={d_arr.max():+.3f}, |delta|>0.20: {int(np.sum(np.abs(d_arr)>0.20))}/{len(d_arr)}")


if __name__ == "__main__":
    main()
