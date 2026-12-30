"""
phase1_audit.py — Read-only diagnostic audit script for IMAGEGUARD Phase 1.

Does NOT modify any existing code, models, or data.
Checks:
1. Environment & hardware (Python, TF, Keras, OpenCV, Pillow, NumPy, CPU/GPU, disk)
2. Saved model artifact inspection (path, size, SHA256, layers, activations, params, trainable state, internal rescaling)
3. Preprocessing parity: evaluation tf.data pipeline vs ImageGuardClassifier.preprocess_image
4. ROI crop impact & TTA impact on a stratified sample of held-out test images (REAL vs FAKE)
5. Dataset filename/source breakdown, image dimensions, formats, and modes
6. Grad-CAM sanity check (target layer, finite gradients, non-zero map, no weight mutation)
"""

import hashlib
import json
import os
import platform
import random
import shutil
import sys
import time
from collections import Counter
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
import tensorflow as tf
import keras
import cv2
import sklearn

from ml.scripts.data_pipeline import preprocess_image as eval_preprocess_image, IMG_SIZE, CLASS_NAMES
from ml.scripts.inference import ImageGuardClassifier, get_classifier


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def inspect_environment():
    print("=" * 70)
    print("1. ENVIRONMENT & HARDWARE")
    print("=" * 70)
    print(f"OS:           {platform.platform()}")
    print(f"Python:       {sys.version.split()[0]} ({sys.executable})")
    print(f"TensorFlow:   {tf.__version__}")
    print(f"Keras:        {keras.__version__}")
    print(f"NumPy:        {np.__version__}")
    print(f"OpenCV:       {cv2.__version__}")
    print(f"Pillow:       {Image.__version__}")
    print(f"scikit-learn: {sklearn.__version__}")
    print(f"CPU logical:  {os.cpu_count()}")
    print(f"GPUs (TF):    {tf.config.list_physical_devices('GPU')}")
    total, used, free = shutil.disk_usage(PROJECT_ROOT)
    print(f"Disk (C:):    total={total/1e9:.1f} GB, used={used/1e9:.1f} GB, free={free/1e9:.1f} GB")


def inspect_model(model_path: Path):
    print("\n" + "=" * 70)
    print("2. MODEL ARTIFACT INSPECTION")
    print("=" * 70)
    print(f"Path:         {model_path.resolve()}")
    print(f"Exists:       {model_path.is_file()}")
    if not model_path.is_file():
        return None
    print(f"Size:         {model_path.stat().st_size:,} bytes ({model_path.stat().st_size / 1e6:.2f} MB)")
    print(f"SHA256:       {sha256_file(model_path)}")

    model = tf.keras.models.load_model(str(model_path))
    print(f"Model name:   {model.name}")
    print(f"Input shape:  {model.input_shape}, dtype={model.inputs[0].dtype}")
    print(f"Output shape: {model.output_shape}, dtype={model.outputs[0].dtype}")

    print("\nTop-level layers:")
    for i, layer in enumerate(model.layers):
        cfg = {}
        if hasattr(layer, "activation"):
            cfg["activation"] = getattr(layer.activation, "__name__", str(layer.activation))
        if hasattr(layer, "rate"):
            cfg["rate"] = layer.rate
        print(f"  [{i}] {layer.name:25s} {layer.__class__.__name__:25s} trainable={str(layer.trainable):5s} out={layer.output.shape} {cfg}")

    # Inspect nested base model
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) or "mobilenet" in layer.name.lower():
            base_model = layer
            break

    if base_model is not None:
        total_base_layers = len(base_model.layers)
        trainable_base = [l for l in base_model.layers if l.trainable]
        bn_layers = [l for l in base_model.layers if isinstance(l, tf.keras.layers.BatchNormalization)]
        trainable_bn = [l for l in bn_layers if l.trainable]
        print(f"\nBase model:   {base_model.name} ({total_base_layers} layers)")
        print(f"  Trainable base layers: {len(trainable_base)}")
        print(f"  BatchNorm layers:      {len(bn_layers)} (trainable BN: {len(trainable_bn)})")
        if trainable_base:
            print(f"  First trainable layer: {trainable_base[0].name} ({trainable_base[0].__class__.__name__})")
            print(f"  Last trainable layer:  {trainable_base[-1].name} ({trainable_base[-1].__class__.__name__})")
        rescaling = [l.name for l in base_model.layers if "rescal" in l.__class__.__name__.lower() or "norm" in l.__class__.__name__.lower()]
        print(f"  Rescaling/Norm layers: {len(rescaling)} (first 5: {rescaling[:5]})")

    total_params = model.count_params()
    trainable_params = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    non_trainable_params = sum(int(np.prod(w.shape)) for w in model.non_trainable_weights)
    print(f"\nParameters:   total={total_params:,}, trainable={trainable_params:,}, non_trainable={non_trainable_params:,}")

    # Check output activation sanity on dummy zeros/random
    dummy = np.zeros((1, 224, 224, 3), dtype=np.float32)
    out = model.predict(dummy, verbose=0)
    print(f"Dummy zero tensor output: {out} (expected in [0, 1] for sigmoid)")
    return model


def inspect_dataset_samples(data_dir: Path):
    print("\n" + "=" * 70)
    print("3. DATASET SOURCE & IMAGE PROPERTY AUDIT")
    print("=" * 70)
    for split in ("train", "val", "test"):
        print(f"\nSplit: {split}")
        for cls in ("REAL", "FAKE"):
            folder = data_dir / split / cls
            if not folder.is_dir():
                print(f"  {cls}: MISSING")
                continue
            files = sorted(folder.iterdir())
            prefixes = Counter()
            exts = Counter()
            for f in files:
                exts[f.suffix.lower()] += 1
                name = f.stem.lower()
                if name.startswith("celeb"):
                    prefixes["celeb"] += 1
                elif name.startswith("ffpp") or "ff" in name.split("_")[0]:
                    prefixes[name.split("_")[0]] += 1
                else:
                    prefixes[name.split("_")[0][:12]] += 1
            print(f"  {cls}: {len(files):,} files | exts={dict(exts)} | top prefixes={prefixes.most_common(6)}")

    # Check dimensions/modes on 100 random images from test/REAL and test/FAKE
    rng = random.Random(42)
    for cls in ("REAL", "FAKE"):
        folder = data_dir / "test" / cls
        files = sorted(folder.iterdir())
        sample = rng.sample(files, min(100, len(files)))
        sizes = Counter()
        modes = Counter()
        formats = Counter()
        for f in sample:
            with Image.open(f) as im:
                sizes[im.size] += 1
                modes[im.mode] += 1
                formats[im.format] += 1
        print(f"\nSampled 100 test/{cls}:")
        print(f"  formats={dict(formats)}, modes={dict(modes)}")
        print(f"  top sizes={sizes.most_common(5)}")


def check_preprocessing_parity(model: tf.keras.Model, classifier: ImageGuardClassifier, data_dir: Path):
    print("\n" + "=" * 70)
    print("4. PREPROCESSING PARITY: EVAL (tf.data) vs PRODUCTION (ImageGuardClassifier)")
    print("=" * 70)
    rng = random.Random(42)
    sample_paths = []
    for cls, label in (("REAL", 0), ("FAKE", 1)):
        files = sorted((data_dir / "test" / cls).iterdir())
        for f in rng.sample(files, 10):
            sample_paths.append((f, label))

    max_diffs_no_roi = []
    score_diffs_no_roi = []
    score_diffs_full_prod = []
    roi_triggered = 0

    for path, label in sample_paths:
        # 1) Eval pipeline (tf.io + tf.image.resize bilinear + mobilenet_v2.preprocess_input)
        raw_bytes = tf.io.read_file(str(path))
        img_tf = tf.io.decode_image(raw_bytes, channels=3, expand_animations=False)
        img_tf = tf.image.resize(img_tf, IMG_SIZE, method="bilinear")
        eval_tensor = eval_preprocess_image(img_tf).numpy()[np.newaxis, ...]

        # 2) Prod pipeline (Pillow LANCZOS + optional Haar ROI + mobilenet_v2.preprocess_input)
        with Image.open(path) as pil_img:
            prod_tensor, meta = classifier.preprocess_image(pil_img)
            # Also compute prod WITHOUT ROI crop (just resize LANCZOS + preprocess_input)
            rgb = pil_img.convert("RGB")
            resized = rgb.resize(IMG_SIZE, Image.Resampling.LANCZOS)
            arr = np.expand_dims(np.array(resized, dtype=np.float32), axis=0)
            from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
            prod_no_roi_tensor = preprocess_input(arr)

        if meta["face_roi"] is not None:
            roi_triggered += 1

        max_diffs_no_roi.append(float(np.max(np.abs(eval_tensor - prod_no_roi_tensor))))

        p_eval = float(model.predict(eval_tensor, verbose=0)[0, 0])
        p_prod_no_roi = float(model.predict(prod_no_roi_tensor, verbose=0)[0, 0])
        p_prod_roi = float(model.predict(prod_tensor, verbose=0)[0, 0])
        score_diffs_no_roi.append(abs(p_eval - p_prod_no_roi))
        score_diffs_full_prod.append(abs(p_eval - p_prod_roi))

    print(f"Tested {len(sample_paths)} held-out test images (10 REAL, 10 FAKE):")
    print(f"  Tensor dtype (eval vs prod): {eval_tensor.dtype} vs {prod_tensor.dtype}")
    print(f"  Tensor range (eval):         [{eval_tensor.min():.3f}, {eval_tensor.max():.3f}]")
    print(f"  Tensor range (prod):         [{prod_tensor.min():.3f}, {prod_tensor.max():.3f}]")
    print(f"  Max pixel diff (bilinear vs Lanczos, no ROI): mean={np.mean(max_diffs_no_roi):.4f}, max={np.max(max_diffs_no_roi):.4f}")
    print(f"  Score diff (eval vs prod no ROI):             mean={np.mean(score_diffs_no_roi):.4f}, max={np.max(score_diffs_no_roi):.4f}")
    print(f"  Score diff (eval vs prod with Haar ROI):      mean={np.mean(score_diffs_full_prod):.4f}, max={np.max(score_diffs_full_prod):.4f}")
    print(f"  Haar ROI triggered on test crops:             {roi_triggered}/{len(sample_paths)}")


def run_ablation_on_test_sample(model: tf.keras.Model, classifier: ImageGuardClassifier, data_dir: Path, n_per_class: int = 100):
    print("\n" + "=" * 70)
    print(f"5. TEST SAMPLE ABLATION (n={n_per_class}/class = {2*n_per_class} images): ROI & TTA")
    print("=" * 70)
    rng = random.Random(123)
    items = []
    for cls, label in (("REAL", 0), ("FAKE", 1)):
        files = sorted((data_dir / "test" / cls).iterdir())
        for f in rng.sample(files, min(n_per_class, len(files))):
            items.append((f, label))

    y_true = np.array([lbl for _, lbl in items])
    probs_no_roi_no_tta = []
    probs_no_roi_tta = []
    probs_roi_no_tta = []
    probs_roi_tta = []
    roi_count = 0

    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    batch_no_roi = []
    batch_no_roi_flip = []
    batch_roi = []
    batch_roi_flip = []

    for f, _ in items:
        with Image.open(f) as im:
            rgb = im.convert("RGB")
            r_no = np.array(rgb.resize(IMG_SIZE, Image.Resampling.LANCZOS), dtype=np.float32)
            t_no = preprocess_input(r_no.copy())
            batch_no_roi.append(t_no)
            batch_no_roi_flip.append(t_no[:, ::-1, :])

            roi = classifier._detect_face_roi(rgb)
            if roi is not None:
                roi_count += 1
                cropped = rgb.crop(roi)
            else:
                cropped = rgb
            r_roi = np.array(cropped.resize(IMG_SIZE, Image.Resampling.LANCZOS), dtype=np.float32)
            t_roi = preprocess_input(r_roi.copy())
            batch_roi.append(t_roi)
            batch_roi_flip.append(t_roi[:, ::-1, :])

    x_no = np.stack(batch_no_roi, axis=0)
    x_no_f = np.stack(batch_no_roi_flip, axis=0)
    x_roi = np.stack(batch_roi, axis=0)
    x_roi_f = np.stack(batch_roi_flip, axis=0)

    p_no = model.predict(x_no, batch_size=32, verbose=0).flatten()
    p_no_f = model.predict(x_no_f, batch_size=32, verbose=0).flatten()
    p_roi = model.predict(x_roi, batch_size=32, verbose=0).flatten()
    p_roi_f = model.predict(x_roi_f, batch_size=32, verbose=0).flatten()

    configs = [
        ("No ROI, No TTA", p_no),
        ("No ROI, Flip TTA", 0.5 * (p_no + p_no_f)),
        ("Haar ROI, No TTA", p_roi),
        ("Haar ROI, Flip TTA (PROD)", 0.5 * (p_roi + p_roi_f)),
    ]

    print(f"Haar ROI triggered on {roi_count}/{len(items)} ({100*roi_count/len(items):.1f}%) test images")
    for name, probs in configs:
        pred = (probs >= 0.5).astype(int)
        acc = sklearn.metrics.accuracy_score(y_true, pred)
        prec = sklearn.metrics.precision_score(y_true, pred, zero_division=0)
        rec = sklearn.metrics.recall_score(y_true, pred, zero_division=0)
        auc_v = sklearn.metrics.roc_auc_score(y_true, probs)
        real_mean = float(np.mean(probs[y_true == 0]))
        fake_mean = float(np.mean(probs[y_true == 1]))
        print(f"  {name:26s} | Acc={acc*100:5.2f}% Prec={prec*100:5.2f}% Rec={rec*100:5.2f}% AUC={auc_v:.4f} | mean(REAL)={real_mean:.3f} mean(FAKE)={fake_mean:.3f}")


def check_gradcam(classifier: ImageGuardClassifier, data_dir: Path):
    print("\n" + "=" * 70)
    print("6. GRAD-CAM SANITY CHECK")
    print("=" * 70)
    sample_file = sorted((data_dir / "test" / "FAKE").iterdir())[0]
    w_before = [w.copy() for w in classifier.model.get_layer("prediction_sigmoid").get_weights()]
    t0 = time.perf_counter()
    with Image.open(sample_file) as im:
        heatmap = classifier.generate_gradcam(im)
    dt_ms = (time.perf_counter() - t0) * 1000
    w_after = classifier.model.get_layer("prediction_sigmoid").get_weights()
    weights_unchanged = all(np.array_equal(a, b) for a, b in zip(w_before, w_after))
    print(f"Sample image:      {sample_file.name}")
    print(f"Heatmap shape:     {None if heatmap is None else heatmap.shape}, dtype={None if heatmap is None else heatmap.dtype}")
    if heatmap is not None:
        print(f"Heatmap min/max:   {heatmap.min()} / {heatmap.max()}, mean={heatmap.mean():.2f}, non-zero={np.count_nonzero(heatmap)}/{heatmap.size}")
    print(f"Weights unchanged: {weights_unchanged}")
    print(f"Latency:           {dt_ms:.1f} ms")


def check_existing_db_stats():
    print("\n" + "=" * 70)
    print("7. LOCAL SQLITE ANALYSIS HISTORY (AGGREGATE STATS ONLY)")
    print("=" * 70)
    import sqlite3
    db_candidates = [
        PROJECT_ROOT / "backend" / "instance" / "imageguard_dev.db",
        PROJECT_ROOT / "instance" / "imageguard_dev.db",
        PROJECT_ROOT / "backend" / "instance" / "imageguard_prod.db",
    ]
    found = False
    for dbp in db_candidates:
        if not dbp.is_file():
            continue
        found = True
        print(f"DB: {dbp}")
        conn = sqlite3.connect(str(dbp))
        cur = conn.cursor()
        try:
            cur.execute("SELECT prediction, COUNT(*), AVG(raw_score), MIN(raw_score), MAX(raw_score), AVG(confidence) FROM analysis_history GROUP BY prediction")
            rows = cur.fetchall()
            if not rows:
                print("  (no records)")
            for pred, cnt, avg_r, min_r, max_r, avg_c in rows:
                print(f"  {pred:10s}: count={cnt:3d} | raw_score avg={avg_r:.4f} [{min_r:.4f}, {max_r:.4f}] | conf avg={avg_c:.4f}")
            cur.execute("SELECT prediction, raw_score, confidence, image_width, image_height, image_format, image_mode FROM analysis_history ORDER BY id DESC LIMIT 15")
            print("  Latest 15 scans (anonymized):")
            for r in cur.fetchall():
                print(f"    pred={r[0]:9s} raw={r[1]:.4f} conf={r[2]:.4f} size={r[3]}x{r[4]} fmt={r[5]} mode={r[6]}")
        except Exception as e:
            print(f"  Query error: {e}")
        finally:
            conn.close()
    if not found:
        print("No local SQLite DB found.")


def main():
    inspect_environment()
    model_path = PROJECT_ROOT / "ml" / "saved_models" / "imageguard_model.keras"
    data_dir = PROJECT_ROOT / "ml" / "data" / "faceswap"
    model = inspect_model(model_path)
    inspect_dataset_samples(data_dir)
    if model is not None:
        classifier = get_classifier(model_path)
        check_preprocessing_parity(model, classifier, data_dir)
        run_ablation_on_test_sample(model, classifier, data_dir, n_per_class=100)
        check_gradcam(classifier, data_dir)
    check_existing_db_stats()


if __name__ == "__main__":
    main()
