"""
benchmark.py — Reproducible Evaluation & Pipeline Comparison Harness for IMAGEGUARD.

Modes:
  1. external:
     Evaluates manifest entries in ml/data/external_benchmark/manifest.json.
     - Defaults to --split dev.
     - --split holdout is LOCKED and refuses to run unless --allow-holdout is explicitly passed.
  2. diagnostic_baseline:
     Runs controlled, reproducible measurements on a deterministic stratified sample of
     known-provenance ml/data/faceswap/test/ images (WITHOUT modifying any dataset files).
     Creates in-memory variants to scientifically test:
       - Original 299x299 tight face crops (ffpp vs celeb)
       - Padded 640x640 portrait-canvas variants (forces Haar ROI to trigger on labeled faces)
       - Recompressed JPEG q=50 and q=30 variants (compression sensitivity)
     Compares:
       - Direct model inference (tf.io + bilinear resize + preprocess_input)
       - Standalone inference (ImageGuardClassifier.predict)
       - Flask API inference (isolated in-memory SQLite + temp upload dir via POST /api/analysis/predict)
       - Frontend display mapping (exact equivalent of ConfidenceBadge.jsx)
       - Inference configs: No-ROI/No-TTA, No-ROI/TTA, Haar-ROI/No-TTA, Haar-ROI/TTA (PROD)

Does NOT modify production code, thresholds, datasets, dev/prod DB, or model weights.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import random
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ml" / "scripts"))

if "KERAS_HOME" not in os.environ:
    _local_keras = PROJECT_ROOT / ".keras"
    if _local_keras.is_dir():
        os.environ["KERAS_HOME"] = str(_local_keras)

import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from ml.scripts.data_pipeline import preprocess_image as eval_preprocess_image, IMG_SIZE
from ml.scripts.inference import ImageGuardClassifier, get_classifier


DEFAULT_MODEL_PATH = PROJECT_ROOT / "ml" / "saved_models" / "imageguard_model.keras"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "ml" / "saved_models" / "model_config.json"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "ml" / "data" / "external_benchmark" / "manifest.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "ml" / "diagnostics" / "benchmark_results"
DEFAULT_TEST_DIR = PROJECT_ROOT / "ml" / "data" / "faceswap" / "test"

IN_SCOPE_CATEGORIES = {
    "genuine",
    "face_swap",
    "compressed_genuine",
    "compressed_faceswap",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def simulate_frontend_badge(prediction: str, confidence: float) -> Dict[str, Any]:
    """Exact code-equivalent of frontend/src/components/ConfidenceBadge.jsx lines 7-22."""
    is_real = prediction in ("REAL", "GENUINE PHOTO")
    is_fake = prediction in ("FAKE", "FACE-SWAPPED PHOTO")
    color = "success" if is_real else ("error" if is_fake else "warning")
    label = "GENUINE PHOTO" if is_real else ("FACE-SWAPPED PHOTO" if is_fake else "UNCERTAIN")
    percentage = int(round((confidence or 0.0) * 100))
    return {
        "ui_label": label,
        "ui_color": color,
        "ui_percentage": percentage,
    }


def make_flask_test_client(model_path: Path, tmp_upload_dir: Path):
    """Creates an isolated Flask test client using in-memory SQLite and temp upload folder."""
    from backend.app import create_app
    from backend.app.extensions import db
    from backend.app.models.user import User

    app = create_app("testing")
    app.config["MODEL_PATH"] = str(model_path)
    app.config["UPLOAD_FOLDER"] = str(tmp_upload_dir)
    app.config["WTF_CSRF_ENABLED"] = False
    app.config["RATELIMIT_ENABLED"] = False

    with app.app_context():
        db.create_all()
        user = User(username="benchmark_bot", email="benchmark@example.local")
        user.set_password("BenchMark!123")
        db.session.add(user)
        db.session.commit()
        user_id = user.id

    client = app.test_client()
    login_resp = client.post(
        "/api/auth/login",
        json={"email": "benchmark@example.local", "password": "BenchMark!123"},
    )
    if login_resp.status_code != 200:
        raise RuntimeError(f"Benchmark login failed: {login_resp.status_code} {login_resp.get_data(as_text=True)}")
    return client


def direct_eval_score(model: tf.keras.Model, image_bytes: bytes) -> float:
    """Exact equivalent of evaluate.py / data_pipeline.py preprocessing (no ROI, no TTA)."""
    img_tf = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    img_tf = tf.image.resize(img_tf, IMG_SIZE, method="bilinear")
    tensor = eval_preprocess_image(img_tf).numpy()[np.newaxis, ...]
    return float(model.predict(tensor, verbose=0)[0, 0])


def run_ablation_scores(
    classifier: ImageGuardClassifier,
    image_bytes: bytes,
) -> Dict[str, Any]:
    """Runs all 4 ROI x TTA configurations on the exact same image bytes."""
    pil_img = Image.open(io.BytesIO(image_bytes))
    try:
        pil_img = ImageOps.exif_transpose(pil_img)
    except Exception:
        pass
    rgb = pil_img.convert("RGB")
    w_img, h_img = rgb.size

    # Full-image (No ROI)
    arr_full = np.array(rgb.resize(IMG_SIZE, Image.Resampling.LANCZOS), dtype=np.float32)
    t_full = preprocess_input(arr_full.copy())
    t_full_flip = t_full[:, ::-1, :]

    # Haar ROI
    roi = classifier._detect_face_roi(rgb)
    if roi is not None:
        cropped = rgb.crop(roi)
        arr_roi = np.array(cropped.resize(IMG_SIZE, Image.Resampling.LANCZOS), dtype=np.float32)
        t_roi = preprocess_input(arr_roi.copy())
        t_roi_flip = t_roi[:, ::-1, :]
        batch = np.stack([t_full, t_full_flip, t_roi, t_roi_flip], axis=0)
        preds = classifier.model.predict(batch, verbose=0).flatten()
        p_full, p_full_flip, p_roi, p_roi_flip = [float(v) for v in preds]
    else:
        batch = np.stack([t_full, t_full_flip], axis=0)
        preds = classifier.model.predict(batch, verbose=0).flatten()
        p_full, p_full_flip = float(preds[0]), float(preds[1])
        p_roi, p_roi_flip = p_full, p_full_flip

    return {
        "width": w_img,
        "height": h_img,
        "roi_detected": roi is not None,
        "roi_box": list(roi) if roi is not None else None,
        "score_no_roi_no_tta": round(p_full, 5),
        "score_no_roi_tta": round(0.5 * (p_full + p_full_flip), 5),
        "score_haar_roi_no_tta": round(p_roi, 5),
        "score_haar_roi_tta": round(0.5 * (p_roi + p_roi_flip), 5),
    }


def classify_score(score: float, t_low: float, t_high: float) -> Tuple[str, float]:
    if score < t_low:
        return "REAL", round(1.0 - score, 4)
    if score > t_high:
        return "FAKE", round(score, 4)
    return "UNCERTAIN", round(1.0 - 2.0 * abs(score - 0.5), 4)


def compute_binary_summary(
    rows: List[Dict[str, Any]],
    score_key: str,
    t_low: float,
    t_high: float,
) -> Dict[str, Any]:
    labeled = [r for r in rows if r.get("binary_label") in (0, 1)]
    if not labeled:
        return {"n": 0}
    y_true = np.array([int(r["binary_label"]) for r in labeled])
    probs = np.array([float(r[score_key]) for r in labeled])
    preds_05 = (probs >= 0.5).astype(int)

    cm = confusion_matrix(y_true, preds_05, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    fpr = fp / max(1, fp + tn)
    fnr = fn / max(1, fn + tp)

    # Three-tier metrics using current thresholds [t_low, t_high]
    tiers = [classify_score(float(p), t_low, t_high)[0] for p in probs]
    unc_count = sum(1 for t in tiers if t == "UNCERTAIN")
    decided_mask = np.array([t != "UNCERTAIN" for t in tiers])
    decided_acc = (
        float(accuracy_score(y_true[decided_mask], (probs[decided_mask] >= 0.5).astype(int)))
        if np.any(decided_mask)
        else None
    )

    # High-confidence errors (using current display confidence >= 0.85 on WRONG decided prediction)
    hc_fp = int(np.sum((y_true == 0) & (probs >= 0.85)))
    hc_fn = int(np.sum((y_true == 1) & (probs <= 0.15)))

    auc_val = (
        float(roc_auc_score(y_true, probs))
        if len(np.unique(y_true)) == 2
        else None
    )

    return {
        "n": int(len(labeled)),
        "n_real": int(np.sum(y_true == 0)),
        "n_fake": int(np.sum(y_true == 1)),
        "accuracy_05": round(float(accuracy_score(y_true, preds_05)), 4),
        "precision_05": round(float(precision_score(y_true, preds_05, zero_division=0)), 4),
        "recall_05": round(float(recall_score(y_true, preds_05, zero_division=0)), 4),
        "auc": round(auc_val, 4) if auc_val is not None else None,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "fpr": round(float(fpr), 4),
        "fnr": round(float(fnr), 4),
        "mean_score_real": round(float(probs[y_true == 0].mean()), 4) if np.any(y_true == 0) else None,
        "mean_score_fake": round(float(probs[y_true == 1].mean()), 4) if np.any(y_true == 1) else None,
        "uncertain_count": int(unc_count),
        "uncertain_rate": round(float(unc_count / len(labeled)), 4),
        "decided_accuracy": round(decided_acc, 4) if decided_acc is not None else None,
        "high_conf_fp_ge_085": hc_fp,
        "high_conf_fn_le_015": hc_fn,
    }


def jpeg_bytes_from_pil(pil_img: Image.Image, quality: int = 95) -> bytes:
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def make_padded_portrait_bytes(pil_img: Image.Image, canvas_size: int = 640, face_size: int = 280) -> bytes:
    """Places a labeled face crop onto a neutral textured-gray portrait canvas so Haar ROI triggers."""
    rng = np.random.default_rng(42)
    bg = rng.integers(110, 140, size=(canvas_size, canvas_size, 3), dtype=np.uint8)
    canvas = Image.fromarray(bg)
    face = pil_img.convert("RGB").resize((face_size, face_size), Image.Resampling.LANCZOS)
    x0 = (canvas_size - face_size) // 2
    y0 = (canvas_size - face_size) // 2 - 40
    canvas.paste(face, (x0, max(0, y0)))
    return jpeg_bytes_from_pil(canvas, quality=92)


def evaluate_record(
    record: Dict[str, Any],
    image_bytes: bytes,
    classifier: ImageGuardClassifier,
    flask_client,
    check_api: bool,
    t_low: float,
    t_high: float,
    model_sha256: str,
) -> Dict[str, Any]:
    direct_score = direct_eval_score(classifier.model, image_bytes)
    ablation = run_ablation_scores(classifier, image_bytes)

    t0 = time.perf_counter()
    standalone = classifier.predict(image_bytes)
    standalone_ms = (time.perf_counter() - t0) * 1000.0

    api_raw_score = None
    api_pred = None
    api_conf = None
    api_label = None
    api_status = None
    api_ms = None
    fe_badge = None

    if check_api and flask_client is not None:
        t1 = time.perf_counter()
        resp = flask_client.post(
            "/api/analysis/predict",
            data={"image": (io.BytesIO(image_bytes), f"{record['image_id']}.jpg", "image/jpeg")},
            content_type="multipart/form-data",
        )
        api_ms = (time.perf_counter() - t1) * 1000.0
        api_status = resp.status_code
        if resp.status_code == 200:
            d = resp.get_json()["data"]
            api_raw_score = float(d["raw_score"])
            api_pred = d["prediction"]
            api_conf = float(d["confidence"])
            api_label = d.get("prediction_label")
            fe_badge = simulate_frontend_badge(api_pred, api_conf)
    else:
        fe_badge = simulate_frontend_badge(standalone["prediction"], standalone["confidence"])

    row = {
        **record,
        "width": ablation["width"],
        "height": ablation["height"],
        "roi_detected": ablation["roi_detected"],
        "roi_box": json.dumps(ablation["roi_box"]) if ablation["roi_box"] else None,
        "direct_raw_score": round(direct_score, 5),
        "score_no_roi_no_tta": ablation["score_no_roi_no_tta"],
        "score_no_roi_tta": ablation["score_no_roi_tta"],
        "score_haar_roi_no_tta": ablation["score_haar_roi_no_tta"],
        "score_haar_roi_tta": ablation["score_haar_roi_tta"],
        "standalone_raw_score": standalone["raw_score"],
        "standalone_prediction": standalone["prediction"],
        "standalone_label": standalone["prediction_label"],
        "standalone_confidence": standalone["confidence"],
        "standalone_latency_ms": round(standalone_ms, 1),
        "api_status": api_status,
        "api_raw_score": api_raw_score,
        "api_prediction": api_pred,
        "api_label": api_label,
        "api_confidence": api_conf,
        "api_latency_ms": round(api_ms, 1) if api_ms is not None else None,
        "frontend_ui_label": fe_badge["ui_label"] if fe_badge else None,
        "frontend_ui_color": fe_badge["ui_color"] if fe_badge else None,
        "frontend_ui_percentage": fe_badge["ui_percentage"] if fe_badge else None,
        "model_sha256": model_sha256,
        "threshold_low": t_low,
        "threshold_high": t_high,
    }
    return row


def save_outputs(
    output_dir: Path,
    tag: str,
    summary: Dict[str, Any],
    rows: List[Dict[str, Any]],
) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{tag}.json"
    csv_path = output_dir / f"{tag}.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)

    if rows:
        fieldnames = list(rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return json_path, csv_path


def main():
    parser = argparse.ArgumentParser(description="IMAGEGUARD Phase 2 Benchmark Harness")
    parser.add_argument("--mode", choices=["external", "diagnostic_baseline"], default="external")
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    parser.add_argument("--allow-holdout", action="store_true", help="Explicitly unlock the final holdout split")
    parser.add_argument("--manifest", type=str, default=str(DEFAULT_MANIFEST_PATH))
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--test-dir", type=str, default=str(DEFAULT_TEST_DIR))
    parser.add_argument("--n-per-source-class", type=int, default=60, help="For diagnostic_baseline mode")
    parser.add_argument("--api-sample-count", type=int, default=20, help="Number of images to pass through full Flask API")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()

    if args.mode == "external" and args.split == "holdout" and not args.allow_holdout:
        print("[✗] Holdout split is LOCKED to prevent overfitting decisions to final evaluation.")
        print("    Pass --allow-holdout explicitly only for baseline or final evaluation.")
        sys.exit(2)

    model_path = Path(args.model)
    model_sha = sha256_file(model_path)
    classifier = get_classifier(model_path)
    t_low, t_high = classifier.threshold_low, classifier.threshold_high

    with open(DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
        model_cfg = json.load(f)

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "split": args.split,
        "model_path": str(model_path.resolve()),
        "model_sha256": model_sha,
        "model_size_bytes": model_path.stat().st_size,
        "preprocessing_config": model_cfg,
        "thresholds": {"low": t_low, "high": t_high},
    }

    output_dir = Path(args.output_dir)

    with tempfile.TemporaryDirectory() as tmp_dir:
        flask_client = make_flask_test_client(model_path, Path(tmp_dir))

        if args.mode == "external":
            manifest_path = Path(args.manifest)
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            entries = [e for e in manifest.get("items", []) if e.get("set") == args.split]
            print(f"[i] External benchmark ({args.split}): {len(entries)} manifest entries found.")
            if not entries:
                summary = {
                    **meta,
                    "manifest_path": str(manifest_path.resolve()),
                    "total_items": 0,
                    "status": "NO_EXTERNAL_IMAGES_POPULATED_YET",
                    "in_scope_summary": {},
                    "out_of_scope_summary": {},
                }
                jp, cp = save_outputs(output_dir, f"external_{args.split}_baseline", summary, [])
                print(f"[!] Saved empty-manifest status report to {jp}")
                return

            rows = []
            bench_root = manifest_path.parent
            for item in entries:
                img_path = bench_root / item["path"]
                if not img_path.is_file():
                    print(f"[!] Missing file skipped: {img_path}")
                    continue
                img_bytes = img_path.read_bytes()
                rec = {
                    "image_id": item["image_id"],
                    "category": item["category"],
                    "expected_scope": item.get("expected_scope", "in_scope" if item["category"] in IN_SCOPE_CATEGORIES else "out_of_scope"),
                    "binary_label": item.get("binary_label"),
                    "source": item.get("source"),
                    "manipulation_method": item.get("manipulation_method"),
                    "compression": item.get("compression"),
                    "set": item.get("set"),
                    "variant": "original",
                }
                rows.append(evaluate_record(rec, img_bytes, classifier, flask_client, True, t_low, t_high, model_sha))

            in_scope_rows = [r for r in rows if r["expected_scope"] == "in_scope"]
            out_scope_rows = [r for r in rows if r["expected_scope"] != "in_scope"]

            per_cat = {}
            by_cat = defaultdict(list)
            for r in rows:
                by_cat[r["category"]].append(r)
            for cat, crows in by_cat.items():
                if crows[0]["expected_scope"] == "in_scope":
                    per_cat[cat] = compute_binary_summary(crows, "standalone_raw_score", t_low, t_high)
                else:
                    preds = [r["standalone_prediction"] for r in crows]
                    per_cat[cat] = {
                        "n": len(crows),
                        "expected_scope": "out_of_scope",
                        "pred_REAL": preds.count("REAL"),
                        "pred_FAKE": preds.count("FAKE"),
                        "pred_UNCERTAIN": preds.count("UNCERTAIN"),
                        "mean_raw_score": round(float(np.mean([r["standalone_raw_score"] for r in crows])), 4),
                    }

            summary = {
                **meta,
                "total_items": len(rows),
                "in_scope_count": len(in_scope_rows),
                "out_of_scope_count": len(out_scope_rows),
                "in_scope_metrics_prod": compute_binary_summary(in_scope_rows, "standalone_raw_score", t_low, t_high),
                "per_category": per_cat,
            }
            jp, cp = save_outputs(output_dir, f"external_{args.split}_baseline", summary, rows)
            print(f"[✓] Saved external benchmark report: {jp} / {cp}")
            return

        # ── diagnostic_baseline mode ──────────────────────────────────────────
        test_dir = Path(args.test_dir)
        rng = random.Random(42)
        base_items = []
        for cls, lbl in (("REAL", 0), ("FAKE", 1)):
            files = sorted((test_dir / cls).iterdir())
            for src in ("ffpp", "celeb"):
                pool = [p for p in files if (p.stem.lower().startswith("celeb") == (src == "celeb"))]
                chosen = rng.sample(pool, min(args.n_per_source_class, len(pool)))
                for p in chosen:
                    base_items.append((p, lbl, src))

        print(f"[i] Diagnostic baseline on {len(base_items)} stratified held-out faceswap/test images...")
        rows: List[Dict[str, Any]] = []

        # Track API parity subset (spread across REAL/FAKE & ffpp/celeb)
        api_indices = set(np.linspace(0, len(base_items) - 1, min(args.api_sample_count, len(base_items)), dtype=int).tolist())

        # 1) Original 299x299 tight crops
        for i, (p, lbl, src) in enumerate(base_items):
            img_bytes = p.read_bytes()
            rec = {
                "image_id": f"orig_{src}_{lbl}_{i:03d}",
                "category": "face_swap" if lbl == 1 else "genuine",
                "expected_scope": "in_scope",
                "binary_label": lbl,
                "source": f"faceswap_test_{src}",
                "manipulation_method": "ffpp_or_celebdf_faceswap" if lbl == 1 else "none",
                "compression": "original_dataset_jpeg",
                "set": "diagnostic_internal_test",
                "variant": "original_299",
            }
            rows.append(
                evaluate_record(rec, img_bytes, classifier, flask_client, i in api_indices, t_low, t_high, model_sha)
            )

        # 2) Padded 640x640 portrait canvas (forces Haar ROI to trigger on labeled faces)
        # Use half per class/source so total runtime stays fast on CPU
        padded_pool = []
        for src in ("ffpp", "celeb"):
            for lbl in (0, 1):
                subset = [x for x in base_items if x[1] == lbl and x[2] == src]
                padded_pool.extend(subset[: min(30, len(subset))])

        print(f"[i] Testing Haar ROI on {len(padded_pool)} labeled 640x640 padded portrait variants...")
        for i, (p, lbl, src) in enumerate(padded_pool):
            with Image.open(p) as im:
                pad_bytes = make_padded_portrait_bytes(im, canvas_size=640, face_size=280)
            rec = {
                "image_id": f"pad640_{src}_{lbl}_{i:03d}",
                "category": "face_swap" if lbl == 1 else "genuine",
                "expected_scope": "in_scope",
                "binary_label": lbl,
                "source": f"faceswap_test_{src}_padded640",
                "manipulation_method": "ffpp_or_celebdf_faceswap" if lbl == 1 else "none",
                "compression": "jpeg_q92_padded",
                "set": "diagnostic_internal_test",
                "variant": "padded_640",
            }
            rows.append(evaluate_record(rec, pad_bytes, classifier, flask_client, False, t_low, t_high, model_sha))

        # 3) Compressed JPEG variants (q=50, q=30) on same subset
        print(f"[i] Testing JPEG compression sensitivity (q=50, q=30) on {len(padded_pool)} labeled faces...")
        for q in (50, 30):
            for i, (p, lbl, src) in enumerate(padded_pool):
                with Image.open(p) as im:
                    c_bytes = jpeg_bytes_from_pil(im, quality=q)
                rec = {
                    "image_id": f"q{q}_{src}_{lbl}_{i:03d}",
                    "category": "compressed_faceswap" if lbl == 1 else "compressed_genuine",
                    "expected_scope": "in_scope",
                    "binary_label": lbl,
                    "source": f"faceswap_test_{src}_q{q}",
                    "manipulation_method": "ffpp_or_celebdf_faceswap" if lbl == 1 else "none",
                    "compression": f"jpeg_q{q}",
                    "set": "diagnostic_internal_test",
                    "variant": f"compressed_q{q}",
                }
                rows.append(evaluate_record(rec, c_bytes, classifier, flask_client, False, t_low, t_high, model_sha))

        # Summarize by variant & config
        by_variant = defaultdict(list)
        for r in rows:
            by_variant[r["variant"]].append(r)

        variant_summaries = {}
        for var, vrows in by_variant.items():
            roi_rate = float(np.mean([r["roi_detected"] for r in vrows]))
            variant_summaries[var] = {
                "n": len(vrows),
                "roi_trigger_rate": round(roi_rate, 4),
                "direct_eval": compute_binary_summary(vrows, "direct_raw_score", t_low, t_high),
                "no_roi_no_tta": compute_binary_summary(vrows, "score_no_roi_no_tta", t_low, t_high),
                "no_roi_tta": compute_binary_summary(vrows, "score_no_roi_tta", t_low, t_high),
                "haar_roi_no_tta": compute_binary_summary(vrows, "score_haar_roi_no_tta", t_low, t_high),
                "haar_roi_tta_prod": compute_binary_summary(vrows, "score_haar_roi_tta", t_low, t_high),
            }

        # Per-source summary on original_299
        orig_rows = by_variant["original_299"]
        source_summaries = {}
        for src in ("ffpp", "celeb"):
            srows = [r for r in orig_rows if r["source"].endswith(src)]
            source_summaries[src] = compute_binary_summary(srows, "score_haar_roi_tta", t_low, t_high)

        # Pipeline parity check (direct vs standalone vs Flask API vs frontend mapping)
        api_rows = [r for r in rows if r["api_raw_score"] is not None]
        parity = {}
        if api_rows:
            d_direct_standalone = np.abs([r["direct_raw_score"] - r["standalone_raw_score"] for r in api_rows])
            d_standalone_api = np.abs([r["standalone_raw_score"] - r["api_raw_score"] for r in api_rows])
            pred_match_sa_api = sum(1 for r in api_rows if r["standalone_prediction"] == r["api_prediction"])
            fe_mismatches = 0
            for r in api_rows:
                expected_fe = simulate_frontend_badge(r["api_prediction"], r["api_confidence"])
                if r["frontend_ui_label"] != expected_fe["ui_label"]:
                    fe_mismatches += 1
            parity = {
                "n_api_checked": len(api_rows),
                "all_status_200": all(r["api_status"] == 200 for r in api_rows),
                "direct_vs_standalone_mean_abs_diff": round(float(d_direct_standalone.mean()), 5),
                "direct_vs_standalone_max_abs_diff": round(float(d_direct_standalone.max()), 5),
                "standalone_vs_api_mean_abs_diff": round(float(d_standalone_api.mean()), 5),
                "standalone_vs_api_max_abs_diff": round(float(d_standalone_api.max()), 5),
                "standalone_vs_api_prediction_matches": f"{pred_match_sa_api}/{len(api_rows)}",
                "frontend_mapping_mismatches": fe_mismatches,
                "standalone_latency_mean_ms": round(float(np.mean([r["standalone_latency_ms"] for r in api_rows])), 1),
                "api_latency_mean_ms": round(float(np.mean([r["api_latency_ms"] for r in api_rows])), 1),
            }

        summary = {
            **meta,
            "total_rows": len(rows),
            "variant_summaries": variant_summaries,
            "original_299_by_source": source_summaries,
            "pipeline_parity": parity,
        }
        jp, cp = save_outputs(output_dir, "phase2_diagnostic_baseline", summary, rows)
        print(f"\n[✓] Saved Phase 2 baseline report: {jp}")
        print(f"[✓] Saved per-image CSV:           {cp}")
        print("\n=== SUMMARY JSON ===")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
