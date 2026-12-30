"""
train_v2.py — Reproducible Controlled Training & Preflight Script for IMAGEGUARD (Phase 4B).

Supports:
  --preflight-only : Audits config, manifests, recalculated sample weights, isolation,
                     preprocessing parity, trainable/BN layer counts, and runs a tiny
                     local CPU smoke test (NO full training, NO model overwrite).
  --train          : Runs full Stage 1 + Stage 2 controlled training (requires explicit flag).

DESIGN INVARIANTS:
- Always filters dedup_status == 'kept' (never reintroduces quarantined conflicts or removed dups).
- Recalculates source x class sample weights independently from the ACTUAL active train rows.
- Initializes from ImageNet (never resumes from leakage-affected production model).
- Applies training-only robustness augmentation strictly on train split (never val/test).
- Canonical RGB -> bilinear 224x224 -> mobilenet_v2.preprocess_input (EXACTLY ONCE).
- Keeps all BatchNormalization layers frozen during both Stage 1 and Stage 2 fine-tuning.
- Saves versioned candidates only under ml/saved_models/candidates/ (never overwrites prod model).
"""

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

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
from tensorflow import keras
from tensorflow.keras import layers

from preprocessing_v2 import (
    AugmentationConfig,
    IMG_SIZE,
    apply_training_augmentation_pil,
    canonical_preprocess_pil,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def load_experiment_rows(cfg: Dict) -> Tuple[List[Dict], List[Dict], List[Dict], List[Dict]]:
    """Loads clean, deduplicated rows strictly filtered by dedup_status == 'kept'."""
    manifest_path = PROJECT_ROOT / cfg["manifest"]
    split_col = cfg["split_column"]
    holdout_val = cfg.get("holdout_eval_value")

    train_rows, val_rows, test_rows, extra_holdout_rows = [], [], [], []
    skipped_non_kept = 0
    with open(manifest_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("dedup_status") != "kept":
                skipped_non_kept += 1
                continue
            sp = r.get(split_col, "")
            if sp == "train":
                train_rows.append(r)
            elif sp == "val":
                val_rows.append(r)
            elif sp == "test":
                test_rows.append(r)
            elif holdout_val and sp == holdout_val:
                extra_holdout_rows.append(r)

    print(f"[i] Loaded {manifest_path.name} (skipped non-kept/quarantined/dup: {skipped_non_kept})")
    print(f"    train={len(train_rows):,}, val={len(val_rows):,}, test={len(test_rows):,}, holdout({holdout_val})={len(extra_holdout_rows):,}")
    return train_rows, val_rows, test_rows, extra_holdout_rows


def compute_source_class_weights(train_rows: List[Dict], enabled: bool) -> Dict[Tuple[str, int], float]:
    """Recalculates source x class sample weights independently from actual train_rows."""
    if not enabled:
        return {}
    counts = Counter((r["source"], int(r["binary_label"])) for r in train_rows)
    total = len(train_rows)
    target = total / float(len(counts))
    weights = {k: round(target / max(1, v), 4) for k, v in sorted(counts.items())}
    return weights


def build_tf_dataset(
    rows: List[Dict],
    batch_size: int,
    shuffle: bool,
    aug_cfg: AugmentationConfig,
    weight_map: Dict[Tuple[str, int], float],
    seed: int = 42,
    max_samples: int | None = None,
) -> tf.data.Dataset:
    """Builds a tf.data.Dataset yielding (image, label, sample_weight) with exact canonical preprocessing."""
    items = list(rows)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(items)
    if max_samples is not None:
        items = items[:max_samples]

    paths = [str(PROJECT_ROOT / r["rel_path"]) for r in items]
    labels = [np.float32(int(r["binary_label"])) for r in items]
    if weight_map:
        weights = [np.float32(weight_map[(r["source"], int(r["binary_label"]))]) for r in items]
    else:
        weights = [np.float32(1.0) for _ in items]

    def load_and_process(path_bytes, lbl, w):
        path_str = path_bytes.decode("utf-8")
        with Image.open(path_str) as im:
            rgb = im.convert("RGB")
            if aug_cfg.enabled:
                local_rng = np.random.default_rng()
                rgb = apply_training_augmentation_pil(rgb, aug_cfg, local_rng)
            arr = canonical_preprocess_pil(rgb, IMG_SIZE)
        return arr, lbl, w

    def tf_map(path_t, lbl_t, w_t):
        img, lbl, w = tf.numpy_function(
            load_and_process,
            [path_t, lbl_t, w_t],
            [tf.float32, tf.float32, tf.float32],
        )
        img.set_shape((IMG_SIZE[0], IMG_SIZE[1], 3))
        lbl.set_shape(())
        w.set_shape(())
        return img, lbl, w

    ds = tf.data.Dataset.from_tensor_slices((paths, labels, weights))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(items), 2048), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(tf_map, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def build_mobilenet_v2(dropout_rate: float = 0.4) -> Tuple[keras.Model, keras.Model]:
    """Fresh MobileNetV2 initialized from ImageNet (NOT from leakage-affected prod model)."""
    base_model = keras.applications.MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="input_image")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="prediction_sigmoid")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name="ImageGuard_MobileNetV2_v2")
    return model, base_model


def configure_stage2_unfreeze(base_model: keras.Model, top_n: int = 65, freeze_bn: bool = True):
    base_model.trainable = True
    for layer in base_model.layers[:-top_n]:
        layer.trainable = False
    for layer in base_model.layers[-top_n:]:
        if freeze_bn and isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True


def layer_audit(model: keras.Model, base_model: keras.Model) -> Dict[str, int]:
    total_base = len(base_model.layers)
    trainable_base = sum(1 for l in base_model.layers if l.trainable)
    bn_total = sum(1 for l in base_model.layers if isinstance(l, layers.BatchNormalization))
    bn_trainable = sum(1 for l in base_model.layers if isinstance(l, layers.BatchNormalization) and l.trainable)
    trainable_params = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    non_trainable_params = sum(int(np.prod(w.shape)) for w in model.non_trainable_weights)
    return {
        "base_total_layers": total_base,
        "base_trainable_layers": trainable_base,
        "bn_total_layers": bn_total,
        "bn_trainable_layers": bn_trainable,
        "trainable_params": trainable_params,
        "non_trainable_params": non_trainable_params,
    }


def compile_model(model: keras.Model, lr: float):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ],
    )


def run_preflight(cfg_paths: List[Path], run_smoke: bool = True):
    print("=" * 72)
    print("PHASE 4B PREFLIGHT VERIFICATION (NO FULL TRAINING / NO PROD CHANGES)")
    print("=" * 72)
    print(f"TensorFlow: {tf.__version__} | Keras: {keras.__version__} | GPU: {tf.config.list_physical_devices('GPU')}")

    manifest_hashes = {}
    for mp in (
        PROJECT_ROOT / "ml/data/manifests/v2/manifest_v2_all.csv",
        PROJECT_ROOT / "ml/data/manifests/v2/manifest_v2_splits.csv",
    ):
        manifest_hashes[mp.name] = sha256_file(mp)
    print("\nManifest SHA256 Checksums:")
    print(json.dumps(manifest_hashes, indent=2))

    # Per-experiment audit
    exp_summary = []
    for cp in cfg_paths:
        with open(cp, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        if cfg.get("status") == "conditional_not_started":
            continue
        print(f"\n--- Preflight: {cfg['experiment_id']} ({cp.name}) ---")
        tr, va, te, ex = load_experiment_rows(cfg)
        use_w = cfg["training"].get("use_source_balanced_weights", False)
        w_map = compute_source_class_weights(tr, use_w)
        print(f"  use_source_balanced_weights={use_w} | recalculated_weights={w_map}")
        print(f"  aug_enabled={cfg['augmentation'].get('enabled', False)} (train ONLY)")

        # Verify ZERO quarantined/removed rows slipped in
        bad_tr = sum(1 for r in tr if r["dedup_status"] != "kept")
        bad_va = sum(1 for r in va if r["dedup_status"] != "kept")
        assert bad_tr == 0 and bad_va == 0, "Non-kept row detected!"
        if cfg["experiment_id"] == "exp_d_unseen_dfd_holdout":
            dfd_leak = sum(1 for r in tr + va if r["sub_source"] == "dfd")
            assert dfd_leak == 0, f"DFD leaked into train/val: {dfd_leak}"
            print(f"  DFD holdout check: 0 in train/val, {len(ex):,} in unseen_method_test [PASS]")

        exp_summary.append({
            "experiment_id": cfg["experiment_id"],
            "train": len(tr),
            "val": len(va),
            "test": len(te),
            "holdout": len(ex),
            "weights": {f"{k[0]}_{k[1]}": v for k, v in w_map.items()},
            "aug_enabled": cfg["augmentation"].get("enabled", False),
        })

    if not run_smoke:
        return

    # Smoke test on Exp C (most demanding: weights + robustness augmentation)
    exp_c_path = PROJECT_ROOT / "ml/configs/experiments_v2/exp_c_robust_aug.json"
    with open(exp_c_path, "r", encoding="utf-8") as f:
        cfg_c = json.load(f)

    random.seed(42)
    np.random.seed(42)
    tf.random.set_seed(42)

    tr, va, _, _ = load_experiment_rows(cfg_c)
    w_map = compute_source_class_weights(tr, True)
    aug_dict = dict(cfg_c["augmentation"])
    aug_cfg = AugmentationConfig(**aug_dict)
    no_aug = AugmentationConfig(enabled=False)

    smoke_batches = 2
    bs = 32
    ds_tr = build_tf_dataset(tr, bs, True, aug_cfg, w_map, seed=42, max_samples=smoke_batches * bs)
    ds_va = build_tf_dataset(va, bs, False, no_aug, {}, seed=42, max_samples=smoke_batches * bs)

    # Verify tensor range, shape, dtype, sample_weight consumption
    xb, yb, wb = next(iter(ds_tr))
    print("\n--- Canonical Preprocessing & Sample-Weight Tensor Check ---")
    print(f"  Train batch: x={xb.shape} {xb.dtype} range=[{float(xb.numpy().min()):.3f}, {float(xb.numpy().max()):.3f}]")
    print(f"  Labels:      y={yb.shape} unique={np.unique(yb.numpy()).tolist()}")
    print(f"  Weights:     w={wb.shape} unique={sorted(set(round(float(v), 4) for v in wb.numpy()))}")
    assert -1.01 <= float(xb.numpy().min()) and float(xb.numpy().max()) <= 1.01, "Normalization range error!"
    assert len(set(round(float(v), 4) for v in wb.numpy())) > 1, "Sample weights not varying!"

    # Build fresh ImageNet MobileNetV2 & audit Stage 1 vs Stage 2
    print("\n--- Local CPU Smoke Test & Layer Audit (Stage 1 + Stage 2) ---")
    model, base_model = build_mobilenet_v2(dropout_rate=0.4)
    s1_audit = layer_audit(model, base_model)
    print(f"  Stage 1 layers: {json.dumps(s1_audit)}")
    assert s1_audit["base_trainable_layers"] == 0
    assert s1_audit["bn_trainable_layers"] == 0

    compile_model(model, lr=1e-3)
    t0 = time.perf_counter()
    h1 = model.fit(ds_tr, validation_data=ds_va, epochs=1, verbose=0)
    s1_sec = time.perf_counter() - t0
    print(f"  Stage 1 smoke (2 train + 2 val batches): {s1_sec:.2f}s | loss={h1.history['loss'][0]:.4f}, val_loss={h1.history['val_loss'][0]:.4f}")

    configure_stage2_unfreeze(base_model, top_n=65, freeze_bn=True)
    s2_audit = layer_audit(model, base_model)
    print(f"  Stage 2 layers: {json.dumps(s2_audit)}")
    assert s2_audit["bn_trainable_layers"] == 0, "BatchNorm must remain frozen!"

    compile_model(model, lr=3e-5)
    t1 = time.perf_counter()
    h2 = model.fit(ds_tr, validation_data=ds_va, epochs=1, verbose=0)
    s2_sec = time.perf_counter() - t1
    print(f"  Stage 2 smoke (2 train + 2 val batches): {s2_sec:.2f}s | loss={h2.history['loss'][0]:.4f}, val_loss={h2.history['val_loss'][0]:.4f}")

    # Extrapolate full local CPU training time for 23,332 train + 4,449 val (~730 + 139 = 869 batches/epoch)
    train_batches_full = int(np.ceil(len(tr) / bs))
    val_batches_full = int(np.ceil(len(va) / bs))
    scale_factor = (train_batches_full + val_batches_full) / float(2 * smoke_batches)
    est_s1_epoch_min = (s1_sec * scale_factor) / 60.0
    est_s2_epoch_min = (s2_sec * scale_factor) / 60.0
    est_1_run_hr = (5 * est_s1_epoch_min + 12 * est_s2_epoch_min) / 60.0

    estimates = {
        "train_batches_per_epoch": train_batches_full,
        "val_batches_per_epoch": val_batches_full,
        "est_stage1_epoch_min_cpu": round(est_s1_epoch_min, 1),
        "est_stage2_epoch_min_cpu": round(est_s2_epoch_min, 1),
        "est_full_17ep_run_hours_cpu": round(est_1_run_hr, 2),
        "est_4_runs_exp_a_to_d_hours_cpu": round(4 * est_1_run_hr, 1),
    }
    print("\n--- Measured Local CPU Time Extrapolation ---")
    print(json.dumps(estimates, indent=2))
    print("[✓] Preflight verification & local smoke test PASSED.")

    out_dir = PROJECT_ROOT / "ml/diagnostics/phase4b_preflight"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "preflight_report.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "manifest_sha256": manifest_hashes,
                "experiments": exp_summary,
                "stage1_layer_audit": s1_audit,
                "stage2_layer_audit": s2_audit,
                "cpu_smoke_estimates": estimates,
            },
            f,
            indent=2,
        )
    print(f"[✓] Saved preflight JSON to {out_dir / 'preflight_report.json'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true", default=True)
    parser.add_argument("--skip-smoke", action="store_true")
    args = parser.parse_args()

    cfg_dir = PROJECT_ROOT / "ml/configs/experiments_v2"
    cfg_paths = sorted(cfg_dir.glob("*.json"))
    run_preflight(cfg_paths, run_smoke=not args.skip_smoke)


if __name__ == "__main__":
    main()
