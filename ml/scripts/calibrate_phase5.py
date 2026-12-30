"""
calibrate_phase5.py — Phase 5 Calibration, Reliability & External WildDeepfake Evaluation.

1. Fits calibration methods STRICTLY on v2 validation data (NEVER on WildDeepfake):
   - Temperature scaling on pre-sigmoid logits: p_cal = sigmoid(logit / T)
   - Platt scaling (logistic regression on logits): p_cal = sigmoid(a * logit + b)
   - Isotonic regression (monotone non-parametric mapping on raw probabilities)
2. Evaluates calibration quality (ECE, Brier score, NLL) & classification metrics
   (Acc, Prec, Rec, F1, ROC AUC, PR AUC, FPR, FNR, HC-FP >= 0.85, HC-FN <= 0.15) on:
   - v2 val (stratified n=1,000)
   - v2 test (internal diagnostic, stratified n=1,000)
   - WildDeepfake external dev (stratified n=1,000: 500 REAL + 500 FAKE, genuinely unseen!)
3. Compares Exp C (uncalibrated & calibrated) vs Legacy Prod model on WildDeepfake.
4. Sweeps uncertainty bands [T_low, T_high] on v2 val and evaluates coverage vs decided acc.
5. Saves reliability_diagram.png, confidence_histograms.png, and calibration_phase5.json.

Does NOT modify any production model, code, thresholds, or datasets.
Does NOT access ml/data/external_benchmark/holdout/.
"""

import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ml" / "scripts"))

if "KERAS_HOME" not in os.environ:
    _local_keras = PROJECT_ROOT / ".keras"
    if _local_keras.is_dir():
        os.environ["KERAS_HOME"] = str(_local_keras)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit as scipy_logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
import tensorflow as tf

from preprocessing_v2 import canonical_preprocess_pil, IMG_SIZE

SEED = 42
EPS = 1e-6
EXP_C_PATH = PROJECT_ROOT / "ml/saved_models/candidates/exp_c_robust_aug/imageguard_v2_exp_c.keras"
PROD_PATH = PROJECT_ROOT / "ml/saved_models/imageguard_model.keras"
MANIFEST_PATH = PROJECT_ROOT / "ml/data/manifests/v2/manifest_v2_splits.csv"
WD_REAL_DIR = PROJECT_ROOT / "ml/data/external_benchmark/dev/real"
WD_FAKE_DIR = PROJECT_ROOT / "ml/data/external_benchmark/dev/fake"
OUT_DIR = PROJECT_ROOT / "ml/diagnostics/phase5_calibration"


def safe_logit(p: np.ndarray) -> np.ndarray:
    return scipy_logit(np.clip(p, EPS, 1.0 - EPS))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error using confidence = max(p, 1-p) and correctness."""
    y_true = np.asarray(y_true, dtype=float)
    probs = np.clip(np.asarray(probs, dtype=float), EPS, 1.0 - EPS)
    preds = (probs >= 0.5).astype(float)
    conf = np.where(preds == 1, probs, 1.0 - probs)
    acc = (preds == y_true).astype(float)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    def nll(T: float) -> float:
        p = expit(logits / T)
        return float(log_loss(y_true, np.clip(p, EPS, 1.0 - EPS)))
    res = minimize_scalar(nll, bounds=(0.25, 8.0), method="bounded")
    return float(res.x)


def eval_all_metrics(y_true: np.ndarray, probs: np.ndarray, t_low: float = 0.35, t_high: float = 0.65) -> Dict:
    y_true = np.asarray(y_true, dtype=int)
    probs = np.clip(np.asarray(probs, dtype=float), EPS, 1.0 - EPS)
    preds = (probs >= 0.5).astype(int)
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_true, preds, labels=[0, 1]).ravel()]
    unc = (probs >= t_low) & (probs <= t_high)
    dec = ~unc
    dec_acc = float(accuracy_score(y_true[dec], (probs[dec] >= 0.5).astype(int))) if np.any(dec) else None

    # Mean confidence on correct vs wrong predictions
    conf = np.where(preds == 1, probs, 1.0 - probs)
    fp_mask = (y_true == 0) & (preds == 1)
    fn_mask = (y_true == 1) & (preds == 0)

    return {
        "n": int(len(y_true)),
        "n_real": int((y_true == 0).sum()),
        "n_fake": int((y_true == 1).sum()),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "ece": round(compute_ece(y_true, probs, n_bins=10), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "nll": round(float(log_loss(y_true, probs)), 4),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "fpr": round(float(fp / max(1, fp + tn)), 4),
        "fnr": round(float(fn / max(1, fn + tp)), 4),
        "mean_score_real": round(float(probs[y_true == 0].mean()), 4),
        "mean_score_fake": round(float(probs[y_true == 1].mean()), 4),
        "mean_conf_fp": round(float(conf[fp_mask].mean()), 4) if np.any(fp_mask) else None,
        "mean_conf_fn": round(float(conf[fn_mask].mean()), 4) if np.any(fn_mask) else None,
        "hc_fp_ge_085": int(((y_true == 0) & (probs >= 0.85)).sum()),
        "hc_fn_le_015": int(((y_true == 1) & (probs <= 0.15)).sum()),
        "uncertain_rate": round(float(unc.mean()), 4),
        "coverage": round(float(dec.mean()), 4),
        "decided_accuracy": round(dec_acc, 4) if dec_acc is not None else None,
    }


def predict_paths(model: tf.keras.Model, items: List[Tuple[Path, int]], batch_size: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    y_true = np.array([lbl for _, lbl in items], dtype=int)
    probs = []
    batch = []
    for i, (p, _) in enumerate(items):
        with Image.open(p) as im:
            batch.append(canonical_preprocess_pil(im, IMG_SIZE))
        if len(batch) == batch_size or i == len(items) - 1:
            x = np.stack(batch, axis=0)
            probs.extend(model.predict(x, verbose=0).flatten().tolist())
            batch = []
    return y_true, np.array(probs, dtype=float)


def sample_v2_split(split_name: str, n_per_class: int) -> List[Tuple[Path, int]]:
    reals, fakes = [], []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["v2_split"] == split_name:
                p = PROJECT_ROOT / r["rel_path"]
                if int(r["binary_label"]) == 0:
                    reals.append((p, 0))
                else:
                    fakes.append((p, 1))
    rng = random.Random(SEED)
    return rng.sample(reals, min(n_per_class, len(reals))) + rng.sample(fakes, min(n_per_class, len(fakes)))


def sample_wilddeepfake(n_per_class: int) -> Tuple[List[Tuple[Path, int]], Dict]:
    exts = {".png", ".jpg", ".jpeg"}
    reals = sorted([p for p in WD_REAL_DIR.rglob("*") if p.is_file() and p.suffix.lower() in exts])
    fakes = sorted([p for p in WD_FAKE_DIR.rglob("*") if p.is_file() and p.suffix.lower() in exts])
    rng = random.Random(SEED)
    sr = rng.sample(reals, min(n_per_class, len(reals)))
    sf = rng.sample(fakes, min(n_per_class, len(fakes)))
    items = [(p, 0) for p in sr] + [(p, 1) for p in sf]
    # Inspect sample image size/format
    sizes = set()
    for p in sr[:20] + sf[:20]:
        with Image.open(p) as im:
            sizes.add((im.size, im.format, im.mode))
    info = {
        "total_real_available": len(reals),
        "total_fake_available": len(fakes),
        "sampled_real": len(sr),
        "sampled_fake": len(sf),
        "sample_formats_modes_sizes": [str(x) for x in sorted(sizes)[:5]],
    }
    return items, info


def plot_reliability(panels: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]], out_png: Path):
    """Plots reliability diagrams (uncalibrated vs temperature-scaled)."""
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.6))
    if len(panels) == 1:
        axes = [axes]
    bins = np.linspace(0.5, 1.0, 11)
    centers = 0.5 * (bins[:-1] + bins[1:])
    for ax, (title, yt, p_raw, p_cal) in zip(axes, panels):
        ax.plot([0.5, 1.0], [0.5, 1.0], "k--", lw=1.2, label="Perfect calibration")
        for label, probs, color in (("Raw", p_raw, "#ff5252"), ("Temp-scaled", p_cal, "#00b0ff")):
            preds = (probs >= 0.5).astype(int)
            conf = np.where(preds == 1, probs, 1.0 - probs)
            acc = (preds == yt).astype(float)
            xs, ys = [], []
            for i in range(10):
                lo, hi = bins[i], bins[i + 1]
                m = (conf >= lo) & (conf <= hi if i == 9 else conf < hi)
                if np.sum(m) >= 5:
                    xs.append(centers[i])
                    ys.append(float(acc[m].mean()))
            ax.plot(xs, ys, "o-", color=color, lw=2, label=f"{label} (ECE={compute_ece(yt, probs):.3f})")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Predicted Confidence")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_xlim(0.5, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.grid(True, alpha=0.35)
        ax.legend(loc="lower left", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    plt.close()


def plot_score_hists(y_wd: np.ndarray, p_prod: np.ndarray, p_expc: np.ndarray, out_png: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, title, probs in (
        (axes[0], "Legacy Prod on WildDeepfake (n=1,000)", p_prod),
        (axes[1], "Exp C (Raw) on WildDeepfake (n=1,000)", p_expc),
    ):
        ax.hist(probs[y_wd == 0], bins=25, alpha=0.55, color="#00c853", label="REAL (0)", density=True)
        ax.hist(probs[y_wd == 1], bins=25, alpha=0.55, color="#ff1744", label="FAKE (1)", density=True)
        ax.axvline(0.35, color="black", ls="--", lw=1)
        ax.axvline(0.65, color="black", ls="--", lw=1)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Predicted P(FAKE)")
        ax.set_ylabel("Density")
        ax.grid(True, alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    plt.close()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print("=" * 72)
    print("PHASE 5: CALIBRATION, RELIABILITY & EXTERNAL WILDDEEPFAKE EVALUATION")
    print("=" * 72)

    val_items = sample_v2_split("val", 500)
    test_items = sample_v2_split("test", 500)
    wd_items, wd_info = sample_wilddeepfake(500)
    print("WildDeepfake info:", json.dumps(wd_info))

    print("\n[1/4] Running Exp C on v2 val (n=1,000), v2 test (n=1,000), WildDeepfake (n=1,000)...")
    expc = tf.keras.models.load_model(str(EXP_C_PATH))
    y_val, p_val_raw = predict_paths(expc, val_items)
    y_test, p_test_raw = predict_paths(expc, test_items)
    y_wd, p_wd_expc_raw = predict_paths(expc, wd_items)
    tf.keras.backend.clear_session()

    print("[2/4] Running Legacy Prod model on WildDeepfake (n=1,000) for comparison...")
    prod = tf.keras.models.load_model(str(PROD_PATH))
    _, p_wd_prod_raw = predict_paths(prod, wd_items)
    tf.keras.backend.clear_session()

    print("[3/4] Fitting calibration methods STRICTLY on v2 val...")
    l_val = safe_logit(p_val_raw)
    l_test = safe_logit(p_test_raw)
    l_wd = safe_logit(p_wd_expc_raw)

    T = fit_temperature(l_val, y_val)
    p_val_temp = expit(l_val / T)
    p_test_temp = expit(l_test / T)
    p_wd_temp = expit(l_wd / T)

    platt = LogisticRegression(C=10.0)
    platt.fit(l_val.reshape(-1, 1), y_val)
    p_val_platt = platt.predict_proba(l_val.reshape(-1, 1))[:, 1]
    p_test_platt = platt.predict_proba(l_test.reshape(-1, 1))[:, 1]
    p_wd_platt = platt.predict_proba(l_wd.reshape(-1, 1))[:, 1]

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(p_val_raw, y_val)
    p_val_iso = iso.transform(p_val_raw)
    p_test_iso = iso.transform(p_test_raw)
    p_wd_iso = iso.transform(p_wd_raw := p_wd_expc_raw)

    # Uncertainty band sweep on v2 val (temperature-scaled probabilities)
    sweep = []
    for delta in (0.05, 0.10, 0.15, 0.20, 0.25):
        lo, hi = round(0.5 - delta, 2), round(0.5 + delta, 2)
        m_val = eval_all_metrics(y_val, p_val_temp, lo, hi)
        m_wd = eval_all_metrics(y_wd, p_wd_temp, lo, hi)
        sweep.append({
            "band": [lo, hi],
            "val_coverage": m_val["coverage"],
            "val_decided_acc": m_val["decided_accuracy"],
            "wd_coverage": m_wd["coverage"],
            "wd_decided_acc": m_wd["decided_accuracy"],
        })

    report = {
        "exp_c_model": str(EXP_C_PATH.relative_to(PROJECT_ROOT)),
        "prod_model": str(PROD_PATH.relative_to(PROJECT_ROOT)),
        "wilddeepfake_info": wd_info,
        "calibration_params": {
            "fitted_on": "v2_val_stratified_n1000",
            "temperature_T": round(T, 4),
            "platt_coef": round(float(platt.coef_[0, 0]), 4),
            "platt_intercept": round(float(platt.intercept_[0]), 4),
        },
        "v2_val": {
            "raw": eval_all_metrics(y_val, p_val_raw),
            "temp_scaled": eval_all_metrics(y_val, p_val_temp),
            "platt": eval_all_metrics(y_val, p_val_platt),
            "isotonic": eval_all_metrics(y_val, p_val_iso),
        },
        "v2_test_diagnostic": {
            "raw": eval_all_metrics(y_test, p_test_raw),
            "temp_scaled": eval_all_metrics(y_test, p_test_temp),
            "platt": eval_all_metrics(y_test, p_test_platt),
            "isotonic": eval_all_metrics(y_test, p_test_iso),
        },
        "wilddeepfake_unseen": {
            "legacy_prod_raw": eval_all_metrics(y_wd, p_wd_prod_raw),
            "exp_c_raw": eval_all_metrics(y_wd, p_wd_expc_raw),
            "exp_c_temp_scaled": eval_all_metrics(y_wd, p_wd_temp),
            "exp_c_platt": eval_all_metrics(y_wd, p_wd_platt),
            "exp_c_isotonic": eval_all_metrics(y_wd, p_wd_iso),
        },
        "uncertainty_band_sweep_temp_scaled": sweep,
        "runtime_seconds": round(time.perf_counter() - t0, 1),
    }

    with open(OUT_DIR / "calibration_phase5.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("[4/4] Saving reliability diagrams and WildDeepfake score histograms...")
    plot_reliability(
        [
            ("v2 val (n=1,000)", y_val, p_val_raw, p_val_temp),
            ("v2 test (n=1,000)", y_test, p_test_raw, p_test_temp),
            ("WildDeepfake UNSEEN (n=1,000)", y_wd, p_wd_expc_raw, p_wd_temp),
        ],
        OUT_DIR / "reliability_diagram.png",
    )
    plot_score_hists(y_wd, p_wd_prod_raw, p_wd_expc_raw, OUT_DIR / "wilddeepfake_score_hist.png")

    print("\n=== SUMMARY ===")
    print(f"Temperature T = {T:.4f} (T>1 means raw model was OVERCONFIDENT)")
    print(f"v2 val  raw  : Acc={report['v2_val']['raw']['accuracy']:.4f} AUC={report['v2_val']['raw']['roc_auc']:.4f} ECE={report['v2_val']['raw']['ece']:.4f} Brier={report['v2_val']['raw']['brier']:.4f} NLL={report['v2_val']['raw']['nll']:.4f}")
    print(f"v2 val  temp : Acc={report['v2_val']['temp_scaled']['accuracy']:.4f} AUC={report['v2_val']['temp_scaled']['roc_auc']:.4f} ECE={report['v2_val']['temp_scaled']['ece']:.4f} Brier={report['v2_val']['temp_scaled']['brier']:.4f} NLL={report['v2_val']['temp_scaled']['nll']:.4f}")
    print(f"v2 test raw  : Acc={report['v2_test_diagnostic']['raw']['accuracy']:.4f} AUC={report['v2_test_diagnostic']['raw']['roc_auc']:.4f} ECE={report['v2_test_diagnostic']['raw']['ece']:.4f} Brier={report['v2_test_diagnostic']['raw']['brier']:.4f} NLL={report['v2_test_diagnostic']['raw']['nll']:.4f}")
    print(f"v2 test temp : Acc={report['v2_test_diagnostic']['temp_scaled']['accuracy']:.4f} AUC={report['v2_test_diagnostic']['temp_scaled']['roc_auc']:.4f} ECE={report['v2_test_diagnostic']['temp_scaled']['ece']:.4f} Brier={report['v2_test_diagnostic']['temp_scaled']['brier']:.4f} NLL={report['v2_test_diagnostic']['temp_scaled']['nll']:.4f}")
    print("\n--- WILDDEEPFAKE (GENUINELY UNSEEN EXTERNAL, n=1,000) ---")
    for k, m in report["wilddeepfake_unseen"].items():
        print(f"  {k:20s}: Acc={m['accuracy']*100:5.2f}% Prec={m['precision']*100:5.2f}% Rec={m['recall']*100:5.2f}% F1={m['f1']:.4f} AUC={m['roc_auc']:.4f} FPR={m['fpr']*100:5.1f}% FNR={m['fnr']*100:5.1f}% ECE={m['ece']:.4f} NLL={m['nll']:.4f} HC-FP={m['hc_fp_ge_085']} HC-FN={m['hc_fn_le_015']}")
    print(f"\n[✓] Saved Phase 5 results to {OUT_DIR} in {report['runtime_seconds']}s")


if __name__ == "__main__":
    main()
