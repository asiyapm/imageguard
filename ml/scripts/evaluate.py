"""
evaluate.py — Comprehensive Model Evaluation & Threshold Tuning for ImageGuard.

EVALUATION METHODOLOGY:
1. Evaluates on the untouched CIFAKE test set (20,000 images).
2. Evaluates on the independent test set (GenImage subset) to measure the generalization gap.
3. Computes:
   - Binary Accuracy, Precision (FAKE), Recall (FAKE), F1 Score
   - Confusion Matrix (TN, FP, FN, TP)
   - ROC Curve & Area Under the Curve (AUC)
4. Tunes the UNCERTAIN threshold band [T_low, T_high] using validation data:
   - Goal: Minimize false alarms on decided predictions while keeping UNCERTAIN rate reasonable.
5. Saves visual charts:
   - ml/saved_models/confusion_matrix.png
   - ml/saved_models/roc_curve.png
   - ml/saved_models/score_distribution.png
6. Exports all metrics to ml/saved_models/evaluation_metrics.json
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure local script imports work
current_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(current_dir))

from data_pipeline import (
    load_train_val_datasets,
    load_test_dataset,
    load_independent_test_set,
)


def compute_metrics(y_true: np.ndarray, y_pred_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    """Computes binary classification metrics at a given decision threshold."""
    y_pred_binary = (y_pred_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred_binary)
    tn, fp, fn, tp = cm.ravel()

    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    roc_auc = float(auc(fpr, tpr))

    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true, y_pred_binary)),
        "precision": float(precision_score(y_true, y_pred_binary, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred_binary, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred_binary, zero_division=0)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "auc": roc_auc,
    }


def tune_uncertain_thresholds(
    val_y_true: np.ndarray,
    val_y_prob: np.ndarray,
) -> Tuple[float, float, Dict[str, Any]]:
    """Tunes the low and high thresholds for the UNCERTAIN zone using validation data.

    Sweeps candidate bands [0.5 - delta, 0.5 + delta] and chooses the band
    that maximizes decisive precision/recall while bounding uncertain rate <= 15%.
    """
    best_t_low = 0.35
    best_t_high = 0.65
    best_decided_accuracy = 0.0
    sweep_results = []

    for delta in [0.05, 0.10, 0.15, 0.20, 0.25]:
        t_low = round(0.5 - delta, 2)
        t_high = round(0.5 + delta, 2)

        is_uncertain = (val_y_prob >= t_low) & (val_y_prob <= t_high)
        uncertain_rate = float(np.mean(is_uncertain))

        decided_mask = ~is_uncertain
        if np.sum(decided_mask) == 0:
            continue

        decided_true = val_y_true[decided_mask]
        decided_prob = val_y_prob[decided_mask]
        decided_pred = (decided_prob >= 0.5).astype(int)
        decided_acc = float(accuracy_score(decided_true, decided_pred))

        sweep_results.append({
            "threshold_low": t_low,
            "threshold_high": t_high,
            "uncertain_rate": round(uncertain_rate, 4),
            "decided_accuracy": round(decided_acc, 4),
        })

        # Prefer high decisive accuracy with reasonable (<15%) uncertain rate
        if uncertain_rate <= 0.15 and decided_acc > best_decided_accuracy:
            best_decided_accuracy = decided_acc
            best_t_low = t_low
            best_t_high = t_high

    return best_t_low, best_t_high, {"sweep": sweep_results, "selected": {"low": best_t_low, "high": best_t_high}}


def plot_confusion_matrix(cm_dict: Dict[str, int], output_path: Path, title: str = "Confusion Matrix"):
    """Plots and saves an annotated 2x2 confusion matrix."""
    cm = np.array([
        [cm_dict["tn"], cm_dict["fp"]],
        [cm_dict["fn"], cm_dict["tp"]]
    ])

    fig, ax = plt.subplots(figsize=(6, 5))
    cax = ax.matshow(cm, cmap=plt.cm.Blues, alpha=0.8)

    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            label = f"{val:,}\n"
            if i == 0 and j == 0:
                label += "(TN)"
            elif i == 0 and j == 1:
                label += "(FP - False Alarm)"
            elif i == 1 and j == 0:
                label += "(FN - Missed Fake)"
            elif i == 1 and j == 1:
                label += "(TP)"
            color = "white" if val > cm.max() / 2 else "black"
            ax.text(j, i, label, ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    fig.colorbar(cax)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred REAL", "Pred FAKE"], fontsize=11)
    ax.set_yticklabels(["Actual REAL", "Actual FAKE"], fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()
    print(f"[✓] Confusion matrix plot saved: {output_path}")


def plot_roc_curve(y_true: np.ndarray, y_prob: np.ndarray, output_path: Path, dataset_name: str = "CIFAKE"):
    """Plots and saves the Receiver Operating Characteristic (ROC) curve."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--", label="Random Chance (AUC = 0.5000)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11)
    plt.title(f"ROC Curve — {dataset_name}", fontsize=13, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="lower right", fontsize=11)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()
    print(f"[✓] ROC curve plot saved: {output_path}")


def plot_score_distribution(y_true: np.ndarray, y_prob: np.ndarray, output_path: Path, t_low: float, t_high: float):
    """Plots probability histogram separated by actual class with threshold bands."""
    plt.figure(figsize=(9, 6))
    plt.hist(y_prob[y_true == 0], bins=50, alpha=0.6, color="green", label="Actual REAL (Class 0)", density=True)
    plt.hist(y_prob[y_true == 1], bins=50, alpha=0.6, color="crimson", label="Actual FAKE (Class 1)", density=True)

    plt.axvline(t_low, color="black", linestyle="--", linewidth=1.5, label=f"Threshold Low ({t_low})")
    plt.axvline(t_high, color="black", linestyle=":", linewidth=1.5, label=f"Threshold High ({t_high})")
    plt.axvspan(t_low, t_high, color="yellow", alpha=0.15, label="UNCERTAIN Band")

    plt.xlabel("Predicted Probability P(FAKE)", fontsize=11)
    plt.ylabel("Density", fontsize=11)
    plt.title("Score Distribution & Decision Thresholds", fontsize=13, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper center", fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()
    print(f"[✓] Score distribution plot saved: {output_path}")


def collect_predictions(model: tf.keras.Model, dataset: tf.data.Dataset) -> Tuple[np.ndarray, np.ndarray]:
    """Runs batch inference over a tf.data.Dataset and returns (y_true, y_prob)."""
    y_true_list = []
    y_prob_list = []

    for images, labels in dataset:
        preds = model.predict(images, verbose=0)
        y_true_list.append(labels.numpy())
        y_prob_list.append(preds)

    y_true = np.concatenate(y_true_list, axis=0).flatten()
    y_prob = np.concatenate(y_prob_list, axis=0).flatten()
    return y_true, y_prob


def main():
    parser = argparse.ArgumentParser(description="Evaluate ImageGuard Classifier")
    parser.add_argument(
        "--model_path",
        type=str,
        default=str(current_dir.parent / "saved_models" / "imageguard_model.keras"),
        help="Path to trained .keras model",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(current_dir.parent / "data" / "cifake"),
        help="Path to CIFAKE root folder",
    )
    parser.add_argument(
        "--independent_dir",
        type=str,
        default=str(current_dir.parent / "data" / "independent_test"),
        help="Path to independent test set folder",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(current_dir.parent / "saved_models"),
        help="Output folder for evaluation metrics and charts",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional max test samples to evaluate for quick checking",
    )
    args = parser.parse_args()

    model_path = Path(args.model_path)
    data_dir = Path(args.data_dir)
    independent_dir = Path(args.independent_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("IMAGEGUARD — MODEL EVALUATION PIPELINE")
    print(f"Model Path: {model_path}")
    print(f"CIFAKE Test Path: {data_dir / 'test'}")
    print("=" * 60)

    if not model_path.is_file():
        print(f"\n[✗] ERROR: Model file not found at {model_path}")
        print("    You must train the model or download the trained weights first.")
        sys.exit(1)

    print("\n[1/5] Loading trained model...")
    model = tf.keras.models.load_model(str(model_path))

    # 1. Evaluate on Validation Set for Threshold Tuning
    print("\n[2/5] Evaluating validation set to tune UNCERTAIN thresholds...")
    _, val_ds = load_train_val_datasets(data_dir)
    if args.max_samples:
        val_ds = val_ds.take(max(1, args.max_samples // 32))
    val_true, val_prob = collect_predictions(model, val_ds)

    t_low, t_high, threshold_info = tune_uncertain_thresholds(val_true, val_prob)
    print(f"[✓] Tuned Thresholds: REAL < {t_low} | UNCERTAIN [{t_low}, {t_high}] | FAKE > {t_high}")

    # 2. Evaluate on Untouched CIFAKE Test Set
    print("\n[3/5] Evaluating on untouched CIFAKE test set...")
    test_ds = load_test_dataset(data_dir)
    if args.max_samples:
        test_ds = test_ds.take(max(1, args.max_samples // 32))
    test_true, test_prob = collect_predictions(model, test_ds)

    cifake_metrics = compute_metrics(test_true, test_prob, threshold=0.5)
    print("\n--- CIFAKE TEST SET RESULTS (at 0.5 threshold) ---")
    print(f"Total Evaluated: {len(test_true):,}")
    print(f"Accuracy:  {cifake_metrics['accuracy'] * 100:.2f}%")
    print(f"Precision: {cifake_metrics['precision'] * 100:.2f}%")
    print(f"Recall:    {cifake_metrics['recall'] * 100:.2f}%")
    print(f"F1 Score:  {cifake_metrics['f1'] * 100:.2f}%")
    print(f"ROC AUC:   {cifake_metrics['auc']:.4f}")
    cm = cifake_metrics['confusion_matrix']
    print(f"Confusion: TN={cm['tn']:,}, FP={cm['fp']:,}, FN={cm['fn']:,}, TP={cm['tp']:,}")

    # Plot CIFAKE charts
    plot_confusion_matrix(cm, output_dir / "confusion_matrix.png", title="CIFAKE Test Set — Confusion Matrix")
    plot_roc_curve(test_true, test_prob, output_dir / "roc_curve.png", dataset_name="CIFAKE Test")
    plot_score_distribution(test_true, test_prob, output_dir / "score_distribution.png", t_low, t_high)

    # 3. Evaluate on Independent Test Set (Generalization)
    independent_metrics = None
    if (independent_dir / "REAL").is_dir() and (independent_dir / "FAKE").is_dir():
        print(f"\n[4/5] Evaluating on independent test set: {independent_dir}...")
        ind_ds = load_independent_test_set(independent_dir)
        ind_true, ind_prob = collect_predictions(model, ind_ds)
        independent_metrics = compute_metrics(ind_true, ind_prob, threshold=0.5)

        print("\n--- INDEPENDENT TEST SET RESULTS (Generalization Gap) ---")
        print(f"Total Evaluated: {len(ind_true):,}")
        print(f"Accuracy:  {independent_metrics['accuracy'] * 100:.2f}%")
        print(f"Precision: {independent_metrics['precision'] * 100:.2f}%")
        print(f"Recall:    {independent_metrics['recall'] * 100:.2f}%")
        print(f"F1 Score:  {independent_metrics['f1'] * 100:.2f}%")
        print(f"ROC AUC:   {independent_metrics['auc']:.4f}")
        ind_cm = independent_metrics['confusion_matrix']
        print(f"Confusion: TN={ind_cm['tn']:,}, FP={ind_cm['fp']:,}, FN={ind_cm['fn']:,}, TP={ind_cm['tp']:,}")
    else:
        print(f"\n[4/5] Independent test set not found at {independent_dir} (will record in report).")

    # 4. Save Combined Evaluation Metrics JSON
    print("\n[5/5] Exporting evaluation report...")
    report = {
        "model_file": str(model_path.name),
        "evaluation_timestamp": "2026-11-26",
        "thresholds": {
            "low": t_low,
            "high": t_high,
            "tuning_details": threshold_info,
        },
        "cifake_test_metrics": cifake_metrics,
        "independent_test_metrics": independent_metrics,
    }

    report_path = output_dir / "evaluation_metrics.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[✓] Evaluation metrics saved to: {report_path}")

    # Also update model_config.json with the tuned thresholds
    model_config_path = output_dir / "model_config.json"
    if model_config_path.is_file():
        try:
            with open(model_config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            cfg["thresholds"] = {"low": t_low, "high": t_high}
            with open(model_config_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2)
            print(f"[✓] Updated thresholds in {model_config_path}")
        except Exception as e:
            print(f"[!] Note: Could not update model_config: {e}")

    print("\n" + "=" * 60)
    print("EVALUATION STAGE COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
