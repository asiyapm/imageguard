"""
evaluate.py — Face-Swap Model Evaluation & Threshold Tuning for ImageGuard.

Evaluates the trained MobileNetV2 classifier on:
1. Validation set (tunes the UNCERTAIN decision band [T_low, T_high]).
2. Held-out video-disjoint Face-Swap Test Set (FaceForensics++ & Celeb-DF frames).
3. Exports confusion_matrix.png, roc_curve.png, score_distribution.png,
   evaluation_metrics.json, and updates model_config.json thresholds.
"""

import os
import sys
import json
import argparse
from datetime import datetime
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

current_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(current_dir))

from data_pipeline import (
    load_train_val_datasets,
    load_test_dataset,
)


def compute_metrics(y_true: np.ndarray, y_pred_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    """Computes binary classification metrics at a given decision threshold."""
    y_pred_binary = (y_pred_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred_binary, labels=[0, 1])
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
    """Tunes [threshold_low, threshold_high] for the UNCERTAIN band on validation data."""
    best_t_low = 0.35
    best_t_high = 0.65
    best_decided_accuracy = 0.0
    sweep_results = []

    for delta in [0.05, 0.10, 0.15, 0.20]:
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

        if uncertain_rate <= 0.20 and decided_acc > best_decided_accuracy:
            best_decided_accuracy = decided_acc
            best_t_low = t_low
            best_t_high = t_high

    return best_t_low, best_t_high, {
        "sweep": sweep_results,
        "selected": {"low": best_t_low, "high": best_t_high},
    }


def plot_confusion_matrix(cm_dict: Dict[str, int], output_path: Path, title: str):
    """Plots and saves an annotated 2x2 confusion matrix."""
    cm = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])

    fig, ax = plt.subplots(figsize=(6, 5))
    cax = ax.matshow(cm, cmap=plt.cm.Blues, alpha=0.8)

    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            if i == 0 and j == 0:
                tag = "(TN - Genuine)"
            elif i == 0 and j == 1:
                tag = "(FP - False Alarm)"
            elif i == 1 and j == 0:
                tag = "(FN - Missed Swap)"
            else:
                tag = "(TP - Face-Swapped)"
            color = "white" if val > cm.max() / 2 else "black"
            ax.text(j, i, f"{val:,}\n{tag}", ha="center", va="center", color=color, fontsize=10, fontweight="bold")

    fig.colorbar(cax)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred GENUINE", "Pred FACE-SWAPPED"], fontsize=10)
    ax.set_yticklabels(["Actual GENUINE", "Actual FACE-SWAPPED"], fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()
    print(f"[✓] Confusion matrix saved: {output_path}")


def plot_roc_curve(y_true: np.ndarray, y_prob: np.ndarray, output_path: Path, dataset_name: str):
    """Plots and saves the ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--", label="Random Chance (AUC = 0.5000)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=11)
    plt.ylabel("True Positive Rate (Recall)", fontsize=11)
    plt.title(f"ROC Curve — {dataset_name}", fontsize=13, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="lower right", fontsize=11)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()
    print(f"[✓] ROC curve saved: {output_path}")


def plot_score_distribution(y_true: np.ndarray, y_prob: np.ndarray, output_path: Path, t_low: float, t_high: float):
    """Plots probability histogram separated by Genuine (0) vs Face-Swapped (1)."""
    plt.figure(figsize=(9, 6))
    plt.hist(y_prob[y_true == 0], bins=40, alpha=0.6, color="green", label="Actual GENUINE (Class 0)", density=True)
    plt.hist(y_prob[y_true == 1], bins=40, alpha=0.6, color="crimson", label="Actual FACE-SWAPPED (Class 1)", density=True)
    plt.axvline(t_low, color="black", linestyle="--", linewidth=1.5, label=f"Threshold Low ({t_low})")
    plt.axvline(t_high, color="black", linestyle=":", linewidth=1.5, label=f"Threshold High ({t_high})")
    plt.axvspan(t_low, t_high, color="yellow", alpha=0.15, label="UNCERTAIN Band")
    plt.xlabel("Predicted Probability P(FACE-SWAPPED)", fontsize=11)
    plt.ylabel("Density", fontsize=11)
    plt.title("Score Distribution & Decision Thresholds", fontsize=13, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper center", fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()
    print(f"[✓] Score distribution saved: {output_path}")


def collect_predictions(model: tf.keras.Model, dataset: tf.data.Dataset) -> Tuple[np.ndarray, np.ndarray]:
    """Runs batch inference over a tf.data.Dataset and returns (y_true, y_prob)."""
    y_true_list, y_prob_list = [], []
    for images, labels in dataset:
        preds = model.predict(images, verbose=0)
        y_true_list.append(labels.numpy())
        y_prob_list.append(preds)
    return np.concatenate(y_true_list, axis=0).flatten(), np.concatenate(y_prob_list, axis=0).flatten()


def main():
    parser = argparse.ArgumentParser(description="Evaluate ImageGuard Face-Swap Classifier")
    parser.add_argument(
        "--model_path",
        type=str,
        default=str(current_dir.parent / "saved_models" / "imageguard_model.keras"),
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(current_dir.parent / "data" / "faceswap"),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(current_dir.parent / "saved_models"),
    )
    parser.add_argument("--max_batches", type=int, default=None)
    args = parser.parse_args()

    model_path = Path(args.model_path)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("IMAGEGUARD — FACE-SWAP MODEL EVALUATION PIPELINE")
    print(f"Model Path: {model_path}")
    print(f"Test Path:  {data_dir / 'test'}")
    print("=" * 60)

    if not model_path.is_file():
        print(f"[✗] ERROR: Model file not found at {model_path}")
        sys.exit(1)

    model = tf.keras.models.load_model(str(model_path))

    print("\n[1/4] Evaluating validation set to tune UNCERTAIN thresholds...")
    _, val_ds = load_train_val_datasets(data_dir)
    if args.max_batches:
        val_ds = val_ds.take(args.max_batches)
    val_true, val_prob = collect_predictions(model, val_ds)
    t_low, t_high, threshold_info = tune_uncertain_thresholds(val_true, val_prob)
    print(f"[✓] Tuned Thresholds: GENUINE < {t_low} | UNCERTAIN [{t_low}, {t_high}] | FACE-SWAPPED > {t_high}")

    print("\n[2/4] Evaluating on held-out video-disjoint face-swap test set...")
    test_ds = load_test_dataset(data_dir, shuffle=False)
    if args.max_batches:
        test_ds = test_ds.take(args.max_batches)
    test_true, test_prob = collect_predictions(model, test_ds)

    test_metrics = compute_metrics(test_true, test_prob, threshold=0.5)
    print("\n--- FACE-SWAP TEST SET RESULTS (0.5 threshold) ---")
    print(f"Total Evaluated: {len(test_true):,}")
    print(f"Accuracy:  {test_metrics['accuracy'] * 100:.2f}%")
    print(f"Precision: {test_metrics['precision'] * 100:.2f}%")
    print(f"Recall:    {test_metrics['recall'] * 100:.2f}%")
    print(f"F1 Score:  {test_metrics['f1'] * 100:.2f}%")
    print(f"ROC AUC:   {test_metrics['auc']:.4f}")
    cm = test_metrics["confusion_matrix"]
    print(f"Confusion: TN={cm['tn']:,}, FP={cm['fp']:,}, FN={cm['fn']:,}, TP={cm['tp']:,}")

    # Also compute decided accuracy excluding UNCERTAIN band
    is_uncertain = (test_prob >= t_low) & (test_prob <= t_high)
    decided_mask = ~is_uncertain
    decided_acc = float(accuracy_score(test_true[decided_mask], (test_prob[decided_mask] >= 0.5).astype(int))) if np.any(decided_mask) else 0.0
    uncertain_rate = float(np.mean(is_uncertain))
    print(f"Uncertain Rate: {uncertain_rate * 100:.2f}% | Decided Accuracy: {decided_acc * 100:.2f}%")

    print("\n[3/4] Generating evaluation plots...")
    plot_confusion_matrix(cm, output_dir / "confusion_matrix.png", title="Face-Swap Test Set — Confusion Matrix")
    plot_roc_curve(test_true, test_prob, output_dir / "roc_curve.png", dataset_name="Face-Swap Test (FF++ & Celeb-DF)")
    plot_score_distribution(test_true, test_prob, output_dir / "score_distribution.png", t_low, t_high)

    print("\n[4/4] Saving evaluation metrics and updating model_config.json...")
    report = {
        "model_file": model_path.name,
        "task": "face_swap_detection",
        "dataset": "FF++ & Celeb-DF (Video-Disjoint Split)",
        "evaluation_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "thresholds": {
            "low": t_low,
            "high": t_high,
            "tuning_details": threshold_info,
        },
        "test_metrics": test_metrics,
        "decided_accuracy": round(decided_acc, 4),
        "uncertain_rate": round(uncertain_rate, 4),
    }
    report_path = output_dir / "evaluation_metrics.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    model_config_path = output_dir / "model_config.json"
    if model_config_path.is_file():
        with open(model_config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        cfg["thresholds"] = {"low": t_low, "high": t_high}
        with open(model_config_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        print(f"[✓] Updated thresholds in {model_config_path}")

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
