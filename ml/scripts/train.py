"""
train.py — Training Script for ImageGuard MobileNetV2 Classifier.

Runs transfer learning training on the CIFAKE dataset:
- Stage 1: Feature Extraction (Frozen MobileNetV2 Base, trains Head)
- Optional Stage 2: Fine-tuning top 20 layers with small learning rate
- Callbacks: ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
- Artifacts saved:
    - ml/saved_models/imageguard_model.keras (best model weights)
    - ml/saved_models/training_curves.png (loss, accuracy, precision, recall)
    - ml/saved_models/training_history.json (numerical epoch metrics)
    - ml/saved_models/model_config.json (provenance & preprocessing metadata)

Can be executed locally (CPU) or on Google Colab / Kaggle (GPU).
"""

import os
import sys
import json
import random
import argparse
from pathlib import Path

# Fixed seed for reproducibility across all random sources
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)

import numpy as np
np.random.seed(SEED)

import tensorflow as tf
tf.random.set_seed(SEED)

# Non-interactive matplotlib backend for headless execution
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure local script imports work
current_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(current_dir))

from model import build_model, unfreeze_for_finetuning
from data_pipeline import (
    load_train_val_datasets,
    get_preprocessing_config,
    IMG_SIZE,
    BATCH_SIZE,
)


def set_reproducibility():
    """Configures deterministic execution where possible."""
    os.environ["TF_DETERMINISTIC_OPS"] = "1"


def plot_and_save_curves(history_dict: dict, output_path: Path):
    """Generates a 2x2 subplot of training vs validation curves."""
    epochs_range = range(1, len(history_dict["loss"]) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("ImageGuard — MobileNetV2 Training History", fontsize=16, fontweight="bold")

    metrics_map = [
        ("loss", "Loss", axes[0, 0]),
        ("accuracy", "Binary Accuracy", axes[0, 1]),
        ("precision", "Precision (Fake)", axes[1, 0]),
        ("recall", "Recall (Fake)", axes[1, 1]),
    ]

    for key, title, ax in metrics_map:
        if key in history_dict:
            ax.plot(epochs_range, history_dict[key], "b-o", label=f"Train {title}", linewidth=2)
            val_key = f"val_{key}"
            if val_key in history_dict:
                ax.plot(epochs_range, history_dict[val_key], "r--s", label=f"Val {title}", linewidth=2)
            ax.set_title(title, fontsize=12, fontweight="bold")
            ax.set_xlabel("Epoch", fontsize=10)
            ax.set_ylabel(title, fontsize=10)
            ax.grid(True, linestyle="--", alpha=0.6)
            ax.legend(loc="best")

    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()
    print(f"[✓] Training curves saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Train ImageGuard Classifier")
    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(current_dir.parent / "data" / "cifake"),
        help="Path to CIFAKE root folder (containing train/ and test/)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(current_dir.parent / "saved_models"),
        help="Output folder to store saved model and metrics",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Max epochs for Stage 1")
    parser.add_argument("--finetune_epochs", type=int, default=5, help="Epochs for Stage 2 fine-tuning")
    parser.add_argument("--enable_finetuning", action="store_true", help="Enable Stage 2 fine-tuning")
    parser.add_argument("--max_batches", type=int, default=None, help="Optional limit on batches per epoch for fast verification")
    args = parser.parse_args()

    set_reproducibility()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("IMAGEGUARD — MOBILENETV2 TRAINING PIPELINE")
    print(f"TensorFlow Version: {tf.__version__}")
    print(f"GPU Available: {bool(tf.config.list_physical_devices('GPU'))}")
    print(f"Data Directory: {data_dir}")
    print(f"Output Directory: {output_dir}")
    print("=" * 60)

    if not (data_dir / "train").is_dir():
        print(f"[✗] Error: Training data not found at {data_dir / 'train'}")
        sys.exit(1)

    # 1. Load Data Pipelines
    print("\n[1/4] Loading and preparing tf.data pipelines...")
    train_ds, val_ds = load_train_val_datasets(data_dir)
    if args.max_batches:
        print(f"[i] Subsetting to {args.max_batches} batches for fast training verification...")
        train_ds = train_ds.take(args.max_batches)
        val_ds = val_ds.take(max(1, args.max_batches // 4))

    # 2. Build Model
    print("\n[2/4] Building MobileNetV2 with frozen base...")
    model = build_model(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3), dropout_rate=0.5, learning_rate=1e-3)
    model.summary()

    # 3. Callbacks
    best_model_path = output_dir / "imageguard_model.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    # 4. Stage 1: Feature Extraction
    print(f"\n[3/4] Starting Stage 1 Training (Frozen Base, Max {args.epochs} epochs)...")
    history_stage1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    combined_history = {k: [float(v) for v in vals] for k, vals in history_stage1.history.items()}

    # Optional Stage 2: Fine-Tuning
    if args.enable_finetuning:
        print(f"\n[Optional] Starting Stage 2 Fine-Tuning ({args.finetune_epochs} epochs)...")
        model = unfreeze_for_finetuning(model, unfreeze_layers=20, finetune_learning_rate=1e-5)
        initial_epoch = len(history_stage1.history["loss"])
        history_stage2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=initial_epoch + args.finetune_epochs,
            initial_epoch=initial_epoch,
            callbacks=callbacks,
            verbose=1,
        )
        for k, vals in history_stage2.history.items():
            if k in combined_history:
                combined_history[k].extend([float(v) for v in vals])
            else:
                combined_history[k] = [float(v) for v in vals]

    # 5. Save History & Visualizations
    print("\n[4/4] Saving training artifacts...")
    history_file = output_dir / "training_history.json"
    with open(history_file, "w", encoding="utf-8") as f:
        json.dump(combined_history, f, indent=2)
    print(f"[✓] Training history saved: {history_file}")

    curves_file = output_dir / "training_curves.png"
    plot_and_save_curves(combined_history, curves_file)

    # Save Preprocessing & Model Configuration
    config = get_preprocessing_config()
    config["architecture"] = {
        "base_model": "MobileNetV2",
        "weights": "imagenet",
        "pooling": "GlobalAveragePooling2D",
        "dropout_rate": 0.5,
        "output_activation": "sigmoid",
        "loss": "BinaryCrossentropy",
    }
    config_file = output_dir / "model_config.json"
    with open(config_file, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f"[✓] Model config saved: {config_file}")

    print("\n" + "=" * 60)
    print("TRAINING STAGE COMPLETE")
    print(f"Final Model: {best_model_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
