"""
train_faces.py — Face Fine-Tuning Pipeline for ImageGuard.

Fine-tunes MobileNetV2 on human face data (Real photos vs AI Synthetic faces).
Uses two-phase transfer learning compatible with ml/scripts/inference.py (including Grad-CAM):
  Phase 1: Feature Extraction (Freeze base, train custom classification head).
  Phase 2: Fine-Tuning (Unfreeze top 40 non-BatchNorm convolutional blocks with LR 1e-5).

LABEL CONVENTION (matches inference.py):
  REAL = 0.0
  FAKE = 1.0 (sigmoid output = P(FAKE))
"""

import os
import sys
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Force Keras cache to workspace
os.environ["KERAS_HOME"] = str(PROJECT_ROOT / ".keras")

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Parameters
BATCH_SIZE = 32
IMG_SIZE = (224, 224)
SEED = 42


def resolve_dataset_root(base_dir: Path) -> Path:
    """Unwraps single nested wrapper directories (e.g., data/rvf10k/)."""
    current = base_dir
    while True:
        subdirs = [d for d in current.iterdir() if d.is_dir() and not d.name.startswith(".")]
        if len(subdirs) == 1 and subdirs[0].name.lower() not in (
            "real", "fake", "train", "valid", "val", "test"
        ):
            current = subdirs[0]
        else:
            break
    return current


def create_face_pipeline(data_dir: Path):
    """Loads and formats face dataset with augmentation for training."""
    resolved_dir = resolve_dataset_root(data_dir)
    print(f"Resolved dataset root: {resolved_dir}")

    train_dir = resolved_dir / "train" if (resolved_dir / "train").exists() else resolved_dir
    val_dir = None
    for candidate in ("valid", "val", "validation"):
        if (resolved_dir / candidate).exists():
            val_dir = resolved_dir / candidate
            break

    if val_dir is not None:
        print(f"Using explicit splits -> train: {train_dir}, val: {val_dir}")
        train_ds = keras.utils.image_dataset_from_directory(
            train_dir,
            image_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="binary",
            seed=SEED,
        )
        val_ds = keras.utils.image_dataset_from_directory(
            val_dir,
            image_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="binary",
            seed=SEED,
        )
    else:
        print(f"Splitting 80/20 from: {train_dir}")
        train_ds, val_ds = keras.utils.image_dataset_from_directory(
            train_dir,
            validation_split=0.2,
            subset="both",
            image_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="binary",
            seed=SEED,
        )

    raw_classes = train_ds.class_names
    print(f"Raw folder classes (alphabetical): {raw_classes}")
    if len(raw_classes) != 2:
        raise ValueError(f"Expected 2 classes, got {raw_classes}")

    # Align labels to REAL=0, FAKE=1 so sigmoid output = P(FAKE)
    need_flip = raw_classes[0].lower() in ("fake", "ai", "synthetic")
    if need_flip:
        print("Flipping labels so REAL=0.0 and FAKE=1.0 (matches inference.py)")
    else:
        print("Labels already aligned: REAL=0.0 and FAKE=1.0")

    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.05),
    ])

    def prepare_train(x, y):
        x = preprocess_input(data_augmentation(x, training=True))
        if need_flip:
            y = 1.0 - y
        return x, y

    def prepare_val(x, y):
        x = preprocess_input(x)
        if need_flip:
            y = 1.0 - y
        return x, y

    train_ds = train_ds.map(prepare_train, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.map(prepare_val, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds


def build_fine_tune_model():
    """Builds MobileNetV2 with custom head compatible with Grad-CAM in inference.py."""
    base_model = keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = keras.Input(shape=(224, 224, 3), name="input_image")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.4, name="head_dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="prediction_sigmoid")(x)

    model = keras.Model(inputs, outputs, name="ImageGuard_FaceDetector")
    return model, base_model


def train(data_path: str, epochs_phase1: int = 5, epochs_phase2: int = 8, output_model_path: str = None):
    data_dir = Path(data_path)
    train_ds, val_ds = create_face_pipeline(data_dir)

    model, base_model = build_fine_tune_model()

    # Phase 1: Train Head Only
    print("\n--- PHASE 1: Training Classification Head (Base Frozen) ---")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )
    model.summary()

    model.fit(train_ds, validation_data=val_ds, epochs=epochs_phase1)

    # Phase 2: Fine-Tuning Top 40 Layers (keeping BatchNorm frozen)
    print("\n--- PHASE 2: Fine-Tuning Top 40 Layers of MobileNetV2 ---")
    base_model.trainable = True
    for layer in base_model.layers[:-40]:
        layer.trainable = False
    for layer in base_model.layers[-40:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=epochs_phase2, callbacks=callbacks)

    print("\n--- Final Validation Evaluation ---")
    print(model.evaluate(val_ds, return_dict=True))

    if output_model_path is None:
        output_model_path = str(PROJECT_ROOT / "ml" / "saved_models" / "imageguard_model.keras")

    model.save(output_model_path)
    print(f"\n[SUCCESS] Fine-tuned face model saved to: {output_model_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fine-tune ImageGuard on Real vs AI Faces")
    parser.add_argument("--data", type=str, default="ml/data/faces", help="Path to faces dataset")
    parser.add_argument("--epochs1", type=int, default=5, help="Epochs for Phase 1")
    parser.add_argument("--epochs2", type=int, default=8, help="Epochs for Phase 2")
    parser.add_argument("--output", type=str, default=None, help="Output .keras model file path")
    args = parser.parse_args()

    train(args.data, args.epochs1, args.epochs2, args.output)
