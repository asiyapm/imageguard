"""
data_pipeline.py — Data loading and preprocessing for ImageGuard.

This module creates the tf.data.Dataset pipelines for training, validation,
and test sets. It is used by both the training script AND the inference module
to ensure IDENTICAL preprocessing.

KEY DESIGN DECISIONS:
- Uses tf.keras.utils.image_dataset_from_directory for loading
- Validation is carved from training set (20%) with a fixed seed
- Augmentation is applied ONLY to training data
- Preprocessing uses MobileNetV2's preprocess_input (scales to [-1, 1])
- All images resized to 224x224 (MobileNetV2 input size)

LABEL MAPPING:
- Directory names are sorted alphabetically: FAKE=0, REAL=1
- We INVERT this so: REAL=0, FAKE=1 (sigmoid output = P(FAKE))
- This makes sigmoid interpretation intuitive: high = likely fake
"""

import os
from pathlib import Path

# Ensure KERAS_HOME points to local project workspace cache if not set
if "KERAS_HOME" not in os.environ:
    _local_keras = Path(__file__).resolve().parent.parent.parent / ".keras"
    if _local_keras.is_dir():
        os.environ["KERAS_HOME"] = str(_local_keras)

import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from pathlib import Path


# ─── Constants (save alongside model for reproducibility) ───────────────────

IMG_HEIGHT: int = 224
IMG_WIDTH: int = 224
IMG_SIZE: tuple[int, int] = (IMG_HEIGHT, IMG_WIDTH)
BATCH_SIZE: int = 32
VALIDATION_SPLIT: float = 0.2
SEED: int = 42
AUTOTUNE: int = tf.data.AUTOTUNE

# Class mapping — tf sorts directories alphabetically:
#   FAKE (index 0), REAL (index 1)
# We want: REAL=0, FAKE=1 (sigmoid output = P(FAKE))
# So we FLIP the labels.
CLASS_NAMES: list[str] = ["REAL", "FAKE"]


# ─── Preprocessing (shared between training and inference) ──────────────────

def preprocess_image(image: tf.Tensor) -> tf.Tensor:
    """Apply MobileNetV2 preprocessing: scales pixels from [0, 255] to [-1, 1].

    This function MUST be used identically in training and inference.
    MobileNetV2 was trained on ImageNet with this specific scaling.

    Args:
        image: A float32 tensor with pixel values in [0, 255].

    Returns:
        A float32 tensor with pixel values in [-1.0, 1.0].
    """
    return preprocess_input(image)


# ─── Augmentation (training only) ──────────────────────────────────────────

def create_augmentation_layer() -> tf.keras.Sequential:
    """Create a data augmentation pipeline.

    Applied ONLY to training data, NOT to validation or test.
    Each augmentation is random — the model sees different variations each epoch.

    Why these specific augmentations:
    - RandomFlip("horizontal"): Real photos can face either direction.
      We don't flip vertically because upside-down photos aren't realistic.
    - RandomRotation(0.04): Slight tilt (±15°). 0.04 = 4% of 360° ≈ 14.4°.
    - RandomZoom(0.1): ±10% zoom. Simulates different distances.
    - RandomBrightness(0.2): ±20% brightness. Simulates different lighting.
    """
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.04),   # ~±15 degrees
        tf.keras.layers.RandomZoom(0.1),         # ±10%
        tf.keras.layers.RandomBrightness(0.2),   # ±20%
    ], name="data_augmentation")


# ─── Label flipping utility ────────────────────────────────────────────────

def flip_labels(image: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Flip labels so FAKE=1 and REAL=0.

    tf.keras.utils.image_dataset_from_directory assigns labels alphabetically:
        FAKE → 0, REAL → 1

    We want the opposite (sigmoid output = probability of FAKE):
        REAL → 0, FAKE → 1

    So we flip: new_label = 1 - old_label
    """
    return image, 1 - label


# ─── Dataset Loaders ───────────────────────────────────────────────────────

def load_train_val_datasets(
    data_dir: str | Path,
) -> tuple[tf.data.Dataset, tf.data.Dataset]:
    """Load training and validation datasets from CIFAKE train/ folder.

    The train/ folder is split 80/20 using a fixed seed for reproducibility.
    Training data gets augmentation; validation data does not.

    Args:
        data_dir: Path to the CIFAKE root (contains train/ and test/ folders).

    Returns:
        (train_ds, val_ds) — preprocessed and batched tf.data.Datasets.
    """
    data_dir = Path(data_dir)
    train_path = data_dir / "train"

    # Load training split (80% of train/)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_path,
        validation_split=VALIDATION_SPLIT,
        subset="training",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",         # Integer labels (0 or 1)
        shuffle=True,
    )

    # Load validation split (20% of train/)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_path,
        validation_split=VALIDATION_SPLIT,
        subset="validation",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,            # Don't shuffle validation — deterministic evaluation
    )

    # Print the class names assigned by TF (should be ['FAKE', 'REAL'])
    print(f"[i] TF class order: {train_ds.class_names}")
    print(f"[i] After label flip: REAL=0, FAKE=1 (sigmoid = P(FAKE))")

    # Apply label flip
    train_ds = train_ds.map(flip_labels, num_parallel_calls=AUTOTUNE)
    val_ds = val_ds.map(flip_labels, num_parallel_calls=AUTOTUNE)

    # Create augmentation layer
    augmentation = create_augmentation_layer()

    # Apply augmentation to TRAINING ONLY, then preprocess both
    train_ds = train_ds.map(
        lambda img, lbl: (preprocess_image(augmentation(img, training=True)), lbl),
        num_parallel_calls=AUTOTUNE,
    )
    val_ds = val_ds.map(
        lambda img, lbl: (preprocess_image(img), lbl),
        num_parallel_calls=AUTOTUNE,
    )

    # Performance optimization: prefetch next batch while GPU processes current
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)

    return train_ds, val_ds


def load_test_dataset(data_dir: str | Path, shuffle: bool = True) -> tf.data.Dataset:
    """Load the CIFAKE test set.

    Args:
        data_dir: Path to the CIFAKE root (contains train/ and test/ folders).
        shuffle: Whether to shuffle. True by default with fixed seed to ensure
                 representative balance even if evaluating on a subset.

    Returns:
        A preprocessed and batched tf.data.Dataset.
    """
    data_dir = Path(data_dir)
    test_path = data_dir / "test"

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_path,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=shuffle,
        seed=SEED,
    )

    # Flip labels and preprocess (no augmentation)
    test_ds = test_ds.map(flip_labels, num_parallel_calls=AUTOTUNE)
    test_ds = test_ds.map(
        lambda img, lbl: (preprocess_image(img), lbl),
        num_parallel_calls=AUTOTUNE,
    )
    test_ds = test_ds.prefetch(AUTOTUNE)

    return test_ds


def load_independent_test_set(folder: str | Path) -> tf.data.Dataset:
    """Load an independent test set for generalization evaluation.

    Expected structure:
        folder/
        ├── REAL/   (real images)
        └── FAKE/   (fake images)

    Same preprocessing as CIFAKE test, no augmentation.

    Args:
        folder: Path to the independent test set root.

    Returns:
        A preprocessed and batched tf.data.Dataset.
    """
    folder = Path(folder)

    ds = tf.keras.utils.image_dataset_from_directory(
        folder,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,
    )

    # Flip labels and preprocess
    ds = ds.map(flip_labels, num_parallel_calls=AUTOTUNE)
    ds = ds.map(
        lambda img, lbl: (preprocess_image(img), lbl),
        num_parallel_calls=AUTOTUNE,
    )
    ds = ds.prefetch(AUTOTUNE)

    return ds


# ─── Config export (saved alongside model) ─────────────────────────────────

def get_preprocessing_config() -> dict:
    """Return the preprocessing config to save alongside the model.

    This config is loaded by the inference module to ensure the exact same
    preprocessing is applied at prediction time.
    """
    return {
        "img_height": IMG_HEIGHT,
        "img_width": IMG_WIDTH,
        "batch_size": BATCH_SIZE,
        "validation_split": VALIDATION_SPLIT,
        "seed": SEED,
        "class_names": CLASS_NAMES,         # ["REAL", "FAKE"]
        "label_mapping": {"REAL": 0, "FAKE": 1},
        "preprocessing": "mobilenet_v2",    # preprocess_input scales to [-1, 1]
        "augmentation": {
            "horizontal_flip": True,
            "rotation": 0.04,
            "zoom": 0.1,
            "brightness": 0.2,
        },
    }
