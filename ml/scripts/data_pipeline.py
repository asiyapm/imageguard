"""
data_pipeline.py — Data loading and preprocessing for ImageGuard Face-Swap Detection.

Loads genuine vs face-swapped face datasets (FaceForensics++ & Celeb-DF frames)
for training, validation, and testing with identical MobileNetV2 preprocessing
as ml/scripts/inference.py.

CLASS MAPPING (explicit via class_names=['REAL', 'FAKE']):
  REAL = 0 -> Genuine Photo
  FAKE = 1 -> Face-Swapped Photo (sigmoid output = P(FACE-SWAPPED))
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

# ─── Constants ─────────────────────────────────────────────────────────────

IMG_HEIGHT: int = 224
IMG_WIDTH: int = 224
IMG_SIZE: tuple[int, int] = (IMG_HEIGHT, IMG_WIDTH)
BATCH_SIZE: int = 32
VALIDATION_SPLIT: float = 0.2
SEED: int = 42
AUTOTUNE: int = tf.data.AUTOTUNE

# Explicit class order: index 0 = REAL (Genuine), index 1 = FAKE (Face-Swapped)
CLASS_NAMES: list[str] = ["REAL", "FAKE"]


def preprocess_image(image: tf.Tensor) -> tf.Tensor:
    """Apply MobileNetV2 preprocessing: scales [0, 255] float32 -> [-1.0, 1.0]."""
    return preprocess_input(tf.cast(image, tf.float32))


def create_augmentation_layer() -> tf.keras.Sequential:
    """Data augmentation applied ONLY during training."""
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.10),
        tf.keras.layers.RandomContrast(0.10),
    ], name="data_augmentation")


def _load_split(split_dir: Path, shuffle: bool) -> tf.data.Dataset:
    """Loads a directory split with enforced REAL=0, FAKE=1 class order."""
    return tf.keras.utils.image_dataset_from_directory(
        split_dir,
        class_names=CLASS_NAMES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=shuffle,
        seed=SEED,
    )


def load_train_val_datasets(
    data_dir: str | Path,
) -> tuple[tf.data.Dataset, tf.data.Dataset]:
    """Loads training and validation datasets from face-swap dataset root.

    Uses explicit video-disjoint train/ and val/ folders when present.
    Falls back to a shuffled 80/20 split with matching seed if val/ is absent.
    """
    data_dir = Path(data_dir)
    train_path = data_dir / "train"
    val_path = data_dir / "val"

    if val_path.is_dir():
        train_ds = _load_split(train_path, shuffle=True)
        # Shuffle validation deterministically with SEED so any batch subset stays 50/50 class-balanced
        val_ds = _load_split(val_path, shuffle=True)
    else:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_path,
            class_names=CLASS_NAMES,
            validation_split=VALIDATION_SPLIT,
            subset="training",
            seed=SEED,
            image_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="int",
            shuffle=True,
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            train_path,
            class_names=CLASS_NAMES,
            validation_split=VALIDATION_SPLIT,
            subset="validation",
            seed=SEED,
            image_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="int",
            shuffle=True,
        )

    print(f"[i] Class mapping enforced: {train_ds.class_names} -> REAL=0, FAKE=1 (sigmoid = P(FAKE))")

    augmentation = create_augmentation_layer()
    train_ds = train_ds.map(
        lambda img, lbl: (preprocess_image(augmentation(img, training=True)), lbl),
        num_parallel_calls=AUTOTUNE,
    ).prefetch(AUTOTUNE)

    val_ds = val_ds.map(
        lambda img, lbl: (preprocess_image(img), lbl),
        num_parallel_calls=AUTOTUNE,
    ).prefetch(AUTOTUNE)

    return train_ds, val_ds


def load_test_dataset(data_dir: str | Path, shuffle: bool = False) -> tf.data.Dataset:
    """Loads the held-out face-swap test set with enforced REAL=0, FAKE=1 mapping."""
    data_dir = Path(data_dir)
    test_path = data_dir / "test"

    test_ds = _load_split(test_path, shuffle=shuffle)
    test_ds = test_ds.map(
        lambda img, lbl: (preprocess_image(img), lbl),
        num_parallel_calls=AUTOTUNE,
    ).prefetch(AUTOTUNE)

    return test_ds


def get_preprocessing_config() -> dict:
    """Returns preprocessing & label metadata saved alongside the trained model."""
    return {
        "task": "face_swap_detection",
        "img_height": IMG_HEIGHT,
        "img_width": IMG_WIDTH,
        "batch_size": BATCH_SIZE,
        "validation_split": VALIDATION_SPLIT,
        "seed": SEED,
        "class_names": CLASS_NAMES,
        "label_mapping": {"REAL": 0, "FAKE": 1},
        "display_labels": {
            "REAL": "GENUINE PHOTO",
            "FAKE": "FACE-SWAPPED PHOTO",
            "UNCERTAIN": "UNCERTAIN",
        },
        "preprocessing": "mobilenet_v2",
        "augmentation": {
            "horizontal_flip": True,
            "rotation": 0.05,
            "zoom": 0.10,
            "contrast": 0.10,
        },
    }
