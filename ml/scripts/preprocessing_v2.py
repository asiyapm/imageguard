"""
preprocessing_v2.py — Canonical Preprocessing & Configurable Robustness Augmentation (Phase 4A).

NEW standalone module for v2 controlled experiments.
Does NOT modify existing production ml/scripts/inference.py or ml/scripts/data_pipeline.py.

DESIGN INVARIANTS:
1. ONE canonical deterministic preprocessing function for BOTH eval and training (after augmentation):
   - Convert to RGB
   - Resize to (224, 224) using bilinear interpolation
   - Float32 cast
   - MobileNetV2 preprocess_input: [0, 255] -> [-1.0, +1.0] (applied EXACTLY ONCE)
2. Configurable training-only robustness augmentation applied EQUIVALENTLY to both classes & sources:
   - Horizontal flip
   - Random scale/resize jitter
   - Mild Gaussian blur (preserves swap boundary artifacts while breaking blur shortcuts)
   - Random brightness, contrast, and saturation jitter
   - Random JPEG recompression (q=30..95)
   Disabled completely for validation, testing, and inference.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Any, Tuple
import io
import os

if "KERAS_HOME" not in os.environ:
    _local_keras = Path(__file__).resolve().parent.parent.parent / ".keras"
    if _local_keras.is_dir():
        os.environ["KERAS_HOME"] = str(_local_keras)

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

IMG_SIZE: Tuple[int, int] = (224, 224)


@dataclass
class AugmentationConfig:
    enabled: bool = False
    horizontal_flip: bool = True
    jpeg_prob: float = 0.50
    jpeg_quality_min: int = 30
    jpeg_quality_max: int = 95
    blur_prob: float = 0.25
    blur_radius_max: float = 1.2
    brightness_delta: float = 0.15
    contrast_delta: float = 0.15
    saturation_delta: float = 0.15
    scale_crop_prob: float = 0.30
    scale_crop_min: float = 0.85

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def canonical_preprocess_pil(
    pil_img: Image.Image,
    target_size: Tuple[int, int] = IMG_SIZE,
) -> np.ndarray:
    """Canonical deterministic preprocessing: RGB -> bilinear resize -> float32 -> [-1, 1]."""
    rgb = pil_img.convert("RGB")
    resized = rgb.resize(target_size, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    return preprocess_input(arr.copy())


def canonical_preprocess_tf(image: tf.Tensor, target_size: Tuple[int, int] = IMG_SIZE) -> tf.Tensor:
    """TensorFlow equivalent of canonical_preprocess_pil for tf.data pipelines."""
    img = tf.image.resize(image, target_size, method="bilinear")
    return preprocess_input(tf.cast(img, tf.float32))


def apply_training_augmentation_pil(
    pil_img: Image.Image,
    cfg: AugmentationConfig,
    rng: np.random.Generator,
) -> Image.Image:
    """Applies identical training-only robustness augmentation to REAL and FAKE alike."""
    if not cfg.enabled:
        return pil_img

    img = pil_img.convert("RGB")

    # 1. Horizontal flip
    if cfg.horizontal_flip and rng.random() < 0.5:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    # 2. Random scale/crop jitter (resizes back later in canonical_preprocess_pil)
    if rng.random() < cfg.scale_crop_prob:
        w, h = img.size
        scale = float(rng.uniform(cfg.scale_crop_min, 1.0))
        nw, nh = max(32, int(w * scale)), max(32, int(h * scale))
        x0 = int(rng.integers(0, max(1, w - nw + 1)))
        y0 = int(rng.integers(0, max(1, h - nh + 1)))
        img = img.crop((x0, y0, x0 + nw, y0 + nh))

    # 3. Mild brightness / contrast / saturation jitter
    if cfg.brightness_delta > 0:
        img = ImageEnhance.Brightness(img).enhance(float(rng.uniform(1.0 - cfg.brightness_delta, 1.0 + cfg.brightness_delta)))
    if cfg.contrast_delta > 0:
        img = ImageEnhance.Contrast(img).enhance(float(rng.uniform(1.0 - cfg.contrast_delta, 1.0 + cfg.contrast_delta)))
    if cfg.saturation_delta > 0:
        img = ImageEnhance.Color(img).enhance(float(rng.uniform(1.0 - cfg.saturation_delta, 1.0 + cfg.saturation_delta)))

    # 4. Mild Gaussian blur
    if rng.random() < cfg.blur_prob:
        radius = float(rng.uniform(0.2, cfg.blur_radius_max))
        img = img.filter(ImageFilter.GaussianBlur(radius=radius))

    # 5. Random JPEG recompression (q=30..95)
    if rng.random() < cfg.jpeg_prob:
        q = int(rng.integers(cfg.jpeg_quality_min, cfg.jpeg_quality_max + 1))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")

    return img


def get_preprocessing_v2_spec(aug_cfg: AugmentationConfig) -> Dict[str, Any]:
    return {
        "schema_version": "2.0",
        "target_size": list(IMG_SIZE),
        "color_mode": "RGB",
        "resize_interpolation": "bilinear",
        "normalization": "mobilenet_v2_preprocess_input_minus1_to_1",
        "applied_once_external": True,
        "training_augmentation": aug_cfg.to_dict(),
    }
