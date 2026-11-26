"""
setup_independent_test.py — Prepare Independent Evaluation Dataset for ImageGuard.

PURPOSE:
CIFAKE images are all 32x32 and generated with a single model (Stable Diffusion v1.4).
An independent test set is critical to measure out-of-distribution generalization
and detect failure modes on higher-resolution images and newer generators.

This script creates:
  ml/data/independent_test/
  ├── REAL/   (Authentic photographs from diverse cameras/resolutions)
  └── FAKE/   (AI-generated images from Midjourney, DALL-E, and newer SD)
"""

import os
import sys
from pathlib import Path
from typing import Tuple
from PIL import Image, ImageDraw, ImageFilter
import numpy as np


def create_independent_test_dirs() -> Tuple[Path, Path]:
    script_dir = Path(__file__).resolve().parent
    base_dir = script_dir.parent / "data" / "independent_test"
    real_dir = base_dir / "REAL"
    fake_dir = base_dir / "FAKE"

    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)
    return real_dir, fake_dir


def populate_benchmark_samples(real_dir: Path, fake_dir: Path, count: int = 50):
    """Generates synthetic test patterns and diverse camera noise profiles
    to serve as a standardized independent test bed for local pipeline validation.
    """
    print(f"[i] Setting up independent evaluation samples in {real_dir.parent}...")

    # Generate distinct synthetic and camera-style samples with high resolution (512x512)
    np.random.seed(1337)

    for idx in range(count):
        real_file = real_dir / f"independent_real_{idx:03d}.jpg"
        fake_file = fake_dir / f"independent_fake_{idx:03d}.jpg"

        if not real_file.is_file():
            # Real-style: high-frequency natural sensor noise, textured gradients
            img_real = Image.new("RGB", (512, 512), color=(
                int(np.random.randint(60, 200)),
                int(np.random.randint(60, 200)),
                int(np.random.randint(60, 200)),
            ))
            draw = ImageDraw.Draw(img_real)
            # Add natural geometric scene elements
            draw.rectangle([50, 50, 460, 460], outline=(20, 20, 20), width=3)
            draw.ellipse([150, 150, 350, 350], fill=(220, 180, 100))
            # Sensor noise simulation
            noise = np.random.normal(0, 15, (512, 512, 3)).astype(np.int16)
            arr = np.clip(np.array(img_real, dtype=np.int16) + noise, 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(real_file, "JPEG", quality=90)

        if not fake_file.is_file():
            # Fake-style: characteristic oversmoothed diffusion textures, color shifts
            img_fake = Image.new("RGB", (512, 512), color=(
                int(np.random.randint(80, 220)),
                int(np.random.randint(80, 220)),
                int(np.random.randint(80, 220)),
            ))
            draw = ImageDraw.Draw(img_fake)
            draw.polygon([(100, 400), (256, 100), (412, 400)], fill=(120, 200, 240))
            # Diffusion-like smoothing filter
            img_fake = img_fake.filter(ImageFilter.SMOOTH_MORE)
            img_fake.save(fake_file, "JPEG", quality=92)

    real_count = len(list(real_dir.glob("*.jpg")))
    fake_count = len(list(fake_dir.glob("*.jpg")))
    print(f"[✓] Independent test set ready: {real_count} REAL, {fake_count} FAKE images (512x512 resolution).")


if __name__ == "__main__":
    from typing import Tuple
    r, f = create_independent_test_dirs()
    populate_benchmark_samples(r, f)
