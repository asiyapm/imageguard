"""
inspect_dataset.py — Inspect the CIFAKE dataset for quality issues.

WHAT IT CHECKS:
- Class balance (REAL vs FAKE in train and test)
- Image dimensions (should all be 32x32)
- Image formats (should be PNG)
- Corrupt / unreadable files
- Sample visualization (saves a grid image)

RUN:
    python ml/scripts/inspect_dataset.py

REQUIRES: Pillow, matplotlib, numpy
"""

import os
import sys
from pathlib import Path
from collections import Counter
from typing import Any

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend (works without display)
import matplotlib.pyplot as plt


def inspect_folder(folder: Path) -> dict[str, Any]:
    """Inspect all images in a folder. Returns stats dict."""
    stats: dict[str, Any] = {
        "total": 0,
        "dimensions": Counter(),
        "formats": Counter(),
        "modes": Counter(),
        "corrupt": [],
        "min_size_bytes": float("inf"),
        "max_size_bytes": 0,
    }

    if not folder.is_dir():
        print(f"  [!] Directory not found: {folder}")
        return stats

    for img_path in sorted(folder.iterdir()):
        if img_path.name.startswith("."):
            continue  # skip hidden files

        stats["total"] += 1
        file_size = img_path.stat().st_size
        stats["min_size_bytes"] = min(stats["min_size_bytes"], file_size)
        stats["max_size_bytes"] = max(stats["max_size_bytes"], file_size)

        try:
            with Image.open(img_path) as img:
                img.verify()  # Check for corruption

            # Re-open after verify (verify closes the file)
            with Image.open(img_path) as img:
                stats["dimensions"][img.size] += 1
                stats["formats"][img.format or "UNKNOWN"] += 1
                stats["modes"][img.mode] += 1

        except Exception as e:
            stats["corrupt"].append((str(img_path.name), str(e)))

    return stats


def print_stats(name: str, stats: dict[str, Any]) -> None:
    """Pretty-print folder stats."""
    print(f"\n  {name}: {stats['total']} images")

    if stats["total"] == 0:
        return

    # Dimensions
    print(f"    Dimensions: {dict(stats['dimensions'])}")
    if len(stats["dimensions"]) == 1:
        dim = list(stats["dimensions"].keys())[0]
        print(f"    ✓ All images are {dim[0]}x{dim[1]}")
    else:
        print(f"    ⚠ MIXED dimensions detected!")

    # Formats
    print(f"    Formats: {dict(stats['formats'])}")

    # Modes
    print(f"    Modes: {dict(stats['modes'])}")

    # Size
    if stats["min_size_bytes"] != float("inf"):
        print(f"    File size range: {stats['min_size_bytes']:,} – {stats['max_size_bytes']:,} bytes")

    # Corrupt
    if stats["corrupt"]:
        print(f"    ⚠ CORRUPT FILES ({len(stats['corrupt'])}):")
        for fname, err in stats["corrupt"][:10]:
            print(f"      - {fname}: {err}")
        if len(stats["corrupt"]) > 10:
            print(f"      ... and {len(stats['corrupt']) - 10} more")
    else:
        print(f"    ✓ No corrupt files found")


def save_sample_grid(data_dir: Path, output_path: Path) -> None:
    """Save a 4x5 grid showing sample REAL and FAKE images."""
    fig, axes = plt.subplots(4, 5, figsize=(12, 10))
    fig.suptitle("CIFAKE Dataset Samples", fontsize=14, fontweight="bold")

    sections = [
        ("Train REAL", data_dir / "train" / "REAL"),
        ("Train FAKE", data_dir / "train" / "FAKE"),
        ("Test REAL", data_dir / "test" / "REAL"),
        ("Test FAKE", data_dir / "test" / "FAKE"),
    ]

    for row_idx, (title, folder) in enumerate(sections):
        if not folder.is_dir():
            for col_idx in range(5):
                axes[row_idx, col_idx].text(0.5, 0.5, "Missing", ha="center", va="center")
                axes[row_idx, col_idx].set_axis_off()
            axes[row_idx, 0].set_ylabel(title, fontsize=10, fontweight="bold")
            continue

        images = sorted(folder.iterdir())[:5]
        for col_idx, img_path in enumerate(images):
            try:
                img = Image.open(img_path)
                axes[row_idx, col_idx].imshow(np.array(img))
            except Exception:
                axes[row_idx, col_idx].text(0.5, 0.5, "Error", ha="center", va="center")

            axes[row_idx, col_idx].set_axis_off()
            if col_idx == 0:
                axes[row_idx, col_idx].set_title(title, fontsize=9, fontweight="bold", loc="left")

    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches="tight")
    print(f"\n[✓] Sample grid saved to: {output_path}")
    plt.close()


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    ml_dir = script_dir.parent
    data_dir = ml_dir / "data" / "cifake"

    print("=" * 60)
    print("CIFAKE Dataset Inspection")
    print("=" * 60)

    if not data_dir.is_dir():
        print(f"\n[✗] Dataset not found at: {data_dir}")
        print("    Run download_cifake.py first.")
        sys.exit(1)

    # Inspect each subset
    all_stats: dict[str, dict[str, Any]] = {}
    for split in ["train", "test"]:
        print(f"\n{'─' * 40}")
        print(f"  Split: {split.upper()}")
        print(f"{'─' * 40}")

        for cls in ["REAL", "FAKE"]:
            folder = data_dir / split / cls
            stats = inspect_folder(folder)
            key = f"{split}/{cls}"
            all_stats[key] = stats
            print_stats(f"{split}/{cls}", stats)

    # Summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")

    total_train = sum(all_stats[k]["total"] for k in all_stats if k.startswith("train"))
    total_test = sum(all_stats[k]["total"] for k in all_stats if k.startswith("test"))
    total_corrupt = sum(len(all_stats[k]["corrupt"]) for k in all_stats)

    print(f"  Training set: {total_train:,} images")
    print(f"    - REAL: {all_stats.get('train/REAL', {}).get('total', 0):,}")
    print(f"    - FAKE: {all_stats.get('train/FAKE', {}).get('total', 0):,}")
    print(f"  Test set:     {total_test:,} images")
    print(f"    - REAL: {all_stats.get('test/REAL', {}).get('total', 0):,}")
    print(f"    - FAKE: {all_stats.get('test/FAKE', {}).get('total', 0):,}")
    print(f"  Total:        {total_train + total_test:,} images")
    print(f"  Corrupt:      {total_corrupt}")

    # Balance check
    train_real = all_stats.get("train/REAL", {}).get("total", 0)
    train_fake = all_stats.get("train/FAKE", {}).get("total", 0)
    if train_real > 0 and train_fake > 0:
        ratio = train_real / train_fake
        if 0.9 <= ratio <= 1.1:
            print(f"  Balance:      ✓ Balanced (ratio {ratio:.2f})")
        else:
            print(f"  Balance:      ⚠ Imbalanced (ratio {ratio:.2f})")

    # Save sample grid
    output_path = ml_dir / "data" / "cifake_sample_grid.png"
    save_sample_grid(data_dir, output_path)

    print(f"\n{'=' * 60}")
    if total_corrupt == 0:
        print("✓ Dataset is clean and ready for training.")
    else:
        print(f"⚠ Found {total_corrupt} corrupt file(s). Review and remove them.")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
