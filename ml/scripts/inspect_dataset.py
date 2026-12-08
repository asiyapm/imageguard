"""
inspect_dataset.py — Inspect the ImageGuard Genuine vs Face-Swapped dataset.

Checks:
- Class balance (REAL vs FAKE across train, val, test)
- Image dimensions, formats, color modes
- Corrupt / unreadable files
- Saves a sample visual grid (ml/data/faceswap_sample_grid.png)
"""

from pathlib import Path
from collections import Counter
from typing import Any

from PIL import Image
import matplotlib
matplotlib.use("Agg")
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
        if img_path.name.startswith(".") or not img_path.is_file():
            continue

        stats["total"] += 1
        file_size = img_path.stat().st_size
        stats["min_size_bytes"] = min(stats["min_size_bytes"], file_size)
        stats["max_size_bytes"] = max(stats["max_size_bytes"], file_size)

        try:
            with Image.open(img_path) as img:
                img.verify()
            with Image.open(img_path) as img:
                stats["dimensions"][img.size] += 1
                stats["formats"][img.format or "UNKNOWN"] += 1
                stats["modes"][img.mode] += 1
        except Exception as e:
            stats["corrupt"].append((str(img_path.name), str(e)))

    return stats


def print_stats(name: str, stats: dict[str, Any]) -> None:
    """Pretty-print folder stats."""
    print(f"\n  {name}: {stats['total']:,} images")
    if stats["total"] == 0:
        return
    print(f"    Dimensions: {dict(stats['dimensions'])}")
    print(f"    Formats: {dict(stats['formats'])}")
    print(f"    Modes: {dict(stats['modes'])}")
    if stats["min_size_bytes"] != float("inf"):
        print(f"    File size range: {stats['min_size_bytes']:,} - {stats['max_size_bytes']:,} bytes")
    if stats["corrupt"]:
        print(f"    [!] CORRUPT FILES ({len(stats['corrupt'])}):")
        for fname, err in stats["corrupt"][:10]:
            print(f"      - {fname}: {err}")
    else:
        print("    [✓] No corrupt files found")


def save_sample_grid(data_dir: Path, output_path: Path) -> None:
    """Save a 4x5 grid showing sample REAL (Genuine) and FAKE (Face-Swapped) images."""
    fig, axes = plt.subplots(4, 5, figsize=(12, 10))
    fig.suptitle("ImageGuard Dataset — Genuine vs Face-Swapped Faces", fontsize=14, fontweight="bold")

    sections = [
        ("Train REAL (Genuine)", data_dir / "train" / "REAL"),
        ("Train FAKE (Face-Swapped)", data_dir / "train" / "FAKE"),
        ("Test REAL (Genuine)", data_dir / "test" / "REAL"),
        ("Test FAKE (Face-Swapped)", data_dir / "test" / "FAKE"),
    ]

    for row_idx, (title, folder) in enumerate(sections):
        files = sorted([f for f in folder.iterdir() if f.is_file() and not f.name.startswith(".")])[:5] if folder.is_dir() else []
        for col_idx in range(5):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx < len(files):
                with Image.open(files[col_idx]) as img:
                    ax.imshow(img.convert("RGB"))
                if col_idx == 0:
                    ax.set_title(title, fontsize=10, fontweight="bold", loc="left")

    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()
    print(f"[✓] Sample grid saved to: {output_path}")


def main() -> None:
    ml_dir = Path(__file__).resolve().parent.parent
    data_dir = ml_dir / "data" / "faceswap"

    print("=" * 60)
    print("ImageGuard Face-Swap Dataset Inspection")
    print("=" * 60)

    if not data_dir.is_dir():
        print(f"[!] Dataset directory not found at {data_dir}")
        return

    all_stats = {}
    for split in ["train", "val", "test"]:
        for cls in ["REAL", "FAKE"]:
            key = f"{split}/{cls}"
            stats = inspect_folder(data_dir / split / cls)
            all_stats[key] = stats
            print_stats(key, stats)

    total = sum(s["total"] for s in all_stats.values())
    total_corrupt = sum(len(s["corrupt"]) for s in all_stats.values())
    print("\n" + "-" * 60)
    print(f"Total verified images: {total:,} | Corrupt: {total_corrupt}")
    save_sample_grid(data_dir, ml_dir / "data" / "faceswap_sample_grid.png")


if __name__ == "__main__":
    main()
