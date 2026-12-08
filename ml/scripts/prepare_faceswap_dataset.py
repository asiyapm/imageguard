"""
prepare_faceswap_dataset.py — Organizes FaceForensics++ & Celeb-DF frames into
video-disjoint, class-balanced train / val / test splits for ImageGuard.

WHY VIDEO-DISJOINT SPLITS:
Frames extracted from the same video clip share identity, lighting, and background.
Splitting randomly at the frame level leaks identical faces between train and test,
artificially inflating accuracy. Grouping by video ID guarantees zero overlap.

CLASS CONVENTION:
  REAL/ -> Genuine unmanipulated human faces (label 0)
  FAKE/ -> Face-swapped human faces from FF++ & Celeb-DF (label 1)
"""

import os
import re
import shutil
import random
from pathlib import Path
from collections import defaultdict

SEED = 42


def extract_video_id(filename: str) -> str:
    """Extracts source video identifier by stripping trailing frame suffix (_f123)."""
    stem = Path(filename).stem
    return re.sub(r"_f\d+$", "", stem)


def organize_dataset(base_dir: Path) -> None:
    src_root = base_dir / "frame_dataset_v3" / "frame_dataset_v3"
    if not src_root.is_dir():
        raise FileNotFoundError(f"Expected source folder not found: {src_root}")

    real_src = src_root / "real"
    fake_src = src_root / "fake"

    # Group files by (source_prefix, video_id)
    def group_by_video(folder: Path) -> dict[str, list[Path]]:
        groups = defaultdict(list)
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                vid = extract_video_id(p.name)
                groups[vid].append(p)
        return groups

    real_groups = group_by_video(real_src)
    fake_groups = group_by_video(fake_src)

    print(f"Found {len(real_groups)} real video groups ({sum(len(v) for v in real_groups.values())} frames)")
    print(f"Found {len(fake_groups)} fake video groups ({sum(len(v) for v in fake_groups.values())} frames)")

    rng = random.Random(SEED)

    def split_groups(groups: dict[str, list[Path]], target_total: int):
        """Stratifies by dataset source (celeb vs ffpp) and splits 75/15/10 by video ID."""
        celeb_vids = [k for k in groups if k.startswith("celeb")]
        ffpp_vids = [k for k in groups if not k.startswith("celeb")]
        rng.shuffle(celeb_vids)
        rng.shuffle(ffpp_vids)

        def slice_list(vids):
            n = len(vids)
            n_train = int(n * 0.75)
            n_val = int(n * 0.15)
            return vids[:n_train], vids[n_train:n_train + n_val], vids[n_train + n_val:]

        c_tr, c_va, c_te = slice_list(celeb_vids)
        f_tr, f_va, f_te = slice_list(ffpp_vids)

        splits = {
            "train": [p for vid in (c_tr + f_tr) for p in groups[vid]],
            "val":   [p for vid in (c_va + f_va) for p in groups[vid]],
            "test":  [p for vid in (c_te + f_te) for p in groups[vid]],
        }

        # Trim proportionally to match balanced target_total across classes
        total_avail = sum(len(v) for v in splits.values())
        if total_avail > target_total:
            ratio = target_total / total_avail
            for k in splits:
                rng.shuffle(splits[k])
                splits[k] = splits[k][: max(1, int(len(splits[k]) * ratio))]
        return splits

    real_total = sum(len(v) for v in real_groups.values())
    fake_total = sum(len(v) for v in fake_groups.values())
    balanced_target = min(real_total, fake_total)

    real_splits = split_groups(real_groups, balanced_target)
    fake_splits = split_groups(fake_groups, balanced_target)

    # Create target directories and move files
    for split_name in ("train", "val", "test"):
        for cls_name, file_list in (("REAL", real_splits[split_name]), ("FAKE", fake_splits[split_name])):
            dest_dir = base_dir / split_name / cls_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            for src_file in file_list:
                shutil.move(str(src_file), str(dest_dir / src_file.name))
            print(f"  Moved {len(file_list):,} images -> {split_name}/{cls_name}")

    # Clean up leftover unmoved frames and nested directory
    leftover_dir = base_dir / "frame_dataset_v3"
    if leftover_dir.exists():
        shutil.rmtree(leftover_dir)
    print("[✓] Dataset organized cleanly into video-disjoint train / val / test splits.")


if __name__ == "__main__":
    data_root = Path(__file__).resolve().parent.parent / "data" / "faceswap"
    organize_dataset(data_root)
