"""
verify_v2_manifests.py — Programmatic Split-Isolation Verifier for v2 Manifests.

Verifies on ml/data/manifests/v2/manifest_v2_splits.csv:
1. Zero exact SHA256 duplicates across train/val/test.
2. Zero video_id overlaps across train/val/test.
3. Zero target_id or donor_id overlaps across train/val/test (for identity_verified == true).
4. Zero cross-class conflicting SHA256 hashes.
5. For Experiment D (v2_split_exp_d_no_dfd), verifies zero DFD rows appear in train or val.
Exits with code 0 only if ALL isolation invariants pass.
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MANIFEST_PATH = PROJECT_ROOT / "ml" / "data" / "manifests" / "v2" / "manifest_v2_splits.csv"
ALL_MANIFEST_PATH = PROJECT_ROOT / "ml" / "data" / "manifests" / "v2" / "manifest_v2_all.csv"


def main():
    if not MANIFEST_PATH.is_file():
        print(f"[✗] Missing manifest: {MANIFEST_PATH}")
        sys.exit(1)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    sha_splits = defaultdict(set)
    sha_labels = defaultdict(set)
    vid_splits = defaultdict(set)
    id_splits = defaultdict(set)

    for r in rows:
        sp = r["v2_split"]
        sha_splits[r["sha256"]].add(sp)
        sha_labels[r["sha256"]].add(r["binary_label"])
        vid_splits[r["video_id"]].add(sp)
        if r["identity_verified"] == "true":
            if r["target_id"]:
                id_splits[r["target_id"]].add(sp)
            if r["donor_id"]:
                id_splits[r["donor_id"]].add(sp)

    # Also verify Experiment D holdout
    with open(ALL_MANIFEST_PATH, "r", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    dfd_in_train_or_val = sum(
        1 for r in all_rows
        if r["sub_source"] == "dfd" and r["v2_split_exp_d_no_dfd"] in ("train", "val")
    )

    checks = {
        "total_active_rows": len(rows),
        "cross_split_sha256_overlaps": sum(1 for s in sha_splits.values() if len(s) > 1),
        "cross_class_sha256_conflicts": sum(1 for s in sha_labels.values() if len(s) > 1),
        "cross_split_video_id_overlaps": sum(1 for s in vid_splits.values() if len(s) > 1),
        "cross_split_verified_id_overlaps": sum(1 for s in id_splits.values() if len(s) > 1),
        "exp_d_dfd_rows_in_train_or_val": dfd_in_train_or_val,
    }
    print(json.dumps(checks, indent=2))

    failures = [k for k, v in checks.items() if k != "total_active_rows" and v != 0]
    if failures:
        print(f"[✗] ISOLATION CHECK FAILED: {failures}")
        sys.exit(1)

    print("[✓] ALL v2 split-isolation invariants PASSED (0 overlaps).")


if __name__ == "__main__":
    main()
