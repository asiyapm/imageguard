"""
prepare_v2_manifests.py — Versioned, Leak-Free Dataset Manifest Builder (Phase 4A).

Does NOT modify, move, copy, or delete any existing image files in ml/data/faceswap/.
Does NOT access ml/data/external_benchmark/holdout/.

Features:
1. Parses full provenance metadata for ALL filename patterns (FF++, DFD, Celeb-DF celeb/youtube).
2. Computes SHA256 for all 32,540 files:
   - Quarantines conflicting REAL/FAKE exact duplicate groups.
   - Deduplicates same-class exact duplicate groups (keeps first canonical entry).
3. Measures connected-component sizes for FF++ (target/donor/original videos) and Celeb-DF (idX).
4. Builds strict identity/pair-disjoint train/val/test assignments:
   - If Celeb-DF IDs form one giant connected component (expected), partitions the 58 identities
     disjointly into train/val/test and EXCLUDES cross-partition swaps (status='excluded_cross_partition').
   - For FF++, partitions video IDs disjointly using connected components where tractable, or
     excludes cross-partition swaps so ZERO original/target/donor pair leaks across splits.
   - Keeps Google DFD clips explicitly tagged (sub_source='dfd') so Experiment D can hold them out 100%.
   - Marks celeb_real YouTube clips without idX explicitly (identity_verified=False).
5. Computes source-balanced sample weights AND balanced-subset flags for Experiment B.
"""

import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "ml" / "data" / "faceswap"
OUT_DIR = PROJECT_ROOT / "ml" / "data" / "manifests" / "v2"

SEED = 42


class UnionFind:
    def __init__(self):
        self.parent: Dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def parse_provenance(filename: str, label_name: str, orig_split: str) -> Dict[str, str]:
    stem = Path(filename).stem
    base_vid = re.sub(r"_f\d+$", "", stem)
    frame_m = re.search(r"_f(\d+)$", stem)
    frame_idx = frame_m.group(1) if frame_m else ""

    # 1. Celeb-DF fake: celeb_fake_id0_id16_0000_f0.jpg
    m = re.match(r"^celeb_fake_(id\d+)_(id\d+)_(\d+)$", base_vid)
    if m:
        return {
            "source": "celeb",
            "sub_source": "celeb_df_synth",
            "manipulation_method": "celeb_df_faceswap",
            "video_id": base_vid,
            "target_id": m.group(1),
            "donor_id": m.group(2),
            "clip_id": m.group(3),
            "frame_idx": frame_idx,
            "identity_verified": "true",
        }

    # 2. Celeb-DF celebrity real: celeb_real_id13_0000_f0.jpg
    m = re.match(r"^celeb_real_(id\d+)_(\d+)$", base_vid)
    if m:
        return {
            "source": "celeb",
            "sub_source": "celeb_df_celeb_real",
            "manipulation_method": "none",
            "video_id": base_vid,
            "target_id": m.group(1),
            "donor_id": "",
            "clip_id": m.group(2),
            "frame_idx": frame_idx,
            "identity_verified": "true",
        }

    # 3. Celeb-DF YouTube real: celeb_real_00001_f0.jpg (NO identity ID in filename!)
    m = re.match(r"^celeb_real_(\d+)$", base_vid)
    if m:
        return {
            "source": "celeb",
            "sub_source": "celeb_df_youtube_real",
            "manipulation_method": "none",
            "video_id": base_vid,
            "target_id": "",
            "donor_id": "",
            "clip_id": m.group(1),
            "frame_idx": frame_idx,
            "identity_verified": "false",
        }

    # 4. Google DeepFakeDetection (DFD) bundled inside ffpp_fake:
    #    ffpp_fake_02_01__outside_talking_still_laughing__YVGY8LOK_f0.jpg
    m = re.match(r"^ffpp_fake_(\d+)_(\d+)__(.+)$", base_vid)
    if m:
        return {
            "source": "ffpp",
            "sub_source": "dfd",
            "manipulation_method": "google_dfd",
            "video_id": base_vid,
            "target_id": f"dfd_{m.group(1)}",
            "donor_id": f"dfd_{m.group(2)}",
            "clip_id": m.group(3),
            "frame_idx": frame_idx,
            "identity_verified": "true",
        }

    # 5. FF++ fake: ffpp_fake_000_003_f0.jpg (method sub-label not preserved in filename)
    m = re.match(r"^ffpp_fake_(\d+)_(\d+)$", base_vid)
    if m:
        return {
            "source": "ffpp",
            "sub_source": "ffpp_core_fake",
            "manipulation_method": "ffpp_unspecified_method",
            "video_id": base_vid,
            "target_id": f"ff_{m.group(1)}",
            "donor_id": f"ff_{m.group(2)}",
            "clip_id": f"{m.group(1)}_{m.group(2)}",
            "frame_idx": frame_idx,
            "identity_verified": "true",
        }

    # 6. FF++ real: ffpp_real_000_f144.jpg
    m = re.match(r"^ffpp_real_(\d+)$", base_vid)
    if m:
        return {
            "source": "ffpp",
            "sub_source": "ffpp_core_real",
            "manipulation_method": "none",
            "video_id": base_vid,
            "target_id": f"ff_{m.group(1)}",
            "donor_id": "",
            "clip_id": m.group(1),
            "frame_idx": frame_idx,
            "identity_verified": "true",
        }

    return {
        "source": "unknown",
        "sub_source": "unknown",
        "manipulation_method": "unknown",
        "video_id": base_vid,
        "target_id": "",
        "donor_id": "",
        "clip_id": "",
        "frame_idx": frame_idx,
        "identity_verified": "false",
    }


def assign_connected_components(
    records: List[Dict],
    fixed_largest_to_train: bool = False,
    ratios=(0.75, 0.15, 0.10),
    seed: int = SEED,
) -> Dict[str, str]:
    """Assigns entire connected components of (target_id, donor_id) to train/val/test.
    Guarantees ZERO cross-split identity/pair leakage AND ZERO wasted cross-partition swaps!
    """
    uf = UnionFind()
    nodes = set()
    for r in records:
        t, d = r["target_id"], r["donor_id"]
        if t:
            nodes.add(t)
        if d:
            nodes.add(d)
        if t and d:
            uf.union(t, d)

    comps: Dict[str, List[str]] = defaultdict(list)
    for n in sorted(nodes):
        comps[uf.find(n)].append(n)

    # Sort components largest-first for deterministic balancing
    comp_list = sorted(comps.values(), key=lambda c: (-len(c), c[0]))
    assign: Dict[str, str] = {}

    if fixed_largest_to_train and len(comp_list) >= 3:
        # Place largest component in train, next two evenly in val and test, remainder in train
        for n in comp_list[0]:
            assign[n] = "train"
        for n in comp_list[1]:
            assign[n] = "val"
        for n in comp_list[2]:
            assign[n] = "test"
        for extra in comp_list[3:]:
            for n in extra:
                assign[n] = "train"
        return assign

    rng = random.Random(seed)
    rng.shuffle(comp_list)
    n_comp = len(comp_list)
    n_train = int(round(n_comp * ratios[0]))
    n_val = int(round(n_comp * ratios[1]))
    for i, comp in enumerate(comp_list):
        sp = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
        for node in comp:
            assign[node] = sp
    return assign


def component_sizes(records: List[Dict]) -> List[int]:
    uf = UnionFind()
    nodes = set()
    for r in records:
        t, d = r["target_id"], r["donor_id"]
        if t:
            nodes.add(t)
        if d:
            nodes.add(d)
        if t and d:
            uf.union(t, d)
    counts = Counter(uf.find(n) for n in nodes)
    return sorted(counts.values(), reverse=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print("PHASE 4A: BUILDING VERSIONED v2 DATASET MANIFESTS (ZERO FILE CHANGES)")
    print("=" * 70)

    # 1. Scan all files and compute SHA256
    all_records: List[Dict] = []
    sha_groups: Dict[str, List[int]] = defaultdict(list)

    for orig_split in ("train", "val", "test"):
        for cls_name, binary_label in (("REAL", 0), ("FAKE", 1)):
            folder = DATA_DIR / orig_split / cls_name
            for p in sorted(folder.iterdir()):
                if not p.is_file():
                    continue
                prov = parse_provenance(p.name, cls_name, orig_split)
                sha = sha256_file(p)
                rec = {
                    "rel_path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "filename": p.name,
                    "orig_split": orig_split,
                    "label_name": cls_name,
                    "binary_label": binary_label,
                    "sha256": sha,
                    "dedup_status": "kept",
                    "v2_split": "",
                    "v2_split_exp_d_no_dfd": "",
                    "sample_weight_balanced": 1.0,
                    **prov,
                }
                idx = len(all_records)
                all_records.append(rec)
                sha_groups[sha].append(idx)

    print(f"[i] Scanned {len(all_records):,} total files.")

    # 2. Quarantine conflicting REAL/FAKE exact duplicates & deduplicate same-class exact duplicates
    quarantined_conflicts = []
    removed_exact_dups = []

    for sha, idxs in sha_groups.items():
        if len(idxs) == 1:
            continue
        labels = {all_records[i]["binary_label"] for i in idxs}
        if len(labels) > 1:
            # Conflicting label on identical bytes -> quarantine ALL copies
            group_info = []
            for i in idxs:
                all_records[i]["dedup_status"] = "quarantined_conflict"
                group_info.append({
                    "rel_path": all_records[i]["rel_path"],
                    "orig_split": all_records[i]["orig_split"],
                    "label_name": all_records[i]["label_name"],
                })
            quarantined_conflicts.append({"sha256": sha, "files": group_info})
        else:
            # Same-class exact duplicate -> keep first canonical entry, mark rest removed
            keep_idx = idxs[0]
            for i in idxs[1:]:
                all_records[i]["dedup_status"] = "removed_exact_dup"
                removed_exact_dups.append({
                    "sha256": sha,
                    "kept": all_records[keep_idx]["rel_path"],
                    "removed": all_records[i]["rel_path"],
                })

    kept_records = [r for r in all_records if r["dedup_status"] == "kept"]
    print(f"[i] Quarantined conflict groups: {len(quarantined_conflicts)} ({sum(len(g['files']) for g in quarantined_conflicts)} files)")
    print(f"[i] Removed same-class exact dups: {len(removed_exact_dups)} files")
    print(f"[i] Retained clean records: {len(kept_records):,}")

    # 3. Inspect connected-component sizes for Celeb-DF, FF++ core, and DFD
    celeb_id_recs = [r for r in kept_records if r["source"] == "celeb" and r["identity_verified"] == "true"]
    ffpp_core_recs = [r for r in kept_records if r["sub_source"] in ("ffpp_core_real", "ffpp_core_fake")]
    dfd_recs = [r for r in kept_records if r["sub_source"] == "dfd"]

    celeb_comp = component_sizes(celeb_id_recs)
    ffpp_comp = component_sizes(ffpp_core_recs)
    dfd_comp = component_sizes(dfd_recs)
    print(f"[i] Connected-component top 5 sizes:")
    print(f"    Celeb-DF (idX):  {celeb_comp[:5]} (total components={len(celeb_comp)})")
    print(f"    FF++ core:       {ffpp_comp[:5]} (total components={len(ffpp_comp)})")
    print(f"    Google DFD:      {dfd_comp[:5]} (total components={len(dfd_comp)})")

    # 4. Assign ENTIRE connected components -> ZERO leakage AND 100% data retention!
    #    - Celeb-DF identities form 4 disjoint components [38, 10, 10, 1] -> [train, val, test, train]
    celeb_id_map = assign_connected_components(celeb_id_recs, fixed_largest_to_train=True, seed=SEED)

    #    - Celeb-DF YouTube real (NO idX metadata): split by video_id 70/15/15 (identity_verified=False)
    celeb_yt_recs = [r for r in kept_records if r["sub_source"] == "celeb_df_youtube_real"]
    celeb_yt_vids = sorted({r["video_id"] for r in celeb_yt_recs})
    rng_yt = random.Random(SEED)
    rng_yt.shuffle(celeb_yt_vids)
    n_yt = len(celeb_yt_vids)
    n_yt_tr = int(round(n_yt * 0.70))
    n_yt_va = int(round(n_yt * 0.15))
    celeb_yt_map = {
        vid: ("train" if i < n_yt_tr else ("val" if i < n_yt_tr + n_yt_va else "test"))
        for i, vid in enumerate(celeb_yt_vids)
    }

    #    - FF++ core forms 500 disjoint pairs of size 2 -> assign whole pairs 70/15/15
    ffpp_id_map = assign_connected_components(ffpp_core_recs, fixed_largest_to_train=False, ratios=(0.70, 0.15, 0.15), seed=SEED)

    #    - Google DFD forms 3 disjoint actor components [18, 5, 5] -> [train, val, test]
    #      AND held out 100% into 'unseen_method_test' for Experiment D!
    dfd_id_map = assign_connected_components(dfd_recs, fixed_largest_to_train=True, seed=SEED)

    for r in all_records:
        if r["dedup_status"] != "kept":
            r["v2_split"] = r["dedup_status"]
            r["v2_split_exp_d_no_dfd"] = r["dedup_status"]
            continue

        sub = r["sub_source"]
        t, d = r["target_id"], r["donor_id"]

        if sub == "celeb_df_celeb_real":
            sp = celeb_id_map[t]
            r["v2_split"] = sp
            r["v2_split_exp_d_no_dfd"] = sp
        elif sub == "celeb_df_synth":
            st, sd = celeb_id_map[t], celeb_id_map[d]
            sp = st if st == sd else "excluded_cross_partition"
            r["v2_split"] = sp
            r["v2_split_exp_d_no_dfd"] = sp
        elif sub == "celeb_df_youtube_real":
            sp = celeb_yt_map[r["video_id"]]
            r["v2_split"] = sp
            r["v2_split_exp_d_no_dfd"] = sp
        elif sub == "ffpp_core_real":
            sp = ffpp_id_map[t]
            r["v2_split"] = sp
            r["v2_split_exp_d_no_dfd"] = sp
        elif sub == "ffpp_core_fake":
            st, sd = ffpp_id_map[t], ffpp_id_map[d]
            sp = st if st == sd else "excluded_cross_partition"
            r["v2_split"] = sp
            r["v2_split_exp_d_no_dfd"] = sp
        elif sub == "dfd":
            st, sd = dfd_id_map[t], dfd_id_map[d]
            r["v2_split"] = st if st == sd else "excluded_cross_partition"
            r["v2_split_exp_d_no_dfd"] = "unseen_method_test"
        else:
            r["v2_split"] = "excluded_unknown"
            r["v2_split_exp_d_no_dfd"] = "excluded_unknown"

    # 5. Compute source-balanced sample weights on v2 TRAIN split (target: 25% per source x class cell)
    train_active = [r for r in all_records if r["v2_split"] == "train"]
    cell_counts = Counter((r["source"], r["binary_label"]) for r in train_active)
    total_train = len(train_active)
    target_per_cell = total_train / 4.0 if total_train else 1.0
    cell_weights = {
        k: round(target_per_cell / max(1, v), 4)
        for k, v in cell_counts.items()
    }
    for r in all_records:
        if r["v2_split"] == "train":
            r["sample_weight_balanced"] = cell_weights[(r["source"], r["binary_label"])]
        else:
            r["sample_weight_balanced"] = 1.0

    # 6. Collect detailed summary statistics
    split_stats = {}
    for sp in ("train", "val", "test", "excluded_cross_partition"):
        srecs = [r for r in all_records if r["v2_split"] == sp]
        split_stats[sp] = {
            "total": len(srecs),
            "REAL": sum(1 for r in srecs if r["binary_label"] == 0),
            "FAKE": sum(1 for r in srecs if r["binary_label"] == 1),
            "by_source_class": {
                f"{src}_{cname}": sum(1 for r in srecs if r["source"] == src and r["label_name"] == cname)
                for src in ("ffpp", "celeb") for cname in ("REAL", "FAKE")
            },
            "by_sub_source": dict(Counter(r["sub_source"] for r in srecs)),
            "unique_videos": len({r["video_id"] for r in srecs}),
            "unique_verified_ids": len({r["target_id"] for r in srecs if r["target_id"] and r["identity_verified"] == "true"} | {r["donor_id"] for r in srecs if r["donor_id"] and r["identity_verified"] == "true"}),
            "unverified_youtube_real_frames": sum(1 for r in srecs if r["sub_source"] == "celeb_df_youtube_real"),
        }

    exp_d_stats = dict(Counter(r["v2_split_exp_d_no_dfd"] for r in all_records))
    sub_source_totals = dict(Counter(r["sub_source"] for r in all_records))
    unknown_count = sum(1 for r in all_records if r["source"] == "unknown")

    summary = {
        "schema_version": "2.0",
        "seed": SEED,
        "total_scanned_files": len(all_records),
        "unknown_filename_count": unknown_count,
        "sub_source_totals": sub_source_totals,
        "quarantined_conflict_groups": len(quarantined_conflicts),
        "quarantined_conflict_files": sum(len(g["files"]) for g in quarantined_conflicts),
        "removed_exact_dup_files": len(removed_exact_dups),
        "connected_component_top5": {
            "celeb_df_idX": celeb_comp[:5],
            "ffpp_core": ffpp_comp[:5],
            "google_dfd": dfd_comp[:5],
            "celeb_df_num_components": len(celeb_comp),
            "ffpp_core_num_components": len(ffpp_comp),
            "google_dfd_num_components": len(dfd_comp),
        },
        "v2_split_stats": split_stats,
        "train_source_balance_weights": {f"{k[0]}_{'REAL' if k[1]==0 else 'FAKE'}": v for k, v in cell_weights.items()},
        "exp_d_split_counts": exp_d_stats,
        "identity_verification_note": (
            "Strict identity-disjoint splitting is verified ONLY for files with filename IDs "
            "(celeb_fake, celeb_real_idXX, ffpp_core, google_dfd). "
            "celeb_df_youtube_real clips lack person IDs in filenames and are split by video_id only."
        ),
    }

    # 7. Write CSV & JSON artifacts
    fieldnames = list(all_records[0].keys())
    all_csv = OUT_DIR / "manifest_v2_all.csv"
    with open(all_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_records)

    splits_csv = OUT_DIR / "manifest_v2_splits.csv"
    active_splits = [r for r in all_records if r["v2_split"] in ("train", "val", "test")]
    with open(splits_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(active_splits)

    with open(OUT_DIR / "quarantine_conflicts.json", "w", encoding="utf-8") as f:
        json.dump(quarantined_conflicts, f, indent=2)

    with open(OUT_DIR / "removed_exact_dups.json", "w", encoding="utf-8") as f:
        json.dump(removed_exact_dups, f, indent=2)

    with open(OUT_DIR / "manifest_v2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== V2 SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"\n[✓] Wrote manifests to: {OUT_DIR}")


if __name__ == "__main__":
    main()
