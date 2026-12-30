"""
phase3_dataset_audit.py — Read-only Dataset Quality, Leakage, Shortcut & Compression Audit.

Does NOT modify any existing code, datasets, thresholds, or model weights.
Does NOT access ml/data/external_benchmark/holdout/.
"""

import hashlib
import io
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ml" / "scripts"))

if "KERAS_HOME" not in os.environ:
    _local_keras = PROJECT_ROOT / ".keras"
    if _local_keras.is_dir():
        os.environ["KERAS_HOME"] = str(_local_keras)

import cv2
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from ml.scripts.inference import get_classifier


DATA_DIR = PROJECT_ROOT / "ml" / "data" / "faceswap"
MODEL_PATH = PROJECT_ROOT / "ml" / "saved_models" / "imageguard_model.keras"
OUT_DIR = PROJECT_ROOT / "ml" / "diagnostics" / "phase3_results"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def compute_dhash(pil_img: Image.Image, hash_size: int = 8) -> int:
    gray = pil_img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


def hamming_dist(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def parse_filename(name: str) -> Dict[str, str]:
    stem = Path(name).stem
    base_vid = re.sub(r"_f\d+$", "", stem)
    m_cf = re.match(r"^celeb_fake_(id\d+)_(id\d+)_(\d+)$", base_vid)
    if m_cf:
        return {
            "source": "celeb",
            "cls": "FAKE",
            "video_id": base_vid,
            "target_id": m_cf.group(1),
            "donor_id": m_cf.group(2),
            "clip_id": m_cf.group(3),
        }
    m_cr = re.match(r"^celeb_real_(\d+)$", base_vid)
    if m_cr:
        return {
            "source": "celeb",
            "cls": "REAL",
            "video_id": base_vid,
            "target_id": "",
            "donor_id": "",
            "clip_id": m_cr.group(1),
        }
    m_ff = re.match(r"^ffpp_fake_(\d+)_(\d+)$", base_vid)
    if m_ff:
        return {
            "source": "ffpp",
            "cls": "FAKE",
            "video_id": base_vid,
            "target_id": m_ff.group(1),
            "donor_id": m_ff.group(2),
            "clip_id": f"{m_ff.group(1)}_{m_ff.group(2)}",
        }
    m_fr = re.match(r"^ffpp_real_(\d+)$", base_vid)
    if m_fr:
        return {
            "source": "ffpp",
            "cls": "REAL",
            "video_id": base_vid,
            "target_id": m_fr.group(1),
            "donor_id": "",
            "clip_id": m_fr.group(1),
        }
    return {
        "source": "unknown",
        "cls": "unknown",
        "video_id": base_vid,
        "target_id": "",
        "donor_id": "",
        "clip_id": "",
    }


def audit_integrity_and_leakage() -> Dict:
    print("=" * 70)
    print("1. INTEGRITY, SOURCE BALANCE, VIDEO/IDENTITY/PAIR LEAKAGE & EXACT HASHES")
    print("=" * 70)

    split_counts = {}
    vid_splits = defaultdict(set)
    celeb_fake_id_splits = defaultdict(set)      # id -> splits (among celeb_fake)
    celeb_fake_target_splits = defaultdict(set)  # target id -> splits
    ffpp_real_target_splits = defaultdict(set)   # ffpp real vid -> splits
    ffpp_fake_target_splits = defaultdict(set)   # ffpp fake target -> splits
    ffpp_fake_donor_splits = defaultdict(set)    # ffpp fake donor -> splits
    unparsed = 0

    sha_to_locs = defaultdict(list)

    all_files = []  # (split, cls, source, path)
    for split in ("train", "val", "test"):
        split_counts[split] = {}
        for cls in ("REAL", "FAKE"):
            folder = DATA_DIR / split / cls
            files = sorted(folder.iterdir())
            src_counter = Counter()
            for p in files:
                meta = parse_filename(p.name)
                if meta["source"] == "unknown":
                    unparsed += 1
                src_counter[meta["source"]] += 1
                vid_splits[meta["video_id"]].add(split)
                all_files.append((split, cls, meta["source"], p))

                if meta["source"] == "celeb" and meta["cls"] == "FAKE":
                    celeb_fake_target_splits[meta["target_id"]].add(split)
                    celeb_fake_id_splits[meta["target_id"]].add(split)
                    celeb_fake_id_splits[meta["donor_id"]].add(split)
                elif meta["source"] == "ffpp" and meta["cls"] == "REAL":
                    ffpp_real_target_splits[meta["target_id"]].add(split)
                elif meta["source"] == "ffpp" and meta["cls"] == "FAKE":
                    ffpp_fake_target_splits[meta["target_id"]].add(split)
                    ffpp_fake_donor_splits[meta["donor_id"]].add(split)

                sha = file_sha256(p)
                sha_to_locs[sha].append((split, cls, p.name))

            split_counts[split][cls] = {
                "total": len(files),
                "by_source": dict(src_counter),
            }

    # Exact video_id overlap across splits
    cross_vid = {v: sorted(s) for v, s in vid_splits.items() if len(s) > 1}

    # Celeb-DF fake identity overlap across splits (target & donor IDs)
    celeb_target_overlap = sum(1 for s in celeb_fake_target_splits.values() if len(s) > 1)
    celeb_any_id_overlap = sum(1 for s in celeb_fake_id_splits.values() if len(s) > 1)
    celeb_train_test_target = sum(1 for s in celeb_fake_target_splits.values() if {"train", "test"}.issubset(s))
    celeb_train_test_any = sum(1 for s in celeb_fake_id_splits.values() if {"train", "test"}.issubset(s))

    # FF++ original/manipulated pair overlap (real video X in one split, fake X_Y or Y_X in another!)
    ffpp_real_ids = set(ffpp_real_target_splits.keys())
    ffpp_fake_t_ids = set(ffpp_fake_target_splits.keys())
    ffpp_fake_d_ids = set(ffpp_fake_donor_splits.keys())

    ffpp_real_fake_target_cross = 0
    ffpp_real_train_fake_test_target = 0
    ffpp_real_train_fake_test_donor = 0
    ffpp_real_any_pair_cross = 0
    for rid in ffpp_real_ids:
        rs = ffpp_real_target_splits[rid]
        fts = ffpp_fake_target_splits.get(rid, set())
        fds = ffpp_fake_donor_splits.get(rid, set())
        if fts and len(rs | fts) > 1:
            ffpp_real_fake_target_cross += 1
        if ("train" in rs and "test" in fts) or ("test" in rs and "train" in fts):
            ffpp_real_train_fake_test_target += 1
        if ("train" in rs and "test" in fds) or ("test" in rs and "train" in fds):
            ffpp_real_train_fake_test_donor += 1
        if (fts | fds) and len(rs | fts | fds) > 1:
            ffpp_real_any_pair_cross += 1

    # Exact duplicate SHA256
    dup_groups = {h: locs for h, locs in sha_to_locs.items() if len(locs) > 1}
    cross_split_dups = []
    cross_class_dups = []
    within_split_dups = 0
    for h, locs in dup_groups.items():
        splits = {x[0] for x in locs}
        classes = {x[1] for x in locs}
        if len(splits) > 1:
            cross_split_dups.append(locs)
        else:
            within_split_dups += 1
        if len(classes) > 1:
            cross_class_dups.append(locs)

    # Near-duplicate perceptual hash (dHash) on stratified subset across splits
    rng = random.Random(42)
    sample_for_dhash = []
    for split, cap in (("test", 1500), ("val", 1500), ("train", 2000)):
        pool = [x for x in all_files if x[0] == split]
        sample_for_dhash.extend(rng.sample(pool, min(cap, len(pool))))

    dhashes = []  # (split, cls, src, name, dhash)
    for split, cls, src, p in sample_for_dhash:
        with Image.open(p) as im:
            dhashes.append((split, cls, src, p.name, compute_dhash(im)))

    # Group by exact dHash (dist == 0) first, and check dist <= 2 across train/test using buckets
    exact_dhash_locs = defaultdict(list)
    for split, cls, src, name, dh in dhashes:
        exact_dhash_locs[dh].append((split, cls, src, name))
    cross_split_exact_dhash = sum(
        1 for locs in exact_dhash_locs.values() if len({x[0] for x in locs}) > 1
    )

    # Sample pairwise check for Hamming <= 4 between test and train (500 test x 500 train = 250k checks, <1s)
    test_dh = [x for x in dhashes if x[0] == "test"][:500]
    train_dh = [x for x in dhashes if x[0] == "train"][:500]
    near_pairs_le4 = 0
    near_pairs_le4_same_cls = 0
    for td in test_dh:
        for tr in train_dh:
            if hamming_dist(td[4], tr[4]) <= 4:
                near_pairs_le4 += 1
                if td[1] == tr[1]:
                    near_pairs_le4_same_cls += 1

    res = {
        "total_files": len(all_files),
        "unparsed_filenames": unparsed,
        "split_counts": split_counts,
        "unique_video_ids": len(vid_splits),
        "cross_split_video_id_overlaps": len(cross_vid),
        "celeb_fake_unique_target_ids": len(celeb_fake_target_splits),
        "celeb_fake_target_id_cross_split": celeb_target_overlap,
        "celeb_fake_target_id_train_test": celeb_train_test_target,
        "celeb_fake_unique_any_ids": len(celeb_fake_id_splits),
        "celeb_fake_any_id_cross_split": celeb_any_id_overlap,
        "celeb_fake_any_id_train_test": celeb_train_test_any,
        "ffpp_unique_real_video_ids": len(ffpp_real_ids),
        "ffpp_unique_fake_target_ids": len(ffpp_fake_t_ids),
        "ffpp_unique_fake_donor_ids": len(ffpp_fake_d_ids),
        "ffpp_real_fake_target_cross_split": ffpp_real_fake_target_cross,
        "ffpp_real_train_fake_test_target": ffpp_real_train_fake_test_target,
        "ffpp_real_train_fake_test_donor": ffpp_real_train_fake_test_donor,
        "ffpp_real_any_pair_cross_split": ffpp_real_any_pair_cross,
        "exact_sha256_duplicate_groups": len(dup_groups),
        "exact_sha256_cross_split_groups": len(cross_split_dups),
        "exact_sha256_cross_class_groups": len(cross_class_dups),
        "exact_sha256_within_split_groups": within_split_dups,
        "dhash_sample_size": len(dhashes),
        "dhash_exact_cross_split_groups": cross_split_exact_dhash,
        "dhash_near_le4_test500_vs_train500_pairs": near_pairs_le4,
        "dhash_near_le4_same_class_pairs": near_pairs_le4_same_cls,
    }
    print(json.dumps(res, indent=2))
    return res


def extract_image_stats(path: Path, cascade) -> Dict[str, float]:
    file_size = float(path.stat().st_size)
    with Image.open(path) as im:
        w, h = im.size
        q_tables = getattr(im, "quantization", None) or {}
        q_luma_mean = float(np.mean(q_tables[0])) if 0 in q_tables else -1.0
        q_chroma_mean = float(np.mean(q_tables[1])) if 1 in q_tables else -1.0
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32)

    r_mean, g_mean, b_mean = [float(rgb[:, :, c].mean()) for c in range(3)]
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    brightness = float(gray.mean())
    contrast = float(gray.std())

    hsv = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2HSV)
    sat_mean = float(hsv[:, :, 1].mean())

    # Center 60% vs outer 20% border luminance & variance
    ch, cw = int(h * 0.2), int(w * 0.2)
    center = gray[ch : h - ch, cw : w - cw]
    mask = np.ones((h, w), dtype=bool)
    mask[ch : h - ch, cw : w - cw] = False
    border = gray[mask]
    border_center_bright_diff = float(border.mean() - center.mean())
    border_std = float(border.std())

    # Sharpness (Laplacian variance)
    lap_var = float(cv2.Laplacian(gray.astype(np.uint8), cv2.CV_64F).var())

    # Frequency-domain high-freq energy ratio (radial FFT > 50% Nyquist)
    f = np.fft.fftshift(np.fft.fft2(gray))
    mag = np.abs(f) ** 2
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    rad = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_r = np.sqrt(cy**2 + cx**2)
    hf_ratio = float(mag[rad > 0.45 * max_r].sum() / max(1.0, mag.sum()))

    # Haar detection relative box area (no 0.75 skip — measure raw face framing!)
    faces = cascade.detectMultiScale(
        cv2.equalizeHist(gray.astype(np.uint8)),
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40),
    )
    if len(faces) > 0:
        _, _, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
        face_detected = 1.0
        face_area_ratio = float((fw * fh) / (w * h))
    else:
        face_detected = 0.0
        face_area_ratio = 0.0

    return {
        "width": float(w),
        "height": float(h),
        "file_size_bytes": file_size,
        "q_luma_mean": q_luma_mean,
        "q_chroma_mean": q_chroma_mean,
        "r_mean": r_mean,
        "g_mean": g_mean,
        "b_mean": b_mean,
        "brightness": brightness,
        "contrast": contrast,
        "sat_mean": sat_mean,
        "border_center_bright_diff": border_center_bright_diff,
        "border_std": border_std,
        "laplacian_var": lap_var,
        "fft_hf_ratio": hf_ratio,
        "face_detected": face_detected,
        "face_area_ratio": face_area_ratio,
    }


def audit_shortcuts(n_per_group: int = 200) -> Dict:
    print("\n" + "=" * 70)
    print(f"2. SHORTCUT FEATURE AUDIT (train split, n={n_per_group}/group = {4*n_per_group} images)")
    print("=" * 70)
    cascade = cv2.CascadeClassifier(
        str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    )
    rng = random.Random(42)
    rows = []
    for cls, lbl in (("REAL", 0), ("FAKE", 1)):
        files = sorted((DATA_DIR / "train" / cls).iterdir())
        for src in ("ffpp", "celeb"):
            pool = [p for p in files if p.stem.lower().startswith("celeb") == (src == "celeb")]
            for p in rng.sample(pool, min(n_per_group, len(pool))):
                st = extract_image_stats(p, cascade)
                st["label"] = lbl
                st["source"] = src
                rows.append(st)

    feat_names = [
        "file_size_bytes", "q_luma_mean", "q_chroma_mean",
        "r_mean", "g_mean", "b_mean", "brightness", "contrast", "sat_mean",
        "border_center_bright_diff", "border_std", "laplacian_var", "fft_hf_ratio",
        "face_area_ratio",
    ]

    group_means = {}
    for src in ("ffpp", "celeb"):
        for lbl, cname in ((0, "REAL"), (1, "FAKE")):
            g = [r for r in rows if r["source"] == src and r["label"] == lbl]
            group_means[f"{src}_{cname}"] = {
                k: round(float(np.mean([x[k] for x in g])), 4)
                for k in feat_names + ["face_detected", "width", "height"]
            }

    # Tabular-only LogisticRegression shortcut probes (5-fold CV AUC)
    def probe_auc(subset_rows, target_fn):
        X = np.array([[r[k] for k in feat_names] for r in subset_rows], dtype=np.float64)
        y = np.array([target_fn(r) for r in subset_rows], dtype=int)
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        return round(float(cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc").mean()), 4)

    probes = {
        "predict_REAL_vs_FAKE_all_lowlevel_stats": probe_auc(rows, lambda r: r["label"]),
        "predict_FFPP_vs_CELEB_all_lowlevel_stats": probe_auc(rows, lambda r: int(r["source"] == "celeb")),
        "predict_REAL_vs_FAKE_within_FFPP": probe_auc([r for r in rows if r["source"] == "ffpp"], lambda r: r["label"]),
        "predict_REAL_vs_FAKE_within_CELEB": probe_auc([r for r in rows if r["source"] == "celeb"], lambda r: r["label"]),
    }

    res = {
        "n_per_group": n_per_group,
        "group_means": group_means,
        "lowlevel_shortcut_probe_cv_auc": probes,
    }
    print("Low-level metadata/pixel-stat ONLY 5-fold CV ROC AUC probes:")
    print(json.dumps(probes, indent=2))
    print("\nSelected group means:")
    for k in ("file_size_bytes", "q_luma_mean", "brightness", "contrast", "sat_mean", "laplacian_var", "fft_hf_ratio", "border_center_bright_diff", "face_detected", "face_area_ratio"):
        vals = " | ".join(f"{gk}={group_means[gk][k]}" for gk in ("ffpp_REAL", "ffpp_FAKE", "celeb_REAL", "celeb_FAKE"))
        print(f"  {k:26s}: {vals}")
    return res


def audit_paired_compression(n_per_group: int = 40) -> Dict:
    print("\n" + "=" * 70)
    print(f"3. PAIRED JPEG COMPRESSION ANALYSIS (val split, n={n_per_group}/group = {4*n_per_group} images)")
    print("=" * 70)
    clf = get_classifier(MODEL_PATH)
    rng = random.Random(42)

    base = []  # (path, lbl, src)
    for cls, lbl in (("REAL", 0), ("FAKE", 1)):
        files = sorted((DATA_DIR / "val" / cls).iterdir())
        for src in ("ffpp", "celeb"):
            pool = [p for p in files if p.stem.lower().startswith("celeb") == (src == "celeb")]
            for p in rng.sample(pool, min(n_per_group, len(pool))):
                base.append((p, lbl, src))

    qualities = ["orig", 95, 75, 50, 30, 15]
    scores_by_q = {}

    for q in qualities:
        batch = []
        for p, _, _ in base:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                if q != "orig":
                    buf = io.BytesIO()
                    rgb.save(buf, format="JPEG", quality=int(q))
                    buf.seek(0)
                    rgb = Image.open(buf).convert("RGB")
                arr = np.array(rgb.resize((224, 224), Image.Resampling.LANCZOS), dtype=np.float32)
                batch.append(preprocess_input(arr))
        x = np.stack(batch, axis=0)
        x_flip = x[:, :, ::-1, :]
        p1 = clf.model.predict(x, batch_size=32, verbose=0).flatten()
        p2 = clf.model.predict(x_flip, batch_size=32, verbose=0).flatten()
        scores_by_q[str(q)] = 0.5 * (p1 + p2)

    y_all = np.array([b[1] for b in base])
    s_all = np.array([b[2] for b in base])
    orig_scores = scores_by_q["orig"]

    summary = {}
    for q in qualities:
        qk = str(q)
        probs = scores_by_q[qk]
        preds = (probs >= 0.5).astype(int)
        q_res = {}
        for sub_name, mask in (
            ("ALL", np.ones(len(base), dtype=bool)),
            ("FFPP", s_all == "ffpp"),
            ("CELEB", s_all == "celeb"),
        ):
            yt = y_all[mask]
            pr = probs[mask]
            pd = preds[mask]
            dlt = pr - orig_scores[mask]
            tn, fp, fn, tp = [int(v) for v in confusion_matrix(yt, pd, labels=[0, 1]).ravel()]
            q_res[sub_name] = {
                "n": int(mask.sum()),
                "acc": round(float(accuracy_score(yt, pd)), 4),
                "auc": round(float(roc_auc_score(yt, pr)), 4),
                "fpr": round(float(fp / max(1, fp + tn)), 4),
                "fnr": round(float(fn / max(1, fn + tp)), 4),
                "mean_real": round(float(pr[yt == 0].mean()), 4),
                "mean_fake": round(float(pr[yt == 1].mean()), 4),
                "delta_real_vs_orig": round(float(dlt[yt == 0].mean()), 4),
                "delta_fake_vs_orig": round(float(dlt[yt == 1].mean()), 4),
            }
        summary[qk] = q_res
        print(f"  q={qk:4s} | ALL: Acc={q_res['ALL']['acc']*100:5.1f}% AUC={q_res['ALL']['auc']:.3f} FPR={q_res['ALL']['fpr']*100:4.1f}% FNR={q_res['ALL']['fnr']*100:4.1f}% dR={q_res['ALL']['delta_real_vs_orig']:+.3f} dF={q_res['ALL']['delta_fake_vs_orig']:+.3f} | "
              f"FFPP FPR={q_res['FFPP']['fpr']*100:4.1f}% FNR={q_res['FFPP']['fnr']*100:4.1f}% | "
              f"CELEB FPR={q_res['CELEB']['fpr']*100:4.1f}% FNR={q_res['CELEB']['fnr']*100:4.1f}%")
    return summary


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    integrity = audit_integrity_and_leakage()
    shortcuts = audit_shortcuts(n_per_group=200)
    compression = audit_paired_compression(n_per_group=40)

    report = {
        "integrity_and_leakage": integrity,
        "shortcut_analysis": shortcuts,
        "paired_compression_val": compression,
    }
    out_file = OUT_DIR / "phase3_audit_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[✓] Saved Phase 3 audit results to: {out_file}")


if __name__ == "__main__":
    main()
