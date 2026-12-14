"""Reproducible data preparation: raw image folders -> validated feature table.

Run from the repository root:
    python src/prepare.py                      # reads data/raw/
    python src/prepare.py --raw-dir path/to/x  # any folder with bird/ and drone/

Stages (each logged as a row count, so nothing vanishes silently):
  1. manifest      one row per raw FILE           (scan of class folders)
  2. image_meta    one row per unique IMAGE       (decode + size; corrupt files flagged)
  3. dedupe        exact byte-duplicates collapsed; cross-label duplicates dropped
  4. dup_groups    near-duplicate groups by thumbnail fingerprint (used later for a GROUPED split)
  5. join          manifest x meta x features x groups  (pandas validate='one_to_one')
  6. contract      executable data contract must pass, else exit code 1
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # allow `python src/prepare.py`
from src import config as C                                       # noqa: E402
from src.contract import all_passed, run_contract_checks         # noqa: E402
from src.features import (content_hash, fingerprint, fingerprint_array,  # noqa: E402
                          image_features, open_image)


def _norm_label(name: str) -> str | None:
    n = name.strip().lower()
    for cls in C.CLASSES:
        if n in (cls, cls + "s"):
            return cls
    return None


# --------------------------------------------------------------------------
# 1. Manifest
# --------------------------------------------------------------------------
def build_manifest(raw_dir: Path) -> tuple[pd.DataFrame, int]:
    rows, skipped = [], 0
    for p in sorted(raw_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in C.IMG_EXT:
            continue
        label = _norm_label(p.parent.name)
        if label is None:
            skipped += 1
            continue
        grand = p.parent.parent.name.lower()
        source_split = grand if grand in C.SPLIT_FOLDER_NAMES else "none"
        data = p.read_bytes()
        rows.append({
            "rel_path": p.relative_to(C.ROOT).as_posix() if p.is_relative_to(C.ROOT) else p.as_posix(),
            "label": label,
            "source_split": "val" if source_split in ("valid", "validation") else source_split,
            "ext": p.suffix.lower().replace(".jpeg", ".jpg"),
            "file_bytes": len(data),
            "image_id": content_hash(data),
        })
    return pd.DataFrame(rows), skipped


# --------------------------------------------------------------------------
# 2. Decode + features (once per unique image)
# --------------------------------------------------------------------------
def decode_and_featurize(manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    first = manifest.drop_duplicates("image_id", keep="first")
    meta_rows, feat_rows = [], []
    t0 = time.time()
    for i, r in enumerate(first.itertuples(index=False), 1):
        path = Path(r.rel_path)
        path = path if path.is_absolute() else C.ROOT / path
        img = open_image(path)
        if img is None:
            meta_rows.append({"image_id": r.image_id, "decode_ok": False,
                              "mode": None, "width": None, "height": None,
                              "fingerprint": None})
        else:
            meta_rows.append({"image_id": r.image_id, "decode_ok": True,
                              "mode": img.mode, "width": img.size[0], "height": img.size[1],
                              "fingerprint": fingerprint(img)})
            f = image_features(img)
            f["image_id"] = r.image_id
            feat_rows.append(f)
        if i % 500 == 0:
            print(f"    featurised {i}/{len(first)} images ({time.time() - t0:.0f}s)")
    return pd.DataFrame(meta_rows), pd.DataFrame(feat_rows)


# --------------------------------------------------------------------------
# 3. Exact duplicates
# --------------------------------------------------------------------------
def dedupe(manifest: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Collapse identical files. If the same bytes carry both labels, drop them."""
    n_labels = manifest.groupby("image_id")["label"].nunique()
    conflict_ids = set(n_labels[n_labels > 1].index)
    conflicts = int(manifest["image_id"].isin(conflict_ids).sum())
    clean = manifest[~manifest["image_id"].isin(conflict_ids)]
    dedup = clean.sort_values("rel_path").drop_duplicates("image_id", keep="first")
    removed = len(clean) - len(dedup)
    return dedup.reset_index(drop=True), removed, conflicts


# --------------------------------------------------------------------------
# 4. Near-duplicate groups (leader clustering; compared only within the same pixel size)
# --------------------------------------------------------------------------
def near_duplicate_groups(meta_ok: pd.DataFrame, max_mad: float = C.NEAR_DUP_MAD) -> pd.DataFrame:
    """Leader clustering: images are visited in image_id order; each joins the first
    existing group whose LEADER (first member) is within max_mad, else starts a new group.

    Plain union-find was used first and rejected: it chains A~B~C~... so slowly
    drifting frames merged into one giant group (907 images on the Kaggle data).
    With a leader, every member is within max_mad of the leader, so a group cannot drift.
    """
    meta_ok = meta_ok.sort_values("image_id").reset_index(drop=True)
    ids = meta_ok["image_id"].tolist()
    leader_of = [-1] * len(ids)

    for _, bucket in meta_ok.groupby(["width", "height"], sort=True):
        idx = bucket.index.to_numpy()                       # already in image_id order
        fp = fingerprint_array(bucket["fingerprint"]).astype(np.float32)
        leaders: list[int] = []                             # positions within the bucket
        for k in range(len(idx)):
            if leaders:
                mad = np.abs(fp[leaders] - fp[k]).mean(axis=1)
                j = int(np.argmin(mad))
                if mad[j] <= max_mad:
                    leader_of[idx[k]] = idx[leaders[j]]
                    continue
            leaders.append(k)
            leader_of[idx[k]] = idx[k]

    members: dict[int, list[str]] = {}
    for i, r in enumerate(leader_of):
        members.setdefault(r, []).append(ids[i])
    gid = {r: "g_" + min(v) for r, v in members.items()}     # deterministic id
    return pd.DataFrame({"image_id": ids, "group_id": [gid[r] for r in leader_of],
                         "group_size": [len(members[r]) for r in leader_of]})


def frame_hash(df: pd.DataFrame) -> str:
    h = pd.util.hash_pandas_object(df.sort_values("image_id").reset_index(drop=True),
                                   index=False).values
    return hashlib.sha256(h.tobytes()).hexdigest()[:16]


# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=C.RAW_DIR)
    args = ap.parse_args(argv)
    raw_dir = args.raw_dir.resolve()

    print(f"[1/6] Scanning {raw_dir}")
    if not raw_dir.is_dir():
        print(f"ERROR: raw folder not found: {raw_dir}\n"
              "Put the Kaggle images in data/raw/bird and data/raw/drone "
              "(see README, 'Data'), or run  python scripts/make_demo_data.py  for a demo set.")
        return 1
    manifest, skipped = build_manifest(raw_dir)
    if manifest.empty:
        print("ERROR: no images found under bird/ or drone/ folders.")
        return 1
    print(f"      {len(manifest)} image files ({skipped} files outside bird/drone folders skipped)")

    print("[2/6] Decoding images and extracting features")
    meta, feats = decode_and_featurize(manifest)
    n_corrupt = int((~meta["decode_ok"]).sum())
    print(f"      {len(meta)} unique images, {n_corrupt} failed to decode")

    print("[3/6] Removing exact duplicates")
    dedup, n_dup_removed, n_conflict = dedupe(manifest)
    print(f"      {n_dup_removed} duplicate files collapsed, {n_conflict} files dropped (same bytes, both labels)")

    print("[4/6] Grouping near-duplicates (thumbnail fingerprint)")
    meta_ok = meta[meta["decode_ok"]].sort_values("image_id").reset_index(drop=True)
    meta_ok = meta_ok[meta_ok["image_id"].isin(dedup["image_id"])]
    groups = near_duplicate_groups(meta_ok)
    multi = groups[groups["group_size"] > 1]
    print(f"      {groups['group_id'].nunique()} groups; {len(multi)} images sit in "
          f"{multi['group_id'].nunique()} multi-image groups")

    print("[5/6] Validated joins")
    j1 = dedup.merge(meta.drop(columns=["width", "height", "fingerprint"]), on="image_id",
                     how="left", validate="one_to_one")
    n_post_join = len(j1)
    j1 = j1[j1["decode_ok"]]
    j2 = j1.merge(feats, on="image_id", how="inner", validate="one_to_one")
    df = j2.merge(groups[["image_id", "group_id", "group_size"]], on="image_id",
                  how="inner", validate="one_to_one")
    mixed = df.groupby("group_id")["label"].nunique()
    n_mixed = int((mixed > 1).sum())
    cols = (["image_id", "rel_path", "label", "group_id", "group_size", "source_split", "ext",
             "file_bytes", "mode", "is_grayscale"] + C.META_NUM + C.STAT_NUM + C.COLOR_NUM
            + C.CAT_COLS + C.HOG_COLS)
    df = df[cols].sort_values("image_id").reset_index(drop=True)
    df["is_grayscale"] = df["is_grayscale"].astype(bool)
    for c in ["width", "height", "file_bytes", "group_size"]:
        df[c] = df[c].astype("int64")

    print("[6/6] Data contract")
    checks = run_contract_checks(df)
    for c in checks:
        print(f"      [{'PASS' if c['passed'] else 'FAIL'}] {c['check']} {c['detail']}")

    C.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(C.TABLES_DIR / "manifest.parquet", index=False)
    meta.to_parquet(C.TABLES_DIR / "image_meta.parquet", index=False)
    groups.to_parquet(C.TABLES_DIR / "dup_groups.parquet", index=False)
    df.to_parquet(C.FEATURES_PATH, index=False)

    nan_by_col = df[C.STATS_FEATURES].isna().sum()
    log = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "raw_dir": raw_dir.as_posix(),
        "grain": "one row = one unique image (by content hash)",
        "counts": {
            "raw_files": int(len(manifest) + skipped),
            "files_in_class_folders": int(len(manifest)),
            "unique_images_by_hash": int(len(meta)),
            "exact_duplicate_files_removed": int(n_dup_removed),
            "label_conflict_files_dropped": int(n_conflict),
            "post_dedupe_rows": int(len(dedup)),
            "post_join_rows": int(n_post_join),
            "decode_failures_dropped": int(n_post_join - len(j1)),
            "final_rows": int(len(df)),
        },
        "class_counts": df["label"].value_counts().to_dict(),
        "near_duplicate_groups": int(groups["group_id"].nunique()),
        "images_in_multi_image_groups": int(len(multi)),
        "groups_with_mixed_labels": n_mixed,
        "grayscale_images": int(df["is_grayscale"].sum()),
        "missing_by_column": {k: int(v) for k, v in nan_by_col.items() if v > 0},
        "contract": checks,
        "data_hash": frame_hash(df),
    }
    C.PREP_LOG.write_text(json.dumps(log, indent=2))
    c = log["counts"]
    print(f"\nRow reconciliation: {c['raw_files']} raw files -> {c['files_in_class_folders']} in class folders"
          f" -> {c['post_dedupe_rows']} after de-dup -> {c['final_rows']} final rows")
    print(f"Wrote {C.FEATURES_PATH.relative_to(C.ROOT)}  (data hash {log['data_hash']})")
    if not all_passed(checks):
        print("ERROR: data contract failed - see FAIL lines above.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
