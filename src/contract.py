"""Executable Data Contract (see DATA_CONTRACT.md).

`run_contract_checks` is used by prepare.py (fail fast), by the pytest suite and
by the dashboard's Data Health tab, so all three always agree.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C

REQUIRED_COLUMNS = (["image_id", "rel_path", "label", "group_id", "source_split", "ext",
                     "file_bytes", "is_grayscale"] + C.ALL_FEATURES)


def run_contract_checks(df: pd.DataFrame) -> list[dict]:
    """Return a list of {check, passed, detail} dicts. Never raises."""
    out: list[dict] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        out.append({"check": name, "passed": bool(ok), "detail": detail})

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    add("required columns present", not missing, f"missing: {missing[:8]}" if missing else
        f"{len(REQUIRED_COLUMNS)} columns")
    if missing:
        return out

    add("primary key image_id unique & non-null",
        df["image_id"].notna().all() and df["image_id"].is_unique,
        f"{df['image_id'].duplicated().sum()} duplicates")

    bad_labels = sorted(set(df["label"].unique()) - set(C.CLASSES))
    add("label in {bird, drone}", not bad_labels, f"unexpected: {bad_labels}" if bad_labels else "")

    add("group_id non-null (foreign key to dup_groups)", df["group_id"].notna().all(),
        f"{df['group_id'].isna().sum()} null")

    # dtypes
    num_bad = [c for c in C.NUMERIC_FEATURES if not pd.api.types.is_float_dtype(df[c])
               and not pd.api.types.is_integer_dtype(df[c])]
    add("numeric feature dtypes", not num_bad, f"non-numeric: {num_bad[:5]}" if num_bad else "")
    add("orientation categorical/string",
        pd.api.types.is_object_dtype(df["orientation"]) or pd.api.types.is_string_dtype(df["orientation"]))
    add("is_grayscale boolean", pd.api.types.is_bool_dtype(df["is_grayscale"]))

    # ranges (NaN skipped here, checked separately)
    viol = {}
    for col, (lo, hi) in C.VALID_RANGES.items():
        s = df[col].dropna()
        n = int(((s < lo) | (s > hi)).sum())
        if n:
            viol[col] = n
    add("values within valid physical ranges", not viol, str(viol) if viol else "")

    hog_bad = int(((df[C.HOG_COLS] < 0) | (df[C.HOG_COLS] > 1)).sum().sum())
    add("HOG values within [0, 1]", hog_bad == 0, f"{hog_bad} out of range")

    # missingness policy: only colour features may be NaN, and only for grayscale images
    non_nullable = [c for c in C.NUMERIC_FEATURES + C.CAT_COLS if c not in C.NULLABLE]
    nn_missing = int(df[non_nullable].isna().sum().sum())
    add("no NaN in non-nullable features", nn_missing == 0, f"{nn_missing} NaN cells")

    color_nan = df[C.COLOR_NUM].isna().any(axis=1)
    mismatch = int((color_nan != df["is_grayscale"]).sum())
    add("colour NaN <=> grayscale (no silent zero-fill)", mismatch == 0,
        f"{mismatch} rows mismatch")

    # sentinel zeros: a real colour image cannot have every channel mean exactly 0 + zero size
    zero_size = int(((df["width"] == 0) | (df["height"] == 0)).sum())
    add("no sentinel zero sizes", zero_size == 0, f"{zero_size} rows")
    col_zero = int((df.loc[~df["is_grayscale"], C.COLOR_NUM].fillna(-1) == 0).all(axis=1).sum())
    add("no all-zero colour rows (unflagged sentinel)", col_zero == 0, f"{col_zero} rows")

    add("both classes present", set(df["label"]) == set(C.CLASSES),
        str(df["label"].value_counts().to_dict()))
    return out


def all_passed(checks: list[dict]) -> bool:
    return all(c["passed"] for c in checks)
