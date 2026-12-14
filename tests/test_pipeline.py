"""Automated verification suite: contract, joins, leakage and end-to-end smoke tests.

Run AFTER  python src/prepare.py && python src/train.py :
    pytest -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C                                         # noqa: E402
from src.contract import run_contract_checks                        # noqa: E402
from src.features import image_features, open_image                # noqa: E402
from src.modeling import make_splits, predict_proba_drone           # noqa: E402
from src.prepare import dedupe, near_duplicate_groups               # noqa: E402


def _need(path: Path):
    if not path.exists():
        pytest.fail(f"{path.relative_to(C.ROOT)} missing - run `python src/prepare.py && "
                    f"python src/train.py` before pytest.")


@pytest.fixture(scope="session")
def features() -> pd.DataFrame:
    _need(C.FEATURES_PATH)
    return pd.read_parquet(C.FEATURES_PATH)


@pytest.fixture(scope="session")
def splits(features) -> pd.DataFrame:
    _need(C.SPLITS_PATH)
    return pd.read_parquet(C.SPLITS_PATH).merge(features, on=["image_id", "group_id", "label"],
                                                 validate="one_to_one")


@pytest.fixture(scope="session")
def bundle() -> dict:
    _need(C.MODEL_PATH)
    return joblib.load(C.MODEL_PATH)


# ------------------------------------------------------------------ schema & contract
def test_data_contract_passes(features):
    failed = [c for c in run_contract_checks(features) if not c["passed"]]
    assert not failed, failed


def test_primary_key_and_dtypes(features):
    assert features["image_id"].is_unique
    assert features["image_id"].str.fullmatch(r"[0-9a-f]{16}").all()
    assert pd.api.types.is_integer_dtype(features["width"])
    assert pd.api.types.is_bool_dtype(features["is_grayscale"])
    assert set(features["label"]) == {"bird", "drone"}


def test_missing_values_are_nan_not_zero(features):
    """Grayscale images have NaN colour features (never a silent 0)."""
    gray = features[features["is_grayscale"]]
    colour = features[~features["is_grayscale"]]
    if len(gray):
        assert gray[C.COLOR_NUM].isna().all().all()
    assert colour[C.COLOR_NUM].notna().all().all()
    assert not (colour[["r_mean", "g_mean", "b_mean"]] == 0).all(axis=1).any()


def test_contract_detects_bad_rows(features):
    """The contract must actually catch violations (guards against a vacuous check)."""
    bad = features.head(20).copy()
    bad.loc[bad.index[0], "brightness_mean"] = 300.0           # out of range
    bad.loc[bad.index[1], "entropy"] = np.nan                   # NaN in non-nullable column
    bad = pd.concat([bad, bad.head(1)])                         # duplicate primary key
    failed = {c["check"] for c in run_contract_checks(bad) if not c["passed"]}
    assert "values within valid physical ranges" in failed
    assert "no NaN in non-nullable features" in failed
    assert "primary key image_id unique & non-null" in failed


# ------------------------------------------------------------------ joins & reconciliation
def test_row_reconciliation_logged_and_consistent(features):
    _need(C.PREP_LOG)
    log = json.loads(C.PREP_LOG.read_text())
    c = log["counts"]
    assert c["final_rows"] == len(features)
    assert c["post_dedupe_rows"] == (c["files_in_class_folders"] - c["exact_duplicate_files_removed"]
                                     - c["label_conflict_files_dropped"])
    assert c["final_rows"] == c["post_join_rows"] - c["decode_failures_dropped"]


def test_dedupe_drops_cross_label_duplicates():
    m = pd.DataFrame({"rel_path": ["a/bird/1.jpg", "a/bird/2.jpg", "a/drone/3.jpg", "a/bird/4.jpg"],
                      "label": ["bird", "bird", "drone", "bird"],
                      "image_id": ["x", "x", "y", "y"]})
    out, removed, conflicts = dedupe(m)
    assert list(out["image_id"]) == ["x"] and removed == 1 and conflicts == 2


def test_near_duplicate_grouping_links_frames_not_strangers():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    near = np.clip(base.astype(int) + 2, 0, 255).astype(np.uint8)      # tiny change
    other = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    from src.features import fingerprint
    fps = [fingerprint(Image.fromarray(a)) for a in (base, near, other)]
    meta = pd.DataFrame({"image_id": ["a", "b", "c"], "width": 64, "height": 64, "fingerprint": fps})
    g = near_duplicate_groups(meta).set_index("image_id")["group_id"]
    assert g["a"] == g["b"] and g["a"] != g["c"]


def test_grouping_does_not_chain_drifting_frames():
    """50 frames each 2 grey levels brighter than the last: neighbours are similar, but the
    first and last differ by 98 levels. They must NOT all collapse into one group."""
    from src.features import fingerprint
    base = np.full((64, 64, 3), 40, dtype=np.uint8)
    fps = [fingerprint(Image.fromarray(np.clip(base.astype(int) + 2 * i, 0, 255).astype(np.uint8)))
           for i in range(50)]
    meta = pd.DataFrame({"image_id": [f"{i:016x}" for i in range(50)], "width": 64, "height": 64,
                         "fingerprint": fps})
    g = near_duplicate_groups(meta)
    assert g["group_size"].max() <= 10
    assert g["group_id"].nunique() >= 5


# ------------------------------------------------------------------ split & leakage
def test_groups_disjoint_across_splits(splits):
    sets = {s: set(splits.loc[splits["split"] == s, "group_id"]) for s in ("train", "val", "test")}
    assert not sets["train"] & sets["val"]
    assert not sets["train"] & sets["test"]
    assert not sets["val"] & sets["test"]


def test_no_exact_or_near_duplicates_leak(splits):
    by_hash = splits.groupby("image_id")["split"].nunique()
    assert (by_hash == 1).all()
    assert all(len(splits[splits["split"] == s]) > 0 for s in ("train", "val", "test"))


def test_split_is_deterministic(features, splits):
    again = make_splits(features).values
    assert (again == features.merge(splits[["image_id", "split"]], on="image_id")["split"].values).all()


def test_preprocessing_fitted_on_train_only(splits, bundle):
    """Imputer medians must equal TRAIN medians (not train+val+test)."""
    imputer = bundle["pipeline"].named_steps["prep"].named_transformers_["num"].named_steps["impute"]
    train = splits[splits["split"] == "train"]
    cols = bundle["numeric_columns"]
    expected = train[cols].median().values
    assert np.allclose(imputer.statistics_, expected, equal_nan=True)


def test_experiment_log_has_required_fields():
    _need(C.EXPERIMENT_LOG)
    log = json.loads(C.EXPERIMENT_LOG.read_text())
    last_run = log[-1]["run_id"]
    run = [r for r in log if r["run_id"] == last_run]
    assert {r["kind"] for r in run} == {"baseline", "model"}
    for r in run:
        for k in ("timestamp", "model", "params", "split", "val", "test", "data_hash", "threshold"):
            assert k in r, k
    assert sum(r.get("selected", False) for r in run) == 1


# ------------------------------------------------------------------ end-to-end smoke
def test_artifact_scores_valid_and_messy_rows(features, bundle):
    X = features[bundle["feature_columns"]].head(5).copy()
    X.loc[X.index[0], "brightness_mean"] = np.nan          # missing numeric
    X.loc[X.index[1], C.COLOR_NUM] = np.nan                 # grayscale-like row
    X.loc[X.index[2], "orientation"] = "panoramic"          # unseen category
    X.loc[X.index[3], "orientation"] = np.nan                # missing category
    p = predict_proba_drone(bundle, X)
    assert p.shape == (5,)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()


def test_raw_image_to_prediction_end_to_end(features, bundle):
    row = features.iloc[0]
    img = open_image(C.ROOT / row["rel_path"]) if not Path(row["rel_path"]).is_absolute() \
        else open_image(row["rel_path"])
    assert img is not None
    X = pd.DataFrame([image_features(img)])
    p = predict_proba_drone(bundle, X)[0]
    assert 0.0 <= p <= 1.0
    # identical features to the stored table (no train/serve skew)
    assert np.allclose(X[C.HOG_COLS].values[0], row[C.HOG_COLS].astype(float).values)


def test_corrupt_upload_is_rejected_gracefully():
    assert open_image(b"definitely not an image") is None


def test_model_beats_baseline_on_test():
    log = json.loads(C.EXPERIMENT_LOG.read_text())
    run = [r for r in log if r["run_id"] == log[-1]["run_id"]]
    chosen = next(r for r in run if r["selected"])
    majority = next(r for r in run if r["model"] == "baseline_majority")
    assert chosen["test"]["roc_auc"] > majority["test"]["roc_auc"]
