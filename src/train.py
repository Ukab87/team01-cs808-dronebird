"""Leakage-safe training: grouped split -> baselines vs models -> frozen test evaluation.

Run from the repository root (after prepare.py):
    python src/train.py

Protocol
  * Split  : StratifiedGroupKFold on near-duplicate group_id -> 60 / 20 / 20
             train / val / test. No group appears in two splits.
  * Prep   : median imputation (+ missing indicators), scaling and one-hot
             encoding live INSIDE each sklearn Pipeline, fitted on train only.
  * Select : hyper-parameters and the decision threshold are chosen on VAL only.
  * Test   : every frozen candidate is scored once on TEST for the report; the
             deployed model is the one with the best VAL ROC-AUC.
"""
from __future__ import annotations

import datetime as dt
import json
import platform
import sys
import time
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C                                                   # noqa: E402
from src.modeling import (best_f1_threshold, build_pipeline, candidate_models,  # noqa: E402
                          make_splits, metrics_at, to_y)
from src.prepare import frame_hash                                            # noqa: E402


def main() -> int:
    if not C.FEATURES_PATH.exists():
        print("ERROR: outputs/features.parquet not found - run  python src/prepare.py  first.")
        return 1
    np.random.seed(C.SEED)
    df = pd.read_parquet(C.FEATURES_PATH)
    data_hash = frame_hash(df)
    df["split"] = make_splits(df)
    df[["image_id", "group_id", "label", "split"]].to_parquet(C.SPLITS_PATH, index=False)

    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    y_tr, y_va, y_te = to_y(tr["label"]), to_y(va["label"]), to_y(te["label"])
    print(f"Split (rows): train {len(tr)} | val {len(va)} | test {len(te)}")
    print(f"Split (groups): train {tr['group_id'].nunique()} | val {va['group_id'].nunique()} "
          f"| test {te['group_id'].nunique()}")
    assert not (set(tr.group_id) & set(va.group_id)) and not (set(tr.group_id) & set(te.group_id)) \
        and not (set(va.group_id) & set(te.group_id)), "group leakage between splits"

    run_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    split_info = {
        "method": ("StratifiedGroupKFold on near-duplicate group_id (same size, 8x8 thumbnail "
                   "MAD <= %d)" % C.NEAR_DUP_MAD),
        "seed": C.SEED,
        "rows": {"train": len(tr), "val": len(va), "test": len(te)},
        "groups": {"train": int(tr.group_id.nunique()), "val": int(va.group_id.nunique()),
                   "test": int(te.group_id.nunique())},
        "class_balance": {s: d["label"].value_counts().to_dict() for s, d in
                          (("train", tr), ("val", va), ("test", te))},
    }

    results, fitted, preds = [], {}, []
    for spec in candidate_models():
        feats = spec["features"] + C.CAT_COLS
        best = None
        for params in spec["grid"]:
            t0 = time.time()
            pipe = build_pipeline(spec).set_params(**params)
            pipe.fit(tr[feats], y_tr)
            p_va = pipe.predict_proba(va[feats])[:, 1]
            m = metrics_at(y_va, p_va, 0.5)
            print(f"  {spec['name']:<22} {str(params):<55} val ROC-AUC {m['roc_auc']:.4f} "
                  f"({time.time() - t0:.1f}s)")
            if best is None or m["roc_auc"] > best["val_auc"]:
                best = {"pipe": pipe, "params": params, "val_auc": m["roc_auc"], "p_va": p_va}
        thr = best_f1_threshold(y_va, best["p_va"])            # tuned on VAL only
        p_te = best["pipe"].predict_proba(te[feats])[:, 1]     # frozen model, scored once
        p_tr = best["pipe"].predict_proba(tr[feats])[:, 1]
        res = {
            "run_id": run_id,
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            "model": spec["name"],
            "kind": spec["kind"],
            "feature_set": "stats (16)" if spec["features"] == C.STATS_FEATURES else "stats + HOG (340)",
            "params": {k.replace("clf__", ""): v for k, v in best["params"].items()},
            "threshold": thr,
            "val": metrics_at(y_va, best["p_va"], thr),
            "test": metrics_at(y_te, p_te, thr),
            "split": split_info,
            "data_hash": data_hash,
        }
        results.append(res)
        fitted[spec["name"]] = (best["pipe"], feats, thr, spec)
        for name_split, d, p in (("train", tr, p_tr), ("val", va, best["p_va"]), ("test", te, p_te)):
            preds.append(pd.DataFrame({"image_id": d["image_id"].values, "split": name_split,
                                       "model": spec["name"], "y_true": to_y(d["label"]),
                                       "p_drone": p}))

    # ---- choose deployed model on VAL only -----------------------------------
    models_only = [r for r in results if r["kind"] == "model"]
    chosen = max(models_only, key=lambda r: (r["val"]["roc_auc"], r["val"]["f1"]))
    for r in results:
        r["selected"] = r["model"] == chosen["model"]
    pipe, feats, thr, spec = fitted[chosen["model"]]

    tr_feats = tr[spec["features"]]
    bundle = {
        "pipeline": pipe,
        "model_name": chosen["model"],
        "threshold": thr,
        "positive_label": C.POSITIVE,
        "classes": C.CLASSES,
        "feature_columns": feats,
        "numeric_columns": spec["features"],
        "categorical_columns": C.CAT_COLS,
        # train-only reference ranges for out-of-distribution warnings in the UI
        "train_ranges": {c: (float(tr_feats[c].quantile(0.01)), float(tr_feats[c].quantile(0.99)))
                         for c in C.STATS_FEATURES},
        "val_metrics": chosen["val"],
        "test_metrics": chosen["test"],
        "run_id": run_id,
        "data_hash": data_hash,
        "trained_at": chosen["timestamp"],
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__},
    }
    joblib.dump(bundle, C.MODEL_PATH)
    pd.concat(preds, ignore_index=True).to_parquet(C.PREDICTIONS_PATH, index=False)

    history = []
    if C.EXPERIMENT_LOG.exists():
        try:
            history = json.loads(C.EXPERIMENT_LOG.read_text())
        except json.JSONDecodeError:
            history = []
    C.EXPERIMENT_LOG.write_text(json.dumps(history + results, indent=2, default=str))

    print("\nModel                   thr   val F1  val AUC | test F1  test AUC  test acc")
    for r in results:
        print(f"{r['model']:<22} {r['threshold']:.2f}  {r['val']['f1']:.3f}   {r['val']['roc_auc']:.3f}  | "
              f"{r['test']['f1']:.3f}    {r['test']['roc_auc']:.3f}     {r['test']['accuracy']:.3f}"
              + ("   <- deployed" if r["selected"] else ""))
    print(f"\nSaved {C.MODEL_PATH.relative_to(C.ROOT)}, {C.PREDICTIONS_PATH.relative_to(C.ROOT)}, "
          f"{C.EXPERIMENT_LOG.relative_to(C.ROOT)} (run {run_id})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
