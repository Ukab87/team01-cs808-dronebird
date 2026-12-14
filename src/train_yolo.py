"""OPTIONAL: train our earlier YOLO11n-cls drone/bird classifier on the SAME grouped split.

Not part of the 3-command quickstart (needs `pip install ultralytics`, downloads
pretrained weights once, and is slow without a GPU). Run after train.py:

    python src/train_yolo.py --epochs 50 --device 0        # GPU
    python src/train_yolo.py --epochs 5  --device cpu      # quick CPU check

It reuses outputs/splits.parquet, so YOLO sees exactly the same train / val /
test groups as the sklearn models. The threshold is tuned on val, test is
scored once, and the result is appended to experiment_log.json and
predictions.parquet, so it appears in the dashboard's Model & decision lab.
(Our first YOLO run used a random 80/20 split; its 99.9 % val accuracy is not
comparable because near-duplicate frames could sit on both sides.)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C                                     # noqa: E402
from src.modeling import best_f1_threshold, metrics_at, to_y    # noqa: E402

NAME = "yolo11n_cls"


def export_folders(df: pd.DataFrame, out: Path) -> None:
    shutil.rmtree(out, ignore_errors=True)
    for r in df.itertuples(index=False):
        src = Path(r.rel_path)
        src = src if src.is_absolute() else C.ROOT / src
        dst = out / r.split / r.label / f"{r.image_id}{Path(r.rel_path).suffix.lower()}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def score(model, df: pd.DataFrame, imgsz: int, device: str) -> np.ndarray:
    drone_idx = [k for k, v in model.names.items() if v == "drone"][0]
    paths = [str(Path(p) if Path(p).is_absolute() else C.ROOT / p) for p in df["rel_path"]]
    out = []
    for i in range(0, len(paths), 64):
        for r in model.predict(paths[i:i + 64], imgsz=imgsz, device=device, verbose=False):
            out.append(float(r.probs.data[drone_idx]))
    return np.array(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo11n-cls.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default=None, help="'0' for first GPU, 'cpu' for CPU")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    try:
        from ultralytics import YOLO
    except ImportError:
        print("pip install ultralytics   (optional dependency)")
        return 1
    if not (C.SPLITS_PATH.exists() and C.MODEL_PATH.exists()):
        print("Run python src/prepare.py && python src/train.py first.")
        return 1

    df = pd.read_parquet(C.FEATURES_PATH).merge(pd.read_parquet(C.SPLITS_PATH)[["image_id", "split"]],
                                                on="image_id", validate="one_to_one")
    data_dir = C.OUT_DIR / "yolo_cls_data"
    export_folders(df, data_dir)
    model = YOLO(a.weights)
    res = model.train(data=str(data_dir), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                      device=a.device, workers=a.workers, seed=C.SEED, deterministic=True,
                      project=str(C.OUT_DIR / "yolo_runs"), name="cls", exist_ok=True, plots=False)
    best = YOLO(str(Path(res.save_dir) / "weights" / "best.pt"))

    va, te = df[df["split"] == "val"], df[df["split"] == "test"]
    p_va, p_te = score(best, va, a.imgsz, a.device), score(best, te, a.imgsz, a.device)
    y_va, y_te = to_y(va["label"]), to_y(te["label"])
    thr = best_f1_threshold(y_va, p_va)

    bundle = joblib.load(C.MODEL_PATH)
    log = json.loads(C.EXPERIMENT_LOG.read_text())
    log = [r for r in log if not (r["model"] == NAME and r["run_id"] == bundle["run_id"])]
    ref = next(r for r in log if r["run_id"] == bundle["run_id"])
    log.append({
        "run_id": bundle["run_id"], "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "model": NAME, "kind": "model", "feature_set": f"raw pixels {a.imgsz}px (CNN)",
        "params": {"weights": a.weights, "epochs": a.epochs, "imgsz": a.imgsz, "batch": a.batch},
        "threshold": thr, "val": metrics_at(y_va, p_va, thr), "test": metrics_at(y_te, p_te, thr),
        "split": ref["split"], "data_hash": ref["data_hash"], "selected": False,
        "note": "optional deep model; not the deployed artifact",
    })
    C.EXPERIMENT_LOG.write_text(json.dumps(log, indent=2, default=str))

    preds = pd.read_parquet(C.PREDICTIONS_PATH)
    preds = preds[preds["model"] != NAME]
    new = pd.concat([pd.DataFrame({"image_id": d["image_id"].values, "split": s, "model": NAME,
                                   "y_true": y, "p_drone": p})
                     for d, s, y, p in ((va, "val", y_va, p_va), (te, "test", y_te, p_te))])
    pd.concat([preds, new], ignore_index=True).to_parquet(C.PREDICTIONS_PATH, index=False)
    m = log[-1]
    print(f"{NAME}: thr {thr:.2f} | val F1 {m['val']['f1']:.3f} AUC {m['val']['roc_auc']:.3f} | "
          f"test F1 {m['test']['f1']:.3f} AUC {m['test']['roc_auc']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
