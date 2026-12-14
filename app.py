"""Drone vs Bird - 4-view interactive dashboard (CS-808 semester project).

    streamlit run app.py

Reads only the artifacts written by src/prepare.py and src/train.py.
The model is loaded from outputs/model_bundle.joblib; nothing is retrained here.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config as C
from src.contract import run_contract_checks
from src.features import image_features, open_image
from src.modeling import metrics_at, predict_proba_drone

st.set_page_config(page_title="Drone vs Bird - CS-808", page_icon="🛩️", layout="wide")

# Validated two-class palette (blue / orange; CVD-safe), fixed per entity
CLASS_COLORS = {"bird": "#257de0", "drone": "#f47230"}
SEQ_BLUE = [[0, "#cce3fd"], [0.5, "#519ced"], [1, "#0f4a96"]]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def style(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=40, b=10),
                      font=dict(color=INK, size=13), legend_title_text="", bargap=0.25,
                      hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(gridcolor=GRID, linecolor=GRID, title_font_color=INK2)
    fig.update_yaxes(gridcolor=GRID, linecolor=GRID, title_font_color=INK2, rangemode="tozero")
    fig.update_traces(selector=dict(type="bar"), marker_line_width=0)
    return fig


# --------------------------------------------------------------------------- loaders
@st.cache_data
def load_tables(mtime: float):
    feats = pd.read_parquet(C.FEATURES_PATH)
    splits = pd.read_parquet(C.SPLITS_PATH)
    preds = pd.read_parquet(C.PREDICTIONS_PATH)
    log = json.loads(C.EXPERIMENT_LOG.read_text())
    prep = json.loads(C.PREP_LOG.read_text())
    df = feats.merge(splits[["image_id", "split"]], on="image_id", how="left", validate="one_to_one")
    return df, preds, log, prep


@st.cache_resource
def load_bundle(mtime: float) -> dict:
    return joblib.load(C.MODEL_PATH)


needed = [C.FEATURES_PATH, C.SPLITS_PATH, C.PREDICTIONS_PATH, C.EXPERIMENT_LOG, C.PREP_LOG, C.MODEL_PATH]
missing = [p.relative_to(C.ROOT).as_posix() for p in needed if not p.exists()]
if missing:
    st.error("Pipeline outputs not found: " + ", ".join(missing))
    st.code("python src/prepare.py\npython src/train.py", language="bash")
    st.stop()

df, preds, exp_log, prep = load_tables(C.MODEL_PATH.stat().st_mtime)
bundle = load_bundle(C.MODEL_PATH.stat().st_mtime)
run = [r for r in exp_log if r["run_id"] == bundle["run_id"]]


def img_path(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else C.ROOT / p


def thumbs(rows: pd.DataFrame, caption_fn, n_cols: int = 6) -> None:
    cols = st.columns(n_cols)
    for i, (_, r) in enumerate(rows.iterrows()):
        p = img_path(r["rel_path"])
        with cols[i % n_cols]:
            if p.exists():
                st.image(str(p), caption=caption_fn(r), width="stretch")
            else:
                st.caption(f"(file not found) {caption_fn(r)}")


st.title("Drone vs Bird — image classification pipeline")
st.caption(f"Team 01 · CS-808 · deployed model **{bundle['model_name']}** · run `{bundle['run_id']}` · "
           f"data hash `{bundle['data_hash']}` · decision threshold {bundle['threshold']:.2f} (tuned on validation)")

tab1, tab2, tab3, tab4 = st.tabs(["1 · Data health & provenance", "2 · EDA & slicing",
                                  "3 · Model & decision lab", "4 · Live scoring"])

# =========================================================================== TAB 1
with tab1:
    checks = run_contract_checks(df.drop(columns=["split"]))
    n_pass = sum(c["passed"] for c in checks)
    c = prep["counts"]
    k = st.columns(5)
    k[0].metric("Final rows (unique images)", f"{c['final_rows']:,}", help=prep["grain"])
    k[1].metric("Raw files scanned", f"{c['raw_files']:,}")
    k[2].metric("Near-duplicate groups", f"{prep['near_duplicate_groups']:,}",
                help="Images in one group always land in the same split.")
    k[3].metric("Grayscale images", f"{prep['grayscale_images']:,} / {c['final_rows']:,}")
    k[4].metric("Contract checks", f"{n_pass} / {len(checks)} pass")

    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Row reconciliation")
        steps = [("Raw image files", c["raw_files"]),
                 ("In bird/drone folders", c["files_in_class_folders"]),
                 ("After exact de-dup & label-conflict drop", c["post_dedupe_rows"]),
                 ("After joins", c["post_join_rows"]),
                 ("After dropping undecodable files", c["final_rows"])]
        rec = pd.DataFrame(steps, columns=["stage", "rows"])
        rec["lost vs previous"] = (-rec["rows"].diff()).fillna(0).astype(int)
        st.dataframe(rec, hide_index=True, width="stretch")
        st.caption(f"{c['exact_duplicate_files_removed']} exact duplicate file(s) collapsed · "
                   f"{c['label_conflict_files_dropped']} file(s) with identical bytes under both labels dropped · "
                   f"{c['decode_failures_dropped']} corrupt file(s) dropped · "
                   f"{prep['groups_with_mixed_labels']} near-duplicate group(s) contain both labels.")
        st.subheader("Data contract")
        ck = pd.DataFrame(checks)
        ck.insert(0, "status", np.where(ck["passed"], "✅ PASS", "❌ FAIL"))
        st.dataframe(ck.drop(columns="passed"), hide_index=True, width="stretch", height=320)
    with right:
        st.subheader("Missingness by column")
        miss = df[C.STATS_FEATURES + C.CAT_COLS].isna().mean().mul(100).rename("% missing").reset_index()
        miss = miss.rename(columns={"index": "column"}).sort_values("% missing")
        fig = px.bar(miss, x="% missing", y="column", orientation="h",
                     color_discrete_sequence=["#257de0"],
                     hover_data={"% missing": ":.1f"})
        fig.update_xaxes(range=[0, 100], ticksuffix="%")
        st.plotly_chart(style(fig, 420), width="stretch")
        st.caption("Colour features are NaN **by design** for grayscale images (not applicable). They are never "
                   "zero-filled; the model imputes them from training data and adds a missing-indicator. "
                   "HOG columns (324) have no missing values.")
        st.subheader("Missingness by class and split")
        g = df.assign(colour_missing=df["r_mean"].isna()).groupby(["split", "label"])["colour_missing"]
        mm = g.agg(["sum", "count"]).reset_index()
        mm["% missing"] = (100 * mm["sum"] / mm["count"]).round(1)
        mm = mm.rename(columns={"sum": "rows missing colour", "count": "rows"})
        st.dataframe(mm, hide_index=True, width="stretch")

    st.subheader("Shortcut audit (fields recorded but never used as model inputs)")
    a1, a2 = st.columns(2)
    for col, box in (("ext", a1), ("source_split", a2)):
        t = pd.crosstab(df[col], df["label"])
        t["drone share"] = (t.get("drone", 0) / t.sum(axis=1)).round(3)
        box.markdown(f"**Class mix by `{col}`**")
        box.dataframe(t, width="stretch")
    st.caption("If one file type or source folder is almost all one class, a model given that field would learn "
               "the shortcut instead of the object. These fields are kept out of the feature set (see config.AUDIT_ONLY).")
    with st.expander("Provenance"):
        st.json({"raw_dir": prep["raw_dir"], "prepared_at": prep["timestamp"], "data_hash": prep["data_hash"],
                 "grain": prep["grain"], "class_counts": prep["class_counts"],
                 "source": "Kaggle drone-vs-bird classification images (see DATA_CONTRACT.md for licence)"})

# =========================================================================== TAB 2
with tab2:
    f = st.columns([1.2, 1.2, 1, 1, 1.6])
    sel_split = f[0].multiselect("Split", ["train", "val", "test"], default=["train", "val", "test"])
    sel_cls = f[1].multiselect("Class", C.CLASSES, default=C.CLASSES)
    sel_gray = f[2].selectbox("Colour", ["all", "colour only", "grayscale only"])
    sel_or = f[3].selectbox("Orientation", ["all"] + sorted(df["orientation"].unique()))
    wmin, wmax = int(df["width"].min()), int(df["width"].max())
    sel_w = f[4].slider("Image width (px)", wmin, wmax, (wmin, wmax)) if wmin < wmax else (wmin, wmax)

    v = df[df["split"].isin(sel_split) & df["label"].isin(sel_cls) & df["width"].between(*sel_w)]
    if sel_gray != "all":
        v = v[v["is_grayscale"] == (sel_gray == "grayscale only")]
    if sel_or != "all":
        v = v[v["orientation"] == sel_or]

    if v.empty:
        st.warning("No images match these filters.")
    else:
        n = len(v)
        kk = st.columns(4)
        kk[0].metric("Images in view", f"{n:,} / {len(df):,}")
        nd = int((v["label"] == "drone").sum())
        kk[1].metric("Drone share", f"{nd / n:.1%}", help=f"{nd:,} drone of {n:,} images in view")
        kk[2].metric("Near-duplicate groups", f"{v['group_id'].nunique():,}",
                     help=f"{v['group_id'].nunique():,} groups covering {n:,} images")
        ng = int(v["is_grayscale"].sum())
        kk[3].metric("Grayscale", f"{ng / n:.1%}", help=f"{ng:,} of {n:,} images")

        c1, c2 = st.columns(2)
        cnt = v.groupby(["split", "label"]).size().rename("images").reset_index()
        fig = px.bar(cnt, x="split", y="images", color="label", barmode="group",
                     color_discrete_map=CLASS_COLORS, category_orders={"split": ["train", "val", "test"],
                                                                        "label": C.CLASSES},
                     title="Images per split and class")
        c1.plotly_chart(style(fig), width="stretch")
        feat = c2.selectbox("Feature distribution", C.STATS_FEATURES,
                            index=C.STATS_FEATURES.index("edge_density"))
        fig = px.histogram(v, x=feat, color="label", nbins=40, barmode="overlay", opacity=0.6,
                           color_discrete_map=CLASS_COLORS, category_orders={"label": C.CLASSES},
                           title=f"{feat} by class (NaN rows excluded: {int(v[feat].isna().sum())})")
        c2.plotly_chart(style(fig), width="stretch")

        c3, c4 = st.columns(2)
        fig = px.scatter(v, x="width", y="height", color="label", color_discrete_map=CLASS_COLORS,
                         category_orders={"label": C.CLASSES}, opacity=0.6,
                         hover_data=["image_id", "group_id", "split"], title="Image size by class")
        fig.update_traces(marker=dict(size=8, line=dict(width=1, color="white")))
        c3.plotly_chart(style(fig), width="stretch")
        fig = px.box(v, x="label", y="object_fraction", color="label", color_discrete_map=CLASS_COLORS,
                     category_orders={"label": C.CLASSES}, points=False,
                     title="Dark-object area fraction (Otsu) by class")
        fig.update_layout(showlegend=False)
        c4.plotly_chart(style(fig), width="stretch")

        st.subheader("Sample images in view")
        thumbs(v.sample(min(6, n), random_state=0), lambda r: f"{r['label']} · {r['split']} · {r['width']}×{r['height']}")

# =========================================================================== TAB 3
with tab3:
    st.subheader("Baselines vs models (same split, same preprocessing)")
    rows = []
    for r in run:
        for s in ("val", "test"):
            rows.append({"model": r["model"] + (" ★" if r.get("selected") else ""), "type": r["kind"],
                         "features": r["feature_set"], "split": s, "threshold": r["threshold"],
                         **{m: r[s][m] for m in ("accuracy", "precision", "recall", "f1", "roc_auc")},
                         "n": r[s]["n"]})
    mt = pd.DataFrame(rows)
    st.dataframe(mt.pivot_table(index=["model", "type", "features"], columns="split",
                                values=["f1", "roc_auc", "accuracy"]).round(3),
                 width="stretch")
    st.caption("★ = deployed (best validation ROC-AUC among non-baseline models). Thresholds are tuned for F1 on "
               "validation only; test is scored once with the frozen model and threshold. Positive class = drone.")

    c = st.columns([1.2, 1, 1.4, 1, 1])
    model_names = [r["model"] for r in run]
    m_sel = c[0].selectbox("Model", model_names, index=model_names.index(bundle["model_name"]))
    s_sel = c[1].radio("Split", ["val", "test"], horizontal=True)
    default_thr = next(r["threshold"] for r in run if r["model"] == m_sel)
    thr = c[2].slider("Decision threshold  P(drone) ≥", 0.01, 0.99, float(default_thr), 0.01)
    cost_fn = c[3].number_input("Cost of a missed drone (FN)", 0.0, 1000.0, 10.0, 1.0)
    cost_fp = c[4].number_input("Cost of a false alarm (FP)", 0.0, 1000.0, 1.0, 1.0)

    p = preds[(preds["model"] == m_sel) & (preds["split"] == s_sel)].merge(
        df.drop(columns=["split"]), on="image_id", validate="one_to_one")
    y, sc = p["y_true"].values, p["p_drone"].values
    yhat = (sc >= thr).astype(int)
    tp, fp = int(((yhat == 1) & (y == 1)).sum()), int(((yhat == 1) & (y == 0)).sum())
    fn, tn = int(((yhat == 0) & (y == 1)).sum()), int(((yhat == 0) & (y == 0)).sum())
    mm = metrics_at(y, sc, thr)
    kk = st.columns(5)
    kk[0].metric("Precision", f"{mm['precision']:.3f}", help=f"{tp} TP / {tp + fp} predicted drone")
    kk[1].metric("Recall", f"{mm['recall']:.3f}", help=f"{tp} TP / {tp + fn} actual drones")
    kk[2].metric("F1", f"{mm['f1']:.3f}")
    kk[3].metric("Accuracy", f"{mm['accuracy']:.3f}", help=f"{tp + tn} correct / {len(y)} images")
    kk[4].metric("Total cost", f"{cost_fn * fn + cost_fp * fp:,.0f}", help=f"{fn} FN × {cost_fn:g} + {fp} FP × {cost_fp:g}")

    g1, g2, g3 = st.columns(3)
    cm = np.array([[tn, fp], [fn, tp]])
    fig = go.Figure(go.Heatmap(z=cm, x=["pred bird", "pred drone"], y=["true bird", "true drone"],
                               colorscale=SEQ_BLUE, showscale=False, text=cm, texttemplate="%{text}",
                               textfont=dict(size=18), xgap=2, ygap=2,
                               hovertemplate="%{y} / %{x}: %{z}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=f"Confusion matrix ({s_sel}, n={len(y)})")
    g1.plotly_chart(style(fig, 320), width="stretch")

    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    curve = pd.DataFrame([{"threshold": t, **{k2: metrics_at(y, sc, t)[k2] for k2 in ("precision", "recall")},
                           "cost": cost_fn * int(((sc < t) & (y == 1)).sum()) + cost_fp * int(((sc >= t) & (y == 0)).sum())}
                          for t in grid])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curve["recall"], y=curve["precision"], mode="lines", line=dict(width=2, color="#257de0"),
                             customdata=curve["threshold"], name="PR curve",
                             hovertemplate="thr %{customdata:.2f}<br>recall %{x:.3f}<br>precision %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[mm["recall"]], y=[mm["precision"]], mode="markers", name="current threshold",
                             marker=dict(size=12, color="#f47230", line=dict(width=2, color="white"))))
    fig.update_layout(title=f"Precision–recall (PR-AUC {mm['pr_auc']:.3f})", showlegend=False,
                      xaxis_title="recall", yaxis_title="precision")
    fig.update_xaxes(range=[0, 1.02]); fig.update_yaxes(range=[0, 1.02])
    g2.plotly_chart(style(fig, 320), width="stretch")
    fig = go.Figure(go.Scatter(x=curve["threshold"], y=curve["cost"], mode="lines",
                               line=dict(width=2, color="#257de0"),
                               hovertemplate="thr %{x:.2f}<br>cost %{y:,.0f}<extra></extra>"))
    fig.add_vline(x=thr, line_width=1, line_dash="dot", line_color=INK2)
    best_t = curve.loc[curve["cost"].idxmin(), "threshold"]
    fig.update_layout(title=f"Cost vs threshold (minimum at {best_t:.2f})", xaxis_title="threshold",
                      yaxis_title="cost")
    g3.plotly_chart(style(fig, 320), width="stretch")
    if s_sel == "test":
        st.info("You are viewing **test**. Choose thresholds on **val**; moving the slider on test is for "
                "illustration only and would leak test information into the decision.")

    st.subheader("Subgroup error audit")
    # size bands from TRAIN tertiles; many images can share one size, so drop repeated edges
    sizes = np.unique(df.loc[df["split"] == "train", "log_pixels"].quantile([1 / 3, 2 / 3]).values)
    size_edges = [-np.inf, *sizes, np.inf]
    size_labels = ["small", "medium", "large"] if len(sizes) == 2 else ["smaller", "larger"]
    p = p.assign(pred=yhat, error=(yhat != y).astype(int),
                 size_band=pd.cut(p["log_pixels"], size_edges, labels=size_labels).astype(str),
                 brightness_band=pd.cut(p["brightness_mean"], [-1, 85, 170, 256],
                                        labels=["dark", "mid", "bright"]).astype(str),
                 colour=np.where(p["is_grayscale"], "grayscale", "colour"))
    dim = st.selectbox("Slice by", ["colour", "size_band", "brightness_band", "orientation", "label",
                                    "ext", "source_split"])
    aud = p.groupby(dim).apply(lambda d: pd.Series({
        "n": len(d), "errors": int(d["error"].sum()), "error_rate": d["error"].mean(),
        "missed_drone_rate (FNR)": ((d["pred"] == 0) & (d["y_true"] == 1)).sum() / max(1, (d["y_true"] == 1).sum()),
        "false_alarm_rate (FPR)": ((d["pred"] == 1) & (d["y_true"] == 0)).sum() / max(1, (d["y_true"] == 0).sum()),
    }), include_groups=False).reset_index()
    aud["n"] = aud["n"].astype(int)
    aud["errors"] = aud["errors"].astype(int)
    a1, a2 = st.columns([1.2, 1])
    a1.dataframe(aud.round(3), hide_index=True, width="stretch")
    fig = px.bar(aud, x=dim, y="error_rate", color_discrete_sequence=["#257de0"],
                 hover_data={"n": True, "errors": True, "error_rate": ":.3f"},
                 title=f"Error rate by {dim} (overall {p['error'].mean():.3f})")
    fig.add_hline(y=p["error"].mean(), line_dash="dot", line_color=INK2, line_width=1)
    fig.update_yaxes(tickformat=".0%")
    a2.plotly_chart(style(fig, 300), width="stretch")
    small = aud[aud["n"] < 30]
    if len(small):
        st.caption(f"⚠️ {len(small)} subgroup(s) have fewer than 30 images; their rates are unstable.")

    st.subheader("Most confident mistakes")
    err = p[p["error"] == 1].assign(conf=lambda d: np.abs(d["p_drone"] - thr)).nlargest(6, "conf")
    if err.empty:
        st.success("No errors at this threshold.")
    else:
        thumbs(err, lambda r: f"true {r['label']} · P(drone) {r['p_drone']:.2f}")

# =========================================================================== TAB 4
with tab4:
    st.info("**Scope (from SYSTEM_CARD.md):** whole-image classifier for images where ONE bird or ONE drone is the "
            "main subject. It does not locate objects, cannot say 'neither', and is not validated for multi-object "
            "scenes, night/IR imagery, or tiny distant targets. Decision support only — never the sole basis for "
            "any engagement, safety or enforcement action.")
    thr_live = bundle["threshold"]
    st.caption(f"Model `{bundle['model_name']}` loaded from outputs/model_bundle.joblib · threshold {thr_live:.2f}")
    mode = st.radio("Input", ["Upload image(s)", "Pick a held-out test image", "Upload feature CSV"], horizontal=True)

    def warnings_for(feat: dict) -> list[str]:
        w = []
        if min(feat["width"], feat["height"]) < 32:
            w.append(f"Very small image ({feat['width']}×{feat['height']} px): features are unreliable.")
        if feat.get("is_grayscale"):
            w.append("Grayscale image: colour features are missing and will be imputed from training medians.")
        ood = [k for k, (lo, hi) in bundle["train_ranges"].items()
               if k in feat and pd.notna(feat[k]) and not lo <= feat[k] <= hi]
        if ood:
            w.append("Outside the 1–99% training range for: " + ", ".join(ood) + " — treat the score with caution.")
        return w

    def show_result(name: str, img, feat: dict) -> None:
        pr = float(predict_proba_drone(bundle, pd.DataFrame([feat]))[0])
        lab = "DRONE" if pr >= thr_live else "BIRD"
        c1, c2 = st.columns([1, 2])
        if img is not None:
            c1.image(img, caption=name, width="stretch")
        c2.markdown(f"### {'🛩️' if lab == 'DRONE' else '🐦'} {lab}")
        c2.progress(pr, text=f"P(drone) = {pr:.3f}   ·   P(bird) = {1 - pr:.3f}   ·   threshold {thr_live:.2f}")
        margin = abs(pr - thr_live)
        if margin < 0.1:
            c2.warning("Low margin: the score is within 0.10 of the threshold. Treat as uncertain.")
        for w in warnings_for(feat):
            c2.warning(w)

    if mode == "Upload image(s)":
        files = st.file_uploader("JPG / PNG / BMP / WEBP", type=["jpg", "jpeg", "png", "bmp", "webp"],
                                 accept_multiple_files=True)
        for up in files or []:
            data = up.getvalue()
            img = open_image(data)
            if img is None:
                st.error(f"{up.name}: could not decode this file as an image. Nothing was scored.")
                continue
            show_result(up.name, img, image_features(img))
            st.divider()
    elif mode == "Pick a held-out test image":
        test = df[df["split"] == "test"].sort_values("image_id")
        idx = st.number_input(f"Test image # (0–{len(test) - 1})", 0, len(test) - 1, 0)
        r = test.iloc[int(idx)]
        st.caption(f"True label: **{r['label']}** · group {r['group_id']}")
        img = open_image(img_path(r["rel_path"]))
        if img is None:
            st.error("Image file not found on disk; scoring from stored features instead.")
            show_result(r["image_id"], None, r[bundle["feature_columns"] + ["width", "height", "is_grayscale"]].to_dict())
        else:
            show_result(r["rel_path"], img, image_features(img))
    else:
        template = df[bundle["feature_columns"]].head(3)
        buf = io.StringIO()
        template.to_csv(buf, index=False)
        st.download_button("Download a template CSV (3 example rows)", buf.getvalue(), "feature_template.csv",
                           "text/csv")
        up = st.file_uploader("Feature CSV with the model's columns", type=["csv"])
        if up is not None:
            try:
                X = pd.read_csv(up)
            except Exception as e:                                        # noqa: BLE001
                st.error(f"Could not read CSV: {e}")
                st.stop()
            miss_cols = [c for c in bundle["feature_columns"] if c not in X.columns]
            if miss_cols:
                st.warning(f"{len(miss_cols)} expected column(s) missing — treated as missing values and imputed: "
                           f"{miss_cols[:10]}{' …' if len(miss_cols) > 10 else ''}")
            notes = []
            for col, (lo, hi) in C.VALID_RANGES.items():
                if col in X.columns:
                    vals = pd.to_numeric(X[col], errors="coerce")
                    bad = (~vals.between(lo, hi)) & vals.notna()
                    nonnum = vals.isna() & X[col].notna()
                    if bad.any() or nonnum.any():
                        notes.append(f"{col}: {int(bad.sum())} out of range [{lo}, {hi}], "
                                     f"{int(nonnum.sum())} non-numeric")
                        X.loc[bad | nonnum, col] = np.nan
            if notes:
                st.warning("Invalid values were set to missing (then imputed): " + "; ".join(notes))
            if "orientation" in X.columns:
                unseen = sorted(set(X["orientation"].dropna()) - set(df["orientation"]))
                if unseen:
                    st.warning(f"Unseen orientation value(s) {unseen} are ignored by the one-hot encoder.")
            pr = predict_proba_drone(bundle, X)
            out = pd.DataFrame({"row": range(len(X)), "P(drone)": pr.round(4),
                                "decision": np.where(pr >= thr_live, "drone", "bird"),
                                "n_missing_inputs": X.reindex(columns=bundle["feature_columns"]).isna().sum(axis=1)})
            st.dataframe(out, hide_index=True, width="stretch")
