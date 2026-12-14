# Drone vs Bird — reproducible image-classification pipeline (CS-808, Team 01)

End-to-end, locally reproducible data product. It takes raw drone/bird images through a validated multi-table preparation step, a leakage-safe scikit-learn pipeline and an automated test suite into a 4-tab Streamlit dashboard. It builds on our earlier YOLO drone/bird classifier and fixes its main weakness: the 99.9 % accuracy came from a **random** split, where near-duplicate video frames could sit in both train and validation. Here every split is **grouped by near-duplicate cluster**.

```
data/raw/{bird,drone}/*.jpg
   │  (1) src/prepare.py  manifest → decode → de-dup → near-dup groups → validated joins → contract
   ▼      outputs/features.parquet  (+ tables/, prep_log.json with row reconciliation)
   │  (2) src/train.py    StratifiedGroupKFold split → baselines vs models → threshold on val → test once
   ▼      outputs/model_bundle.joblib, experiment_log.json, predictions.parquet, splits.parquet
   │  (3) pytest          contract, joins, leakage, train-only preprocessing, end-to-end smoke tests
   ▼
   (4) streamlit run app.py   Data health · EDA · Model & decision lab · Live scoring
   (5) SYSTEM_CARD.md + DATA_CONTRACT.md
```

## Quick start (3 commands, from the repository root)
```bash
pip install -r requirements.txt
python src/prepare.py && python src/train.py && pytest
streamlit run app.py
```
Use Python 3.12 or 3.13 in a fresh virtual environment. On Windows PowerShell, run the second line as three separate commands if `&&` is not supported (PowerShell 5). Everything runs offline on CPU in about 1–2 minutes for the full dataset.

## Data
The raw images live in `data/raw/bird/` and `data/raw/drone/` (an extra `train/ val/ test/` level is also accepted and recorded only as `source_split`). They are a downscaled copy of the Kaggle dataset, made with:
```bash
python scripts/make_subset.py --src "C:/path/to/kaggle/drone_vs_bird"     # ≤ 320 px, keeps folder structure
```
To try the pipeline without the real data, generate a **synthetic** demo set (planted near-duplicates, grayscale images, a corrupt file and a mislabelled copy):
```bash
python scripts/make_demo_data.py --out data/raw
```
Details, keys, valid ranges and missing-value policy: [DATA_CONTRACT.md](DATA_CONTRACT.md).

## Optional: deep model on the same split
```bash
pip install ultralytics
python src/train_yolo.py --epochs 50 --device 0      # GPU; use --device cpu --epochs 5 for a quick check
```
This retrains our YOLO11n-cls classifier on **the same** grouped train/val/test split and appends its results to the experiment log, so it appears in dashboard tab 3 next to the sklearn models. It is not part of the graded 3-command path.

## Repository tree
```
team01-cs808-dronebird/
├── README.md               setup, quickstart, contributions
├── SYSTEM_CARD.md          1-page system / model card
├── DATA_CONTRACT.md        grain, keys, types, ranges, missingness policy, licence
├── requirements.txt        pinned dependencies
├── app.py                  4-tab Streamlit dashboard (loads the saved bundle; never retrains)
├── data/raw/               immutable raw images (bird/, drone/)
├── scripts/
│   ├── make_subset.py      Kaggle folder → downscaled data/raw (< 50 MB)
│   └── make_demo_data.py   synthetic demo/CI image set
├── src/
│   ├── config.py           paths, seed, feature lists, valid ranges
│   ├── features.py         image → features (shared by prepare, tests and the app)
│   ├── contract.py         executable data contract
│   ├── prepare.py          raw → outputs/features.parquet (+ tables, prep log)
│   ├── modeling.py         grouped split, pipeline factory, metrics
│   ├── train.py            baselines vs models → model_bundle.joblib + experiment log
│   └── train_yolo.py       optional CNN on the same split
├── tests/test_pipeline.py  16 pytest checks
└── outputs/                generated: features.parquet, model_bundle.joblib, experiment_log.json, …
```

## What is tested (`pytest`)
| Area | Tests |
|---|---|
| Schema & contract | contract passes; contract catches planted violations; PK unique + dtypes; NaN (not 0) for missing colour |
| Joins & reconciliation | logged counts add up; cross-label duplicates dropped; near-dup grouping links frames, not strangers |
| Split & leakage | groups disjoint across train/val/test; no image in two splits; split deterministic; imputer medians = train medians |
| Experiment log | required fields; baselines + models; exactly one deployed model; model beats majority baseline on test |
| End-to-end smoke | artifact scores rows with missing numeric, missing / unseen category; raw image → features → score matches stored features; corrupt upload rejected |

## Dashboard
1. **Data health & provenance:** row reconciliation, contract pass/fail, missingness by column / class / split, shortcut audit (file type, source folder).
2. **EDA & slicing:** split / class / colour / orientation / width filters; KPIs with denominators; class-by-split bars, feature histograms, size scatter, sample images.
3. **Model & decision lab:** baselines vs models on val and test; threshold slider with live precision / recall / F1 / cost; confusion matrix; PR and cost curves; subgroup error audit; most confident mistakes.
4. **Live scoring:** upload images (or a feature CSV, or pick a test image); validates corrupt, tiny, grayscale and out-of-range inputs with warnings; shows P(drone), the decision and the System Card scope caveats.

## Team member contributions
| Member | Contributions |
|---|---|
| Lt Cdr Muhammad Basit Farooq PN | Original YOLO drone/bird classifier, feature extraction, prepare.py, data contract, dashboard tabs 1–2 |
| Lt Aqeel Akbar PN | Grouped split & training pipeline, experiment log, test suite, dashboard tabs 3–4, System Card |

## Reproducibility notes
* All paths are resolved from the repository root (`src/config.py`); no hardcoded machine paths.
* Seed `808` for every split and model; split assignments are saved to `outputs/splits.parquet`.
* `experiment_log.json` records the timestamp, model, parameters, split sizes and groups, val/test metrics, threshold and a hash of the feature table.
