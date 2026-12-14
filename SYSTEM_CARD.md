# System / Model Card — Drone vs Bird image classifier (Team 01, CS-808)

**Model:** `outputs/model_bundle.joblib` — `hgb_hog`, a scikit-learn `Pipeline` (median imputation + missing indicators → scaling → one-hot → `HistGradientBoostingClassifier`, learning rate 0.05, 15 leaves) on 16 global image statistics plus 324 HOG shape features. Chosen for the best **validation** ROC-AUC among non-baseline models. Decision threshold **0.26** (F1-optimal on validation). Run `20261214-092957-5a70`, data hash `ea47f1f4b6d31d9d`; full details in `outputs/experiment_log.json`. An optional YOLO11n-cls CNN can be trained on the same split for comparison (`src/train_yolo.py`).

| Model (test set, n = 763) | Threshold | Accuracy | F1 (drone) | ROC-AUC |
|---|---|---|---|---|
| Majority-class baseline | 0.50 | 0.688 | 0.815 | 0.500 |
| Logistic regression, 16 stats (baseline) | 0.69 | 0.930 | 0.949 | 0.963 |
| Logistic regression, stats + HOG | 0.25 | 0.903 | 0.932 | 0.964 |
| **Gradient boosting, stats + HOG (deployed)** | 0.26 | **0.965** | **0.974** | **0.994** |

## Intended use & users
Course demonstration of a reproducible, leakage-safe pipeline. It answers: *"Is the main subject of this image a drone or a bird?"* Intended users: students, reviewers and analysts triaging still images or extracted video frames, with a human reviewing every decision. Output: P(drone) plus a label at a threshold tuned on validation.

## Data coverage & known biases
* Kaggle images. Mostly daylight, sky backgrounds, one object filling a good part of the frame; drone images over-represent consumer quadcopters.
* 4,106 files → 3,695 unique images after removing 411 exact duplicates; 2,438 drone (66 %) and 1,257 bird. Because of the imbalance, a model that always says "drone" is already 69 % accurate on test, so we report precision, recall, F1 and ROC-AUC.
* **Background shortcut:** logistic regression on 16 global statistics alone (brightness, colour, texture, size) reaches 0.963 test ROC-AUC. Drones are mostly photographed against open sky and birds more often close-up or among trees, so part of what the model learns is the scene, not the object. Expect lower accuracy on drones over trees or birds against plain sky.
* File format, source folder and image size can correlate with the label. They are **excluded** from the model and audited in dashboard tab 1.
* 2,084 images fall into 322 multi-image near-duplicate groups (mostly drone video frames). That is why the split is grouped (below).

## Validation protocol
* `StratifiedGroupKFold` on near-duplicate `group_id`, most balanced fold chosen → 2,148 / 784 / 763 images (58 / 21 / 21 %) in 1,160 / 385 / 388 groups. No group crosses splits (tested). An earlier chained grouping merged 907 drone frames into one group and skewed the split to 78 / 14 / 8; leader clustering fixed this.
* All preprocessing is fitted on train only (tested against train medians).
* Hyper-parameters and the threshold (F1-optimal) are chosen on **val**. Each frozen model is scored **once** on test.
* Baselines: majority class, and logistic regression on 16 simple statistics.
* Our earlier YOLO run reported 99.9 % accuracy on a **random** split. That figure is optimistic because near-duplicate frames could fall on both sides; the grouped split gives the honest number.

## Subgroup failure modes (see tab 3, "Subgroup error audit")
* **Grayscale images:** colour features are imputed, so the model relies on shape alone. Error rates are higher.
* **Small / low-resolution images:** HOG on a 64×64 resize loses wing and rotor detail.
* **Dark or backlit frames:** silhouettes remove texture, so birds with spread wings look like drones.
* **Light-coloured objects on bright sky:** the Otsu object area is unreliable.
Subgroups with fewer than 30 images are flagged as unstable.

## Drift & monitoring triggers
* Share of uploads outside the 1st–99th percentile **training** range of any statistic (the UI already warns per image) > 10 % in a week.
* Grayscale share or median image size shifts by > 2× compared with training (new cameras, IR, thumbnails).
* Mean P(drone) moves by > 0.15 from the validation mean, or more than 20 % of scores fall within ±0.10 of the threshold.
* Re-labelled audit sample of 100 images per month: recall on drones drops below the validation recall minus 0.10.
Any trigger → freeze the threshold, collect labelled samples, re-run `prepare.py` → `train.py` and compare in the experiment log.

## Ethical & operational risks
* **False negatives** (a missed drone) are costly in security settings. **False positives** waste response effort and may harm wildlife if acted on. The cost slider in tab 3 makes this trade-off explicit.
* Scores are not calibrated probabilities of a real-world threat.
* Images may show people or private property. Process only data you are entitled to use.

## Out of scope / refused uses
* **Refused:** using this model as the sole or automatic trigger for any kinetic, jamming, take-down or enforcement action against a drone, or for culling or deterring birds. A human must decide.
* Not for: locating or counting objects (it does not draw boxes), frames containing both or neither class (it always answers one of the two), night / thermal / radar imagery, tiny distant targets, or video tracking.
