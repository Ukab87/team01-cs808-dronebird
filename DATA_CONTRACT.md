# Data Contract — Drone vs Bird images

Executable version: `src/contract.py` (run by `prepare.py`, `pytest` and dashboard tab 1). If any check fails, `prepare.py` exits with code 1.

## Source & licence
| Item | Value |
|---|---|
| Dataset | Kaggle drone-vs-bird ("https://www.kaggle.com/datasets/muhammadsaoodsarwar/drone-vs-bird/data") **classification** images (folder per class: `bird/`, `drone/`)|
| Licence | Apache 2.0 Sythetic Data from open source GITHUB Repo  |
| Size used | ≈1,607 bird + 2,499 drone images (before removing duplication) |
| Stored in repo | `data/raw/`, downscaled to ≤ 320 px longest side by `scripts/make_subset.py` so the repo stays < 50 MB. This downscaled copy is the dataset of record. |

## Relational structure (4 tables, joined on `image_id`)
| Table | Grain | Key | Written to |
|---|---|---|---|
| `manifest` | one row per raw **file** | `rel_path` (PK), `image_id` (FK) | `outputs/tables/manifest.parquet` |
| `image_meta` | one row per unique **image content** | `image_id` (PK) | `outputs/tables/image_meta.parquet` |
| `dup_groups` | one row per unique image | `image_id` (PK), `group_id` | `outputs/tables/dup_groups.parquet` |
| **features** (analysis-ready) | **one row = one unique image** | `image_id` (PK), `group_id` (FK) | `outputs/features.parquet` |

* `image_id` = first 16 hex characters of SHA-1 of the file bytes, so identical files share a key.
* All joins use `pandas.merge(..., validate="one_to_one")`; a fan-out raises an error instead of silently duplicating rows.
* `group_id` = near-duplicate group: images with the **same pixel size** whose 8×8 RGB thumbnail is within a mean absolute difference of 6 grey levels of the group's **leader** (its first member in `image_id` order), e.g. consecutive video frames or re-saved copies. A 64-bit dHash was tried first and rejected (flat skies made unrelated images collide). Plain union-find chaining was also rejected: slowly drifting frames chained into one 907-image group, which unbalanced the split.

## Row-reconciliation rules (logged in `outputs/prep_log.json`)
1. Files outside a `bird`/`drone` folder are skipped and counted.
2. Exact duplicates with the **same** label are collapsed to one row (first path alphabetically).
3. Identical bytes under **both** labels are a label conflict: all copies are dropped.
4. Files that cannot be decoded are kept in `image_meta` with `decode_ok = False` and dropped from features.

## Columns
| Column | Type | Valid range | Missing allowed? |
|---|---|---|---|
| `image_id` | str (16 hex) | unique | no |
| `label` | str | {bird, drone} | no |
| `group_id` | str | — | no |
| `width`, `height` | int64 | 8 – 20,000 px | no |
| `aspect_ratio` | float | 0.05 – 20 | no |
| `log_pixels` | float | 4 – 20 | no |
| `brightness_mean` | float | 0 – 255 | no |
| `brightness_std` | float | 0 – 128 | no |
| `contrast_p95_p05` | float | 0 – 255 | no |
| `entropy` | float | 0 – 8 bits | no |
| `edge_density` | float | 0 – 1 | no |
| `sharpness_logvar` | float | −5 – 15 | no |
| `object_fraction` | float | 0 – 0.5 (Otsu minority area) | no |
| `r_mean`, `g_mean`, `b_mean`, `colorfulness` | float | 0 – 255 | **NaN only when `is_grayscale`** |
| `saturation_mean` | float | 0 – 1 | **NaN only when `is_grayscale`** |
| `hog_000` … `hog_323` | float | 0 – 1 | no |
| `orientation` | category | landscape / portrait / square | no (unseen values ignored at scoring) |
| `is_grayscale`, `ext`, `source_split`, `file_bytes`, `mode` | audit only | — | **never model inputs** (possible label shortcuts) |

## Missing-value policy
* **Never silent zero-filling.** Colour features of a grayscale image are *not applicable* and are stored as NaN. The check `colour NaN ⇔ grayscale` enforces this both ways.
* The model pipeline imputes with the **training-set** median and adds a missing-indicator column. Both are fitted inside the sklearn `Pipeline`.
* Sentinel checks: no zero width or height, and no colour image whose channel means are all exactly 0.
