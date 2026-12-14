"""Central configuration: paths, seeds, feature lists, contract constants.

Every path is resolved relative to the repository root, so the project runs
from any clone location without editing hardcoded paths.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
# Raw images: data/raw/<class>/*.jpg  or  data/raw/<split>/<class>/*.jpg
# Override with the environment variable DVB_RAW_DIR or `prepare.py --raw-dir`.
RAW_DIR = Path(os.environ.get("DVB_RAW_DIR", DATA_DIR / "raw"))

OUT_DIR = ROOT / "outputs"
TABLES_DIR = OUT_DIR / "tables"
FEATURES_PATH = OUT_DIR / "features.parquet"
SPLITS_PATH = OUT_DIR / "splits.parquet"
PREDICTIONS_PATH = OUT_DIR / "predictions.parquet"
MODEL_PATH = OUT_DIR / "model_bundle.joblib"
EXPERIMENT_LOG = OUT_DIR / "experiment_log.json"
PREP_LOG = OUT_DIR / "prep_log.json"

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
SEED = 808

# --------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------
CLASSES = ["bird", "drone"]          # index 0 = bird, 1 = drone
POSITIVE = "drone"                   # positive class for precision / recall
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLIT_FOLDER_NAMES = {"train", "val", "valid", "validation", "test"}

# --------------------------------------------------------------------------
# Feature extraction
# --------------------------------------------------------------------------
STATS_SIZE = 128          # image resized to 128x128 for colour / texture stats
HOG_SIZE = 64             # image resized to 64x64 grayscale for HOG
HOG_ORIENT = 9
HOG_PPC = 16              # pixels per cell
HOG_CPB = 2               # cells per block  -> 3x3 blocks x 2x2 cells x 9 = 324
N_HOG = 324
FP_SIZE = 8              # near-duplicate fingerprint: 8x8 RGB thumbnail
NEAR_DUP_MAD = 6         # same size and mean |diff| <= 6 grey levels => same group

# Columns of the feature table -------------------------------------------------
META_NUM = ["width", "height", "aspect_ratio", "log_pixels"]
STAT_NUM = [
    "brightness_mean", "brightness_std", "contrast_p95_p05", "entropy",
    "edge_density", "sharpness_logvar", "object_fraction",
]
COLOR_NUM = ["r_mean", "g_mean", "b_mean", "saturation_mean", "colorfulness"]
HOG_COLS = [f"hog_{i:03d}" for i in range(N_HOG)]
CAT_COLS = ["orientation"]           # landscape / portrait / square

STATS_FEATURES = META_NUM + STAT_NUM + COLOR_NUM          # "simple" feature set
NUMERIC_FEATURES = STATS_FEATURES + HOG_COLS              # "full" feature set
ALL_FEATURES = NUMERIC_FEATURES + CAT_COLS

# Columns that are recorded for auditing but are NEVER model inputs
# (file extension / source folder could act as label shortcuts).
AUDIT_ONLY = ["ext", "source_split", "file_bytes", "is_grayscale"]

# --------------------------------------------------------------------------
# Data contract: valid ranges (inclusive). NaN is allowed only where listed.
# --------------------------------------------------------------------------
VALID_RANGES = {
    "width": (8, 20000),
    "height": (8, 20000),
    "aspect_ratio": (0.05, 20.0),
    "log_pixels": (4.0, 20.0),
    "brightness_mean": (0.0, 255.0),
    "brightness_std": (0.0, 128.0),
    "contrast_p95_p05": (0.0, 255.0),
    "entropy": (0.0, 8.0),
    "edge_density": (0.0, 1.0),
    "sharpness_logvar": (-5.0, 15.0),
    "object_fraction": (0.0, 0.5),
    "r_mean": (0.0, 255.0),
    "g_mean": (0.0, 255.0),
    "b_mean": (0.0, 255.0),
    "saturation_mean": (0.0, 1.0),
    "colorfulness": (0.0, 255.0),
}
# Colour features are "not applicable" (NaN) for grayscale images, by design.
NULLABLE = set(COLOR_NUM)

# --------------------------------------------------------------------------
# Split
# --------------------------------------------------------------------------
TEST_FRACTION = 0.20      # of groups (StratifiedGroupKFold, 5 folds -> 1 fold)
VAL_FRACTION = 0.25       # of the remaining groups (4 folds -> 1 fold) = 20 % overall
