"""Image -> tabular feature extraction (shared by prepare.py, the tests and the dashboard).

Keeping this in one module guarantees that the live-scoring tab computes features
exactly the same way as the training pipeline (no train/serve skew).
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from skimage.feature import hog
from skimage.filters import laplace, sobel, threshold_otsu

from src import config as C


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def content_hash(data: bytes) -> str:
    """Primary key of an image = first 16 hex chars of SHA-1 of its bytes."""
    return hashlib.sha1(data).hexdigest()[:16]


def open_image(src: str | Path | bytes | BinaryIO) -> Image.Image | None:
    """Decode an image; return None (never raise) if the file is corrupt."""
    try:
        if isinstance(src, (bytes, bytearray)):
            src = io.BytesIO(src)
        img = Image.open(src)
        img.load()
        img = ImageOps.exif_transpose(img)
        return img
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return None


def is_grayscale(img: Image.Image) -> bool:
    """True for L/LA/1/I/F modes, or RGB images whose three channels are identical."""
    if img.mode in ("1", "L", "LA", "I", "I;16", "F"):
        return True
    rgb = np.asarray(img.convert("RGB").resize((64, 64)), dtype=np.int16)
    return bool(np.abs(rgb[..., 0] - rgb[..., 1]).max() <= 2
                and np.abs(rgb[..., 1] - rgb[..., 2]).max() <= 2)


# --------------------------------------------------------------------------
# Near-duplicate fingerprint
# --------------------------------------------------------------------------
def fingerprint(img: Image.Image) -> str:
    """8x8 RGB thumbnail (192 bytes) as hex. Two images are near-duplicates when
    they have the same pixel size and a mean absolute thumbnail difference
    <= config.NEAR_DUP_MAD (e.g. consecutive video frames, re-saved copies).

    A plain 64-bit dHash was tried first and rejected: on flat sky backgrounds
    its bits are dominated by noise, so it linked unrelated images.
    """
    t = np.asarray(img.convert("RGB").resize((C.FP_SIZE, C.FP_SIZE), Image.BILINEAR), dtype=np.uint8)
    return t.tobytes().hex()


def fingerprint_array(hexes) -> np.ndarray:
    return np.array([np.frombuffer(bytes.fromhex(h), dtype=np.uint8) for h in hexes], dtype=np.int16)


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
def _orientation(w: int, h: int) -> str:
    r = w / h
    if r > 1.1:
        return "landscape"
    if r < 0.9:
        return "portrait"
    return "square"


def image_features(img: Image.Image) -> dict:
    """Return the full feature dict for one decoded image.

    Colour features are NaN (not applicable) for grayscale images. They are
    never zero-filled: the model pipeline imputes them from training data only
    and adds a missing-indicator column.
    """
    w, h = img.size
    gray_flag = is_grayscale(img)
    rgb = np.asarray(img.convert("RGB").resize((C.STATS_SIZE, C.STATS_SIZE),
                                               Image.BILINEAR), dtype=np.float32)
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])

    f: dict = {
        "width": int(w),
        "height": int(h),
        "aspect_ratio": float(w / h),
        "log_pixels": float(np.log(w * h)),
        "orientation": _orientation(w, h),
        "is_grayscale": gray_flag,
    }

    # --- global intensity / texture -------------------------------------
    f["brightness_mean"] = float(gray.mean())
    f["brightness_std"] = float(gray.std())
    p5, p95 = np.percentile(gray, [5, 95])
    f["contrast_p95_p05"] = float(p95 - p5)
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    p = hist[hist > 0] / hist.sum()
    f["entropy"] = float(-(p * np.log2(p)).sum())
    g01 = gray / 255.0
    edges = sobel(g01)
    f["edge_density"] = float((edges > 0.1).mean())
    f["sharpness_logvar"] = float(np.log10(laplace(gray).var() + 1e-3))
    # Otsu split of the frame; the minority side approximates the object area.
    if gray.max() - gray.min() < 1e-6:
        f["object_fraction"] = 0.0
    else:
        t = threshold_otsu(gray)
        dark = float((gray <= t).mean())
        f["object_fraction"] = min(dark, 1.0 - dark)

    # --- colour (NaN = not applicable for grayscale) ---------------------
    if gray_flag:
        for c in C.COLOR_NUM:
            f[c] = np.nan
    else:
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        f["r_mean"], f["g_mean"], f["b_mean"] = float(r.mean()), float(g.mean()), float(b.mean())
        mx, mn = rgb.max(axis=2), rgb.min(axis=2)
        sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
        f["saturation_mean"] = float(sat.mean())
        rg, yb = r - g, 0.5 * (r + g) - b
        f["colorfulness"] = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2)
                                  + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))

    # --- shape: HOG on 64x64 grayscale -----------------------------------
    small = np.asarray(img.convert("L").resize((C.HOG_SIZE, C.HOG_SIZE), Image.BILINEAR),
                       dtype=np.float32) / 255.0
    hv = hog(small, orientations=C.HOG_ORIENT, pixels_per_cell=(C.HOG_PPC, C.HOG_PPC),
             cells_per_block=(C.HOG_CPB, C.HOG_CPB), block_norm="L2-Hys", feature_vector=True)
    assert hv.shape[0] == C.N_HOG, hv.shape
    for i, v in enumerate(hv):
        f[f"hog_{i:03d}"] = float(v)
    return f
