"""Copy the Kaggle drone-vs-bird images into data/raw/, downscaled so the repo stays < 50 MB.

    python scripts/make_subset.py --src "C:/datasets/drone_vs_bird"
    python scripts/make_subset.py --src "C:/datasets/drone_vs_bird" --max-side 256 --per-class 1500

* Keeps the folder structure (bird/, drone/ and any train/val/test level).
* Keeps each file's format (a PNG stays PNG) so provenance fields stay honest.
* Deterministic: files are processed in sorted order; --per-class keeps the first N.
* The downscaled copy IS the project's dataset of record; commit data/raw/.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="downloaded Kaggle folder")
    ap.add_argument("--dst", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--max-side", type=int, default=320)
    ap.add_argument("--per-class", type=int, default=0, help="0 = keep all")
    ap.add_argument("--quality", type=int, default=85)
    a = ap.parse_args()
    if not a.src.is_dir():
        raise SystemExit(f"Not a folder: {a.src}")
    shutil.rmtree(a.dst, ignore_errors=True)
    kept: dict[str, int] = {}
    corrupt = 0
    for p in sorted(a.src.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMG_EXT:
            continue
        cls = p.parent.name.lower().rstrip("s")
        if cls not in ("bird", "drone"):
            continue
        if a.per_class and kept.get(cls, 0) >= a.per_class:
            continue
        out = a.dst / p.relative_to(a.src)
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            img = ImageOps.exif_transpose(Image.open(p))
            img.thumbnail((a.max_side, a.max_side))
            if out.suffix.lower() in (".jpg", ".jpeg"):
                img.convert("RGB").save(out, quality=a.quality)
            else:
                img.save(out)
        except Exception:                                   # noqa: BLE001
            shutil.copy2(p, out)                            # keep corrupt files: prepare.py flags them
            corrupt += 1
        kept[cls] = kept.get(cls, 0) + 1
    mb = sum(f.stat().st_size for f in a.dst.rglob("*") if f.is_file()) / 1e6
    print(f"Copied {kept} to {a.dst} ({mb:.1f} MB; {corrupt} undecodable kept as-is)")
    if mb > 50:
        print("Over 50 MB: rerun with a smaller --max-side (e.g. 256) or --per-class.")


if __name__ == "__main__":
    main()
