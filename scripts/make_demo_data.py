"""Generate a small SYNTHETIC drone/bird image set for demos and CI.

This is NOT the real dataset. It exists so a reviewer can exercise the whole
pipeline offline in ~1 minute, and it deliberately contains the problems the
pipeline must handle:
  * near-duplicate "video frame" sequences (tests the grouped split)
  * grayscale images (colour features become NaN, never zero)
  * one corrupt file, one exact duplicate, one file present under both labels

    python scripts/make_demo_data.py                 # -> data/raw_demo/
    python src/prepare.py --raw-dir data/raw_demo
"""
from __future__ import annotations

import argparse
import math
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]


def sky(w: int, h: int, rng: random.Random) -> Image.Image:
    top = np.array([rng.randint(40, 120), rng.randint(90, 170), rng.randint(170, 250)], float)
    bot = np.array([rng.randint(170, 240), rng.randint(190, 240), rng.randint(210, 255)], float)
    if rng.random() < 0.3:                                   # overcast
        g = rng.randint(120, 210)
        top, bot = np.array([g, g, g + 5], float), np.array([g + 30] * 3, float)
    t = np.linspace(0, 1, h)[:, None, None]
    arr = (top * (1 - t) + bot * t) * np.ones((1, w, 1))
    arr += np.random.default_rng(rng.randint(0, 10**6)).normal(0, 4, arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if rng.random() < 0.35:                                  # tree line
        d = ImageDraw.Draw(img)
        base = int(h * rng.uniform(0.8, 0.92))
        pts = [(0, h)] + [(x, base - rng.randint(0, h // 10)) for x in range(0, w + 20, 20)] + [(w, h)]
        d.polygon(pts, fill=(rng.randint(20, 60), rng.randint(60, 100), rng.randint(20, 50)))
    return img


def draw_drone(d: ImageDraw.ImageDraw, cx, cy, s, ang, col):
    arm = s
    for k in range(4):
        a = ang + math.pi / 4 + k * math.pi / 2
        x, y = cx + arm * math.cos(a), cy + arm * math.sin(a)
        d.line([(cx, cy), (x, y)], fill=col, width=max(2, int(s * 0.12)))
        r = s * 0.42
        d.ellipse([x - r, y - r * 0.35, x + r, y + r * 0.35], outline=col, width=max(1, int(s * 0.06)))
    b = s * 0.32
    d.rectangle([cx - b, cy - b * 0.7, cx + b, cy + b * 0.7], fill=col)
    if s > 15:
        d.line([(cx - b, cy + b), (cx - b * 1.4, cy + b * 1.8)], fill=col, width=2)
        d.line([(cx + b, cy + b), (cx + b * 1.4, cy + b * 1.8)], fill=col, width=2)


def draw_bird(d: ImageDraw.ImageDraw, cx, cy, s, ang, col):
    flap = random.uniform(-0.5, 0.6)
    pts_l = [(cx, cy), (cx - s * 0.6, cy - s * (0.35 + flap)), (cx - s * 1.4, cy - s * (0.1 + flap * 0.6))]
    pts_r = [(cx, cy), (cx + s * 0.6, cy - s * (0.35 + flap)), (cx + s * 1.4, cy - s * (0.1 + flap * 0.6))]
    wdt = max(2, int(s * 0.16))
    d.line(pts_l, fill=col, width=wdt, joint="curve")
    d.line(pts_r, fill=col, width=wdt, joint="curve")
    d.ellipse([cx - s * 0.18, cy - s * 0.1, cx + s * 0.18, cy + s * 0.3], fill=col)


def render(label: str, w: int, h: int, cx: float, cy: float, s: float, rng: random.Random,
           bright: float = 1.0) -> Image.Image:
    img = sky(w, h, rng)
    ss = 2
    big = img.resize((w * ss, h * ss))
    d = ImageDraw.Draw(big)
    g = rng.randint(10, 70)
    col = (g, g, g + rng.randint(0, 15)) if rng.random() < 0.85 else (230, 230, 230)
    (draw_drone if label == "drone" else draw_bird)(d, cx * ss, cy * ss, s * ss, rng.uniform(-0.3, 0.3), col)
    img = big.resize((w, h), Image.LANCZOS)
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.5)))
    if bright != 1.0:
        img = Image.fromarray(np.clip(np.asarray(img, float) * bright, 0, 255).astype(np.uint8))
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "raw_demo")
    ap.add_argument("--n-sequences", type=int, default=200, help="sequences per class")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    shutil.rmtree(a.out, ignore_errors=True)
    rng = random.Random(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    n = 0
    for label in ("bird", "drone"):
        out = a.out / label
        out.mkdir(parents=True, exist_ok=True)
        for sidx in range(a.n_sequences):
            w, h = rng.choice([(320, 240), (480, 360), (640, 480), (400, 400), (360, 480), (256, 256)])
            s = rng.uniform(0.05, 0.22) * min(w, h)
            cx, cy = rng.uniform(0.25, 0.75) * w, rng.uniform(0.2, 0.7) * h
            frames = 1 if rng.random() < 0.65 else rng.randint(2, 5)
            gray = rng.random() < 0.12
            ext = ".jpg" if rng.random() < 0.8 else ".png"
            seed = rng.randint(0, 10**6)
            for f in range(frames):
                frng = random.Random(seed)               # same background per sequence
                img = render(label, w, h, cx + f * rng.uniform(-3, 3), cy + f * rng.uniform(-2, 2),
                             s, frng, bright=1.0 + 0.01 * f)
                if gray:
                    img = img.convert("L")
                name = out / f"{label}_{sidx:04d}_f{f}{ext}"
                img.save(name, quality=85) if ext == ".jpg" else img.save(name)
                n += 1
    # deliberate data problems
    (a.out / "drone" / "corrupt_0001.jpg").write_bytes(b"not really a jpeg")
    shutil.copy2(a.out / "bird" / "bird_0000_f0.jpg" if (a.out / "bird" / "bird_0000_f0.jpg").exists()
                 else next((a.out / "bird").glob("*.jpg")), a.out / "bird" / "bird_dup_copy.jpg")
    src = next((a.out / "drone").glob("drone_0001_*"))
    shutil.copy2(src, a.out / "bird" / ("mislabelled_copy" + src.suffix))
    (a.out / "README.txt").write_text("Synthetic demo images generated by scripts/make_demo_data.py. Not real data.\n")
    print(f"Wrote {n + 3} files to {a.out}")


if __name__ == "__main__":
    main()
