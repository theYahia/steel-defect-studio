"""Generate the README hero image: run the trained seg model on diverse val frames,
overlay defect masks, save assets/demo.png.

Run after training:  python scripts/make_demo.py --weights runs/steel_yolo11s_seg/weights/best.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image  # noqa: E402

from steel_studio.infer import SteelSegmenter  # noqa: E402
from steel_studio.viz import render  # noqa: E402


def pick_diverse_frames(val_img_dir: Path, n: int) -> list[Path]:
    """Pick frames spanning different defect classes (by first token of the YOLO label)."""
    labels = val_img_dir.parent.parent / "labels" / "val"
    by_class: dict[str, Path] = {}
    for img in sorted(val_img_dir.glob("*.jpg")):
        lbl = labels / f"{img.stem}.txt"
        if not lbl.exists():
            continue
        lines = lbl.read_text().splitlines()
        if not lines:
            continue
        cls = lines[0].split()[0]
        by_class.setdefault(cls, img)  # first image seen per class
        if len(by_class) >= n:
            break
    return list(by_class.values())[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/steel_yolo11s_seg/weights/best.pt")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out", default="assets/demo.png")
    args = ap.parse_args()

    seg = SteelSegmenter(args.weights, conf=0.30)
    class_index = {name: i for i, name in enumerate(seg.model.names.values())}

    frames = pick_diverse_frames(ROOT / "data" / "steel" / "images" / "val", args.n)
    if not frames:
        raise SystemExit("no val frames found — run data_steel first")

    rendered = [render(Image.open(f), seg.predict(f), class_index) for f in frames]

    # Horizontal montage at a common height (upscale 256px tiles for legibility).
    h = max(im.height for im in rendered)
    scaled = [im.resize((int(im.width * h / im.height), h)) for im in rendered]
    gap = 12
    total_w = sum(im.width for im in scaled) + gap * (len(scaled) - 1)
    canvas = Image.new("RGB", (total_w, h), (247, 245, 241))
    x = 0
    for im in scaled:
        canvas.paste(im, (x, 0))
        x += im.width + gap

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    print(f"wrote {out}  ({len(frames)} frames, classes: {[f.stem for f in frames]})")


if __name__ == "__main__":
    main()
