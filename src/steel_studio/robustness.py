"""Robustness panel — the runnable half of the flagship's honesty story.

Evaluates the same weights on the clean val set vs corrupted copies (blur, low light) to show
how performance degrades under distribution shift. No extra dataset, no downloads — corruptions
are generated from the existing val images, labels reused. The drop is reported openly.

    python -m steel_studio.robustness --weights runs/steel_yolo11s_seg/weights/best.pt
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml
from PIL import Image, ImageEnhance, ImageFilter

from .eval import evaluate


def _corrupt(img: Image.Image, kind: str) -> Image.Image:
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=2.0))
    if kind == "lowlight":
        return ImageEnhance.Brightness(img.convert("RGB")).enhance(0.45)
    return img


def _build_corrupted_set(clean_yaml: Path, kind: str, out_root: Path) -> Path:
    cfg = yaml.safe_load(clean_yaml.read_text(encoding="utf-8"))
    base = Path(cfg["path"])
    src_img = base / cfg["val"]
    src_lbl = base / cfg["val"].replace("images", "labels")

    dst = out_root / kind
    dst_img = dst / "images" / "val"
    dst_lbl = dst / "labels" / "val"
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    for img_path in src_img.glob("*.jpg"):
        _corrupt(Image.open(img_path), kind).save(dst_img / img_path.name)
        lbl = src_lbl / f"{img_path.stem}.txt"
        if lbl.exists():
            shutil.copy(lbl, dst_lbl / lbl.name)

    data_yaml = dst / "data.yaml"
    data_yaml.write_text(
        "\n".join([
            f"path: {dst.resolve().as_posix()}",
            "train: images/val",  # unused for val
            "val: images/val",
            f"nc: {cfg['nc']}",
            f"names: {cfg['names']}",
        ]) + "\n",
        encoding="utf-8",
    )
    return data_yaml


def panel(weights: str, clean_yaml: str, kinds=("blur", "lowlight"), device: str = "auto") -> dict:
    clean = evaluate(weights, clean_yaml, device)["overall"]["mask_mAP50"]
    out_root = Path("data/_robustness")
    rows = {"clean": {"mask_mAP50": clean, "drop_pct": 0.0}}
    for kind in kinds:
        cy = _build_corrupted_set(Path(clean_yaml), kind, out_root)
        m = evaluate(weights, str(cy), device)["overall"]["mask_mAP50"]
        rows[kind] = {
            "mask_mAP50": m,
            "drop_pct": round(100 * (clean - m) / clean, 1) if clean else None,
        }
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Robustness panel: clean vs corrupted val.")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data/steel/data.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="reports/robustness.json")
    args = ap.parse_args()

    result = panel(args.weights, args.data, device=args.device)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nRobustness (mask mAP50 / drop%):")
    for k, v in result.items():
        print(f"  {k:<10} {v['mask_mAP50']:.4f}  (-{v['drop_pct']}%)")
    print(f"\nwritten → {args.out}")


if __name__ == "__main__":
    main()
