"""Fine-tune a YOLO segmentation model on SteelDefectX defect polygons.

Defaults tuned for a single RTX 3080. Long runs go overnight:
    python -m steel_studio.train_seg --data data/steel/data.yaml --epochs 100
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .runtime import resolve_device


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune YOLO-seg for steel defect segmentation.")
    ap.add_argument("--model", default="yolo11s-seg.pt", help="base seg weights")
    ap.add_argument("--data", default="data/steel/data.yaml")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=256, help="SteelDefectX images are 256px")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--name", default="steel_yolo11s_seg")
    ap.add_argument("--fraction", type=float, default=1.0)
    args = ap.parse_args()

    from ultralytics import YOLO

    repo_root = Path(__file__).resolve().parents[2]
    project = str(repo_root / "runs")
    device = resolve_device(args.device)
    print(f"[train] data={args.data} device={device} model={args.model}")

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=project,
        name=args.name,
        patience=20,
        fraction=args.fraction,
        plots=True,
    )
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    print(f"[train] done — best weights: {best}")


if __name__ == "__main__":
    main()
