"""Evaluate a trained seg model — honest per-class mask mAP. Output feeds the README verbatim.
    python -m steel_studio.eval --weights runs/steel_yolo11s_seg/weights/best.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .runtime import resolve_device


def evaluate(weights: str, data: str, device: str = "auto") -> dict:
    from ultralytics import YOLO

    model = YOLO(weights)
    m = model.val(data=data, device=resolve_device(device), verbose=False)
    names = model.names

    # Segmentation metrics live under m.seg; box metrics under m.box.
    per_class = {}
    try:
        for i, cidx in enumerate(m.seg.ap_class_index):
            per_class[names[int(cidx)]] = {
                "mask_mAP50": round(float(m.seg.ap50[i]), 4),
                "mask_mAP50_95": round(float(m.seg.maps[int(cidx)]), 4),
            }
    except Exception as exc:  # noqa: BLE001
        per_class["_warning"] = f"per-class parse failed: {exc}"

    return {
        "weights": weights,
        "data": data,
        "overall": {
            "mask_mAP50": round(float(m.seg.map50), 4),
            "mask_mAP50_95": round(float(m.seg.map), 4),
            "box_mAP50": round(float(m.box.map50), 4),
        },
        "per_class": per_class,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data/steel/data.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="reports/metrics.json")
    args = ap.parse_args()

    result = evaluate(args.weights, args.data, args.device)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    o = result["overall"]
    print(f"\nmask mAP50={o['mask_mAP50']}  mask mAP50-95={o['mask_mAP50_95']}  box mAP50={o['box_mAP50']}")
    for cls, mm in result["per_class"].items():
        if isinstance(mm, dict) and "mask_mAP50" in mm:
            print(f"  {cls:<24} {mm['mask_mAP50']:.4f} / {mm['mask_mAP50_95']:.4f}")
    print(f"\nwritten → {args.out}  (paste into README — no hand-editing)")


if __name__ == "__main__":
    main()
