"""Honesty panel — the flagship differentiator.

Recruiters discount a model evaluated only on its own held-out split. This module measures
the generalization gap: same weights, evaluated on the in-domain val set vs an out-of-domain
dataset (a different steel-defect or anomaly benchmark). A large drop is shown openly, not
hidden — that self-awareness is the hire signal the research synthesis calls out explicitly.

    python -m steel_studio.honesty --weights runs/steel_yolo11s_seg/weights/best.pt \
        --in-domain data/steel/data.yaml --out-domain data/steel_ood/data.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .eval import evaluate


def panel(weights: str, in_domain: str, out_domain: str, device: str = "auto") -> dict:
    ind = evaluate(weights, in_domain, device)
    ood = evaluate(weights, out_domain, device)
    a = ind["overall"]["mask_mAP50"]
    b = ood["overall"]["mask_mAP50"]
    gap = round(a - b, 4)
    return {
        "in_domain": {"data": in_domain, "mask_mAP50": a},
        "out_domain": {"data": out_domain, "mask_mAP50": b},
        "generalization_gap_mAP50": gap,
        "relative_drop_pct": round(100 * gap / a, 1) if a else None,
        "verdict": (
            "strong domain shift — model is dataset-specific"
            if a and gap / a > 0.3
            else "moderate generalization"
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Cross-dataset generalization panel.")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--in-domain", required=True)
    ap.add_argument("--out-domain", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="reports/honesty.json")
    args = ap.parse_args()

    result = panel(args.weights, args.in_domain, args.out_domain, args.device)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
