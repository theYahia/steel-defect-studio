"""Segmentation inference: YOLO-seg → defect instances (class, conf, mask polygon, bbox)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .runtime import resolve_device


@dataclass
class Defect:
    cls_name: str
    conf: float
    bbox: tuple[float, float, float, float]  # x1,y1,x2,y2 normalized
    polygon: list[tuple[float, float]] = field(default_factory=list)  # normalized


@dataclass
class SegResult:
    defects: list[Defect]
    width: int
    height: int


class SteelSegmenter:
    """Thin wrapper around an Ultralytics YOLO-seg model."""

    def __init__(self, weights: str | Path, device: str = "auto", conf: float = 0.30):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.device = resolve_device(device)
        self.conf = conf

    def predict(self, image) -> SegResult:
        r = self.model.predict(image, device=self.device, conf=self.conf, verbose=False)[0]
        h, w = r.orig_shape
        defects: list[Defect] = []
        polys = r.masks.xy if r.masks is not None else [None] * len(r.boxes)
        for b, poly in zip(r.boxes, polys):
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
            norm_poly = [(float(px) / w, float(py) / h) for px, py in poly] if poly is not None else []
            defects.append(
                Defect(
                    cls_name=r.names[int(b.cls)],
                    conf=float(b.conf),
                    bbox=(x1 / w, y1 / h, x2 / w, y2 / h),
                    polygon=norm_poly,
                )
            )
        return SegResult(defects, w, h)
