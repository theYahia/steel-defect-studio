"""Drawing: overlay defect masks + labels (and optional anomaly heatmap) on a steel image.

Palette follows impeccable.style — tinted, distinct per class, no neon. Per-class colors are
assigned deterministically by index so the legend is stable across runs.
"""
from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

# A calm, distinguishable categorical palette (tinted, OKLCH-ish → RGB).
PALETTE = [
    (200, 96, 88), (96, 158, 120), (120, 132, 200), (210, 168, 96),
    (170, 110, 170), (96, 168, 178), (188, 132, 96), (140, 150, 92),
    (188, 110, 130), (110, 140, 170),
]
TEXT = (38, 40, 46)
PANEL = (244, 242, 238)


def _font(size: int = 14):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def color_for(idx: int) -> tuple[int, int, int]:
    return PALETTE[idx % len(PALETTE)]


def render(image: Image.Image, result, class_index: dict[str, int] | None = None) -> Image.Image:
    """Overlay defect polygons + labels. `class_index` keeps colors stable per class name."""
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    small = _font(13)

    for d in result.defects:
        idx = class_index.get(d.cls_name, 0) if class_index else 0
        color = color_for(idx)
        if d.polygon:
            pts = [(x * w, y * h) for x, y in d.polygon]
            draw.polygon(pts, fill=(*color, 70), outline=(*color, 230), width=2)
        x1, y1, x2, y2 = d.bbox[0] * w, d.bbox[1] * h, d.bbox[2] * w, d.bbox[3] * h
        draw.rectangle([x1, y1, x2, y2], outline=(*color, 255), width=2)
        draw.text((x1, max(0, y1 - 15)), f"{d.cls_name} {d.conf:.2f}", fill=color, font=small)

    if result.defects:
        summary = ", ".join(sorted({d.cls_name for d in result.defects}))
        pad = 6
        draw.rectangle([0, 0, w, 22 + pad], fill=(*PANEL, 235))
        draw.text((pad, pad), f"Дефекты: {summary}", fill=TEXT, font=small)
    return img


def overlay_heatmap(image: Image.Image, heatmap, alpha: float = 0.45) -> Image.Image:
    """Blend a single-channel anomaly heatmap (HxW, 0..1 ndarray) over the image."""
    import numpy as np

    base = image.convert("RGB").resize((heatmap.shape[1], heatmap.shape[0]))
    hm = (np.clip(heatmap, 0, 1) * 255).astype("uint8")
    # map intensity to a calm clay ramp (no jet/rainbow)
    color = np.zeros((*hm.shape, 3), dtype="uint8")
    color[..., 0] = hm                      # red rises with anomaly
    color[..., 1] = (hm * 0.35).astype("uint8")
    color[..., 2] = (hm * 0.30).astype("uint8")
    blended = (np.array(base) * (1 - alpha) + color * alpha).astype("uint8")
    return Image.fromarray(blended)
