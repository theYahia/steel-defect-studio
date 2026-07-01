"""Few-shot defect segmentation with SAM2 (Segment Anything 2).

The angle: a user uploads a steel photo with a defect type the supervised model never saw,
clicks/points at it, and SAM2 segments it zero-shot — no labeling, no retraining. This removes
the "$250k labelling" objection the research synthesis flags and shows range beyond a fixed
class set.

STATUS: interface defined; import paths + predict signature verified against the official
facebookresearch/sam2 README. SAM2 weights + the `sam2` package are large and GPU-bound, so the
checkpoint download + a live smoke test happen on the GPU box before the final run. Defaults use
SAM 2.1 (the improved release). A point or box prompt is required.

    from steel_studio.fewshot import FewShotSegmenter
    seg = FewShotSegmenter()                       # sam2.1_hiera_small
    mask = seg.segment(image, points=[(128, 96)])
"""
from __future__ import annotations

from .runtime import resolve_device


class FewShotSegmenter:
    def __init__(self, checkpoint: str = "checkpoints/sam2.1_hiera_small.pt",
                 config: str = "configs/sam2.1/sam2.1_hiera_s.yaml", device: str = "auto"):
        self.checkpoint = checkpoint
        self.config = config
        self.device = resolve_device(device)
        self._predictor = None

    def _build(self):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        model = build_sam2(self.config, self.checkpoint, device=self.device)
        self._predictor = SAM2ImagePredictor(model)

    def segment(self, image, points=None, box=None):
        """Return a boolean mask (HxW). Provide `points` [(x,y),...] or a `box` (x1,y1,x2,y2)."""
        import numpy as np
        import torch

        if self._predictor is None:
            self._build()
        autocast = torch.autocast(
            "cuda" if str(self.device) not in ("cpu",) else "cpu", dtype=torch.bfloat16
        )
        with torch.inference_mode(), autocast:
            self._predictor.set_image(np.array(image.convert("RGB")))
            pt = np.array(points) if points else None
            labels = np.ones(len(points)) if points else None
            masks, _, _ = self._predictor.predict(
                point_coords=pt, point_labels=labels,
                box=np.array(box) if box else None, multimask_output=False,
            )
        return masks[0].astype(bool)
