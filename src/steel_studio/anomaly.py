"""Unsupervised anomaly detection via Anomalib (PatchCore / PaDiM).

The depth angle: find defects you never labeled. Train on *defect-free* steel, flag anything
that deviates, and produce a pixel-level anomaly heatmap. Complements the supervised seg model
(which only knows the classes it was trained on).

STATUS: interface defined; the model calls are written against the Anomalib v2.x high-level
API (Engine + model + datamodule). The exact import paths shifted between Anomalib v1 and v2,
so this is verified live against the installed `anomalib>=2.2` on the GPU box before the final
run (see README "Implementation status"). Until then `fit`/`predict` raise a clear error if the
API differs, rather than silently returning wrong results.

    from steel_studio.anomaly import AnomalyEngine
    eng = AnomalyEngine(category="metal_nut")   # MVTec AD category
    eng.fit(); heatmap, score = eng.predict(image)
"""
from __future__ import annotations

from pathlib import Path

from .runtime import resolve_device


class AnomalyEngine:
    def __init__(self, model: str = "patchcore", category: str = "metal_nut",
                 data_root: str = "data/mvtec", device: str = "auto"):
        self.model_name = model
        self.category = category
        self.data_root = Path(data_root)
        self.device = resolve_device(device)
        self._model = None
        self._engine = None

    def _build(self):
        # Anomalib v2 high-level API. Adjust import paths if the installed version differs.
        from anomalib.data import MVTecAD
        from anomalib.engine import Engine
        from anomalib.models import Padim, Patchcore

        models = {"patchcore": Patchcore, "padim": Padim}
        self._datamodule = MVTecAD(root=str(self.data_root), category=self.category)
        self._model = models[self.model_name]()
        self._engine = Engine()

    def fit(self) -> None:
        if self._engine is None:
            self._build()
        self._engine.fit(model=self._model, datamodule=self._datamodule)

    def predict(self, image_path: str):
        """Return (heatmap ndarray HxW in 0..1, image-level anomaly score)."""
        if self._engine is None:
            raise RuntimeError("call fit() (or load a checkpoint) before predict()")
        preds = self._engine.predict(model=self._model, data_path=image_path)
        # preds shape depends on Anomalib version; normalized anomaly_map + pred_score expected.
        p = preds[0]
        return p["anomaly_map"].squeeze().cpu().numpy(), float(p["pred_score"])
