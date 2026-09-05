# Steel-Defect-Studio

Inspect steel surfaces for defects — segment them, find anomalies you never labeled, and
auto-write the inspection report. Built as the flagship of an Innopolis industrial-CV study
(topic #14, the strongest hire-signal of 21 themes).

> **Open-source learning artifact, not a КИИ-grade production system.** It demonstrates a full
> modern CV stack on open data. It does not integrate with plant SCADA, carries no ФСТЭК
> certification, and is not pitched against Cognex, Keyence, or the Russian import-substitution
> vendors (Дейтон, ВижнТех). The Russian market here is structurally closed to a solo vendor
> (КИИ 187-ФЗ + 44-ФЗ + gos-replacement); the value is engineering depth, shown honestly.

![demo](assets/demo.png)

## Not "yet another YOLO on steel"

Steel-defect benchmarks are saturated — a bare detector signals little. What makes this a real
artifact is **honest measurement**, not the headline number.

**Built and run in this repo:**
1. **Supervised segmentation** — YOLO11-seg on SteelDefectX, 25 defect classes, polygons from
   masks. The visible result.
2. **LLM inspection report** — detected classes + dataset descriptions → grounded Russian
   report + PDF, deterministic offline fallback. ([`report.py`](src/steel_studio/report.py))
3. **Honesty / robustness panel** — per-class mAP spread (which defects the model nails vs
   misses) **and** degradation under corruption (clean vs blur vs low-light), reported openly.
   ([`robustness.py`](src/steel_studio/robustness.py)) This is the differentiator recruiters reward.

**Designed extensions (interfaces + verified APIs, not run in this build):**
4. **Unsupervised anomaly detection** — Anomalib (PatchCore/PaDiM) for defects no label covers.
   Not run here: requires the ~4.9 GB MVTec AD corpus and defect-free training images, which
   SteelDefectX lacks. API verified; see [`anomaly.py`](src/steel_studio/anomaly.py).
5. **Few-shot SAM2** — segment an unseen defect from one point prompt. API verified against the
   official SAM2.1 interface; checkpoint/build deferred. See [`fewshot.py`](src/steel_studio/fewshot.py).

## Architecture

```
steel image ─┬─▶ YOLO11-seg ───▶ defect polygons + classes ─┐
             ├─▶ Anomalib ─────▶ anomaly heatmap + score ───┼─▶ viz overlay
             └─▶ SAM2 (prompt) ─▶ few-shot mask ────────────┘        │
                                                                      ▼
                  class descriptions ─▶ LLM report (+ PDF)   honesty panel (cross-dataset)
```

## Quickstart

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# Data — no API key. Pulls SteelDefectX (CC-BY-4.0) from HF, masks → YOLO-seg polygons.
python -m steel_studio.data_steel --out data/steel

# Train segmentation (overnight on RTX 3080)
python -m steel_studio.train_seg --data data/steel/data.yaml --epochs 100

# Evaluate — per-class mask mAP, written for the README (no hand-editing)
python -m steel_studio.eval --weights runs/steel_yolo11s_seg/weights/best.pt

# Demo
streamlit run app.py
```

## Results

> _From `python -m steel_studio.eval` on the 2,324-image val split (33,561 instances).
> YOLO11s-seg, 25 defect classes, 100 epochs @ 256 px. Do not hand-edit._

| Metric | Value |
|---|---|
| box mAP@50 | **0.698** |
| mask mAP@50 | **0.583** |
| mask mAP@50-95 | 0.309 |
| inference | 1.6 ms/frame (RTX 3080) |

**Per-class spread is the point — not a single headline.** The model nails visually distinct
defects and struggles with diffuse, low-contrast ones — shown openly:

| Strong (mask mAP@50) | Weak (mask mAP@50) |
|---|---|
| Crescent gap 0.995 · Punching 0.995 | Waist folding 0.152 |
| Oxide scale (plate) 0.946 · Patches 0.923 | Pitted surface 0.219 |
| Oil spot 0.829 · Water spot 0.816 | Crazing 0.379 · Silk spot 0.362 |

Full 25-class table: `reports/metrics.json`. Dataset: SteelDefectX (CC-BY-4.0) —
train 5,454 / val 2,324, 25 classes, polygons from binary masks. Hardware: single RTX 3080.

### Robustness (distribution shift)

Same weights, val set corrupted at inference (`python -m steel_studio.robustness`):

| Condition | mask mAP@50 | drop |
|---|---|---|
| clean | 0.583 | — |
| low light (×0.45 brightness) | 0.502 | −13.9% |
| Gaussian blur (r=2) | 0.368 | −37.0% |

The model is fairly light-robust but blur-fragile — useful to know before pointing it at a
real mill camera. This is the kind of number most portfolios hide; here it's the point.

## Implementation status

| Layer | Status |
|---|---|
| Data loader (SteelDefectX → YOLO-seg, via Parquet) | ✅ implemented + run + unit-tested |
| Segmentation train / eval / infer / viz | ✅ trained (box mAP50 0.698, mask 0.583) |
| LLM report (template + Ollama/OpenAI, PDF) | ✅ implemented (template path run) |
| Honesty / robustness panel | ✅ implemented + run (per-class + corruption) |
| Cross-dataset honesty (`honesty.py`) | 🔶 designed — needs a label-aligned out-of-domain steel set |
| Anomaly detection (Anomalib) | 🔶 designed, not run — needs ~4.9 GB MVTec + defect-free images; API verified |
| Few-shot SAM2 | 🔶 designed, not run — SAM2.1 API verified, checkpoint/build deferred |

🔶 = interface fixed and the library API confirmed against the official docs, but not executed
in this build (heavy downloads / out of scope for a portfolio demo). Marked plainly rather than
implied to work — that honesty is the whole point of the project.

## Limitations (read before judging)

- Trained on 256-px web-sourced steel imagery — domain shift to a specific mill (lighting,
  resolution, defect mix) degrades performance. The honesty panel quantifies exactly that.
- Segmentation polygons are derived from binary masks via contour extraction, so very thin or
  fragmented defects lose fidelity.
- Not a production NDT system: no calibration, no traceability, no certification.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q          # mask→polygon conversion — no GPU needed
```

## Provenance

Topic #14 from the Innopolis industrial-CV research sprint (heavy-max, composite 10.0,
"лучший hire-сигнал" of 21 themes). Build spec and market context:
`../../research/topics/14_cv_metallurgy_surface_defects/150_synthesis_2026-06.md`.

## License

Code: MIT. Data: SteelDefectX (CC-BY-4.0). Weights derive from Ultralytics YOLO (AGPL-3.0).

---

Telegram: [@vhodvai](https://t.me/vhodvai)
