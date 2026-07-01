---
title: Steel-Defect-Studio
emoji: 🔬
colorFrom: slate
colorTo: orange
sdk: streamlit
app_file: app.py
pinned: false
license: mit
---

# Steel-Defect-Studio — live demo

Open-source steel surface-defect segmentation + auto-written inspection report. Upload a
steel photo → defect masks + a Russian inspection summary. Learning artifact, not a КИИ-grade
NDT system. Full repo (training, anomaly/SAM2 layers, honesty panel): GitHub link in the model card.

> When pushing to a Hugging Face Space, the Space's `README.md` must start with the YAML
> block above. Also copy `data/steel/descriptions.json` into the Space (used by the LLM report).
