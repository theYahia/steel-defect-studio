"""Steel-Defect-Studio — Streamlit demo (Hugging Face Space entry point).

Upload a steel-surface photo → segment defects → auto-write an inspection report (+ PDF).
Open-source learning artifact, not a КИИ-grade production system. See README for limits.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

st.set_page_config(page_title="Steel-Defect-Studio", page_icon="🔬", layout="wide")
st.markdown(
    """
    <style>
      :root { --ink:#26282e; --bg:#f7f5f1; }
      .stApp { background: var(--bg); }
      h1,h2,h3 { color: var(--ink); letter-spacing:-0.01em; }
      .block-container { max-width: 1100px; padding-top: 2rem; }
      p, label, .stMarkdown { color: var(--ink); line-height: 1.6; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Steel-Defect-Studio")
st.markdown(
    "Сегментация дефектов поверхности проката + авто-отчёт контроля. "
    "YOLO-seg · Anomalib · SAM2 few-shot. Открытый учебный проект — не сертифицированная система НК."
)

with st.sidebar:
    st.header("Параметры")
    weights = st.text_input("Веса seg-модели", value="runs/steel_yolo11s_seg/weights/best.pt")
    conf = st.slider("Порог уверенности", 0.1, 0.9, 0.30, 0.05)
    llm = st.selectbox("Бэкенд отчёта", ["template", "ollama", "openai"], index=0)

uploaded = st.file_uploader("Загрузите фото поверхности проката", type=["jpg", "jpeg", "png"])
if uploaded is None:
    st.info("Загрузите кадр — модель выделит дефекты и составит отчёт.")
    st.stop()

image = Image.open(uploaded)
if not Path(weights).exists():
    st.warning(f"Веса не найдены: `{weights}`. Обучите модель (`python -m steel_studio.train_seg`).")
    st.image(image, caption="Исходный кадр", use_container_width=True)
    st.stop()

from steel_studio.infer import SteelSegmenter  # noqa: E402
from steel_studio.report import generate_report  # noqa: E402
from steel_studio.viz import render  # noqa: E402

descriptions = {}
desc_path = ROOT / "data" / "steel" / "descriptions.json"
if desc_path.exists():
    descriptions = json.loads(desc_path.read_text(encoding="utf-8"))


@st.cache_resource
def _load(w: str, c: float):
    return SteelSegmenter(w, conf=c)


seg = _load(weights, conf)
class_index = {n: i for i, n in enumerate(seg.model.names.values())}

with st.spinner("Инференс…"):
    result = seg.predict(image)
    rendered = render(image, result, class_index)
    report = generate_report(result.defects, descriptions, llm=llm)

col1, col2 = st.columns([3, 2])
with col1:
    st.image(rendered, caption="Сегментация дефектов", use_container_width=True)
with col2:
    st.subheader("Отчёт контроля")
    st.write(report)
    st.caption(f"Найдено дефектов: {len(result.defects)}")
