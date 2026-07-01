"""Inspection report: defects + class descriptions → natural-language summary → PDF.

The LLM is pluggable. A deterministic template fallback always works offline, so the demo
never hard-depends on an API key. With `llm="ollama"` it calls a local model; with
`llm="openai"` it uses the OpenAI-compatible API (key from env). Keeping the report grounded
in the detected classes + dataset descriptions avoids hallucinated defect types.
"""
from __future__ import annotations

import os
from collections import Counter

SYSTEM = (
    "Ты инженер контроля качества металлопроката. По списку обнаруженных дефектов составь "
    "краткий отчёт: что найдено, вероятная причина, приоритет вмешательства (низкий/средний/"
    "высокий). Пиши по-русски, по делу, без воды. Не выдумывай дефекты вне списка."
)


def _context(defects, descriptions: dict[str, str]) -> str:
    counts = Counter(d.cls_name for d in defects)
    lines = []
    for cls, n in counts.most_common():
        desc = descriptions.get(cls, "")
        lines.append(f"- {cls} ×{n}: {desc}")
    return "\n".join(lines) if lines else "Дефектов не обнаружено."


def build_prompt(defects, descriptions: dict[str, str]) -> str:
    return f"Обнаруженные дефекты:\n{_context(defects, descriptions)}\n\nСоставь отчёт."


def _template_report(defects, descriptions: dict[str, str]) -> str:
    if not defects:
        return "Дефектов не обнаружено. Поверхность в пределах нормы."
    counts = Counter(d.cls_name for d in defects)
    max_conf = max(d.conf for d in defects)
    priority = "высокий" if (len(defects) >= 3 or max_conf >= 0.8) else "средний"
    body = "\n".join(
        f"• {cls} (×{n}) — {descriptions.get(cls, 'описание отсутствует')}"
        for cls, n in counts.most_common()
    )
    return (
        f"Обнаружено дефектов: {len(defects)} ({len(counts)} типов).\n\n"
        f"{body}\n\n"
        f"Приоритет вмешательства: {priority}. "
        f"Рекомендуется проверить участок и сопоставить с режимом прокатки/охлаждения."
    )


def generate_report(defects, descriptions: dict[str, str], llm: str = "template") -> str:
    """Return a Russian inspection summary. llm: "template" | "ollama" | "openai"."""
    if llm == "template":
        return _template_report(defects, descriptions)

    prompt = build_prompt(defects, descriptions)
    try:
        if llm == "ollama":
            import requests

            resp = requests.post(
                os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat"),
                json={
                    "model": os.environ.get("OLLAMA_MODEL", "qwen2.5:14b"),
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": prompt},
                    ],
                    "stream": False,
                },
                timeout=120,
            )
            return resp.json()["message"]["content"].strip()
        if llm == "openai":
            from openai import OpenAI

            client = OpenAI()
            out = client.chat.completions.create(
                model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt},
                ],
            )
            return out.choices[0].message.content.strip()
    except Exception as exc:  # noqa: BLE001 — never let report gen crash the demo
        return _template_report(defects, descriptions) + f"\n\n[LLM fallback: {exc}]"
    return _template_report(defects, descriptions)


def to_pdf(text: str, out_path: str, title: str = "Отчёт контроля поверхности") -> str:
    """Render the report text to a simple PDF (reportlab)."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    doc = SimpleDocTemplate(out_path, pagesize=A4)
    styles = getSampleStyleSheet()
    flow = [Paragraph(title, styles["Title"]), Spacer(1, 12)]
    for para in text.split("\n"):
        flow.append(Paragraph(para or "&nbsp;", styles["Normal"]))
        flow.append(Spacer(1, 6))
    doc.build(flow)
    return out_path
