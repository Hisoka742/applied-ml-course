"""All prompt variants used in the experiments."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PONYTAIL = (ROOT / "third_party" / "ponytail_SKILL.md").read_text(encoding="utf-8")
CAVEMAN = (ROOT / "third_party" / "caveman_SKILL.md").read_text(encoding="utf-8")

# ---------- naive prompts: what a person types first ----------
NAIVE_RU = (
    "Определи тональность отзыва покупателя об одежде из интернет-магазина. "
    "Тональность может быть позитивной, негативной или нейтральной.\n\nОтзыв: {text}"
)
NAIVE_EN = (
    "Determine the sentiment of a customer review of clothing bought from an online store. "
    "The sentiment can be positive, negative or neutral.\n\nReview: {text}"
)

# ---------- ponytail-style wrapper adapted to labelling ----------
# Same philosophy as the ponytail skill ("smallest thing that fully solves the task"),
# rewritten for a labelling job instead of coding.
PONYTAIL_LABELER = (
    "You are a lazy senior annotator. The best answer is the shortest one that fully solves the task. "
    "Do exactly what is asked and nothing more: no explanations, no restating the input, no hedging, "
    "no markdown. If the task asks for a label, output only the label."
)

# ---------- compact label codes ----------
CODES = {"-": "neg", "0": "neu", "+": "pos"}
CODE_OF = {v: k for k, v in CODES.items()}

GUIDE_EN = """Label the overall sentiment of a customer review of clothing bought online.
Codes:
+ positive: the customer is satisfied overall (small remarks like "slightly large" are fine).
- negative: the customer is dissatisfied overall: defect, poor quality, "don't buy", money wasted, \
item never arrived and no refund, wrong item, or an explicit "I don't like it".
0 neutral: mixed or mild: size/colour/description mismatch without a clear verdict, slow delivery, \
item not received but refunded, pros and cons balanced.
Reviews may be in any language."""

GUIDE_RU = """Определи общую тональность отзыва покупателя об одежде из интернет-магазина.
Коды:
+ позитивный: покупатель в целом доволен (мелкие замечания вроде «чуть великовато» допустимы).
- негативный: покупатель в целом недоволен: брак, плохое качество, «не покупайте», деньги на ветер, \
товар не пришёл и деньги не вернули, прислали не тот товар, или явное «мне не нравится».
0 нейтральный: смешанно или мягко: не подошёл размер/цвет/описание без явного вердикта, долгая доставка, \
товар не пришёл, но деньги вернули, плюсы и минусы уравновешены.
Отзывы могут быть на любом языке."""

ANSWER_CODE_EN = "Answer with one character only: +, - or 0."
NAIVE_EN_CODES = (
    "Determine the sentiment of a customer review of clothing bought from an online store.\n"
    "Answer with one character only: + (positive), - (negative) or 0 (neutral)."
)


def fewshot_block(examples: list[dict]) -> str:
    lines = ["Examples:"]
    for e in examples:
        lines.append(f"Review: {e['text'].strip()}\nLabel: {CODE_OF[e['gold']]}")
    return "\n\n".join(lines)


def batch_user(items: list[dict], max_chars: int | None = None) -> str:
    rows = []
    for i, it in enumerate(items, 1):
        t = " ".join(it["text"].split())
        if max_chars:
            t = t[:max_chars]
        rows.append(f"{i}. {t}")
    return "\n".join(rows)


BATCH_FORMAT_LINES = (
    "You get N numbered reviews. Output exactly N lines, one per review, in the form "
    "`<number> <code>` (e.g. `1 +`). No other text."
)
BATCH_FORMAT_JSON = (
    'You get N numbered reviews. Output JSON {"labels": [...]} with exactly N codes in order. No other text.'
)


def label_schema(n: int | None = None) -> dict:
    """json_schema response_format for structured output (single item or batch)."""
    if n is None:
        props = {"label": {"type": "string", "enum": list(CODES)}}
        req = ["label"]
    else:
        props = {"labels": {"type": "array", "items": {"type": "string", "enum": list(CODES)}, "minItems": n, "maxItems": n}}
        req = ["labels"]
    return {
        "type": "json_schema",
        "json_schema": {"name": "labels", "strict": True,
                        "schema": {"type": "object", "properties": props, "required": req, "additionalProperties": False}},
    }


def dumps(o) -> str:
    return json.dumps(o, ensure_ascii=False)
