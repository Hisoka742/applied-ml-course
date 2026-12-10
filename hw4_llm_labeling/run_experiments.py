"""All experiments of HW4. Usage: python run_experiments.py [stage ...]
Stages: ladder, batch, models, yandex, cache, extras, all.  Results -> results/runs.json, results/preds/."""
from __future__ import annotations

import sys
from collections import Counter

from hwlab import prompts as P
from hwlab.llm import spent
from hwlab.runner import Cfg, load, run

TEST, DEV = load("test"), load("dev")
DEFAULT = "google/gemini-2.5-flash-lite"
# 6 hand-picked tricky shots from the dev split (never from test)
SHOTS = [DEV[i] for i in (1, 18, 23, 12, 39, 25)]

SYS_GUIDE = P.GUIDE_EN + "\n" + P.ANSWER_CODE_EN
SYS_GUIDE_FEW = P.GUIDE_EN + "\n\n" + P.fewshot_block(SHOTS) + "\n\n" + P.ANSWER_CODE_EN
SYS_MANY = P.GUIDE_EN + "\n\n" + P.fewshot_block(DEV[:30]) + "\n\n" + P.ANSWER_CODE_EN
SYS_GUIDE_RU =P.GUIDE_RU + "\nОтветь одним символом: +, - или 0."


def ladder():
    """One improvement at a time on the default model, one review per request."""
    cfgs = [
        Cfg("00_baseline_ru", "prompt", user=P.NAIVE_RU, parse="free", note="naive Russian prompt, free-text answer"),
        Cfg("01_en_prompt", "prompt", user=P.NAIVE_EN, parse="free", note="same prompt in English"),
        Cfg("02_ponytail_skill", "wrapper", system=P.PONYTAIL, user=P.NAIVE_EN, parse="free",
            note="original ponytail SKILL.md as system prompt"),
        Cfg("03_caveman_skill", "wrapper", system=P.CAVEMAN, user=P.NAIVE_EN, parse="free",
            note="caveman SKILL.md (terse-output skill) as system prompt"),
        Cfg("04_ponytail_labeler", "wrapper", system=P.PONYTAIL_LABELER, user=P.NAIVE_EN, parse="free",
            note="ponytail idea rewritten for labelling (5 lines)"),
        Cfg("05_short_codes", "output", user=P.NAIVE_EN_CODES + "\n\nReview: {text}", parse="code", max_tokens=3,
            note="label codes + - 0, max_tokens=3"),
        Cfg("06_json_schema", "output", user=P.NAIVE_EN_CODES.replace("Answer with one character only", "Return JSON with the label")
            + "\n\nReview: {text}", parse="json", response_format=P.label_schema(), note="strict json_schema structured output"),
        Cfg("07_guidelines_ru", "prompt", system=SYS_GUIDE_RU, user="Отзыв: {text}", parse="code", max_tokens=3,
            note="labelling guideline in Russian + codes"),
        Cfg("08_guidelines_en", "prompt", system=SYS_GUIDE, user="Review: {text}", parse="code", max_tokens=3,
            note="labelling guideline in English + codes"),
        Cfg("09_fewshot", "prompt", system=SYS_GUIDE_FEW, user="Review: {text}", parse="code", max_tokens=3,
            note="guideline + 6 few-shot examples from dev"),
        Cfg("11_manyshot30", "prompt", system=SYS_MANY, user="Review: {text}", parse="code", max_tokens=3, note="guideline + 30 dev examples (many-shot)"),
        Cfg("10_truncate_200", "input", system=SYS_GUIDE, user="Review: {text}", parse="code", max_tokens=3,
            max_chars=200, note="input compression: reviews cut to 200 chars"),
    ]
    for c in cfgs:
        run(c, TEST)


def batch():
    for bs in (10, 25, 50, 150):
        run(Cfg(f"20_batch{bs}", "batch", system=SYS_GUIDE.replace(P.ANSWER_CODE_EN, P.BATCH_FORMAT_LINES),
                user="Reviews:", batch=bs, note=f"{bs} reviews per request, `n code` lines"), TEST)
    run(Cfg("21_batch25_json", "batch", system=SYS_GUIDE.replace(P.ANSWER_CODE_EN, P.BATCH_FORMAT_JSON),
            user="Reviews:", batch=25, batch_fmt="json", note="25 per request, JSON array output"), TEST)
    run(Cfg("22_batch25_fewshot", "batch",
            system=SYS_GUIDE_FEW.replace(P.ANSWER_CODE_EN, P.BATCH_FORMAT_LINES),
            user="Reviews:", batch=25, note="25 per request + few-shot"), TEST)
    for bs in (10, 25):
        run(Cfg(f"23_batch{bs}_fewshot_bisect", "batch",
                system=SYS_GUIDE_FEW.replace(P.ANSWER_CODE_EN, P.BATCH_FORMAT_LINES), user="Reviews:", batch=bs,
                fallback=True, note=f"{bs} per request + few-shot + bisect fallback on blocked/missing"), TEST)


MODELS = [
    ("mistralai/mistral-nemo", "tiny"),
    ("meta-llama/llama-3.1-8b-instruct", "tiny"),
    ("google/gemini-2.5-flash-lite", "cheap"),
    ("openai/gpt-4.1-nano", "cheap"),
    ("anthropic/claude-haiku-5.5", "cheap"),
    ("qwen/qwen3-235b-a22b-2507", "mid"),
    ("deepseek/deepseek-v3.2", "mid"),
    ("google/gemini-3.1-flash-lite", "mid"),
    ("openai/gpt-4.1-mini", "mid"),
    ("anthropic/claude-sonnet-5.5", "strong"),
    ("google/gemma-4-31b-it:free", "free"),
]


def models():
    """Price/quality grid. Batches of 25 with the best prompt keep the strong models affordable."""
    for m, tier in MODELS:
        run(Cfg(f"30_{m.split('/')[1]}", f"model:{tier}", model=m,
                system=SYS_GUIDE_FEW.replace(P.ANSWER_CODE_EN, P.BATCH_FORMAT_LINES),
                user="Reviews:", batch=25, workers=3, fallback=True, note=f"{tier}; guideline+few-shot, batch 25"), TEST)


# Yandex models are not on OpenRouter. The open-weights YandexGPT-5-Lite-8B (Q4_K_M GGUF from
# huggingface.co/yandex/YandexGPT-5-Lite-8B-instruct-GGUF) runs locally in Ollama, registered with
# ollama/Modelfile.yandexgpt: `ollama create yandexgpt-5-lite-8b -f ollama/Modelfile.yandexgpt`. Cloud YandexGPT Lite/Pro can be added
# as ("yandex-cloud/yandexgpt-lite", ...) given YC_API_KEY + YC_FOLDER_ID (see hwlab/llm.py).
YANDEX = [
    ("ollama/yandexgpt-5-lite-8b", "YandexGPT-5-Lite-8B open weights, Q4, local CPU"),
]


def yandex(only: str | None = None):
    """Instructor request: the same grid run for Yandex models (not on OpenRouter)."""
    for m, desc in YANDEX:
        if only and only not in m:
            continue
        short = "yandexgpt-5-lite-8b-local" if m.startswith("ollama/") else m.split("/")[1]
        run(Cfg(f"30_{short}", "model:yandex", model=m,
                system=SYS_GUIDE_FEW.replace(P.ANSWER_CODE_EN, P.BATCH_FORMAT_LINES),
                user="Reviews:", batch=25, workers=1 if m.startswith("ollama/") else 3, fallback=True,
                note=f"{desc}; guideline+few-shot, batch 25"), TEST)


def cache():
    """Provider-side prompt caching: long static prefix (guideline + 30 shots) then the review.
    Run twice without the local disk cache; the 2nd pass should hit the provider cache."""
    long_shots = P.fewshot_block(DEV[:30])
    sys_long = P.GUIDE_EN + "\n\n" + long_shots + "\n\n" + P.ANSWER_CODE_EN
    for m in ("deepseek/deepseek-v3.2", "openai/gpt-4.1-nano"):  # gemini implicit caching: see 03_caveman_skill
        short = m.split("/")[1]
        for rep in (1, 2):
            run(Cfg(f"40_cache_{short}_pass{rep}", "cache", model=m, system=sys_long, user="Review: {text}",
                    max_tokens=3, use_cache=False, workers=4, note=f"30-shot prefix, pass {rep}"), TEST[:30])


def extras():
    """Self-consistency and a confidence cascade."""
    base = dict(system=SYS_GUIDE_FEW, user="Review: {text}", max_tokens=3)
    votes = [run(Cfg(f"50_sc_t07_s{s}", "extra", temperature=0.7, extra={"seed": s}, **base,
                     note=f"sample {s} at T=0.7"), TEST, verbose=True)["preds"] for s in range(3)]
    gold = [it["gold"] for it in TEST]
    maj = [Counter(v).most_common(1)[0][0] or "neu" for v in zip(*votes)]
    unanimous = [len(set(v)) == 1 for v in zip(*votes)]
    from sklearn.metrics import accuracy_score, f1_score
    print("self-consistency x3: acc=%.3f F1=%.3f unanimous=%d/150" % (
        accuracy_score(gold, maj), f1_score(gold, maj, average="macro"), sum(unanimous)))

    # cascade: cheap model 3 votes; only disagreements go to the strong model
    hard = [it for it, u in zip(TEST, unanimous) if not u]
    strong = run(Cfg("51_cascade_strong_part", "extra", model="anthropic/claude-sonnet-5.5", **base,
                     note="strong model only on items the cheap model is unsure about"), hard, verbose=True)
    sp = dict(zip([h["id"] for h in hard], strong["preds"]))
    casc = [sp.get(it["id"], m) or "neu" for it, m in zip(TEST, maj)]
    print("cascade: acc=%.3f F1=%.3f escalated=%d" % (
        accuracy_score(gold, casc), f1_score(gold, casc, average="macro"), len(hard)))
    return maj, casc, hard


def cascade():
    """Cascade v2: confidence = agreement of two different prompts on the cheap model
    (09_fewshot and 61_gepa_best, already computed). Disagreements go to the strong model."""
    import json
    from sklearn.metrics import accuracy_score, f1_score
    from hwlab.llm import RESULTS

    def preds(n):
        return {r["id"]: r["pred"] for r in map(json.loads, (RESULTS / "preds" / f"{n}.jsonl").open(encoding="utf-8"))}
    a, b = preds("09_fewshot"), preds("61_gepa_best")
    hard = [it for it in TEST if a[it["id"]] != b[it["id"]]]
    strong = run(Cfg("52_cascade2_strong_part", "extra", model="anthropic/claude-sonnet-5.5", system=SYS_GUIDE_FEW,
                     user="Review: {text}", max_tokens=20, parse="json", response_format=P.label_schema(),
                     note="sonnet (json_schema output) on items where two cheap prompts disagree"), hard)
    runs = json.loads((RESULTS / "runs.json").read_text(encoding="utf-8"))  # re-read: run() just wrote to it
    sp = dict(zip([h["id"] for h in hard], strong["preds"]))
    final = [sp.get(it["id"]) or a[it["id"]] or "neu" for it in TEST]
    gold = [it["gold"] for it in TEST]
    cost = runs["09_fewshot"]["cost"] + runs["61_gepa_best"]["cost"] + strong["cost"]
    toks = sum(runs[n]["in_tok"] + runs[n]["out_tok"] for n in ("09_fewshot", "61_gepa_best")) + strong["in_tok"] + strong["out_tok"]
    rec = {"name": "53_cascade2_total", "group": "extra", "model": "flash-lite x2 -> claude-sonnet-5.5",
           "note": f"2 cheap prompts, {len(hard)} disagreements escalated", "n": 150, "batch": 1,
           "acc": accuracy_score(gold, final), "macro_f1": f1_score(gold, final, average="macro"), "invalid": 0,
           "requests": 300 + len(hard), "in_tok": toks, "out_tok": 0, "cached_tok": 0, "cost": cost,
           "wall_s": runs["09_fewshot"]["wall_s"] + runs["61_gepa_best"]["wall_s"] + strong["wall_s"],
           "mean_latency_s": None, "tok_per_item": toks / 150, "cost_per_1k": cost / 150 * 1000}
    runs[rec["name"]] = rec
    (RESULTS / "runs.json").write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"cascade2: escalated={len(hard)} acc={rec['acc']:.3f} F1={rec['macro_f1']:.3f} cost=${cost:.4f}")


if __name__ == "__main__":
    stages = sys.argv[1:] or ["all"]
    for st in ["ladder", "batch", "models", "yandex", "cache", "extras"]:
        if st in stages or "all" in stages:
            print(f"=== {st} ===")
            globals()[st]()
            print(f"spent so far: ${spent():.4f}")
