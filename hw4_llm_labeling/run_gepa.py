"""GEPA: automatic prompt optimisation (reflective prompt evolution, gepa package).

Seed = the naive English prompt with short codes (no guideline). GEPA sees only the dev split
(30 train / 30 val); the best prompt is then scored once on the held-out test set.
Task model: gemini-2.5-flash-lite (cheap). Reflection model: gpt-4.1-mini.
"""
from __future__ import annotations

import json
import time

import gepa
from gepa.adapters.default_adapter.default_adapter import EvaluationResult

from hwlab import prompts as P
from hwlab.llm import RESULTS, chat, spent
from hwlab.runner import Cfg, load, parse_code, run

TASK_LM = "google/gemini-2.5-flash-lite"
REFLECT_LM = "openai/gpt-4.1-mini"
DEV, TEST = load("dev"), load("test")
NAMES = {"neg": "- (negative)", "neu": "0 (neutral)", "pos": "+ (positive)"}


def task_lm(messages):
    return chat(TASK_LM, list(messages), tag="gepa_task", max_tokens=3).text


def reflect_lm(prompt):
    msgs = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
    return chat(REFLECT_LM, msgs, tag="gepa_reflect", max_tokens=1500, temperature=0.7).text


def evaluator(data, response):
    pred, gold = parse_code(response), data["answer"]
    if pred == gold:
        return EvaluationResult(1.0, f"Correct: {NAMES[gold]}.", None)
    return EvaluationResult(0.0, f"Wrong. Predicted {NAMES.get(pred, repr(response))}, "
                                 f"the human annotator labelled it {NAMES[gold]}.", None)


def to_inst(it):
    return {"input": f"Review: {it['text']}", "additional_context": {}, "answer": it["gold"]}


if __name__ == "__main__":
    seed = {"system_prompt": P.NAIVE_EN_CODES}
    train, val = [to_inst(x) for x in DEV[:30]], [to_inst(x) for x in DEV[30:]]
    t0, s0 = time.time(), spent()
    res = gepa.optimize(
        seed_candidate=seed, trainset=train, valset=val,
        task_lm=task_lm, evaluator=evaluator, reflection_lm=reflect_lm,
        max_metric_calls=450, reflection_minibatch_size=6, seed=0,
        run_dir=str(RESULTS / "gepa_run"), display_progress_bar=False,
    )
    best = res.best_candidate["system_prompt"]
    info = {
        "opt_wall_s": time.time() - t0, "opt_cost": spent() - s0,
        "val_scores": res.val_aggregate_scores, "best_idx": res.best_idx,
        "n_candidates": len(res.candidates), "best_prompt": best, "seed_prompt": seed["system_prompt"],
    }
    (RESULTS / "gepa_result.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "best_prompt"}, ensure_ascii=False))
    print("BEST PROMPT:\n" + best)
    run(Cfg("60_gepa_seed", "gepa", system=seed["system_prompt"], user="Review: {text}", max_tokens=3,
            note="GEPA seed prompt (naive, codes)"), TEST)
    run(Cfg("61_gepa_best", "gepa", system=best, user="Review: {text}", max_tokens=3,
            note="prompt found by GEPA on dev"), TEST)
    print(f"spent so far: ${spent():.4f}")
