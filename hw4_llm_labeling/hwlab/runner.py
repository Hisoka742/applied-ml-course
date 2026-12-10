"""Run one labelling configuration on a set of items and log quality / tokens / cost / time."""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

from . import prompts as P
from .llm import RESULTS, Resp, chat

ROOT = Path(__file__).resolve().parent.parent
RUNS_PATH = RESULTS / "runs.json"
LABELS = ["neg", "neu", "pos"]


def load(split: str) -> list[dict]:
    return [json.loads(l) for l in (ROOT / "data" / f"gold_{split}.jsonl").open(encoding="utf-8")]


# ---------------- parsing ----------------
_FREE = [
    ("neg", r"негатив|отрицат|negative"),
    ("pos", r"позитив|положит|positive"),
    ("neu", r"нейтрал|смешан|neutral|mixed"),
]


def parse_free(text: str) -> str | None:
    t = text.lower()
    hits = []
    for lab, pat in _FREE:
        m = re.search(pat, t)
        if m:
            hits.append((m.start(), lab))
    return min(hits)[1] if hits else None


def parse_code(text: str) -> str | None:
    t = text.strip().strip("`*\"' ")
    if t[:1] in P.CODES:
        return P.CODES[t[:1]]
    if t.startswith("{"):
        try:
            return P.CODES.get(json.loads(t).get("label", ""))
        except Exception:
            pass
    m = re.search(r"(?<![\w])([+\-0])(?![\w])", t)
    return P.CODES[m.group(1)] if m else parse_free(t)


def parse_batch(text: str, n: int, fmt: str) -> list[str | None]:
    out: list[str | None] = [None] * n
    if fmt == "json":
        try:
            t = text.strip().strip("`")
            t = t[t.index("{"): t.rindex("}") + 1]
            labs = json.loads(t)["labels"]
            for i, c in enumerate(labs[:n]):
                out[i] = P.CODES.get(str(c).strip())
        except Exception:
            pass
        return out
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)\s*[\.\):\-]?\s*([+\-0])\s*$", line.strip("` "))
        if m and 1 <= int(m.group(1)) <= n:
            out[int(m.group(1)) - 1] = P.CODES[m.group(2)]
    return out


# ---------------- config ----------------
@dataclass
class Cfg:
    name: str
    group: str
    model: str = "google/gemini-2.5-flash-lite"
    system: str | None = None
    user: str = P.NAIVE_EN  # single mode: format(text=...); batch mode: header
    parse: str = "code"  # free | code | json
    batch: int = 1
    batch_fmt: str = "lines"  # lines | json
    max_tokens: int | None = None
    response_format: dict | None = None
    temperature: float = 0.0
    max_chars: int | None = None
    workers: int = 8
    use_cache: bool = True
    extra: dict = field(default_factory=dict)  # extra chat() params (extra_body, ...)
    fallback: bool = False  # batch mode: re-ask failed/missing items in halves (bisect)
    note: str = ""


def _messages(cfg: Cfg, chunk: list[dict]) -> list[dict]:
    msgs = []
    if cfg.system:
        msgs.append({"role": "system", "content": cfg.system})
    if cfg.batch == 1:
        t = chunk[0]["text"] if not cfg.max_chars else chunk[0]["text"][: cfg.max_chars]
        user = cfg.user.format(text=t) if "{text}" in cfg.user else f"{cfg.user}\n\nReview: {t}"
    else:
        user = f"{cfg.user}\n\nN = {len(chunk)}\n\n{P.batch_user(chunk, cfg.max_chars)}"
    msgs.append({"role": "user", "content": user})
    return msgs


def _call(cfg: Cfg, chunk: list[dict]) -> tuple[list[str | None], list[Resp]]:
    labs, r = _call1(cfg, chunk)
    resps = [r]
    if cfg.fallback and cfg.batch > 1 and None in labs:
        miss = [i for i, p in enumerate(labs) if p is None]
        if len(chunk) == 1:
            return labs, resps
        sub = [chunk[i] for i in miss]
        halves = [sub] if len(sub) < len(chunk) else [sub[: len(sub) // 2], sub[len(sub) // 2:]]
        got = []
        for h in halves:
            l2, r2 = _call(cfg, h)
            got += l2
            resps += r2
        for i, p in zip(miss, got):
            labs[i] = p
    return labs, resps


def _call1(cfg: Cfg, chunk: list[dict]) -> tuple[list[str | None], Resp]:
    params = dict(temperature=cfg.temperature, **cfg.extra)
    # always cap output: OpenRouter reserves credit for max_tokens (an uncapped call can be refused with 402)
    params["max_tokens"] = cfg.max_tokens or (8 * len(chunk) + 32 if cfg.batch > 1 else 512)
    if cfg.response_format:
        params["response_format"] = cfg.response_format
    r = chat(cfg.model, _messages(cfg, chunk), tag=cfg.name, use_cache=cfg.use_cache, **params)
    if cfg.batch == 1:
        p = {"free": parse_free, "code": parse_code, "json": parse_code}[cfg.parse](r.text)
        return [p], r
    return parse_batch(r.text, len(chunk), cfg.batch_fmt), r


def run(cfg: Cfg, items: list[dict], save: bool = True, verbose: bool = True) -> dict:
    chunks = [items[i: i + cfg.batch] for i in range(0, len(items), cfg.batch)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(cfg.workers) as ex:
        outs = list(ex.map(lambda c: _call(cfg, c), chunks))
    wall = time.perf_counter() - t0

    preds, resps, raw = [], [], []
    for chunk, (labs, rs) in zip(chunks, outs):
        preds += labs
        resps += rs
        raw += [rs[0].text] * len(chunk)
    gold = [it["gold"] for it in items]
    filled = [p or "neu" for p in preds]  # unparsable -> counted as the "neu" fallback
    rec = {
        "name": cfg.name, "group": cfg.group, "model": cfg.model, "note": cfg.note,
        "n": len(items), "batch": cfg.batch,
        "acc": accuracy_score(gold, filled),
        "macro_f1": f1_score(gold, filled, labels=LABELS, average="macro"),
        "invalid": sum(p is None for p in preds),
        "requests": len(resps),
        "errors": sum(r.error is not None for r in resps),
        "retries": sum(r.retries for r in resps),
        "in_tok": sum(r.in_tok for r in resps),
        "out_tok": sum(r.out_tok for r in resps),
        "cached_tok": sum(r.cached_tok for r in resps),
        "reasoning_tok": sum(r.reasoning_tok for r in resps),
        "cost": sum(r.cost for r in resps),
        "wall_s": wall,
        "mean_latency_s": sum(r.latency for r in resps) / len(resps),
        "blocked": sum(1 for r in resps if r.error and "PROHIBITED" in r.error),
        "all_cached": all(r.from_cache for r in resps),
        "pred_dist": dict(Counter(filled)),
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    rec["tok_per_item"] = (rec["in_tok"] + rec["out_tok"]) / rec["n"]
    rec["cost_per_1k"] = rec["cost"] / rec["n"] * 1000
    if save:
        runs = json.loads(RUNS_PATH.read_text(encoding="utf-8")) if RUNS_PATH.exists() else {}
        old = runs.get(cfg.name)
        if rec["all_cached"] and old:  # timings from a cache replay are meaningless: keep the real ones
            for k in ("wall_s", "ts"):
                rec[k] = old[k]
        runs[cfg.name] = rec
        RUNS_PATH.write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding="utf-8")
        with (RESULTS / "preds" / f"{cfg.name.replace(':', '_')}.jsonl").open("w", encoding="utf-8") as f:
            for it, p, t in zip(items, preds, raw):
                f.write(json.dumps({"id": it["id"], "gold": it["gold"], "pred": p, "raw": t[:300]}, ensure_ascii=False) + "\n")
    if verbose:
        print(f"{cfg.name:28s} acc={rec['acc']:.3f} F1={rec['macro_f1']:.3f} inv={rec['invalid']:3d} "
              f"in={rec['in_tok']:6d} out={rec['out_tok']:6d} cache={rec['cached_tok']:5d} "
              f"${rec['cost']:.5f} wall={rec['wall_s']:.1f}s lat={rec['mean_latency_s']:.2f}s"
              + (" [cached]" if rec["all_cached"] else ""), flush=True)
    rec["preds"] = preds
    return rec
