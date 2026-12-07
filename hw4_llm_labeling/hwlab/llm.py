"""Thin OpenRouter client: one call = one logged record (tokens, cost, latency, cache hits).

The API key is read from the OPENROUTER_API_KEY environment variable only.
Responses are cached on disk (results/cache.jsonl) so re-running the notebook/scripts
does not spend money again; pass use_cache=False for timing/caching experiments.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
CACHE_PATH = RESULTS / "cache.jsonl"
LEDGER_PATH = RESULTS / "calls.jsonl"

_lock = threading.Lock()
_client: OpenAI | None = None
_cache: dict[str, dict] | None = None


def client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ["OPENROUTER_API_KEY"],
            timeout=120,
            max_retries=0,  # retries are handled (and counted) below
        )
    return _client


def _load_cache() -> dict[str, dict]:
    global _cache
    if _cache is None:
        _cache = {}
        if CACHE_PATH.exists():
            for line in CACHE_PATH.open(encoding="utf-8"):
                rec = json.loads(line)
                _cache[rec["key"]] = rec["resp"]
    return _cache


@dataclass
class Resp:
    text: str
    model: str
    in_tok: int = 0
    out_tok: int = 0
    cached_tok: int = 0
    reasoning_tok: int = 0
    cost: float = 0.0
    latency: float = 0.0
    retries: int = 0
    from_cache: bool = False
    error: str | None = None
    provider: str | None = None
    extra: dict = field(default_factory=dict)


def chat(
    model: str,
    messages: list[dict],
    *,
    tag: str = "",
    use_cache: bool = True,
    max_retries: int = 6,
    **params,
) -> Resp:
    """Call a chat model. params go straight to chat.completions.create
    (temperature, max_tokens, response_format, seed, extra_body, ...)."""
    params.setdefault("temperature", 0)
    key_src = json.dumps({"m": model, "msg": messages, "p": params}, sort_keys=True, ensure_ascii=False)
    key = hashlib.sha256(key_src.encode()).hexdigest()
    cache = _load_cache()
    if use_cache and key in cache:
        r = Resp(**cache[key])
        r.from_cache = True
        return r

    extra_body = dict(params.pop("extra_body", {}) or {})
    extra_body.setdefault("usage", {"include": True})
    retries, err = 0, None
    t0 = time.perf_counter()
    while True:
        try:
            out = client().chat.completions.create(model=model, messages=messages, extra_body=extra_body, **params)
            break
        except Exception as e:  # rate limits / transient provider errors
            err = f"{type(e).__name__}: {str(e)[:200]}"
            status = getattr(e, "status_code", None)
            if retries >= max_retries or status in (400, 401, 402, 403, 404):
                r = Resp(text="", model=model, error=err, retries=retries, latency=time.perf_counter() - t0)
                _log(tag, r)
                return r
            retries += 1
            time.sleep(min(60, 2 ** retries))
    latency = time.perf_counter() - t0

    u = out.usage
    ud = u.model_dump() if u is not None else {}
    details = ud.get("prompt_tokens_details") or {}
    cdetails = ud.get("completion_tokens_details") or {}
    text = (out.choices[0].message.content or "") if out.choices else ""
    r = Resp(
        text=text,
        model=model,
        in_tok=ud.get("prompt_tokens") or 0,
        out_tok=ud.get("completion_tokens") or 0,
        cached_tok=details.get("cached_tokens") or 0,
        reasoning_tok=cdetails.get("reasoning_tokens") or 0,
        cost=float(ud.get("cost") or 0.0),
        latency=latency,
        retries=retries,
        provider=getattr(out, "provider", None),
    )
    with _lock:
        cache[key] = {k: v for k, v in asdict(r).items() if k != "from_cache"}
        with CACHE_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "resp": cache[key]}, ensure_ascii=False) + "\n")
    _log(tag, r)
    return r


def _log(tag: str, r: Resp) -> None:
    rec = {"ts": time.time(), "tag": tag, **{k: v for k, v in asdict(r).items() if k not in ("text", "extra")}}
    with _lock, LEDGER_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def spent() -> float:
    """Total money actually spent so far (from the ledger, cache hits excluded)."""
    if not LEDGER_PATH.exists():
        return 0.0
    return sum(json.loads(l)["cost"] for l in LEDGER_PATH.open(encoding="utf-8"))
