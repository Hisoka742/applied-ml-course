"""Thin chat client (OpenRouter, Yandex Cloud AI Studio, local Ollama): one call = one logged record (tokens, cost, latency, cache hits).

Keys are read from environment variables only: OPENROUTER_API_KEY; for models named
"yandex-cloud/<model>" YC_API_KEY + YC_FOLDER_ID (OpenAI-compatible Yandex endpoint);
"ollama/<model>" goes to a local Ollama server (free, cost 0).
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
_clients: dict[str, OpenAI] = {}
# Yandex Cloud bills in roubles per 1000 tokens (input and output alike, sync mode, VAT incl.);
# converted at a fixed rate so the cost is comparable with OpenRouter dollars.
RUB_PER_USD = 80.0
YC_RUB_PER_1K = {"yandexgpt-lite": 0.20, "yandexgpt": 0.40}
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


def _env(name: str) -> str:
    v = os.environ.get(name)
    if not v and os.name == "nt":  # set with `setx` after this shell started: read the user registry
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                v = winreg.QueryValueEx(k, name)[0]
        except OSError:
            v = None
    if not v:
        raise KeyError(f"environment variable {name} is not set")
    return v


def route(model: str) -> tuple[OpenAI, str, bool]:
    """-> (client, model id for that API, is_openrouter)."""
    if model.startswith("yandex-cloud/"):
        if "yc" not in _clients:
            _clients["yc"] = OpenAI(base_url="https://llm.api.cloud.yandex.net/v1", api_key=_env("YC_API_KEY"),
                                    project=_env("YC_FOLDER_ID"), timeout=120, max_retries=0)
        name = model.split("/", 1)[1]
        return _clients["yc"], f"gpt://{_env('YC_FOLDER_ID')}/{name}/latest", False
    if model.startswith("ollama/"):
        if "ollama" not in _clients:
            _clients["ollama"] = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama", timeout=1800, max_retries=0)
        return _clients["ollama"], model.split("/", 1)[1], False
    return client(), model, True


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

    cl, api_model, is_or = route(model)
    extra_body = dict(params.pop("extra_body", {}) or {})
    if is_or:
        extra_body.setdefault("usage", {"include": True})
    retries, err = 0, None
    t0 = time.perf_counter()
    while True:
        try:
            out = cl.chat.completions.create(model=api_model, messages=messages, extra_body=extra_body or None, **params)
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
        cost=float(ud.get("cost") or 0.0) if is_or else _yc_cost(model, ud),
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


def _yc_cost(model: str, ud: dict) -> float:
    name = model.split("/", 1)[1]
    if not model.startswith("yandex-cloud/"):
        return 0.0
    rub = YC_RUB_PER_1K.get(name.split("/")[0], 0.0) * (ud.get("total_tokens") or 0) / 1000
    return rub / RUB_PER_USD


def _log(tag: str, r: Resp) -> None:
    rec = {"ts": time.time(), "tag": tag, **{k: v for k, v in asdict(r).items() if k not in ("text", "extra")}}
    with _lock, LEDGER_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def spent() -> float:
    """Total money actually spent so far (from the ledger, cache hits excluded)."""
    if not LEDGER_PATH.exists():
        return 0.0
    return sum(json.loads(l)["cost"] for l in LEDGER_PATH.open(encoding="utf-8"))
