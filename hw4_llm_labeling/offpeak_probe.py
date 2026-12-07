"""Time-of-day probe: every INTERVAL minutes send the same 20 single-review requests (no local cache)
to a few models and log latency / errors / rate-limit hits -> results/offpeak.jsonl.
Usage: python offpeak_probe.py [hours=9] [interval_min=30]"""
from __future__ import annotations

import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from hwlab import prompts as P
from hwlab.llm import RESULTS, chat
from hwlab.runner import load

MODELS = ["google/gemini-2.5-flash-lite", "deepseek/deepseek-v3.2", "google/gemma-4-31b-it:free"]
ITEMS = load("test")[:20]
SYS = P.GUIDE_EN + "\n" + P.ANSWER_CODE_EN


def probe(model: str) -> dict:
    def one(it):
        return chat(model, [{"role": "system", "content": SYS}, {"role": "user", "content": f"Review: {it['text']}"}],
                    tag="offpeak", use_cache=False, max_tokens=3, max_retries=1)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(5) as ex:
        rs = list(ex.map(one, ITEMS))
    ok = [r for r in rs if not r.error]
    lat = [r.latency for r in ok]
    return {
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), "model": model, "wall_s": time.perf_counter() - t0,
        "ok": len(ok), "rate_limited": sum(1 for r in rs if r.error and "429" in r.error),
        "lat_median": statistics.median(lat) if lat else None, "lat_p90": sorted(lat)[int(0.9 * len(lat)) - 1] if lat else None,
        "cost": sum(r.cost for r in rs),
    }


if __name__ == "__main__":
    hours = float(sys.argv[1]) if len(sys.argv) > 1 else 9
    interval = float(sys.argv[2]) if len(sys.argv) > 2 else 30
    end = time.time() + hours * 3600
    while True:
        for m in MODELS:
            rec = probe(m)
            print(rec, flush=True)
            with (RESULTS / "offpeak.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        if time.time() + interval * 60 > end:
            break
        time.sleep(interval * 60)
