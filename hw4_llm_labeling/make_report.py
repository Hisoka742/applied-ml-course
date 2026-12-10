"""Build results/summary.md + results/summary.csv + plots from results/runs.json, offpeak.jsonl, gepa_result.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = Path(__file__).resolve().parent / "results"
PL = R / "plots"
PL.mkdir(exist_ok=True)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TXT2, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})

runs = json.loads((R / "runs.json").read_text(encoding="utf-8"))
df = pd.DataFrame(runs.values()).sort_values("name")
cols = ["name", "group", "model", "batch", "acc", "macro_f1", "invalid", "requests", "in_tok", "out_tok",
        "cached_tok", "tok_per_item", "cost", "cost_per_1k", "wall_s", "mean_latency_s", "note"]
df[cols].to_csv(R / "summary.csv", index=False)


def label(m: str) -> str:
    if m.startswith("ollama/"):
        return "YandexGPT-5-Lite-8B\n(локально, $0)"
    return m.split("/")[-1].replace(":free", " (free)")


def fmt(d: pd.DataFrame) -> str:
    out = d[["name", "model", "acc", "macro_f1", "invalid", "in_tok", "out_tok", "tok_per_item",
             "cost_per_1k", "wall_s"]].copy()
    out["model"] = out["model"].map(label).str.replace("\n", " ")
    out.columns = ["run", "model", "acc", "macro-F1", "invalid", "in tok", "out tok", "tok/item", "$ / 1k items", "time, s"]
    return out.to_markdown(index=False, floatfmt=(".3f"))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(PL / name, dpi=160)
    plt.close(fig)


# 1. ladder: quality and token cost per step (two charts, one axis each)
lad = df[df.name.str[:2].astype(int) < 30].sort_values("name")
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
y = range(len(lad))
axes[0].barh(y, lad.macro_f1, color=SERIES[0], height=0.6)
for i, v in zip(y, lad.macro_f1):
    axes[0].text(v + 0.01, i, f"{v:.2f}", va="center", color=TXT, fontsize=8)
axes[0].set_xlim(0, 1)
axes[0].set_title("macro-F1 (150 отзывов)", color=TXT, loc="left")
axes[0].set_yticks(list(y), lad.name)
axes[0].invert_yaxis()
axes[1].barh(y, lad.tok_per_item, color=SERIES[1], height=0.6)
axes[1].set_xscale("log")
for i, v in zip(y, lad.tok_per_item):
    axes[1].text(v * 1.08, i, f"{v:.0f}", va="center", color=TXT, fontsize=8)
axes[1].set_title("токенов на отзыв (вход+выход, лог. шкала)", color=TXT, loc="left")
save(fig, "ladder.png")

# 2. model price / quality
mod = df[df.name.str.startswith("30_") & (df.invalid < df.n)].copy()
tiers = ["tiny", "cheap", "mid", "strong", "yandex"]  # free gemma: 0/150 answered (429), not plotted
OFF = {"YandexGPT-5-Lite-8B\n(локально, $0)": (-4, 9), "gemini-3.1-flash-lite": (-20, 8), "claude-haiku-5.5": (6, -11), "mistral-nemo": (6, 4), "gpt-4.1-nano": (6, -10)}
fig, ax = plt.subplots(figsize=(7.5, 4.6))
for k, t in enumerate(tiers):
    d = mod[mod.group == f"model:{t}"]
    x = d.cost_per_1k.clip(lower=1e-3)  # local model ($0) is drawn at the left edge
    ax.scatter(x, d.macro_f1, s=46, color=SERIES[k], label=t, edgecolor="white", linewidth=2, zorder=3)
    for xi, yi, m in zip(x, d.macro_f1, d.model):
        ax.annotate(label(m), (xi, yi), xytext=OFF.get(label(m), (5, 3)), textcoords="offset points",
                    fontsize=7.5, color=TXT)
ax.set_xscale("log")
ax.set_xlabel("$ за 1000 отзывов (батч 25, лог. шкала)")
ax.set_ylabel("macro-F1")
ax.legend(title="класс модели", frameon=False, loc="lower right")
ax.set_title("Цена / качество моделей (одинаковый промпт)", color=TXT, loc="left")
save(fig, "models.png")

# 3. batching
bt = df[df.name.str.match(r"20_batch\d+$")].copy()
single = runs.get("08_guidelines_en")
if single:
    bt = pd.concat([pd.DataFrame([single]), bt])
bt = bt.sort_values("batch")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
axes[0].plot(bt.batch, bt.macro_f1, marker="o", color=SERIES[0], lw=2, ms=6)
axes[0].set_xscale("log")
axes[0].set_title("macro-F1", color=TXT, loc="left")
axes[0].set_xlabel("отзывов в одном запросе")
axes[1].plot(bt.batch, bt.tok_per_item, marker="o", color=SERIES[1], lw=2, ms=6)
axes[1].set_xscale("log")
axes[1].set_title("токенов на отзыв", color=TXT, loc="left")
axes[1].set_xlabel("отзывов в одном запросе")
for a in axes:
    a.set_xticks(list(bt.batch), [str(b) for b in bt.batch])
save(fig, "batching.png")

# 4. time of day
op_path = R / "offpeak.jsonl"
if op_path.exists():
    op = pd.DataFrame([json.loads(l) for l in op_path.open(encoding="utf-8")])
    op["t"] = pd.to_datetime(op.utc)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, (m, d) in enumerate(op.groupby("model", sort=False)):
        lab = m.split("/")[1]
        axes[0].plot(d.t, d.lat_median, marker="o", ms=4, lw=2, color=SERIES[k], label=lab)
        axes[1].plot(d.t, d.rate_limited, marker="o", ms=4, lw=2, color=SERIES[k], label=lab)
    axes[0].set_title("медианная задержка запроса, с", color=TXT, loc="left")
    axes[1].set_title("ответов 429 из 20", color=TXT, loc="left")
    for a in axes:
        a.set_xlabel("время UTC (МСК = UTC+3)")
        a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, "time_of_day.png")
    op[["utc", "model", "ok", "rate_limited", "lat_median", "lat_p90", "wall_s"]].to_csv(R / "offpeak_summary.csv", index=False)

# summary.md
parts = ["# Сводная таблица прогонов\n", "Все прогоны на 150 размеченных вручную отзывах, если не указано иное.\n"]
for title, mask in [
    ("Лестница улучшений (одна модель gemini-2.5-flash-lite, 1 отзыв на запрос)", df.name.str[:2].astype(int) < 20),
    ("Батчинг", df.name.str.startswith("2")),
    ("Сетка моделей (guideline + few-shot, батч 25)", df.name.str.startswith("30_")),
    ("Кэширование промпта (30 отзывов, 30-shot префикс)", df.name.str.startswith("40_")),
    ("Self-consistency / каскад", df.name.str.startswith("5")),
    ("GEPA", df.name.str.startswith("6")),
]:
    d = df[mask]
    if len(d):
        parts += [f"\n## {title}\n", fmt(d), ""]
cache = df[df.name.str.startswith("40_")]
if len(cache):
    parts += ["\nКэш: доля закэшированных входных токенов по прогонам\n",
              cache.assign(cached_share=cache.cached_tok / cache.in_tok)[["name", "in_tok", "cached_tok", "cached_share", "cost", "mean_latency_s"]]
              .to_markdown(index=False, floatfmt=".4f"), ""]
(R / "summary.md").write_text("\n".join(parts), encoding="utf-8")
print((R / "summary.md").read_text(encoding="utf-8"))
