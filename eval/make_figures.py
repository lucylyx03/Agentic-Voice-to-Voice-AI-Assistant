"""Draw the evaluation figures used in the README (docs/assets/eval_*.png) from eval/results/*.json.

    python eval/make_figures.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RES, IMG = ROOT / "results", ROOT.parent / "docs" / "assets"
GREEN, RED, BLUE, ORANGE, GREY = "#2e9d5b", "#d64545", "#2f6fb5", "#e8762c", "#9aa3ad"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def load(name):
    return json.loads((RES / name).read_text())


def save(fig, name):
    fig.tight_layout()
    fig.savefig(IMG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1) scenario pass rate per scorecard version
versions = ["v1", "v2", "v3", "v4", "v5", "v6"]
runs = [load(f"scenarios_{v}.json") for v in versions]
rates = [r["pass_rate"] * 100 for r in runs]
cases = [r["cases_run"] for r in runs]
fig, ax = plt.subplots(figsize=(8.5, 4))
ax.plot(versions, rates, color=BLUE, lw=2.4, marker="o")
for x, y, n in zip(versions, rates, cases):
    ax.annotate(f"{y:.1f}%\n({n} cases)", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
ax.set_ylim(80, 106)
ax.set_ylabel("Scenario pass rate (%)")
ax.set_title("Scenario suite pass rate by scorecard version", fontweight="bold", loc="left")
ax.text(0, 0.02, "The suite grew from 46 to 48 cases in v6, so the first five versions and v6 are not strictly like for like.",
        transform=ax.transAxes, fontsize=7.5, color="#555")
save(fig, "eval_scenarios_by_version.png")

# 2) v6 pass rate by category
cat = runs[-1]["pass_rate_by_category"]
names = sorted(cat, key=lambda k: cat[k])
fig, ax = plt.subplots(figsize=(8.5, 4.2))
ax.barh([n.replace("_", " ") for n in names], [cat[n] * 100 for n in names], color=[GREEN if cat[n] == 1 else ORANGE for n in names])
for y, n in enumerate(names):
    ax.text(cat[n] * 100 + 1, y, f"{cat[n] * 100:.0f}%", va="center", fontsize=10)
ax.set_xlim(0, 112)
ax.set_xlabel("Pass rate (%)")
ax.set_title("v6 scenario pass rate by category (46 / 48 cases)", fontweight="bold", loc="left")
save(fig, "eval_scenarios_by_category.png")

# 3) retrieval ablation
ab = load("retrieval_ablation.json")
cfgs = list(ab["configs"])
metrics = [("recall@5", "Recall@5"), ("mrr@10", "MRR@10"), ("ndcg@10", "nDCG@10")]
x, w = np.arange(len(metrics)), 0.26
fig, ax = plt.subplots(figsize=(8.5, 4.2))
for i, (c, col) in enumerate(zip(cfgs, [GREY, ORANGE, BLUE])):
    vals = [ab["configs"][c][m] for m, _ in metrics]
    bars = ax.bar(x + (i - 1) * w, vals, w, label=c, color=col)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels([n for _, n in metrics])
ax.set_ylim(0, 1.0)
ax.legend(frameon=False, ncol=3, loc="upper left")
ax.set_title("Retrieval ablation: BM25 vs vector vs hybrid (0% filter violations in all)", fontweight="bold", loc="left")
save(fig, "eval_retrieval_ablation.png")

# 4) recall@5 by query category
rc = ab["recall@5_by_category"]
cats = ["discovery", "constraints", "brand", "comparison", "asr_style"]
x, w = np.arange(len(cats)), 0.26
fig, ax = plt.subplots(figsize=(8.5, 4.2))
for i, (c, col) in enumerate(zip(cfgs, [GREY, ORANGE, BLUE])):
    ax.bar(x + (i - 1) * w, [rc[c][k] for k in cats], w, label=c, color=col)
ax.set_xticks(x)
ax.set_xticklabels([k.replace("_", "-") for k in cats])
ax.set_ylim(0, 1.0)
ax.set_ylabel("Recall@5")
ax.legend(frameon=False, ncol=3, loc="upper left")
ax.set_title("Recall@5 by query category (ASR-style queries are where BM25 is weakest)", fontweight="bold", loc="left")
save(fig, "eval_retrieval_by_category.png")

# 5) voice WER per speaker and noise level
v = load("voice_v1.json")
sp = ["edward", "leo", "lucy", "tom", "wang"]
q = [v["wer_by_speaker_noise"][f"{s}/quiet"] * 100 for s in sp]
n = [v["wer_by_speaker_noise"][f"{s}/noisy"] * 100 for s in sp]
x, w = np.arange(len(sp)), 0.36
fig, ax = plt.subplots(figsize=(8.5, 4.2))
b1 = ax.bar(x - w / 2, q, w, label="quiet", color=BLUE)
b2 = ax.bar(x + w / 2, n, w, label="noisy", color=ORANGE)
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.2, f"{b.get_height():.1f}", ha="center", fontsize=9)
ax.axhline(v["wer_overall"] * 100, color=RED, ls="--", lw=1.2)
ax.text(2.0, v["wer_overall"] * 100 + 0.5, f"overall {v['wer_overall'] * 100:.1f}%", color=RED, ha="center", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels([s.title() for s in sp])
ax.set_ylabel("Word error rate (%)")
ax.legend(frameon=False)
ax.set_title(f"Speech recognition WER per speaker ({v['clips']} clips, 5 speakers)", fontweight="bold", loc="left")
save(fig, "eval_voice_wer.png")
print("figures written to", IMG)
