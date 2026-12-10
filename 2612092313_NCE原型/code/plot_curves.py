"""Training curves of the locked A3 run (per optimizer step, 30 steps / epoch) -> results/a3/curves.png
python plot_curves.py
"""
import gzip, json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = f"{HERE}/../results/a3"
COL = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}          # validated categorical slots 1-3 (light)
NAME = {"A": "A numeric+joint", "B": "B L16+joint", "C": "C numeric, no joint"}
TXT, TXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
log = {a: [json.loads(l) for l in gzip.open(f"{RES}/{a}/train_log.jsonl.gz", "rt")] for a in "ABC"}
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), dpi=150)
panels = [("loss_joint", "4-state joint CE (train, per step)", "AB"), ("loss_answer", "3-way answer CE (train, per step) - three arms overlap", "ABC"),
          ("msg_over_res", "message / residual norm (bound 0.10)", "ABC")]
for ax, (key, title, arms) in zip(axs, panels):
    for a in arms:
        x = [r["step"] for r in log[a]]; y = [r[key] for r in log[a]]
        ax.plot(x, y, color=COL[a], lw=2, label=NAME[a])
        ax.annotate(a, (x[-1], y[-1]), xytext=(5, {"A": -7, "B": 7, "C": 0}[a] if len(arms) == 3 else {"A": -6, "B": 6}[a]), textcoords="offset points", color=TXT, fontsize=9, va="center")
    if key == "loss_joint":
        ax.axhline(1.039, color=TXT2, lw=1, ls="--")
        ax.text(1, 1.70, "dashed: train class-prior entropy 1.039", color=TXT2, fontsize=8, va="top")
    if key == "msg_over_res":
        ax.axhline(0.10, color=TXT2, lw=1, ls="--")
        ax.text(40, 0.06, "dashed: locked bound 0.10", color=TXT2, fontsize=8)
    for e in (30, 60):
        ax.axvline(e + 0.5, color=GRID, lw=1)
    ax.set_title(title, fontsize=10, color=TXT, loc="left")
    ax.set_xlabel("optimizer step (epoch boundaries at 30, 60)", fontsize=8, color=TXT2)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TXT2, labelsize=8)
axs[2].legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(f"{RES}/curves.png")
print("saved", f"{RES}/curves.png")
