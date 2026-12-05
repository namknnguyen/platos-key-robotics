"""Figures for the exploratory addenda (race, sweep). Reads analysis/<what>/ tables only; writes PNG + data CSV.
usage: python3 experiments/figures_extra.py race|sweep"""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLUE, ORANGE, GRAY, TXT, TXT2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8})
what = sys.argv[1]
A = os.path.join(ROOT, "analysis", what); F = os.path.join(ROOT, "figures", what); os.makedirs(F, exist_ok=True)

if what == "race":
    c = pd.read_csv(os.path.join(A, "race_curve_median.csv"))
    c = c[c["head"] == "v"]
    kz = float(c[c.method == "keyed_zeroshot"].r2.iloc[0])
    lines = [("keyed_finetune", 1000, "Keyed head + fine-tune, 1,000 labels", BLUE, "-"),
             ("scratch", 1000, "From scratch, 1,000 labels", ORANGE, "-"),
             ("scratch", 100, "From scratch, 100 labels", ORANGE, ":")]
    rows = []
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.axhline(kz, color=BLUE, lw=2, ls="--")
    ax.text(1, kz - 0.03, f"Keyed zero-shot (0 labels, 0 steps): {kz:.2f}", color=TXT, ha="left", va="top", fontsize=8)
    for m, n, lab, col, ls in lines:
        d = c[(c.method == m) & (c.n_labels == n)].sort_values("step")
        ax.plot(d.step, d.r2, color=col, lw=2, ls=ls, marker="o", ms=4, label=lab)
        rows += [(lab, int(s), float(r)) for s, r in zip(d.step, d.r2)]
    rows.append(("Keyed zero-shot", 0, kz))
    pd.DataFrame(rows, columns=["line", "step", "r2_median"]).to_csv(os.path.join(F, "fig_race_data.csv"), index=False)
    ax.set_xscale("symlog", linthresh=25); ax.set_xlim(0, 2100)
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax.set_xticks([0, 25, 50, 100, 200, 500, 1000, 2000]); ax.set_xticklabels(["0", "25", "50", "100", "200", "500", "1k", "2k"])
    ax.set_ylim(-0.05, 1.02); ax.set_xlabel("gradient steps on the new robot's own labels"); ax.set_ylabel("value head R², held-out states")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.set_title("New robot's value head: keyed from the fleet vs trained on its own labels\n(median of 6 robots, each keyed into a ring of the other five; v2 seed 3)", fontsize=9, color=TXT, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(F, "fig_race.png"), dpi=180); plt.close(fig)
    print("wrote", F)
