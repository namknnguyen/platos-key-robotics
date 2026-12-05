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

if what == "sweep":
    d = pd.read_csv(os.path.join(A, "robots.csv"))
    MOD = {"cart": "Cartesian", "polar": "polar", "heat": "heat-map"}
    d["label"] = [f"#{r.robot:02d}  {r.n_links}-link, {MOD.get(r.modality, r.modality)}" + ("" if r.deploy else "  (gate: refused)") for r in d.itertuples()]
    d = d.sort_values(["deploy", "keyed_success"], ascending=[True, True]).reset_index(drop=True)
    d[["robot", "label", "deploy", "keyed_success", "straight_success", "random_rot_success"]].to_csv(os.path.join(F, "fig_sweep_data.csv"), index=False)
    fig, ax = plt.subplots(figsize=(6.4, 0.26 * len(d) + 1.8))
    y = np.arange(len(d))
    for yi, r in zip(y, d.itertuples()):
        ax.plot([min(r.keyed_success, r.straight_success, r.random_rot_success), max(r.keyed_success, r.straight_success, r.random_rot_success)], [yi, yi], color="#dddddd", lw=1.5, zorder=1)
    ax.scatter(d.random_rot_success, y, s=36, color=GRAY, marker="s", label="Random rotation (control)", zorder=2, edgecolors="white", linewidths=1)
    ax.scatter(d.straight_success, y, s=40, color=ORANGE, marker="D", label="Straight line (knows goal)", zorder=3, edgecolors="white", linewidths=1)
    ax.scatter(d.keyed_success, y, s=52, color=BLUE, marker="o", label="Keyed, zero labels", zorder=4, edgecolors="white", linewidths=1)
    ax.set_yticks(y); ax.set_yticklabels(d.label, fontsize=7.5); ax.set_xlim(-0.02, 1.0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.set_xlabel("task success, 100 episodes per robot")
    ax.grid(axis="y", visible=False)
    h, l = ax.get_legend_handles_labels(); ax.legend(h[::-1], l[::-1], frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.07), ncol=3, fontsize=7.5, handletextpad=0.3, columnspacing=1.2)
    ax.set_title(f"{len(d)} robots that never existed, keyed into the fleet\n(v2 seed-3 KeyRing; sorted by keyed success)", fontsize=9, color=TXT, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(F, "fig_sweep.png"), dpi=180); plt.close(fig)
    print("wrote", F)
