"""Lane t1_3d: floor verdict (H1 in PREREG.md) + summary table + chart, from saved swap3d CSVs only.

    python lanes/t1_3d/analyze3d.py lanes/t1_3d/runs/<run-seed11> lanes/t1_3d/runs/<run-seed12> --tag floor
    python lanes/t1_3d/analyze3d.py lanes/t1_3d/runs/20261205-124341 --tag pilot      # pilot check

Writes lanes/t1_3d/analysis/<tag>_h1.csv (one row per pair x seed: pass/fail), <tag>_summary.csv,
<tag>_verdict.json and lanes/t1_3d/figures/<tag>_swap3d.png.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--tag", default="floor")
a = ap.parse_args()

df = pd.concat([pd.read_csv(f) for r in a.runs for f in glob.glob(os.path.join(r, "csv", "swap3d_seed*.csv"))])
os.makedirs(os.path.join(HERE, "analysis"), exist_ok=True); os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)

# ---- H1: procrustes R2 > random_rot R2 and > shuffled R2, for every ordered pair and seed ----
x = df[df.method != "self"].pivot_table(index=["seed", "donor", "recipient"], columns="method", values="r2").reset_index()
x["beats_random_rot"] = x["procrustes"] > x["random_rot"]
x["beats_shuffled"] = x["procrustes"] > x["shuffled"]
x["pass"] = x.beats_random_rot & x.beats_shuffled
x.to_csv(os.path.join(HERE, "analysis", f"{a.tag}_h1.csv"), index=False)
summ = df.groupby("method")[["r2", "err_goal", "err_haz", "err_ee", "acc5_all3"]].agg(["mean", "min", "max"]).round(4)
summ.to_csv(os.path.join(HERE, "analysis", f"{a.tag}_summary.csv"))
verdict = dict(tag=a.tag, runs=[os.path.basename(r.rstrip("/\\")) for r in a.runs], seeds=sorted(df.seed.unique().tolist()),
               n_cases=int(len(x)), n_pass=int(x["pass"].sum()), H1_pass=bool(x["pass"].all()),
               procrustes_r2_min=float(x.procrustes.min()), procrustes_r2_max=float(x.procrustes.max()),
               controls_r2_max=float(x[["random_rot", "shuffled"]].max().max()),
               self_r2_range=[float(df[df.method == "self"].r2.min()), float(df[df.method == "self"].r2.max())],
               mean_err_m={m: {e: float(df[df.method == m][e].mean()) for e in ["err_goal", "err_haz", "err_ee"]}
                           for m in ["procrustes", "random_rot", "shuffled", "self", "ridge", "mlp"]})
json.dump(verdict, open(os.path.join(HERE, "analysis", f"{a.tag}_verdict.json"), "w"), indent=1)
print(x.round(3).to_string(index=False))
print(json.dumps(verdict, indent=1))

# ---- chart: dot plot, one column per ordered pair ----
SER = [("procrustes", "Key: one rotation", "#257de0", "o"),
       ("random_rot", "Control: random rotation", "#f47230", "s"),
       ("shuffled", "Control: shuffled anchors", "#00b894", "D")]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
pairs = [(d, r) for d, r in x[["donor", "recipient"]].drop_duplicates().itertuples(index=False)]
seeds = sorted(df.seed.unique())
fig, ax = plt.subplots(figsize=(10, 5.2), dpi=160)
fig.patch.set_facecolor("#ffffff")
for i, (d, r) in enumerate(pairs):
    selfv = df[(df.method == "self") & (df.recipient == r)].r2.mean()
    ax.plot([i - 0.34, i + 0.34], [selfv, selfv], color=INK2, lw=2, solid_capstyle="round", zorder=2)
    for j, (m, _, col, mk) in enumerate(SER):
        for k, s in enumerate(seeds):
            v = x[(x.seed == s) & (x.donor == d) & (x.recipient == r)][m].values[0]
            ax.scatter(i + (j - 1) * 0.22 + (k - (len(seeds) - 1) / 2) * 0.07, v, s=46, color=col, marker=mk,
                       edgecolor="#ffffff", linewidth=1.2, zorder=3)
ax.axhline(0, color=AXIS, lw=1, zorder=1)
ax.set_xticks(range(len(pairs)))
ax.set_xticklabels([f"{d} → {r}" for d, r in pairs], color=INK, fontsize=9)
ax.set_ylabel("R² of the recipient's world-state read-out", color=INK2, fontsize=9)
lo = min(-1.25, float(x[["procrustes", "random_rot", "shuffled"]].min().min()) - 0.12)
ax.set_ylim(lo, 1.1)
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for sp in ["top", "right", "left"]:
    ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color(AXIS)
ax.tick_params(colors=INK2, labelsize=8, length=0)
handles = [plt.Line2D([], [], ls="", marker=mk, color=col, markersize=7, label=lab) for _, lab, col, mk in SER]
handles.append(plt.Line2D([], [], color=INK2, lw=2, label="Recipient reading its own latents (reference)"))
ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.80), frameon=False, fontsize=8, ncol=2,
          labelcolor=INK)  # sits in the empty band between the key (~1) and the controls (< 0)
pilot = " — PILOT (exploratory, dev seed)" if a.tag == "pilot" else ""
ax.set_title(f"Real 3-D arm kinematics: one rotation links independently trained world models{pilot}",
             loc="left", color=INK, fontsize=11, pad=22)
ax.text(0, 1.02, f"Donor → recipient, 1,000 held-out calibration states, key fitted on 512 anchors; "
        f"seeds {', '.join(map(str, seeds))} (one dot each). Simulated kinematics only.",
        transform=ax.transAxes, color=INK2, fontsize=8)
fig.tight_layout()
out = os.path.join(HERE, "figures", f"{a.tag}_swap3d.png")
fig.savefig(out)
print("wrote", out)
