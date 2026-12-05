"""Headline figures and the interactive plots page for the showcase.
Reads only saved analysis tables and raw lane CSVs (the same files evidence/ checks); writes
showcase/figures/*.png, showcase/data/headline_data.json and showcase/live.html.
usage: python3 showcase/make_showcase.py"""
import os, glob, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = os.path.join(ROOT, "showcase"); FIG = os.path.join(S, "figures"); DAT = os.path.join(S, "data")
os.makedirs(FIG, exist_ok=True); os.makedirs(DAT, exist_ok=True)
P = lambda *a: os.path.join(ROOT, *a)
BLUE, ORANGE, GRAY, TXT, TXT2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"
import math
f1 = lambda v: f"{math.floor(abs(v) * 10 + 0.5 + 1e-7) / 10 * (1 if v >= 0 else -1):.1f}"  # half away from zero, as REPORT.md
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8,
                     "axes.axisbelow": True})

# ---------- 1. zero-label control across four robot families ----------
v2 = pd.read_csv(P("analysis/v2/control_by_condition_deploy.csv")).set_index("condition")
sw = json.load(open(P("analysis/sweep/sweep_summary.json")))
d3 = pd.concat([pd.read_csv(P(f"lanes/t1_3d/runs/{r}/csv/control3d_seed{s}.csv")) for r, s in [("20261205-133343", 11), ("20261205-133346", 12)]])
g3 = d3.groupby(["target", "condition"])[["success", "hazard_hit"]].mean()
groups = [
    dict(name="6-robot 2-D fleet", sub="12 robot-seeds × 200 episodes", src="analysis/v2/control_by_condition_deploy.csv",
         key=v2.loc["keyring_procrustes", "success"], straight=v2.loc["straight_line_privileged", "success"], random=v2.loc["keyring_random_rot", "success"],
         key_haz=v2.loc["keyring_procrustes", "hazard_hit"], straight_haz=v2.loc["straight_line_privileged", "hazard_hit"]),
    dict(name="19 never-seen robot designs", sub="mean of 19 deployed robots × 100 episodes", src="analysis/sweep/sweep_summary.json",
         key=sw["mean_success_deployed"]["keyed"], straight=sw["mean_success_deployed"]["straight"], random=sw["mean_success_deployed"]["random_rot"],
         key_haz=sw["mean_hazard_deployed"]["keyed"], straight_haz=sw["mean_hazard_deployed"]["straight"]),
]
for t, lab in [("UR5e", "UR5e kinematics (3-D)"), ("Panda", "Franka Panda kinematics (3-D)")]:
    groups.append(dict(name=lab, sub="2 seeds × 200 episodes", src="lanes/t1_3d/runs/20261205-1333{43,46}/csv/control3d_seed*.csv",
                       key=g3.loc[(t, "keyring_procrustes"), "success"], straight=g3.loc[(t, "straight_line"), "success"], random=g3.loc[(t, "keyring_random_rot"), "success"],
                       key_haz=g3.loc[(t, "keyring_procrustes"), "hazard_hit"], straight_haz=g3.loc[(t, "straight_line"), "hazard_hit"]))
for g in groups:
    for k in ["key", "straight", "random", "key_haz", "straight_haz"]:
        g[k] = float(g[k])


def bars(ax, labels, series, title, ylab):
    x = np.arange(len(labels)); w = 0.8 / len(series)
    for i, (lab, vals, col) in enumerate(series):
        b = ax.bar(x + (i - (len(series) - 1) / 2) * w, [100 * v for v in vals], w * 0.9, color=col, label=lab, edgecolor="white", linewidth=1)
        for r, v in zip(b, vals):
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.2, f1(100 * v), ha="center", va="bottom", fontsize=7.5, color=TXT)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8); ax.set_ylabel(ylab); ax.grid(axis="x", visible=False)
    ax.set_title(title, fontsize=10, color=TXT, loc="left")


labs = [g["name"].replace(" (3-D)", "\n(3-D)").replace("never-seen ", "never-seen\n").replace("2-D fleet", "2-D\nfleet") for g in groups]
fig, ax = plt.subplots(figsize=(7.6, 3.8))
bars(ax, labs, [("Plato's Key (zero task labels)", [g["key"] for g in groups], BLUE),
                ("Straight line that knows the goal", [g["straight"] for g in groups], ORANGE),
                ("Random rotation (control)", [g["random"] for g in groups], GRAY)],
     "A new robot reaches the goal around the hazard using the fleet's knowledge", "task success (%)")
ax.set_ylim(0, 85); ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3, bbox_to_anchor=(0, 1.0))
fig.text(0.01, 0.01, "Simulation. Kinematic arms; the 3-D arms use the published UR5e and Panda joint chains. Sources: REPORT.md §4.2, §4.8, §4.9.", fontsize=6.5, color=TXT2)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(FIG, "hero_success.png"), dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.6, 3.6))
bars(ax, labs, [("Plato's Key (zero task labels)", [g["key_haz"] for g in groups], BLUE),
                ("Straight line that knows the goal", [g["straight_haz"] for g in groups], ORANGE)],
     "...and touches the hazard far less often", "episodes that touched the hazard (%)")
ax.set_ylim(0, 75); ax.legend(frameon=False, fontsize=8, loc="upper right")
fig.text(0.01, 0.01, "Simulation. Same episodes as the success chart. Sources: REPORT.md §4.1 table (v2 column), §4.8 lane CSVs, §4.9 sweep summary.", fontsize=6.5, color=TXT2)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(FIG, "hero_fails_less.png"), dpi=200); plt.close(fig)

# ---------- 2. labels: how many of its own labels a robot needs to match the key ----------
ft = pd.read_csv(P("analysis/v2/finetune_median_deploy.csv")); ft = ft[ft["head"] == "v"]
kz = float(ft[ft.method == "keyed_zeroshot"].r2.iloc[0])
sc = ft[ft.method == "scratch"].sort_values("n_labels_target")
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.axhline(kz, color=BLUE, lw=2, ls="--"); ax.text(30, kz + 0.02, f"Plato's Key, 0 labels: R² {kz:.2f}", color=TXT, fontsize=8, va="bottom")
ax.plot(sc.n_labels_target, sc.r2, color=ORANGE, lw=2, marker="o", ms=5, label="Trained on the robot's own labels")
for n, r in zip(sc.n_labels_target, sc.r2):
    ax.text(n, r - 0.06, f"{r:.2f}", ha="center", va="top", fontsize=7.5, color=TXT)
ax.set_xscale("log"); ax.set_xticks(sc.n_labels_target); ax.set_xticklabels([f"{int(n):,}" for n in sc.n_labels_target])
ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_ylim(0, 1.08); ax.set_xlabel("task labels collected on the new robot"); ax.set_ylabel("value head R² (held-out states)")
ax.legend(frameon=False, loc="lower right", fontsize=8)
ax.set_title("The key is worth about 300 of the robot's own labels", fontsize=10, color=TXT, loc="left")
fig.text(0.01, 0.01, "Simulation, v2 recipe, median over 12 deployed robot-seeds. Source: analysis/v2/finetune_median_deploy.csv (REPORT.md §4.2, §4.3).", fontsize=6.5, color=TXT2)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(FIG, "labels_saved.png"), dpi=200); plt.close(fig)

# ---------- 3. little practice: 25 play trajectories (lane t3) ----------
T3 = "lanes/t3_budget/runs/20261205-133932/csv"
e3 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(P(T3, "episodes_*.csv")))])
low = e3[e3.budget == 25].groupby(["target", "seed", "method"]).success.mean().unstack("method").reset_index()
pool = e3[e3.budget == 25].groupby("method").success.agg(["sum", "count", "mean"])
t3labs = [f"{r.target}, seed {r.seed}" for r in low.itertuples()] + ["all 800\nepisodes"]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
bars(ax, t3labs, [("Plato's Key (zero task labels)", low.keyed.tolist() + [pool.loc["keyed", "mean"]], BLUE),
                  ("Heads trained on its own 1,025 labelled states", low.own_labels.tolist() + [pool.loc["own_labels", "mean"]], ORANGE)],
     "With only 25 practice runs, the fleet's knowledge beats the robot's own", "task success (%)")
ax.set_ylim(0, 75); ax.legend(frameon=False, fontsize=8, loc="upper right")
fig.text(0.01, 0.01, "Simulation, lane t3 (pre-registered), 25 play trajectories of 40 steps, 200 episodes per bar. Source: REPORT.md §4.11.", fontsize=6.5, color=TXT2)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(FIG, "little_practice.png"), dpi=200); plt.close(fig)

import shutil
shutil.copy(P("figures/sweep/fig_sweep.png"), os.path.join(FIG, "never_seen_robots.png"))  # made by experiments/figures_extra.py sweep
# ---------- 4. data for the interactive page ----------
rb = pd.read_csv(P("analysis/sweep/robots.csv"))
robots = []
for r in rb.itertuples():
    sp = json.loads(r.spec)
    robots.append(dict(robot=int(r.robot), links=int(r.n_links), sensor=r.modality, deploy=bool(r.deploy), readback=round(float(r.readback), 3),
                       key=float(r.keyed_success), straight=float(r.straight_success), random=float(r.random_rot_success),
                       key_haz=float(r.keyed_hazard), straight_haz=float(r.straight_hazard), key_fit_ms=round(float(r.key_fit_ms), 2),
                       reach=round(sum(sp["links"]), 2)))
rows = [g for g in groups]
D = dict(key_fit_median_ms=float(sw["median_key_fit_ms"]), groups=rows, robots=[x for x in robots if x["deploy"]],
         labels=dict(keyed_zero=kz, scratch=[dict(n=int(n), r2=float(r)) for n, r in zip(sc.n_labels_target, sc.r2)]),
         practice=dict(cells=[dict(target=r.target, seed=int(r.seed), key=float(r.keyed), own=float(r.own_labels)) for r in low.itertuples()],
                       pooled=dict(key=int(pool.loc["keyed", "sum"]), own=int(pool.loc["own_labels", "sum"]), n=int(pool.loc["keyed", "count"]))),
         sources={"groups": [g["src"] for g in groups], "robots": "analysis/sweep/robots.csv", "labels": "analysis/v2/finetune_median_deploy.csv",
                  "practice": T3 + "/episodes_*_25.csv"})
json.dump(D, open(os.path.join(DAT, "headline_data.json"), "w"), indent=1)
html = open(os.path.join(S, "live_template.html")).read().replace("/*DATA*/null", json.dumps(D))
open(os.path.join(S, "live.html"), "w").write(html)
print("wrote", FIG, "and showcase/live.html")
print(json.dumps({g["name"]: {k: f1(100 * g[k]) for k in ["key", "straight", "random", "key_haz", "straight_haz"]} for g in groups}, indent=1))
print("practice pooled", pool.to_dict())
