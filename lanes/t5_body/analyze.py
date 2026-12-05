"""Lane t5_body: summarise the body-transfer runs against the bars in PREREG.md. Writes analysis/ and figures/.

    python lanes/t5_body/analyze.py
"""
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "analysis"); os.makedirs(OUT, exist_ok=True)
FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)


def load(kind):
    fs = sorted(glob.glob(os.path.join(HERE, "runs", "2*", "csv", f"{kind}_*d_seed*.csv")))
    df = pd.concat([pd.read_csv(f).assign(dim=os.path.basename(f).split("_")[-2]) for f in fs], ignore_index=True)
    return df, sorted({os.path.basename(os.path.dirname(os.path.dirname(f))) for f in fs})


swap, runs = load("body_swap"); roll, _ = load("rollout"); ctl, _ = load("control")
S = dict(runs=runs, seeds=sorted(int(x) for x in ctl.seed.unique()))

# 1. body swap test
sw = swap.pivot_table(index=["dim", "group", "recipient", "donor", "seed"], columns="method", values="r2").reset_index()
sw["bar_met"] = (sw.procrustes >= 0.9) & (sw.procrustes > sw.random_rot) & (sw.procrustes > sw.shuffled)
sw.to_csv(os.path.join(OUT, "body_swap_pairs.csv"), index=False)
S["body_swap"] = {f"{d}/{g}": dict(n=int(len(x)), bar_met=int(x.bar_met.sum()), r2_min=float(x.procrustes.min()), r2_max=float(x.procrustes.max()),
                                    random_max=float(x.random_rot.max()), shuffled_max=float(x.shuffled.max()), self_min=float(x.donor_self.min()))
                  for (d, g), x in sw.groupby(["dim", "group"])}

# 2. borrowed dynamics, 5-step end-effector error
r5 = roll[roll.k == 5].pivot_table(index=["dim", "group", "recipient", "donor", "seed"], columns="variant", values="ee_err_mean").reset_index()
r5["bar_met"] = (r5.borrowed_keyed < r5.borrowed_all_random) & (r5.borrowed_keyed < r5.no_motion)
r5["ratio_to_own"] = r5.borrowed_keyed / r5.own_model
r5.to_csv(os.path.join(OUT, "rollout5_pairs.csv"), index=False)
S["rollout5"] = {f"{d}/{g}": dict(n=int(len(x)), bar_met=int(x.bar_met.sum()), **{f"mean_{c}": float(x[c].mean()) for c in
                                  ["own_model", "borrowed_keyed", "borrowed_body_random", "borrowed_all_random", "no_motion"]},
                                  ratio_to_own_median=float(x.ratio_to_own.median()))
                 for (d, g), x in r5.groupby(["dim", "group"])}

# 3. control
rate = ctl.groupby(["dim", "recipient", "donor", "group", "condition", "seed"]).success.agg(["mean", "size"]).reset_index()
rate.to_csv(os.path.join(OUT, "control_rates.csv"), index=False)
ref = rate[rate.group == "reference"].pivot_table(index=["dim", "recipient", "seed"], columns="condition", values="mean").reset_index()
pr = rate[rate.group != "reference"].pivot_table(index=["dim", "group", "recipient", "donor", "seed"], columns="condition", values="mean").reset_index()
pr = pr.merge(ref, on=["dim", "recipient", "seed"])
pr["bar_met"] = (pr.borrowed_world_model > pr.borrowed_all_random) & (pr.borrowed_world_model > pr.borrowed_body_random) & \
                (pr.borrowed_world_model > pr.straight_line)
pr.to_csv(os.path.join(OUT, "control_pairs.csv"), index=False)
C = ["borrowed_world_model", "donor_heads_own_dynamics", "borrowed_body_random", "borrowed_all_random", "own_labels", "straight_line"]
S["control"] = {f"{d}/{g}": dict(n=int(len(x)), episodes_per_pair=int(rate[(rate.dim == d) & (rate.group == g)]["size"].iloc[0]),
                                 bar_met=int(x.bar_met.sum()), **{f"mean_{c}": float(x[c].mean()) for c in C},
                                 beats_body_random=int((x.borrowed_world_model > x.borrowed_body_random).sum()),
                                 beats_all_random=int((x.borrowed_world_model > x.borrowed_all_random).sum()),
                                 beats_straight=int((x.borrowed_world_model > x.straight_line).sum()),
                                 within10_of_main_method=int((x.borrowed_world_model >= x.donor_heads_own_dynamics - 0.10).sum()))
                for (d, g), x in pr.groupby(["dim", "group"])}

# 4. SO-101: body-matched twin vs cross-body ring
so = pr[(pr.dim == "3d") & (pr.recipient == "SO101")]
if len(so):
    S["so101"] = dict(seeds=[int(s) for s in so.seed], twin_heads=[float(v) for v in so.donor_heads_own_dynamics],
                      twin_world_model=[float(v) for v in so.borrowed_world_model], ring_heads=[float(v) for v in so.ring_heads_cross_body],
                      own_labels=[float(v) for v in so.own_labels], straight=[float(v) for v in so.straight_line],
                      bar_met=bool((so.donor_heads_own_dynamics > so.ring_heads_cross_body).all()))
json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(json.dumps(S, indent=1))

# figure: control success by condition, one panel per group
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
groups = list(S["control"])
lab = {"borrowed_world_model": "Borrowed world model\n(body + world keyed)", "donor_heads_own_dynamics": "Donor heads,\nown dynamics",
       "borrowed_body_random": "Body key\nrandom", "borrowed_all_random": "Both keys\nrandom", "own_labels": "Own labels\n(reference)",
       "straight_line": "Straight line"}
col = {"borrowed_world_model": "#257de0", "donor_heads_own_dynamics": "#7fb2ec", "borrowed_body_random": "#9c9c9c",
       "borrowed_all_random": "#c8c8c8", "own_labels": "#f47230", "straight_line": "#5a5a5a"}
fig, axs = plt.subplots(1, len(groups), figsize=(4.2 * len(groups), 4.2), sharey=True)
axs = np.atleast_1d(axs)
names = {"2d/same_body_other_sensor": "2-D, same body, other sensor", "2d/similar_body": "2-D, similar arms (B3, E3)",
         "3d/same_body_other_sensor": "3-D SO-101, twin with other sensor", "3d/similar_body": "3-D, UR5e and xArm6"}
for ax, g in zip(axs, groups):
    x = S["control"][g]; vals = [100 * x[f"mean_{c}"] for c in C]
    ax.bar(range(len(C)), vals, color=[col[c] for c in C], width=0.7)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.5, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(C))); ax.set_xticklabels([lab[c] for c in C], rotation=60, ha="right", fontsize=7)
    ax.set_title(f"{names.get(g, g)}\n({x['n']} pair-seeds, zero target labels)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False); ax.set_ylim(0, 105)
axs[0].set_ylabel("Task success (%)")
fig.suptitle("Body transfer (exploratory, simulation): steering with another robot's whole world model", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "body_control.png"), dpi=160)
print("wrote", os.path.join(FIG, "body_control.png"))

# figure: 5-step end-effector prediction error through the donor's dynamics
V = ["own_model", "borrowed_keyed", "borrowed_body_random", "borrowed_all_random", "no_motion"]
vl = {"own_model": "Own world model", "borrowed_keyed": "Borrowed model\n(body + world keyed)", "borrowed_body_random": "Body key\nrandom",
      "borrowed_all_random": "Both keys\nrandom", "no_motion": "Predict\nno motion"}
vc = {"own_model": "#f47230", "borrowed_keyed": "#257de0", "borrowed_body_random": "#9c9c9c", "borrowed_all_random": "#c8c8c8", "no_motion": "#5a5a5a"}
rg = list(S["rollout5"])
fig, axs = plt.subplots(1, len(rg), figsize=(4.2 * len(rg), 4.0))
axs = np.atleast_1d(axs)
for ax, g in zip(axs, rg):
    x = S["rollout5"][g]; vals = [x[f"mean_{v}"] for v in V]
    ax.bar(range(len(V)), vals, color=[vc[v] for v in V], width=0.7)
    for i, v in enumerate(vals):
        ax.text(i, v * 1.02, f"{v:.3f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(V))); ax.set_xticklabels([vl[v] for v in V], rotation=60, ha="right", fontsize=7)
    ax.set_title(f"{names.get(g, g)}\n({x['n']} pair-seeds)", fontsize=9); ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("End-effector error after 5 steps (m in 3-D; workspace units in 2-D)")
fig.suptitle("Borrowed body dynamics predict the new robot's motion (exploratory, simulation)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "body_rollout.png"), dpi=160)
print("wrote", os.path.join(FIG, "body_rollout.png"))
