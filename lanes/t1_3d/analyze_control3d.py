"""Lane t1_3d: target-rung verdict (H2 in PREREG.md) + summary + chart, from saved control3d CSVs only.

    python lanes/t1_3d/analyze_control3d.py lanes/t1_3d/runs/<run-seed11> lanes/t1_3d/runs/<run-seed12> --tag target
    python lanes/t1_3d/analyze_control3d.py lanes/t1_3d/runs/20261205-132259 --tag pilot      # pilot check

Writes lanes/t1_3d/analysis/<tag>_h2.csv (per target: pass/fail of each comparison), <tag>_control_summary.csv,
<tag>_control_verdict.json and lanes/t1_3d/figures/<tag>_control3d.png.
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
ap.add_argument("--tag", default="target")
a = ap.parse_args()

df = pd.concat([pd.read_csv(f) for r in a.runs for f in glob.glob(os.path.join(r, "csv", "control3d_seed*.csv"))])
df["timeout"] = ~df.success & ~df.hazard_hit
os.makedirs(os.path.join(HERE, "analysis"), exist_ok=True); os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
KEY, BASE = "keyring_procrustes", ["keyring_random_rot", "keyring_shuffled", "straight_line"]
targets = list(dict.fromkeys(df.target))


def rate(t, c, hard=None):
    d = df[(df.target == t) & (df.condition == c)]
    return float(d[d.hard == hard].success.mean()) if hard is not None else float(d.success.mean())


def wilson(p, n, z=1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def paired_ci(t, c1, c2, hard_only=False, B=2000):
    """Paired bootstrap over episodes (same seed + episode index in both conditions)."""
    s = df[df.hard] if hard_only else df
    x = s[(s.target == t) & (s.condition == c1)].sort_values(["seed", "episode"]).success.values.astype(float)
    y = s[(s.target == t) & (s.condition == c2)].sort_values(["seed", "episode"]).success.values.astype(float)
    rng = np.random.default_rng(0); idx = rng.integers(0, len(x), (B, len(x)))
    d = (x[idx] - y[idx]).mean(1)
    return float((x - y).mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


# ---- H2: per target, key success > each baseline (pooled seeds); pass = holds on >= 2 of 3 targets ----
rows = []
for t in targets:
    r = dict(target=t, n_episodes=int(((df.target == t) & (df.condition == KEY)).sum()), key=rate(t, KEY))
    for b in BASE:
        r[b] = rate(t, b); r[f"beats_{b}"] = r["key"] > r[b]
    r["H2_holds"] = all(r[f"beats_{b}"] for b in BASE)
    r["own_labels_full"] = rate(t, "own_labels_full")
    r["key_minus_straight"], r["ci_lo"], r["ci_hi"] = paired_ci(t, KEY, "straight_line")
    r["key_hard"], r["straight_hard"], r["own_hard"] = rate(t, KEY, True), rate(t, "straight_line", True), rate(t, "own_labels_full", True)
    r["key_minus_straight_hard"], r["ci_lo_hard"], r["ci_hi_hard"] = paired_ci(t, KEY, "straight_line", hard_only=True)
    rows.append(r)
h2 = pd.DataFrame(rows)
h2.to_csv(os.path.join(HERE, "analysis", f"{a.tag}_h2.csv"), index=False)

summ = df.groupby(["target", "hard", "condition"])[["success", "hazard_hit", "timeout"]].mean().round(4)
summ.to_csv(os.path.join(HERE, "analysis", f"{a.tag}_control_summary.csv"))
n_hold = int(h2.H2_holds.sum())
verdict = dict(tag=a.tag, runs=[os.path.basename(r.rstrip("/\\")) for r in a.runs], seeds=sorted(df.seed.unique().tolist()),
               targets=targets, n_targets_H2_holds=n_hold, H2_pass=bool(n_hold >= 2),
               per_target={r.target: {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else (bool(v) if isinstance(v, (bool, np.bool_)) else v))
                                      for k, v in r._asdict().items() if k != "target"} for r in h2.itertuples(index=False)})
json.dump(verdict, open(os.path.join(HERE, "analysis", f"{a.tag}_control_verdict.json"), "w"), indent=1)
print(h2.round(3).to_string(index=False))
print(summ.unstack(0).to_string())
print(json.dumps({k: verdict[k] for k in ["tag", "runs", "seeds", "n_targets_H2_holds", "H2_pass"]}))

# ---- chart: one panel per target arm; bars = success on all episodes (95% Wilson CI); diamond = hard episodes ----
CONDS = [(KEY, "Key: other arms' heads, one rotation", "#257de0"),
         ("own_labels_full", "Own labels (reference, not zero-shot)", "#666666"),
         ("straight_line", "Straight line to the goal (baseline)", "#b0b0b0"),
         ("keyring_random_rot", "Control: random rotation", "#d4d4d4"),
         ("keyring_shuffled", "Control: shuffled anchors", "#d4d4d4")]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
fig, axes = plt.subplots(1, len(targets), figsize=(12, 4.6), dpi=160, sharey=True)
fig.patch.set_facecolor("#ffffff")
y = np.arange(len(CONDS))[::-1]
for ax, t in zip(np.atleast_1d(axes), targets):
    for yi, (c, lab, col) in zip(y, CONDS):
        d = df[(df.target == t) & (df.condition == c)]
        p, n = d.success.mean(), len(d)
        lo, hi = wilson(p, n)
        ax.barh(yi, p, height=0.62, color=col, zorder=2)
        ax.plot([lo, hi], [yi, yi], color=INK, lw=1, zorder=3)
        ph = d[d.hard].success.mean()
        ax.scatter(ph, yi, marker="D", s=34, color="#ffffff", edgecolor=INK, linewidth=1.2, zorder=4)
        ax.text(max(hi, ph) + 0.02, yi, f"{p:.0%}", va="center", fontsize=8, color=INK)
    ax.set_title(t, loc="left", color=INK, fontsize=10)
    ax.set_xlim(-0.03, 1.1); ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(AXIS); ax.tick_params(colors=INK2, labelsize=8, length=0)
axes[0].set_yticks(y); axes[0].set_yticklabels([lab for _, lab, _ in CONDS], color=INK, fontsize=8)
axes[1].set_xlabel("Success rate (reach the goal without touching the hazard)", color=INK2, fontsize=9)
hd = plt.Line2D([], [], ls="", marker="D", markersize=6, markerfacecolor="#ffffff", markeredgecolor=INK, label="Success when the hazard is in the way")
ci = plt.Line2D([], [], color=INK, lw=1, label="95% interval (all episodes)")
fig.legend(handles=[hd, ci], loc="lower right", frameon=False, fontsize=8, ncol=2, labelcolor=INK)
pilot = " — PILOT (exploratory, dev seed)" if a.tag == "pilot" else ""
seeds = sorted(df.seed.unique()); n_ep = int(h2.n_episodes.iloc[0])
fig.suptitle(f"Zero-shot control on real 3-D arm kinematics: steering with other arms' experience{pilot}",
             x=0.01, y=0.975, ha="left", color=INK, fontsize=11)
fig.text(0.01, 0.905, f"Each panel: the new arm. Heads trained only on the other two arms, reached through one rotation. "
         f"{n_ep} episodes per arm ({'seed' if len(seeds) == 1 else 'seeds'} {', '.join(map(str, seeds))}), "
         f"~60% with the hazard on the straight line. Simulated kinematics only.", color=INK2, fontsize=8)
fig.subplots_adjust(left=0.19, right=0.99, top=0.82, bottom=0.2, wspace=0.08)
out = os.path.join(HERE, "figures", f"{a.tag}_control3d.png")
fig.savefig(out)
print("wrote", out)
