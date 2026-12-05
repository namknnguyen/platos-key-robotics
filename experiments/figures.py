"""Figures from analysis/<tag>/ tables (no recomputation from models). Writes PNGs + the data behind each.
usage: python3 experiments/figures.py <tag>"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tag = sys.argv[1]
A = os.path.join(ROOT, "analysis", tag); F = os.path.join(ROOT, "figures", tag); os.makedirs(F, exist_ok=True)
BLUE, ORANGE, AQUA, GRAY, TXT, TXT2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8})
S = json.load(open(os.path.join(A, "summary.json")))

# ---- Fig 1: control success by condition (deploy targets), bootstrap 95% CI ----
h2 = S["H2_control"]
_hd = pd.read_csv(os.path.join(A, "heads_all.csv")); N_FULL = int(_hd[_hd.source == "own"].n_labels_target.max())
order = [("keyring_procrustes", "Keyed: rotation (ours)", BLUE), ("keyring_ridge", "Keyed: ridge", AQUA), ("keyring_mlp", "Keyed: MLP adapter", AQUA),
         ("own_labels_full", f"Own heads, {N_FULL:,} labels", ORANGE), ("own_labels_1000", "Own heads, 1,000 labels", ORANGE),
         ("own_labels_100", "Own heads, 100 labels", ORANGE), ("straight_line_privileged", "Straight line (knows goal)", GRAY),
         ("keyring_shuffled", "Control: shuffled anchors", GRAY), ("keyring_random_rot", "Control: random rotation", GRAY)]
rows = [(lab, h2[f"ci_{c}"]["mean"], h2[f"ci_{c}"]["lo95"], h2[f"ci_{c}"]["hi95"], col) for c, lab, col in order if f"ci_{c}" in h2]
pd.DataFrame(rows, columns=["condition", "success", "lo95", "hi95", "color"]).to_csv(os.path.join(F, "fig1_control_data.csv"), index=False)
fig, ax = plt.subplots(figsize=(6.4, 3.7))
y = np.arange(len(rows))[::-1]
for yi, (lab, m, lo, hi, col) in zip(y, rows):
    ax.barh(yi, m, color=col, height=0.62)
    ax.plot([lo, hi], [yi, yi], color=TXT, lw=1)
    ax.text(hi + 0.015, yi, f"{100*m:.0f}%", va="center", color=TXT, fontsize=8)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0, 1.08); ax.set_xlabel("task success (new robot, zero task labels unless stated)")
ax.grid(axis="y", visible=False); ax.set_axisbelow(True)
ax.set_title(f"Task success on new robots that pass the gate\n({h2['n_deploy_target_seeds']} robot-seeds × {h2['ci_keyring_procrustes']['n'] // h2['n_deploy_target_seeds']} episodes; bars: 95% bootstrap interval)", fontsize=9, color=TXT, loc="left")
fig.tight_layout(); fig.savefig(os.path.join(F, "fig1_control.png"), dpi=180); plt.close(fig)

# ---- Fig 2: label budget curve vs keyed zero-shot (value R2), deploy targets ----
hd = pd.read_csv(os.path.join(A, "heads_all.csv"))
gate = pd.read_csv(os.path.join(A, "gate_targets.csv")).rename(columns={"robot": "target"})
dep = gate[gate.accepted][["seed", "target"]]
own = hd[hd.source == "own"].merge(dep, on=["seed", "target"])
ring = hd[(hd.source == "keyring") & (hd.method == "procrustes")].merge(dep, on=["seed", "target"])
curve = own.groupby("n_labels_target").value_r2.median().reset_index()
curve.to_csv(os.path.join(F, "fig2_label_curve_data.csv"), index=False)
kz = float(ring.value_r2.median())
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.plot(curve.n_labels_target, curve.value_r2, "-o", color=ORANGE, lw=2, ms=5, label="new robot's own value head, trained on N labels")
ax.axhline(kz, color=BLUE, lw=2, label=f"keyed zero-shot (0 labels): R² {kz:.2f}")
ax.set_xscale("log"); ax.set_xlabel("labelled states on the new robot (N)"); ax.set_ylabel("value-head R² (held-out)"); ax.set_ylim(min(-0.1, float(curve.value_r2.min()) - 0.05), 1.02)
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.set_title(f"What the key is worth in labels\n(median over the {len(dep)} robot-seeds that pass the gate)", fontsize=9, color=TXT, loc="left")
fig.tight_layout(); fig.savefig(os.path.join(F, "fig2_label_curve.png"), dpi=180); plt.close(fig)

# ---- Fig 3: anchor curve ----
an = pd.read_csv(os.path.join(A, "anchors_median_deploy.csv"))
an.to_csv(os.path.join(F, "fig3_anchors_data.csv"), index=False)
fig, ax = plt.subplots(figsize=(5.2, 3.2))
for kind, lab, col, ls in [("procrustes", "rotation + scale (closed form)", BLUE, "-"), ("ridge", "ridge (closed form)", AQUA, "--"), ("mlp", "MLP adapter (gradient-trained)", GRAY, ":")]:
    d = an[an.method == kind]
    ax.plot(d.n_anchor, d.value_r2, ls, marker="o", color=col, lw=2, ms=4, label=lab)
ax.set_xscale("log", base=2); ax.set_xlabel("calibration anchors"); ax.set_ylabel("zero-shot value-head R²\n(median, robots that pass the gate)"); ax.set_ylim(min(-0.1, float(an[an.method.isin(["procrustes", "ridge", "mlp"])].value_r2.min()) - 0.05), 1.02)
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.set_title("How many calibration poses does a key need?\n(exploratory; anchor consensus not unit-normalised, see ERRATA 4)", fontsize=9, color=TXT, loc="left")
fig.tight_layout(); fig.savefig(os.path.join(F, "fig3_anchors.png"), dpi=180); plt.close(fig)

# ---- Fig 4: swap matrix (rotation) ----
sp = pd.read_csv(os.path.join(A, "swap_rotation_pairs.csv"))
mat = sp.groupby(["donor", "recipient"]).r2.mean().unstack()
mat.to_csv(os.path.join(F, "fig4_swap_matrix_data.csv"))
fig, ax = plt.subplots(figsize=(4.4, 3.8))
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colors import TwoSlopeNorm
# diverging: negative R² (worse than predicting the mean) in orange, 0 = white, 1 = dark blue; no clamping
cm = LinearSegmentedColormap.from_list("d", ["#a3420f", "#f47230", "#fbd3bd", "#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
im = ax.imshow(mat.values, cmap=cm, norm=TwoSlopeNorm(vmin=min(-0.05, float(np.nanmin(mat.values))), vcenter=0, vmax=1))
for i in range(len(mat)):
    for j in range(len(mat)):
        v = mat.values[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.6 else TXT)
ax.set_xticks(range(len(mat))); ax.set_xticklabels(mat.columns); ax.set_yticks(range(len(mat))); ax.set_yticklabels(mat.index)
ax.set_xlabel("recipient (reads the key)"); ax.set_ylabel("donor"); ax.grid(False)
ax.set_title(f"Swap test: world-state R² through one rotation\n(mean of {sp.seed.nunique()} seeds; C4, E3 = heat-map sensors)", fontsize=9, color=TXT, loc="left")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout(); fig.savefig(os.path.join(F, "fig4_swap_matrix.png"), dpi=180); plt.close(fig)
print("figures ->", F)
