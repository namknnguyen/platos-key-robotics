"""Lane t1_3d: video of what the key does: other arms' mental maps snapping onto one arm's map.

Seed 11 floor models. Each dot is one HELD-OUT calibration pose (seed 444) as an arm encodes it (its 12-number world
latent), drawn in 3-D along the 3 main directions (PCA) of the recipient's map. The donors' clouds start as their own
code (centred and scaled to the recipient's spread, no rotation) and move to where one Procrustes rotation, fitted on
512 OTHER poses (seed 333), puts them. Left: the key. Right: a random rotation (control). Thin lines join the same
pose in two maps. "Mismatch" = ||mapped donor - recipient|| / ||recipient - its mean|| over all held-out poses
(0 = identical maps), the same statistic as robokey.key.key_residual.

    python lanes/t1_3d/mapvid3d.py --recipient Panda --donors UR5e SO101 --seed 11
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
import numpy as np
import pandas as pd
import torch

import env3d as E
import pipe3d as P
from robokey.key import fit_key
from robokey.runlog import log_event, new_run, save_table

FFMPEG = os.path.join(os.path.expanduser("~"), "alloyhacksyippie", "alloy-hackathontest", ".venv", "Lib", "site-packages",
                      "imageio_ffmpeg", "binaries", "ffmpeg-win-x86_64-v9.0.2.exe")
ap = argparse.ArgumentParser()
ap.add_argument("--recipient", default="Panda")
ap.add_argument("--donors", nargs="+", default=["UR5e", "SO101"])
ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--n_show", type=int, default=350)
ap.add_argument("--n_lines", type=int, default=45)
ap.add_argument("--fps", type=int, default=20)
args = ap.parse_args()
torch.set_num_threads(6)
seed, rec = args.seed, args.recipient
RUN = new_run(os.path.join(HERE, "runs"), config=dict(vars(args), lane="t1_3d", purpose="key visualisation video",
                                                     calib_fit_seed=333, calib_test_seed=444))
print("RUN", RUN, flush=True)
T0 = time.time()
CACHE = os.path.join(HERE, "runs", "_cache")
cal_fit, cal_test = E.calibration_set(512, seed=333), E.calibration_set(1000, seed=444)
A_fit, A_test = {}, {}
for nm in [rec] + args.donors:
    Rb = P.build_robot(nm, seed, steps=3000, cache_dir=CACHE)
    A_fit[nm], _ = P.anchors(Rb, cal_fit, 1, world_only=True)
    A_test[nm], _ = P.anchors(Rb, cal_test, 2, world_only=True)
    print(f"loaded {nm} [{time.time() - T0:.0f}s]", flush=True)

Zr = A_test[rec]; mu_r = Zr.mean(0); spread_r = np.linalg.norm(Zr - mu_r)
U, S, Vt = np.linalg.svd(Zr - mu_r, full_matrices=False)
PC = Vt[:3].T                                                      # recipient's 3 main directions
proj = lambda Z: (Z - mu_r) @ PC                                   # noqa: E731
mism = lambda Z: float(np.linalg.norm(Z - Zr) / spread_r)          # noqa: E731
STARTS, ENDS, MIS = {}, {}, {}
rows = []
for d in args.donors:
    Zd = A_test[d]; mu_d = Zd.mean(0)
    STARTS[d] = (Zd - mu_d) * (spread_r / np.linalg.norm(Zd - mu_d)) + mu_r   # own code, same size, no rotation
    for kind in ["procrustes", "random_rot"]:
        ENDS[(d, kind)] = fit_key(kind, A_fit[d], A_fit[rec], np.random.default_rng(seed))(Zd)
        MIS[(d, kind)] = (mism(STARTS[d]), mism(ENDS[(d, kind)]))
        rows.append(dict(donor=d, recipient=rec, method=kind, mismatch_start=MIS[(d, kind)][0], mismatch_end=MIS[(d, kind)][1]))
        print(f"{d}->{rec} {kind}: mismatch {MIS[(d, kind)][0]:.3f} -> {MIS[(d, kind)][1]:.3f}", flush=True)
save_table(RUN, "mismatch", pd.DataFrame(rows))
idx = np.random.default_rng(0).choice(len(Zr), args.n_show, replace=False)
lidx = idx[:args.n_lines]

COL = {rec: "#257de0", "UR5e": "#f47230", "SO101": "#00b894", "Panda": "#257de0", "xArm6": "#f2a600", "Gen3": "#6a4ce2"}
INK, INK2 = "#191919", "#666666"
HOLD0, MORPH, HOLD1 = int(1.5 * args.fps), int(3.5 * args.fps), int(3.0 * args.fps)
N = HOLD0 + MORPH + HOLD1
allp = np.concatenate([proj(Zr[idx])] + [proj(STARTS[d][idx]) for d in args.donors]
                      + [proj(ENDS[(d, k)][idx]) for d in args.donors for k in ["procrustes", "random_rot"]])
lim = np.percentile(np.abs(allp), 99, axis=0) * 1.1

fig = plt.figure(figsize=(12, 6.4), dpi=110); fig.patch.set_facecolor("#ffffff")
axes = [fig.add_subplot(1, 2, j + 1, projection="3d") for j in range(2)]
PAN = [("procrustes", "One rotation (the key)"), ("random_rot", "Control: a random rotation")]


def ease(f):
    s = np.clip((f - HOLD0) / MORPH, 0, 1)
    return 3 * s * s - 2 * s ** 3


def draw(f):
    s = ease(f)
    for ax, (kind, title) in zip(axes, PAN):
        ax.cla()
        R3 = proj(Zr[idx])
        ax.scatter(R3[:, 0], R3[:, 1], R3[:, 2], s=7, color=COL[rec], alpha=0.55, depthshade=False)
        txt = []
        for d in args.donors:
            cur = (1 - s) * STARTS[d] + s * ENDS[(d, kind)]
            C3 = proj(cur[idx])
            ax.scatter(C3[:, 0], C3[:, 1], C3[:, 2], s=7, color=COL.get(d, "#666666"), alpha=0.55, depthshade=False)
            L3, Rl = proj(cur[lidx]), proj(Zr[lidx])
            for a_, b_ in zip(L3, Rl):
                ax.plot([a_[0], b_[0]], [a_[1], b_[1]], [a_[2], b_[2]], color=COL.get(d, "#666666"), lw=0.6, alpha=0.5)
            m0, m1 = MIS[(d, kind)]
            txt.append(f"{d} vs {rec}: mismatch {(1 - s) * m0 + s * m1:.2f}")
        ax.set_xlim(-lim[0], lim[0]); ax.set_ylim(-lim[1], lim[1]); ax.set_zlim(-lim[2], lim[2])
        ax.view_init(elev=20, azim=-60 + 0.35 * f)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
            a_.pane.set_facecolor("#fbfbfb"); a_.pane.set_edgecolor("#e7e7e7")
        ax.set_title(title, color=INK, fontsize=12, pad=0)
        ax.text2D(0.03, 0.02, "\n".join(txt) + "   (0 = identical maps)", transform=ax.transAxes, color=INK, fontsize=10)
    return []


handles = [plt.Line2D([], [], ls="", marker="o", color=COL.get(n, "#666666"), markersize=7,
                      label=f"{n}'s map" + (" (target)" if n == rec else "")) for n in [rec] + args.donors]
fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=10, ncol=3, bbox_to_anchor=(0.99, 0.93))
fig.suptitle(f"What the key does: other robots' mental maps, rotated into {rec}'s", x=0.02, ha="left", color=INK, fontsize=14)
fig.text(0.02, 0.855, f"Each dot = one test pose as a robot encodes it (its 12 world numbers, drawn along the 3 main "
         f"directions of {rec}'s map).\nLines join the same pose in two maps. The rotation was fitted on 512 OTHER poses; "
         f"these {args.n_show} of 1,000 test poses never helped fit it. Real arm kinematics, simulated, seed {seed}.",
         color=INK2, fontsize=9, va="bottom")
fig.subplots_adjust(left=0.0, right=1.0, top=0.80, bottom=0.0, wspace=0.0)
base = os.path.join(HERE, "figures", f"keymap_{'_'.join(args.donors)}_to_{rec}_seed{seed}")
anim = animation.FuncAnimation(fig, draw, frames=N, blit=False)
plt.rcParams["animation.ffmpeg_path"] = FFMPEG
anim.save(base + ".mp4", writer=animation.FFMpegWriter(fps=args.fps, bitrate=3000, extra_args=["-pix_fmt", "yuv420p"]))
draw(0); fig.savefig(base + "_before.png"); draw(N - 1); fig.savefig(base + "_after.png")
log_event(RUN, "render", "video", os.path.basename(base) + ".mp4")
print("wrote", base + ".mp4", f"[{time.time() - T0:.0f}s]")
