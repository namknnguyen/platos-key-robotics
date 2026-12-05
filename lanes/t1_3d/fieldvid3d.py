"""Lane t1_3d: "danger landscape" video: what the new arm's BORROWED scorers say about every hand position.

Same setup as control3d.py / arrive3d.py (target rung, seed 11, Panda never trained on the task; value + clearance
heads trained only on the ring arms' data). For one episode, take the plane through the start-goal line and the point
where the key's path passes the hazard (the hazard centre lies within a few cm of it). Put the Panda's hand at every
grid point of that plane (IK), encode its own observation with its own world model and score it the way the planner
does, value + safety penalty (planner: v + 10 * max(0.04 - c, 0) / 0.04). For display the penalty is rescaled so the
wall rises from 0 at 4 cm clearance to the cap at 0 cm:  height = min(v + CAP * min(max(0.04 - c, 0) / 0.04, 1), CAP).
Panels: the real labels from geometry (the robot never sees them) / heads through the key / heads through a random
rotation (control). Paths are the recorded episode (arrive3d.py's trajectory CSV), scored the same way at every step
and drawn at their projection onto the plane. "Agreement" = Pearson r of displayed heights vs the real ones.

    python lanes/t1_3d/fieldvid3d.py --seed 11 --target Panda       (after arrive3d.py; reads its newest trajectory CSV)
"""
import argparse
import glob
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
from matplotlib.colors import LinearSegmentedColormap, LightSource
import numpy as np
import pandas as pd
import torch

import env3d as E
import pipe3d as P
from robokey.control import KeyedHeads
from robokey.key import fit_key, gpa
from robokey.runlog import log_event, new_run, save_table

FFMPEG = os.path.join(os.path.expanduser("~"), "alloyhacksyippie", "alloy-hackathontest", ".venv", "Lib", "site-packages",
                      "imageio_ffmpeg", "binaries", "ffmpeg-win-x86_64-v9.0.2.exe")
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--target", default="Panda")
ap.add_argument("--arms", nargs="+", default=["UR5e", "Panda", "SO101"])
ap.add_argument("--episodes", type=int, default=200)
ap.add_argument("--traj", default="", help="arrive3d trajectory CSV; default = newest trajectory3_<target>_seed<seed>_*.csv")
ap.add_argument("--ns", type=int, default=64)
ap.add_argument("--nt", type=int, default=48)
ap.add_argument("--fps", type=int, default=15)
args = ap.parse_args()
torch.set_num_threads(6)
MARGIN = 0.04               # the planner's safety margin, as in control3d.py
seed, tgt = args.seed, args.target
traj_csv = args.traj or max(glob.glob(os.path.join(HERE, "runs", "*", "csv", f"trajectory3_{tgt}_seed{seed}_ep*.csv")),
                            key=os.path.getmtime)
TR = pd.read_csv(traj_csv); e = int(TR.episode.iloc[0])
RUN = new_run(os.path.join(HERE, "runs"), config=dict(vars(args), lane="t1_3d", purpose="danger-landscape video",
                                                     traj=os.path.relpath(traj_csv, HERE), episode=e, margin=MARGIN))
print("RUN", RUN, "episode", e, flush=True)
T0 = time.time()
CACHE = os.path.join(HERE, "runs", "_cache")

# ---------------- same heads as the target rung ----------------
cal_fit = E.calibration_set(512, seed=333)
R, FS, ZW, A_fit = {}, {}, {}, {}
for nm in args.arms:
    R[nm] = P.build_robot(nm, seed, steps=3000, cache_dir=CACHE)
    FS[nm] = P.flat_states(R[nm]["data"])
    ZW[nm] = R[nm]["model"].encode_np(FS[nm]["obs"])[:, :R[nm]["model"].zw]
    A_fit[nm], _ = P.anchors(R[nm], cal_fit, 1, world_only=True)
    print(f"loaded {nm} ({time.time() - T0:.0f}s)", flush=True)
zw = R[args.arms[0]]["model"].zw
ti = args.arms.index(tgt)
rob, mod = R[tgt]["robot"], R[tgt]["model"]
members = [s for s in args.arms if s != tgt]
keys, M = gpa([A_fit[s] for s in members])
Zpool = np.concatenate([keys[i](ZW[s]) for i, s in enumerate(members)], 0)
v_ring = P.train_head(Zpool, np.concatenate([FS[s]["v"] for s in members]), seed=seed)
c_ring = P.train_head(Zpool, np.concatenate([FS[s]["clr"] for s in members]), seed=seed)
HEADS = {k: KeyedHeads(v_ring, c_ring, fit_key(k, A_fit[tgt], M, np.random.default_rng(seed)), zw)
         for k in ["procrustes", "random_rot"]}
ep = E.task_episodes(args.episodes, seed=555 + 100 * seed + ti)
start, goal, haz = ep["start"][e], ep["goal"][e], ep["haz"][e]


def score(q, kind):
    """(value, clearance) at joint angles q: real labels from geometry ("truth") or the borrowed heads behind a key."""
    n = len(q); G, Hz = np.repeat(goal[None], n, 0), np.repeat(haz[None], n, 0)
    if kind == "truth":
        v, c, _ = E.labels(rob.fk(q), G, Hz)
        return v, c
    o = rob.observe(q, G, Hz, rng=None)
    with torch.no_grad():
        z = mod.encode(torch.as_tensor(o)).numpy()
    return HEADS[kind](z)


def height(v, c):
    """display height = the planner's own cost, value + safety penalty, with the penalty rescaled to the display:
    planner: v + 10 * max(0.04 - c, 0) / 0.04 ; display: v + CAP * min(max(0.04 - c, 0) / 0.04, 1), capped at CAP."""
    pen = np.clip((MARGIN - c) / MARGIN, 0, 1)
    return np.clip(np.maximum(v, 0) + CAP * pen, 0, CAP)


# ---------------- the plane: start->goal line (u) and the direction the key's path passes the hazard (w) ----------------
kp = TR[TR.condition == "keyring_procrustes"].sort_values("t")[["ee_x", "ee_y", "ee_z"]].values
L = np.linalg.norm(goal - start); u = (goal - start) / L
i_pass = int(np.abs((kp - start) @ u - (haz - start) @ u).argmin())          # path point level with the hazard
w = (kp[i_pass] - start) - ((kp[i_pass] - start) @ u) * u; w /= np.linalg.norm(w)
mid = 0.5 * (start + goal)
print(f"hazard centre is {abs((haz - mid) @ np.cross(u, w)) * 100:.1f} cm off the plane; passing point step {i_pass}",
      flush=True)
S, Tt = np.meshgrid(np.linspace(-0.68 * L, 0.68 * L, args.ns), np.linspace(-0.24, 0.24, args.nt))
pts = mid + S.reshape(-1, 1) * u + Tt.reshape(-1, 1) * w
qg, ok = rob.ik(pts, np.random.default_rng(0))
print(f"IK on {len(pts)} grid points: {ok.mean():.0%} reached ({time.time() - T0:.0f}s)", flush=True)
VC = {k: score(qg, k) for k in ["truth", "procrustes", "random_rot"]}
open_ground = ok & (VC["truth"][1] >= MARGIN)
CAP = float(np.percentile(VC["truth"][0][open_ground], 99)) * 1.35               # wall height: just above open ground
C = {k: height(*VC[k]) for k in VC}
AGREE = {k: float(np.corrcoef(C[k][ok], C["truth"][ok])[0, 1]) for k in ["procrustes", "random_rot"]}
print("agreement with the real map (Pearson r of displayed heights):", AGREE, flush=True)
save_table(RUN, "landscape_grid", pd.DataFrame(dict(s=S.ravel(), t=Tt.ravel(), ik_ok=ok,
                                                    **{f"{n}_{k}": VC[k][j] for k in VC for j, n in enumerate("vc")})))
log_event(RUN, "landscape", "agreement_r", AGREE)

# ---------------- paths, scored the same way ----------------
PATH = {}
for cname, kind in [("straight_line", "truth"), ("keyring_procrustes", "procrustes"), ("keyring_random_rot", "random_rot")]:
    d = TR[TR.condition == cname].sort_values("t")
    q = d[[f"q{j}" for j in range(rob.n)]].values
    p = d[["ee_x", "ee_y", "ee_z"]].values - mid
    PATH[cname] = np.stack([p @ u, p @ w, height(*score(q, kind))], 1)
STEPS = max(len(v) for v in PATH.values())

# ---------------- render ----------------
INK, INK2 = "#191919", "#666666"
HAZ_COL, GOAL_COL = "#dc3c3d", "#0aac23"
CM = LinearSegmentedColormap.from_list("terrain1", ["#fbf3e6", "#e9b98a", "#b8652a", "#6e2f0b"])
LS = LightSource(azdeg=315, altdeg=45)
PANELS = [("The real cost landscape\n(from geometry; the robot never sees this)", "truth", "straight_line", "#666666",
           "grey path = straight line (no borrowing)"),
          ("What the Panda's borrowed scorers say,\nread through the key", "procrustes", "keyring_procrustes", "#257de0",
           f"agreement with the real map: r = {AGREE['procrustes']:.2f}"),
          ("The same scorers through a random rotation\n(control)", "random_rot", "keyring_random_rot", "#8b6fd6",
           f"agreement with the real map: r = {AGREE['random_rot']:.2f}")]
SURF = {}
for _, k, _, _, _ in PANELS:
    Z = C[k].reshape(S.shape).astype(float); Z[~ok.reshape(S.shape)] = CAP          # unreachable: drawn as wall
    rgb = LS.shade(Z, cmap=CM, vert_exag=0.4, blend_mode="soft", vmin=0, vmax=CAP)
    SURF[k] = (Z, rgb)
hz = (haz - mid); ha, hb = hz @ u, hz @ w
rr_ = np.sqrt(max(E.HAZ_R ** 2 - ((haz - mid) @ np.cross(u, w)) ** 2, 0))     # hazard's cross-section in the plane
ang = np.linspace(0, 2 * np.pi, 60)
ga, gb = (goal - mid) @ u, (goal - mid) @ w
sa, sb = (start - mid) @ u, (start - mid) @ w
HOLD0, HOLD1 = args.fps, 2 * args.fps
N = HOLD0 + STEPS + HOLD1

fig = plt.figure(figsize=(15, 6.6), dpi=110); fig.patch.set_facecolor("#ffffff")
axes = [fig.add_subplot(1, 3, i + 1, projection="3d") for i in range(3)]
fig.subplots_adjust(left=0.0, right=1.0, top=0.76, bottom=0.07, wspace=0.0)
for i, (_, _, _, _, note) in enumerate(PANELS):
    fig.text(i / 3 + 0.02, 0.025, note, color=INK, fontsize=10)
gi = np.argmin((S.ravel() - ga) ** 2 + (Tt.ravel() - gb) ** 2)                  # grid point nearest the goal


def draw(f):
    t = int(np.clip(f - HOLD0, 0, STEPS - 1))
    for ax, (title, k, cname, col, note) in zip(axes, PANELS):
        ax.cla()
        Z, rgb = SURF[k]
        ax.plot_surface(S, Tt, Z, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
        ax.computed_zorder = False                                         # markers and paths drawn on top
        ax.plot(ha + rr_ * np.cos(ang), hb + rr_ * np.sin(ang), np.full_like(ang, CAP * 1.02), color=HAZ_COL, lw=2.2)
        ax.scatter([ga], [gb], [C[k][gi] + 0.03 * CAP], color=GOAL_COL, s=110, marker="*", edgecolor=INK, lw=0.5,
                   depthshade=False)
        pth = PATH[cname]; tt = min(t, len(pth) - 1)
        ax.scatter(*(pth[0] + [0, 0, 0.03 * CAP]), s=40, facecolor="#ffffff", edgecolor=INK, depthshade=False)
        ax.plot(pth[:tt + 1, 0], pth[:tt + 1, 1], pth[:tt + 1, 2] + 0.03 * CAP, color=col, lw=2.8)
        ax.scatter(*(pth[tt] + [0, 0, 0.03 * CAP]), color=col, s=70, edgecolor=INK, depthshade=False)
        ax.set_xlim(S.min(), S.max()); ax.set_ylim(Tt.min(), Tt.max()); ax.set_zlim(0, CAP * 1.05)
        ax.view_init(elev=38, azim=-62 + 0.25 * f)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.set_xlabel("toward the goal", color=INK2, fontsize=9, labelpad=-12)
        ax.set_ylabel("sideways", color=INK2, fontsize=9, labelpad=-12)
        for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
            a_.pane.set_facecolor("#ffffff"); a_.pane.set_edgecolor("#e7e7e7")
        ax.set_title(title, color=INK, fontsize=11, pad=0)
    return []


fig.suptitle(f"What the new robot 'feels' about the scene. Height = how far from the goal (low = good); "
             f"wall = 'too close to the ball'.", x=0.02, ha="left", color=INK, fontsize=13)
fig.text(0.02, 0.85, f"Each point: the Panda's hand placed there, its own observation encoded by its own world model, then "
         f"scored by value + clearance heads trained only on {' + '.join(members)} data (the Panda never practised this "
         f"task).\nSlice through the start (white circle), goal (star) and the point where the key's path passes the "
         f"hazard (red ring = real ball) of seed {seed}, episode {e}. Paths: the recorded run, projected onto the slice.\n"
         f"Height = the planner's own score: distance-to-goal plus its safety penalty, which rises as the clearance score "
         f"drops below 4 cm (rescaled and capped for display). Kinematics only, simulated.",
         color=INK2, fontsize=9, va="bottom")
base = os.path.join(HERE, "figures", f"landscape_{tgt}_seed{seed}_ep{e}")
anim = animation.FuncAnimation(fig, draw, frames=N, blit=False)
plt.rcParams["animation.ffmpeg_path"] = FFMPEG
anim.save(base + ".mp4", writer=animation.FFMpegWriter(fps=args.fps, bitrate=3000, extra_args=["-pix_fmt", "yuv420p"]))
draw(N - 1); fig.savefig(base + "_final.png")
log_event(RUN, "render", "video", os.path.basename(base) + ".mp4")
print("wrote", base + ".mp4", f"({time.time() - T0:.0f}s)")
