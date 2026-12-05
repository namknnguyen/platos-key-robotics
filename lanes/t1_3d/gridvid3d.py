"""Lane t1_3d: anti-cherry-picking video. 12 HARD episodes (hazard on the straight line) drawn at RANDOM from the
confirmatory target-rung run (seed 11, Panda), not filtered by outcome. Each cell shows the hand path of the straight
line (grey) and of the key (blue), with a live tally of goals reached.

Re-runs the target-rung setup of control3d.py (identical seeds and settings, fresh default_rng(seed) per condition),
checks the per-episode outcomes against the saved confirmatory CSV, then picks the cells with
np.random.default_rng(0).choice(hard episodes, 12) BEFORE looking at any outcome.

    python lanes/t1_3d/gridvid3d.py --seed 11 --target Panda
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
CONFIRMATORY = {11: "20261205-133343", 12: "20261205-133346"}
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--target", default="Panda")
ap.add_argument("--arms", nargs="+", default=["UR5e", "Panda", "SO101"])
ap.add_argument("--episodes", type=int, default=200)
ap.add_argument("--n_cells", type=int, default=12)
ap.add_argument("--pick_seed", type=int, default=0)
ap.add_argument("--fps", type=int, default=12)
args = ap.parse_args()
torch.set_num_threads(6)                                    # same as the confirmatory runs
MPC = dict(n_cand=256, H=3, lam=10.0, margin=0.04, T=80)   # must equal control3d.py
RUN = new_run(os.path.join(HERE, "runs"), config=dict(vars(args), lane="t1_3d", mpc=MPC, calib_fit_seed=333,
                                                     purpose="random hard-episode grid video (anti-cherry-picking)"))
print("RUN", RUN, flush=True)
CACHE = os.path.join(HERE, "runs", "_cache")
T0 = time.time()
seed, tgt = args.seed, args.target
ti = args.arms.index(tgt)
members = [s for s in args.arms if s != tgt]
ep = E.task_episodes(args.episodes, seed=555 + 100 * seed + ti)
hard_idx = np.where(np.asarray(ep["hard"], bool))[0]
cells = np.sort(np.random.default_rng(args.pick_seed).choice(hard_idx, args.n_cells, replace=False))
print(f"cells picked before any rollout: {cells.tolist()} (from {len(hard_idx)} hard episodes)", flush=True)
log_event(RUN, "pick", "cells", cells.tolist())


@torch.no_grad()
def run_mpc_rec(robot, model, heads, ep, rng, n_cand=256, H=3, lam=10.0, margin=0.04, T=80):
    """control3d.run_mpc, unchanged except that it records the joint angles at every step."""
    Ep = len(ep["start"])
    q, _ = robot.ik(ep["start"], rng)
    goal, haz = ep["goal"], ep["haz"]
    done = np.zeros(Ep, bool); success = np.zeros(Ep, bool); hit = np.zeros(Ep, bool)
    steps = np.full(Ep, T); n = robot.n
    Q = np.repeat(q[:, None, :], T + 1, 1)
    for t in range(T):
        act = np.zeros((Ep, n), np.float32)
        live = np.where(~done)[0]
        if len(live) == 0:
            break
        o = robot.observe(q[live], goal[live], haz[live], rng)
        z0 = model.encode(torch.as_tensor(o))
        L = len(live)
        cand = rng.uniform(-1, 1, (L, n_cand, n)).astype(np.float32); cand[:, 0] = 0.0
        z = z0[:, None, :].expand(L, n_cand, z0.shape[1]).reshape(L * n_cand, -1)
        a = torch.as_tensor(cand.reshape(L * n_cand, n))
        pen = np.zeros(L * n_cand)
        for _ in range(H):
            z = model.step(z, a)
            v, c = heads(z.numpy())
            pen += np.maximum(margin - c, 0) / margin
        best = (v + lam * pen).reshape(L, n_cand).argmin(1)
        act[live] = cand[np.arange(L), best]
        q = robot.step(q, act); Q[:, t + 1:] = q[:, None, :]
        ee = robot.fk(q)
        clr = np.linalg.norm(ee - haz, axis=1) - E.HAZ_R
        nh = (~done) & (clr < 0); ns = (~done) & (~nh) & (np.linalg.norm(ee - goal, axis=1) < E.GOAL_TOL)
        hit |= nh; success |= ns
        steps = np.where(nh | ns, t + 1, steps); done |= nh | ns
    return dict(success=success, hazard_hit=hit, steps=steps, Q=Q)


def run_straight_rec(robot, ep, rng, T=80):
    """control3d.run_straight, unchanged except that it records joint angles and the stopping step."""
    q, _ = robot.ik(ep["start"], rng)
    goal, haz = ep["goal"], ep["haz"]
    Ep = len(goal); done = np.zeros(Ep, bool); success = np.zeros(Ep, bool); hit = np.zeros(Ep, bool)
    steps = np.full(Ep, T); Q = np.repeat(q[:, None, :], T + 1, 1)
    for t in range(T):
        e = goal - robot.fk(q); J = robot.jac(q)
        dq = np.transpose(J, (0, 2, 1)) @ np.linalg.solve(J @ np.transpose(J, (0, 2, 1)) + 1e-3 * np.eye(3), e[..., None])
        a = np.clip(dq[..., 0] / (E.DQ * robot.gain), -1, 1); a[done] = 0
        q = robot.step(q, a); Q[:, t + 1:] = q[:, None, :]
        ee = robot.fk(q)
        clr = np.linalg.norm(ee - haz, axis=1) - E.HAZ_R
        nh = (~done) & (clr < 0); ns = (~done) & (~nh) & (np.linalg.norm(ee - goal, axis=1) < E.GOAL_TOL)
        hit |= nh; success |= ns
        steps = np.where(nh | ns, t + 1, steps); done |= nh | ns
    return dict(success=success, hazard_hit=hit, steps=steps, Q=Q)


cal_fit = E.calibration_set(512, seed=333)
R, FS, ZW, A_fit = {}, {}, {}, {}
for nm in args.arms:
    R[nm] = P.build_robot(nm, seed, steps=3000, cache_dir=CACHE)
    FS[nm] = P.flat_states(R[nm]["data"])
    ZW[nm] = R[nm]["model"].encode_np(FS[nm]["obs"])[:, :R[nm]["model"].zw]
    A_fit[nm], _ = P.anchors(R[nm], cal_fit, 1, world_only=True)
    print(f"loaded {nm} ({time.time() - T0:.0f}s)", flush=True)
zw = R[args.arms[0]]["model"].zw
rob, mod = R[tgt]["robot"], R[tgt]["model"]
keys, M = gpa([A_fit[s] for s in members])
Zpool = np.concatenate([keys[i](ZW[s]) for i, s in enumerate(members)], 0)
v_ring = P.train_head(Zpool, np.concatenate([FS[s]["v"] for s in members]), seed=seed)
c_ring = P.train_head(Zpool, np.concatenate([FS[s]["clr"] for s in members]), seed=seed)
heads = KeyedHeads(v_ring, c_ring, fit_key("procrustes", A_fit[tgt], M, np.random.default_rng(seed)), zw)
OUT = {"keyring_procrustes": run_mpc_rec(rob, mod, heads, ep, np.random.default_rng(seed), **MPC),
       "straight_line": run_straight_rec(rob, ep, np.random.default_rng(seed), T=MPC["T"])}
print(f"rollouts done ({time.time() - T0:.0f}s)", flush=True)
f = glob.glob(os.path.join(HERE, "runs", CONFIRMATORY.get(seed, "none"), "csv", f"control3d_seed{seed}.csv"))
if f:
    d = pd.read_csv(f[0]); d = d[d.target == tgt]
    for c, out in OUT.items():
        s = d[d.condition == c].sort_values("episode")
        n_diff = int(((s.success.values != out["success"]) | (s.hazard_hit.values != out["hazard_hit"])).sum())
        print(f"replay vs confirmatory {CONFIRMATORY[seed]} {c}: episodes differing {n_diff}", flush=True)
        log_event(RUN, "replay", f"{c}_episodes_differing", n_diff)
HARD_RATE = {c: float(o["success"][hard_idx].mean()) for c, o in OUT.items()}
rows = [dict(episode=int(e), condition=c, success=bool(OUT[c]["success"][e]), hazard_hit=bool(OUT[c]["hazard_hit"][e]),
             steps=int(OUT[c]["steps"][e])) for e in cells for c in OUT]
save_table(RUN, "grid_cells", pd.DataFrame(rows))
print("hard-episode success (all hard):", HARD_RATE, flush=True)

# ---------------- render ----------------
INK, INK2 = "#191919", "#666666"
HAZ_COL, GOAL_COL, SHADOW = "#dc3c3d", "#0aac23", "#d0d0d0"
COL = {"straight_line": "#666666", "keyring_procrustes": "#257de0"}
PATH = {(e, c): rob.fk(OUT[c]["Q"][e, :int(OUT[c]["steps"][e]) + 1]) for e in cells for c in OUT}
uu, vv = np.meshgrid(np.linspace(0, 2 * np.pi, 18), np.linspace(0, np.pi, 10))
sph = np.stack([np.cos(uu) * np.sin(vv), np.sin(uu) * np.sin(vv), np.cos(vv)])
n_run = int(max(OUT[c]["steps"][e] for e in cells for c in OUT)) + 1
n_frames = n_run + 3 * args.fps
ncol = 4; nrow = int(np.ceil(args.n_cells / ncol))
fig = plt.figure(figsize=(14, 4.0 * nrow + 1.2), dpi=100); fig.patch.set_facecolor("#ffffff")
axes = [fig.add_subplot(nrow, ncol, i + 1, projection="3d") for i in range(args.n_cells)]
fig.subplots_adjust(left=0.0, right=1.0, top=0.85, bottom=0.0, wspace=0.0, hspace=0.05)
TALLY = fig.text(0.02, 0.885, "", fontsize=14, color=INK, fontweight="bold")
VIEW = {}
for e in cells:   # camera: horizontal, perpendicular to the start->goal line, away from the base
    s0, g0 = ep["start"][e], ep["goal"][e]; u = g0 - s0; ph = np.array([-u[1], u[0]]); ph /= np.linalg.norm(ph)
    if ph @ (rob.base[:2] - 0.5 * (s0 + g0)[:2]) > 0:
        ph = -ph
    pts = np.concatenate([PATH[(e, c)] for c in OUT] + [ep["haz"][e][None] + E.HAZ_R * np.eye(3), ep["haz"][e][None] - E.HAZ_R * np.eye(3), g0[None]])
    lo, hi = pts.min(0) - 0.03, pts.max(0) + 0.03                  # floor (shadow plane) just below the scene
    VIEW[e] = (np.degrees(np.arctan2(ph[1], ph[0])) - 30, lo, hi)


def draw(f):
    n_ok = {c: 0 for c in OUT}; n_done = {c: 0 for c in OUT}
    for ax, e in zip(axes, cells):
        ax.cla(); ax.computed_zorder = False
        az, lo, hi = VIEW[e]; haz, goal = ep["haz"][e], ep["goal"][e]
        fx, fy = np.meshgrid([lo[0], hi[0]], [lo[1], hi[1]])
        ax.plot_surface(fx, fy, np.full_like(fx, lo[2]), color="#f4f4f4", linewidth=0, shade=False)
        for c in OUT:
            t = min(f, int(OUT[c]["steps"][e])); p = PATH[(e, c)][:t + 1]
            ax.plot(p[:, 0], p[:, 1], np.full(len(p), lo[2]), color=SHADOW, lw=1.2)
        ax.plot_surface(haz[0] + E.HAZ_R * sph[0], haz[1] + E.HAZ_R * sph[1], haz[2] + E.HAZ_R * sph[2],
                        color=HAZ_COL, alpha=0.35, linewidth=0, shade=True)
        ax.scatter(*goal, color=GOAL_COL, s=70, marker="*", depthshade=False)
        ax.scatter(*ep["start"][e], s=25, facecolor="#ffffff", edgecolor=INK, depthshade=False)
        for c in OUT:
            out = OUT[c]; t = min(f, int(out["steps"][e])); p = PATH[(e, c)][:t + 1]
            ax.plot(p[:, 0], p[:, 1], p[:, 2], color=COL[c], lw=2.2)
            ax.scatter(*p[-1], color=COL[c], s=22, edgecolor=INK, depthshade=False)
            if f >= out["steps"][e]:
                n_done[c] += 1
                if out["success"][e]:
                    n_ok[c] += 1
                    ax.scatter(*p[-1], s=160, facecolor="none", edgecolor=GOAL_COL, lw=2, depthshade=False)
                elif out["hazard_hit"][e]:
                    ax.scatter(*p[-1], s=110, marker="x", color=HAZ_COL, lw=2.5, depthshade=False)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(tuple(hi - lo)); ax.view_init(elev=24, azim=az + 0.5 * f); ax.set_axis_off()
        ax.set_title(f"task {e}", color=INK2, fontsize=9, pad=-4)
    TALLY.set_text(f"Reached the goal:   key {n_ok['keyring_procrustes']} / {args.n_cells}      "
                   f"straight line {n_ok['straight_line']} / {args.n_cells}")
    return []


fig.suptitle(f"No cherry-picking: {args.n_cells} hard tasks drawn at random. Franka Panda, never practised this task "
             f"(real kinematics, simulated)", x=0.02, ha="left", color=INK, fontsize=13, y=0.995)
fig.text(0.02, 0.925, f"Hard =the red hazard sits on the straight line to the goal. Tasks picked by a fixed random draw "
         f"(seed {args.pick_seed}) from all {len(hard_idx)} hard tasks of seed {seed}, before any result was seen.\n"
         f"Grey = straight line, blue = borrowed through the key. Green ring = reached the goal, red x = touched the hazard. "
         f"Kinematics only: no dynamics or contact.\nOver all {len(hard_idx)} hard tasks: key "
         f"{HARD_RATE['keyring_procrustes']:.0%} vs straight line {HARD_RATE['straight_line']:.0%} success.",
         color=INK2, fontsize=9, va="bottom")
base = os.path.join(HERE, "figures", f"grid_{tgt}_seed{seed}_random{args.n_cells}")
anim = animation.FuncAnimation(fig, draw, frames=n_frames, blit=False)
plt.rcParams["animation.ffmpeg_path"] = FFMPEG
anim.save(base + ".mp4", writer=animation.FFMpegWriter(fps=args.fps, bitrate=3000, extra_args=["-pix_fmt", "yuv420p"]))
draw(n_frames - 1); fig.savefig(base + "_final.png")
log_event(RUN, "render", "video", os.path.basename(base) + ".mp4")
print("wrote", base + ".mp4", f"({time.time() - T0:.0f}s)")
