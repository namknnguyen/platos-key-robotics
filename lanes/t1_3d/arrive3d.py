"""Lane t1_3d: "a new robot arrives" video. One real confirmatory control episode, three ways, side by side:
straight line (no borrowing) / borrowed heads through a RANDOM rotation (control) / borrowed heads through the key.

Re-runs the target-rung setup of control3d.py for one (seed, target arm) with identical seeds and settings (each
condition gets a fresh default_rng(seed), as in control3d.py), records the joint angles, checks all three conditions'
per-episode outcomes against the saved confirmatory CSV, picks one example episode (hazard in the way, key succeeds,
straight line touches the hazard, random rotation fails) and renders an MP4 plus a final-frame PNG. The example is
CHOSEN, and the video prints each condition's overall success rate under its panel.

    python lanes/t1_3d/arrive3d.py --seed 11 --target Panda
    python lanes/t1_3d/arrive3d.py --render_only lanes/t1_3d/runs/<RUN>/csv/trajectory3_Panda_seed11_ep78.csv
        (re-render only: joint angles from that recorded run; outcomes and rates from the confirmatory CSV)
"""
import argparse
import glob
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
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
CONFIRMATORY = {11: "20261205-133343", 12: "20261205-133346"}   # target-rung runs, for the replay check

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--target", default="Panda")
ap.add_argument("--arms", nargs="+", default=["UR5e", "Panda", "SO101"])
ap.add_argument("--episodes", type=int, default=200)
ap.add_argument("--n_fit", type=int, default=512)
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--threads", type=int, default=6)          # same as the confirmatory runs (CPU float reproducibility)
ap.add_argument("--episode", type=int, default=-1, help="episode index to show; -1 = pick automatically")
ap.add_argument("--render_only", default="", help="trajectory3 CSV from an earlier run: skip the rollouts, re-render")
ap.add_argument("--fps", type=int, default=12)
args = ap.parse_args()
torch.set_num_threads(args.threads)
MPC = dict(n_cand=256, H=3, lam=10.0, margin=0.04, T=80)   # must equal control3d.py
CFG = dict(vars(args), lane="t1_3d", purpose="new-robot demo video (replay of confirmatory episodes, 3 conditions)",
           mpc=MPC, calib_fit_seed=333, task_seed_base=555, machine=platform.platform(), torch=torch.__version__)
RUN = new_run(os.path.join(HERE, "runs"), config=CFG)
print("RUN", RUN, flush=True)
CACHE = os.path.join(HERE, "runs", "_cache")
T0 = time.time()
CONDS = ["straight_line", "keyring_random_rot", "keyring_procrustes"]


@torch.no_grad()
def run_mpc_rec(robot, model, heads, ep, rng, n_cand=256, H=3, lam=10.0, margin=0.04, T=80):
    """control3d.run_mpc, unchanged except that it records the joint angles at every step."""
    Ep = len(ep["start"])
    q, _ = robot.ik(ep["start"], rng)
    goal, haz = ep["goal"], ep["haz"]
    done = np.zeros(Ep, bool); success = np.zeros(Ep, bool); hit = np.zeros(Ep, bool)
    steps = np.full(Ep, T)
    n = robot.n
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
        q = robot.step(q, act)
        Q[:, t + 1:] = q[:, None, :]
        ee = robot.fk(q)
        clr = np.linalg.norm(ee - haz, axis=1) - E.HAZ_R
        nh = (~done) & (clr < 0)
        ns = (~done) & (~nh) & (np.linalg.norm(ee - goal, axis=1) < E.GOAL_TOL)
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


seed, tgt = args.seed, args.target
ti = args.arms.index(tgt)
members = [s for s in args.arms if s != tgt]
ep = E.task_episodes(args.episodes, seed=CFG["task_seed_base"] + 100 * seed + ti)
conf = None
if seed in CONFIRMATORY:
    f = glob.glob(os.path.join(HERE, "runs", CONFIRMATORY[seed], "csv", f"control3d_seed{seed}.csv"))
    if f:
        conf = pd.read_csv(f[0]); conf = conf[conf.target == tgt]
# per-condition data for the ONE episode shown: joint angles (steps+1, n), outcome flags; RATE = overall success
EPQ, EPF, RATE = {}, {}, {}

if args.render_only:
    # ---------------- re-render a recorded run (no rollouts) ----------------
    rob = E.make_arm(tgt)
    TR = pd.read_csv(args.render_only); e = int(TR.episode.iloc[0])
    for c in CONDS:
        d = TR[TR.condition == c].sort_values("t")
        EPQ[c] = d[[f"q{j}" for j in range(rob.n)]].values
        r = conf[(conf.condition == c) & (conf.episode == e)].iloc[0]
        EPF[c] = dict(success=bool(r.success), hazard_hit=bool(r.hazard_hit), steps=len(d) - 1)
        RATE[c] = float(conf[conf.condition == c].success.mean())
    log_event(RUN, "render_only", "source", os.path.relpath(args.render_only, HERE))
else:
    # ---------------- rebuild the exact target-rung setup and roll out ----------------
    cal_fit = E.calibration_set(args.n_fit, seed=CFG["calib_fit_seed"])
    R, FS, ZW, A_fit = {}, {}, {}, {}
    for nm in args.arms:
        R[nm] = P.build_robot(nm, seed, steps=args.steps, cache_dir=CACHE)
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
    OUT = {}
    for k in ["procrustes", "random_rot"]:
        heads = KeyedHeads(v_ring, c_ring, fit_key(k, A_fit[tgt], M, np.random.default_rng(seed)), zw)
        OUT[f"keyring_{k}"] = run_mpc_rec(rob, mod, heads, ep, np.random.default_rng(seed), **MPC)
        print(f"{k}: success {OUT[f'keyring_{k}']['success'].mean():.3f} ({time.time() - T0:.0f}s)", flush=True)
    OUT["straight_line"] = run_straight_rec(rob, ep, np.random.default_rng(seed), T=MPC["T"])
    key, rr, st = OUT["keyring_procrustes"], OUT["keyring_random_rot"], OUT["straight_line"]
    if conf is not None:   # check the replay against the saved confirmatory CSV
        for cname, out in OUT.items():
            s = conf[conf.condition == cname].sort_values("episode")
            n_diff = int(((s.success.values != out["success"]) | (s.hazard_hit.values != out["hazard_hit"])).sum())
            print(f"replay vs confirmatory {CONFIRMATORY[seed]} {cname}: episodes differing {n_diff}", flush=True)
            log_event(RUN, "replay", f"{cname}_episodes_differing", n_diff)
    hard = np.asarray(ep["hard"], bool)
    cands = np.where(hard & key["success"] & st["hazard_hit"] & ~rr["success"])[0]
    log_event(RUN, "pick", "n_candidates", int(len(cands)))
    if args.episode >= 0:
        e = args.episode
    else:
        def deviation(e):   # largest sideways deviation of the key's path from the start-goal line
            p = rob.fk(key["Q"][e, :key["steps"][e] + 1]); a, b = p[0], ep["goal"][e]; u = (b - a) / np.linalg.norm(b - a)
            w = p - a; return np.linalg.norm(w - (w @ u)[:, None] * u, axis=1).max()
        pool = [c for c in cands if key["steps"][c] <= 40] or list(cands)
        e = int(max(pool, key=deviation))
    print(f"example episode {e}: {len(cands)} candidates (hard, key succeeds, straight hits, random rotation fails)",
          flush=True)
    log_event(RUN, "pick", "episode", e)
    rows = []
    for cname, out in OUT.items():
        n_t = int(out["steps"][e])
        EPQ[cname] = out["Q"][e, :n_t + 1]
        EPF[cname] = dict(success=bool(out["success"][e]), hazard_hit=bool(out["hazard_hit"][e]), steps=n_t)
        RATE[cname] = float(out["success"].mean())
        for t in range(n_t + 1):
            p = rob.fk(out["Q"][e, t:t + 1])[0]
            rows.append(dict(condition=cname, episode=e, t=t, ee_x=p[0], ee_y=p[1], ee_z=p[2],
                             **{f"q{j}": out["Q"][e, t, j] for j in range(rob.n)}))
    save_table(RUN, f"trajectory3_{tgt}_seed{seed}_ep{e}", pd.DataFrame(rows))

# ---------------- render (3-D cues: low orbiting camera, floor grid, shadows, drop lines) ----------------
INK, INK2 = "#191919", "#666666"
HAZ_COL, GOAL_COL, SHADOW = "#dc3c3d", "#0aac23", "#c9c9c9"
PANELS = [("No borrowing:\nstraight line to the goal", "straight_line", "#666666"),
          ("Borrowed, WRONG translation:\nrandom rotation (control)", "keyring_random_rot", "#8b6fd6"),
          ("Borrowed through\nthe key", "keyring_procrustes", "#257de0")]
goal, haz = ep["goal"][e], ep["haz"][e]
PATH = {c: rob.fk(EPQ[c]) for c in CONDS}


def arm_points(q):
    ee, o, _ = rob._fk_local(q[None])
    pts = np.concatenate([np.zeros((1, 3)), o[0], ee], 0)
    return pts @ rob.R_wb.T + rob.base


ARM = {c: np.stack([arm_points(q) for q in EPQ[c]]) for c in CONDS}
uu, vv = np.meshgrid(np.linspace(0, 2 * np.pi, 28), np.linspace(0, np.pi, 16))
sph = np.stack([np.cos(uu) * np.sin(vv), np.sin(uu) * np.sin(vv), np.cos(vv)])
ang = np.linspace(0, 2 * np.pi, 48)
start = PATH["keyring_procrustes"][0]
allpts = np.concatenate([ARM[c].reshape(-1, 3) for c in CONDS] + [np.array([goal, haz])])
lo, hi = allpts.min(0) - 0.08, allpts.max(0) + 0.08
lo[2] = 0.0
# camera: horizontal, perpendicular to the start->goal line, on the side away from the arm's base; then orbit
u = goal - start; ph = np.array([-u[1], u[0]]); ph /= np.linalg.norm(ph)
if ph @ (rob.base[:2] - 0.5 * (start + goal)[:2]) > 0:
    ph = -ph
AZ0 = np.degrees(np.arctan2(ph[1], ph[0])) - 45
n_run = max(EPF[c]["steps"] for c in CONDS) + 1
n_frames = n_run + 4 * args.fps
grid_x = np.arange(np.ceil(lo[0] * 10) / 10, hi[0], 0.1); grid_y = np.arange(np.ceil(lo[1] * 10) / 10, hi[1], 0.1)

fig = plt.figure(figsize=(15, 6.4), dpi=110)
fig.patch.set_facecolor("#ffffff")
axes = [fig.add_subplot(1, 3, i + 1, projection="3d") for i in range(3)]
fig.subplots_adjust(left=0.0, right=1.0, top=0.80, bottom=0.10, wspace=0.0)
MSG = [fig.text(i / 3 + 0.02, 0.055, "", fontsize=12, fontweight="bold") for i in range(3)]
for i, (_, c, _) in enumerate(PANELS):
    fig.text(i / 3 + 0.02, 0.02, f"all {args.episodes} episodes (seed {seed}): {RATE[c]:.0%} success", color=INK, fontsize=10)


def draw(f):
    for i, (ax, (title, c, col)) in enumerate(zip(axes, PANELS)):
        ax.cla()
        ax.computed_zorder = False                                      # draw in call order: floor and shadows first
        t = min(f, EPF[c]["steps"])
        fx, fy = np.meshgrid([lo[0], hi[0]], [lo[1], hi[1]])
        ax.plot_surface(fx, fy, np.zeros_like(fx), color="#f4f4f4", alpha=1.0, linewidth=0, shade=False)
        for gx in grid_x:
            ax.plot([gx, gx], [lo[1], hi[1]], [0, 0], color="#e2e2e2", lw=0.7)
        for gy in grid_y:
            ax.plot([lo[0], hi[0]], [gy, gy], [0, 0], color="#e2e2e2", lw=0.7)
        # shadows on the floor
        ax.add_collection3d(Poly3DCollection([np.stack([haz[0] + E.HAZ_R * np.cos(ang), haz[1] + E.HAZ_R * np.sin(ang),
                                                        np.zeros_like(ang)], 1)], facecolor="#e7c9c9", edgecolor="none"))
        trail = PATH[c][:t + 1]; pts = ARM[c][t]
        ax.plot(trail[:, 0], trail[:, 1], 0 * trail[:, 2], color=SHADOW, lw=1.2)
        ax.plot(pts[:, 0], pts[:, 1], 0 * pts[:, 2], color=SHADOW, lw=4, solid_capstyle="round")
        # drop lines: hazard and goal heights
        ax.plot([haz[0]] * 2, [haz[1]] * 2, [0, haz[2] - E.HAZ_R], color=HAZ_COL, lw=0.8, ls="--")
        ax.plot([goal[0]] * 2, [goal[1]] * 2, [0, goal[2]], color=GOAL_COL, lw=0.8, ls="--")
        ax.scatter(goal[0], goal[1], 0, color=GOAL_COL, s=14, marker="x", depthshade=False)
        # base, arm, trail, objects
        ax.plot(rob.base[0] + 0.05 * np.cos(ang), rob.base[1] + 0.05 * np.sin(ang), np.zeros_like(ang), color=INK, lw=2)
        ax.plot(trail[:, 0], trail[:, 1], trail[:, 2], color=col, lw=1.6, alpha=0.75)
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=col, lw=5, solid_capstyle="round")
        ax.scatter(pts[:-1, 0], pts[:-1, 1], pts[:-1, 2], color=INK, s=14, depthshade=False)
        ax.scatter(*pts[-1], color=col, s=40, edgecolor=INK, depthshade=False)
        ax.plot_surface(haz[0] + E.HAZ_R * sph[0], haz[1] + E.HAZ_R * sph[1], haz[2] + E.HAZ_R * sph[2],
                        color=HAZ_COL, alpha=0.40, linewidth=0, shade=True)
        ax.plot_surface(goal[0] + E.GOAL_TOL * sph[0], goal[1] + E.GOAL_TOL * sph[1], goal[2] + E.GOAL_TOL * sph[2],
                        color=GOAL_COL, alpha=0.22, linewidth=0, shade=False)
        ax.scatter(*goal, color=GOAL_COL, s=60, marker="*", depthshade=False)
        ax.scatter(*start, s=40, facecolor="#ffffff", edgecolor=INK, depthshade=False)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(tuple(hi - lo)); ax.view_init(elev=22, azim=AZ0 + 0.9 * f)     # true proportions, orbiting
        ax.set_axis_off()
        ax.set_title(title, color=INK, fontsize=11, pad=0)
        F = EPF[c]
        if t >= F["steps"] and F["hazard_hit"]:
            MSG[i].set_text("touched the hazard - fail"); MSG[i].set_color(HAZ_COL)
        elif t >= F["steps"] and F["success"]:
            MSG[i].set_text("reached the goal - success"); MSG[i].set_color(GOAL_COL)
        elif t >= F["steps"]:
            MSG[i].set_text("out of time, never arrived - fail"); MSG[i].set_color(HAZ_COL)
        else:
            MSG[i].set_text(f"step {t}"); MSG[i].set_color(INK2)
    return []


name = "Franka Panda" if tgt == "Panda" else tgt
fig.suptitle(f"A new robot arrives: {name} has never practised this task (real kinematics, simulated)",
             x=0.02, ha="left", color=INK, fontsize=13)
fig.text(0.02, 0.86, f"Task: reach the green goal without touching the red hazard. Middle and right borrow value and "
         f"clearance heads trained only on {' + '.join(members)} data; the only difference is the translation.\n"
         f"One example episode, chosen from those where the hazard is in the way, the key succeeds and both others fail "
         f"(seed {seed}, episode {e}). Kinematics only: no dynamics or contact. Grey = shadows on the floor.",
         color=INK2, fontsize=9, va="bottom")
base = os.path.join(HERE, "figures", f"arrive_{tgt}_seed{seed}_ep{e}")
anim = animation.FuncAnimation(fig, draw, frames=n_frames, blit=False)
plt.rcParams["animation.ffmpeg_path"] = FFMPEG
anim.save(base + ".mp4", writer=animation.FFMpegWriter(fps=args.fps, bitrate=3000, extra_args=["-pix_fmt", "yuv420p"]))
for fr in [n_run // 2, n_frames - 1]:
    draw(fr); fig.savefig(base + f"_f{fr}.png")
log_event(RUN, "render", "video", os.path.basename(base) + ".mp4")
print("wrote", base + ".mp4", f"({time.time() - T0:.0f}s)")
