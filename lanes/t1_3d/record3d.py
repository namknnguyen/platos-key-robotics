"""Lane t1_3d: replay a real confirmatory control episode and render a side-by-side 3-D animation
(straight-line baseline vs the key), for the pitch video.

Re-runs the target-rung setup of control3d.py for one (seed, target arm) with identical seeds and settings, records
the joint angles at every step, checks the per-episode outcomes against the saved confirmatory CSV, picks one example
episode (hazard in the way, key succeeds, straight line touches the hazard) and renders an MP4 (GIF fallback) plus a
final-frame PNG. The example is CHOSEN, and the video says so next to the overall success rates.

    python lanes/t1_3d/record3d.py --seed 11 --target Panda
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
ap.add_argument("--fps", type=int, default=12)
ap.add_argument("--ffmpeg", default=FFMPEG)
args = ap.parse_args()
torch.set_num_threads(args.threads)
MPC = dict(n_cand=256, H=3, lam=10.0, margin=0.04, T=80)   # must equal control3d.py
CFG = dict(vars(args), lane="t1_3d", purpose="demo video (replay of confirmatory episodes)", mpc=MPC,
           calib_fit_seed=333, task_seed_base=555, machine=platform.platform(), torch=torch.__version__)
RUN = new_run(os.path.join(HERE, "runs"), config=CFG)
print("RUN", RUN, flush=True)
CACHE = os.path.join(HERE, "runs", "_cache")
T0 = time.time()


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


# ---------------- rebuild the exact target-rung setup ----------------
seed, tgt = args.seed, args.target
cal_fit = E.calibration_set(args.n_fit, seed=CFG["calib_fit_seed"])
R, FS, ZW, A_fit = {}, {}, {}, {}
for nm in args.arms:
    R[nm] = P.build_robot(nm, seed, steps=args.steps, cache_dir=CACHE)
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
heads = KeyedHeads(v_ring, c_ring, fit_key("procrustes", A_fit[tgt], M, np.random.default_rng(seed)), zw)
ep = E.task_episodes(args.episodes, seed=CFG["task_seed_base"] + 100 * seed + ti)
key = run_mpc_rec(rob, mod, heads, ep, np.random.default_rng(seed), **MPC)
st = run_straight_rec(rob, ep, np.random.default_rng(seed), T=MPC["T"])
print(f"{tgt} seed {seed}: key success {key['success'].mean():.3f}, straight {st['success'].mean():.3f} "
      f"({time.time() - T0:.0f}s)", flush=True)

# ---------------- check the replay against the saved confirmatory CSV ----------------
match = None
if seed in CONFIRMATORY:
    f = glob.glob(os.path.join(HERE, "runs", CONFIRMATORY[seed], "csv", f"control3d_seed{seed}.csv"))
    if f:
        d = pd.read_csv(f[0]); d = d[d.target == tgt]
        ks = d[d.condition == "keyring_procrustes"].sort_values("episode")
        ss = d[d.condition == "straight_line"].sort_values("episode")
        match = bool((ks.success.values == key["success"]).all() and (ks.hazard_hit.values == key["hazard_hit"]).all()
                     and (ss.success.values == st["success"]).all() and (ss.hazard_hit.values == st["hazard_hit"]).all())
        n_diff = int((ks.success.values != key["success"]).sum())
        print(f"replay matches confirmatory run {CONFIRMATORY[seed]}: {match} (key episodes differing: {n_diff})", flush=True)
        log_event(RUN, "replay", "matches_confirmatory", match)
        log_event(RUN, "replay", "key_episodes_differing", n_diff)
overall_key = float(key["success"].mean()); overall_st = float(st["success"].mean())

# ---------------- pick the example episode ----------------
def ee_path(Q, e, upto):
    return rob.fk(Q[e, :upto + 1])


hard = np.asarray(ep["hard"], bool)
cands = np.where(hard & key["success"] & st["hazard_hit"])[0]
log_event(RUN, "pick", "n_candidates", int(len(cands)))
if args.episode >= 0:
    e = args.episode
else:
    # prefer a clear, short detour: largest sideways deviation of the key's path from the start-goal line,
    # among candidates the key finishes within 40 steps
    def deviation(e):
        p = ee_path(key["Q"], e, key["steps"][e]); a, b = p[0], ep["goal"][e]; u = (b - a) / np.linalg.norm(b - a)
        w = p - a; return np.linalg.norm(w - (w @ u)[:, None] * u, axis=1).max()
    pool = [c for c in cands if key["steps"][c] <= 40] or list(cands)
    e = int(max(pool, key=deviation))
print(f"example episode {e}: {len(cands)} candidates (hard, key succeeds, straight line hits)", flush=True)
log_event(RUN, "pick", "episode", e)

rows = []
for cname, out in [("straight_line", st), ("keyring_procrustes", key)]:
    for t in range(out["steps"][e] + 1):
        p = rob.fk(out["Q"][e, t:t + 1])[0]
        rows.append(dict(condition=cname, episode=e, t=t, ee_x=p[0], ee_y=p[1], ee_z=p[2],
                         **{f"q{j}": out["Q"][e, t, j] for j in range(rob.n)}))
save_table(RUN, f"trajectory_{tgt}_seed{seed}_ep{e}", pd.DataFrame(rows))

# ---------------- render ----------------
INK, INK2 = "#191919", "#666666"
HAZ_COL, GOAL_COL = "#dc3c3d", "#0aac23"
PANELS = [("Straight line to the goal (baseline)", st, "#666666"),
          ("Steering with other arms' experience (the key)", key, "#257de0")]
goal, haz = ep["goal"][e], ep["haz"][e]


def arm_points(q):
    ee, o, _ = rob._fk_local(q[None])
    pts = np.concatenate([np.zeros((1, 3)), o[0], ee], 0)
    return pts @ rob.R_wb.T + rob.base


uu, vv = np.meshgrid(np.linspace(0, 2 * np.pi, 24), np.linspace(0, np.pi, 14))
sph = np.stack([np.cos(uu) * np.sin(vv), np.sin(uu) * np.sin(vv), np.cos(vv)])
start = rob.fk(key["Q"][e, :1])[0]
# camera: look along (start->goal line) x (key's sideways detour), so both the line and the detour lie in the image
u = (goal - start) / np.linalg.norm(goal - start)
kp = ee_path(key["Q"], e, int(key["steps"][e])); w = kp - start; w = w - (w @ u)[:, None] * u
w = w[np.linalg.norm(w, axis=1).argmax()]; w /= np.linalg.norm(w)
v = np.cross(u, w); v = -v if v[2] < 0 else v
azim = np.degrees(np.arctan2(v[1], v[0])); elev = float(np.clip(np.degrees(np.arcsin(v[2])), 12, 60))
allpts = np.concatenate([arm_points(out["Q"][e, t]) for _, out, _ in PANELS for t in range(out["steps"][e] + 1)]
                        + [np.array([goal, haz])])
lo, hi = allpts.min(0) - 0.06, allpts.max(0) + 0.06
lo[2] = 0.0                                                     # keep the floor in view

fig = plt.figure(figsize=(12, 6.2), dpi=110)
fig.patch.set_facecolor("#ffffff")
axes = [fig.add_subplot(1, 2, i + 1, projection="3d") for i in range(2)]
n_frames = int(max(st["steps"][e], key["steps"][e])) + 1 + 2 * args.fps


def draw(f):
    for ax, (title, out, col) in zip(axes, PANELS):
        ax.cla()
        t = min(f, int(out["steps"][e]))
        fx, fy = np.meshgrid([lo[0], hi[0]], [lo[1], hi[1]])
        ax.plot_surface(fx, fy, np.zeros_like(fx), color="#efefef", alpha=0.6, linewidth=0, shade=False, zorder=0)  # floor
        ax.plot_surface(haz[0] + E.HAZ_R * sph[0], haz[1] + E.HAZ_R * sph[1], haz[2] + E.HAZ_R * sph[2],
                        color=HAZ_COL, alpha=0.35, linewidth=0, shade=True)
        ax.plot_surface(goal[0] + E.GOAL_TOL * sph[0], goal[1] + E.GOAL_TOL * sph[1], goal[2] + E.GOAL_TOL * sph[2],
                        color=GOAL_COL, alpha=0.18, linewidth=0, shade=False)
        ax.scatter(*goal, color=GOAL_COL, s=40, marker="*", depthshade=False)
        ax.scatter(*start, s=40, facecolor="#ffffff", edgecolor=INK, depthshade=False)
        trail = ee_path(out["Q"], e, t)
        ax.plot(trail[:, 0], trail[:, 1], trail[:, 2], color=col, lw=1.5, alpha=0.7)
        pts = arm_points(out["Q"][e, t])
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=col, lw=4, solid_capstyle="round")
        ax.scatter(pts[:-1, 0], pts[:-1, 1], pts[:-1, 2], color=INK, s=12, depthshade=False)
        ax.scatter(*pts[-1], color=col, s=30, edgecolor=INK, depthshade=False)
        b = rob.base
        ax.plot([b[0] - 0.06, b[0] + 0.06], [b[1], b[1]], [0, 0], color=INK, lw=3)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(tuple(hi - lo)); ax.view_init(elev=elev, azim=azim)   # true proportions
        ax.computed_zorder = False                                             # draw in call order: floor first
        ax.grid(False); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        for a_ in (ax.xaxis, ax.yaxis):
            a_.pane.set_facecolor("#ffffff"); a_.pane.set_edgecolor("#ffffff"); a_.line.set_color("#ffffff")
        ax.zaxis.pane.set_facecolor("#ffffff"); ax.zaxis.pane.set_edgecolor("#ffffff"); ax.zaxis.line.set_color("#ffffff")
        ax.set_title(title, color=INK, fontsize=11, pad=0)
        if t >= out["steps"][e] and out["hazard_hit"][e]:
            msg, mcol = "touched the hazard - fail", HAZ_COL
        elif t >= out["steps"][e] and out["success"][e]:
            msg, mcol = "reached the goal - success", GOAL_COL
        else:
            msg, mcol = f"step {t}", INK2
        ax.text2D(0.03, 0.02, msg, transform=ax.transAxes, color=mcol, fontsize=12, fontweight="bold")
    return []


fig.suptitle(f"Franka Panda (real kinematics, simulated): reach the green goal without touching the red hazard"
             if tgt == "Panda" else f"{tgt} (real kinematics, simulated): reach the green goal without touching the red hazard",
             x=0.02, ha="left", color=INK, fontsize=12)
fig.text(0.02, 0.865, f"Right: this arm never trained on the task. It steers with value and clearance heads trained only on "
         f"{' + '.join(members)} data, used through one rotation.\nOne example episode, chosen from those where the hazard "
         f"is in the way, the key succeeds and the straight line fails (seed {seed}, episode {e}).\nOverall on {tgt}, "
         f"seed {seed} ({args.episodes} episodes): key {overall_key:.0%} vs straight line {overall_st:.0%} success. "
         f"Kinematics only: no dynamics or contact. White circle = start.", color=INK2, fontsize=8.5, va="bottom")
fig.subplots_adjust(left=0.0, right=1.0, top=0.80, bottom=0.0, wspace=0.0)
base = os.path.join(HERE, "figures", f"demo_{tgt}_seed{seed}_ep{e}")
os.makedirs(os.path.dirname(base), exist_ok=True)
anim = animation.FuncAnimation(fig, draw, frames=n_frames, blit=False)
out_path = None
if os.path.exists(args.ffmpeg):
    plt.rcParams["animation.ffmpeg_path"] = args.ffmpeg
    try:
        anim.save(base + ".mp4", writer=animation.FFMpegWriter(fps=args.fps, bitrate=2400,
                                                              extra_args=["-pix_fmt", "yuv420p"]))
        out_path = base + ".mp4"
    except Exception as ex:   # fall back to GIF
        print("ffmpeg failed:", ex, flush=True)
if out_path is None:
    anim.save(base + ".gif", writer=animation.PillowWriter(fps=args.fps)); out_path = base + ".gif"
draw(n_frames - 1); fig.savefig(base + "_final.png")
log_event(RUN, "render", "video", os.path.basename(out_path))
print("wrote", out_path, "and", base + "_final.png", f"({time.time() - T0:.0f}s)")
