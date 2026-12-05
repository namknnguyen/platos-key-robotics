"""Lane t1_3d: video of the floor (swap) test: one arm reads another arm's translated mental map.

For a (donor, recipient) pair and one seed, this re-runs the floor setup of swap3d.py with the same seeds (cached
world models, recipient's own world-state probe, Procrustes and random-rotation keys on 512 anchors), checks the R²
against the saved confirmatory CSV, then animates the donor arm moving through randomly picked held-out calibration
poses. Solid markers = truth (goal, hazard, hand). Hollow markers = where the recipient says they are, reading the
donor's latents through the key (left) or through a random rotation (right).

    python lanes/t1_3d/floorvid3d.py --pairs UR5e:Panda Panda:SO101 --seed 11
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
FLOOR_RUNS = {11: "20261205-125926", 12: "20261205-125929"}
ap = argparse.ArgumentParser()
ap.add_argument("--pairs", nargs="+", default=["UR5e:Panda", "Panda:SO101"])
ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--n_poses", type=int, default=12)
ap.add_argument("--fps", type=int, default=12)
ap.add_argument("--threads", type=int, default=6)
args = ap.parse_args()
torch.set_num_threads(args.threads)
seed = args.seed
RUN = new_run(os.path.join(HERE, "runs"), config=dict(vars(args), lane="t1_3d", purpose="floor demo video",
                                                     calib_fit_seed=333, calib_test_seed=444))
print("RUN", RUN, flush=True)
T0 = time.time()
CACHE = os.path.join(HERE, "runs", "_cache")
cal_fit = E.calibration_set(512, seed=333)
cal_test = E.calibration_set(1000, seed=444)
world_test = np.concatenate([cal_test["goal"], cal_test["haz"], cal_test["ee"]], 1)
arms = sorted({a for p in args.pairs for a in p.split(":")})
R, PROBE, A_fit, A_test, Q_test = {}, {}, {}, {}, {}
for nm in arms:
    R[nm] = P.build_robot(nm, seed, steps=3000, cache_dir=CACHE)
    zw = R[nm]["model"].zw
    fs = P.flat_states(R[nm]["data"])
    PROBE[nm] = P.train_head(R[nm]["model"].encode_np(fs["obs"])[:, :zw], fs["world"], seed=seed)   # as swap3d.py
    A_fit[nm], _ = P.anchors(R[nm], cal_fit, 1, world_only=True)
    o, ok, q = E.anchor_obs(R[nm]["robot"], cal_test, np.random.default_rng(2))     # = P.anchors(..., 2), plus q
    A_test[nm], Q_test[nm] = R[nm]["model"].encode_np(o)[:, :zw], q
    print(f"loaded {nm} [{time.time() - T0:.0f}s]", flush=True)
floor = pd.read_csv(os.path.join(HERE, "runs", FLOOR_RUNS[seed], "csv", f"swap3d_seed{seed}.csv"))
uu, vv = np.meshgrid(np.linspace(0, 2 * np.pi, 20), np.linspace(0, np.pi, 12))
SPH = np.stack([np.cos(uu) * np.sin(vv), np.sin(uu) * np.sin(vv), np.cos(vv)])
INK, INK2, GOAL, HAZ, HAND = "#191919", "#666666", "#0aac23", "#dc3c3d", "#257de0"

for pair in args.pairs:
    d, r = pair.split(":")
    preds, stats = {}, {}
    for kind in ["procrustes", "random_rot"]:
        key = fit_key(kind, A_fit[d], A_fit[r], np.random.default_rng(seed))
        preds[kind] = P.head_np(PROBE[r], key(A_test[d]))
        err = np.linalg.norm((preds[kind] - world_test).reshape(-1, 3, 3), axis=2)
        stats[kind] = dict(r2=P.r2(world_test, preds[kind]), err=float(err.mean()))
        ref = floor[(floor.donor == d) & (floor.recipient == r) & (floor.method == kind)].r2.values[0]
        print(f"{d}->{r} {kind}: R2 {stats[kind]['r2']:.4f} (official {ref:.4f})  mean error {stats[kind]['err'] * 100:.1f} cm", flush=True)
        log_event(RUN, f"{d}_to_{r}", f"{kind}_r2", round(stats[kind]["r2"], 4))
        log_event(RUN, f"{d}_to_{r}", f"{kind}_r2_official", round(float(ref), 4))
    idx = np.random.default_rng(0).choice(len(world_test), args.n_poses, replace=False)
    save_table(RUN, f"poses_{d}_to_{r}", pd.DataFrame(dict(pose=idx)))
    rob = R[d]["robot"]

    def pts_of(q):
        ee, o_, _ = rob._fk_local(q[None])
        return np.concatenate([np.zeros((1, 3)), o_[0], ee], 0) @ rob.R_wb.T + rob.base

    # frames: move (8 frames, joint interpolation) then hold (10 frames, predictions shown)
    MOVE, HOLD = 8, 10
    frames = []
    q_prev = Q_test[d][idx[0]]
    for k, i in enumerate(idx):
        q_i = Q_test[d][i]
        if k > 0:
            for s in np.linspace(0, 1, MOVE, endpoint=False):
                frames.append((q_prev + (3 * s * s - 2 * s ** 3) * (q_i - q_prev), None))
        frames += [(q_i, i)] * HOLD
        q_prev = q_i
    allp = np.concatenate([pts_of(q) for q, _ in frames[::3]] + [world_test[idx].reshape(-1, 3)])
    lo, hi = allp.min(0) - 0.06, allp.max(0) + 0.06; lo[2] = 0.0
    centre = 0.5 * (E.BOX_LO + E.BOX_HI); head = np.degrees(np.arctan2(centre[1] - rob.base[1], centre[0] - rob.base[0]))
    fig = plt.figure(figsize=(12, 6.2), dpi=110); fig.patch.set_facecolor("#ffffff")
    axes = [fig.add_subplot(1, 2, j + 1, projection="3d") for j in range(2)]
    PAN = [("procrustes", "Translated with the key (one rotation)"), ("random_rot", "Control: a random rotation")]
    last_i = [idx[0]]

    def draw(f):
        q, i = frames[f]
        show = i is not None
        if show:
            last_i[0] = i
        i = last_i[0]
        g, h, e = world_test[i, :3], world_test[i, 3:6], world_test[i, 6:]
        for ax, (kind, title) in zip(axes, PAN):
            ax.cla(); ax.computed_zorder = False
            fx, fy = np.meshgrid([lo[0], hi[0]], [lo[1], hi[1]])
            ax.plot_surface(fx, fy, np.zeros_like(fx), color="#efefef", alpha=0.6, linewidth=0, shade=False)
            ax.plot_surface(h[0] + E.HAZ_R * SPH[0], h[1] + E.HAZ_R * SPH[1], h[2] + E.HAZ_R * SPH[2],
                            color=HAZ, alpha=0.3, linewidth=0, shade=True)
            ax.scatter(*g, color=GOAL, s=70, marker="*", depthshade=False)
            p = pts_of(q)
            ax.plot(p[:, 0], p[:, 1], p[:, 2], color="#8a8a8a", lw=4, solid_capstyle="round")
            ax.scatter(p[:-1, 0], p[:-1, 1], p[:-1, 2], color=INK, s=10, depthshade=False)
            ax.scatter(*e, color=HAND, s=40, depthshade=False)
            msg = ""
            if show:
                pr = preds[kind][i].reshape(3, 3); errs = np.linalg.norm(pr - np.stack([g, h, e]), axis=1)
                for tp, pp, col in zip([g, h, e], pr, [GOAL, HAZ, HAND]):
                    ax.plot(*np.stack([tp, pp]).T, color=col, lw=1.2, ls="--")
                    ax.scatter(*pp, s=90, facecolor="#ffffff", edgecolor=col, linewidth=2.2, depthshade=False)
                msg = f"guess off by: goal {errs[0] * 100:.0f} cm, hazard {errs[1] * 100:.0f} cm, hand {errs[2] * 100:.0f} cm"
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
            ax.set_box_aspect(tuple(hi - lo)); ax.view_init(elev=22, azim=head - 70)
            ax.grid(False); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
            for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
                a_.pane.set_facecolor("#ffffff"); a_.pane.set_edgecolor("#ffffff"); a_.line.set_color("#ffffff")
            ax.set_title(title, color=INK, fontsize=11, pad=0)
            st = stats[kind]
            ax.text2D(0.03, 0.06, msg, transform=ax.transAxes, color=INK, fontsize=10)
            ax.text2D(0.03, 0.01, f"all 1,000 test poses: R² {st['r2']:.2f}, mean error {st['err'] * 100:.1f} cm",
                      transform=ax.transAxes, color=INK2, fontsize=9)
        return []

    fig.suptitle(f"{r} reads {d}'s mental map (real arm kinematics, simulated)", x=0.02, ha="left", color=INK, fontsize=13)
    fig.text(0.02, 0.86, f"{d} (grey arm) looks at the scene. Its world numbers are rotated into {r}'s map, and {r}'s own "
             f"read-out says where things are.\nSolid = truth (green star goal, red hazard, blue hand). Hollow = {r}'s guess. "
             f"{args.n_poses} of 1,000 held-out poses, picked at random. Seed {seed}.", color=INK2, fontsize=9, va="bottom")
    fig.subplots_adjust(left=0.0, right=1.0, top=0.82, bottom=0.0, wspace=0.0)
    base = os.path.join(HERE, "figures", f"floor_demo_{d}_to_{r}_seed{seed}")
    anim = animation.FuncAnimation(fig, draw, frames=len(frames), blit=False)
    plt.rcParams["animation.ffmpeg_path"] = FFMPEG
    try:
        anim.save(base + ".mp4", writer=animation.FFMpegWriter(fps=args.fps, bitrate=2400, extra_args=["-pix_fmt", "yuv420p"]))
        out = base + ".mp4"
    except Exception as ex:
        print("ffmpeg failed:", ex); anim.save(base + ".gif", writer=animation.PillowWriter(fps=args.fps)); out = base + ".gif"
    draw(MOVE + HOLD - 1 if len(idx) > 1 else HOLD - 1); fig.savefig(base + "_frame.png"); plt.close(fig)
    log_event(RUN, f"{d}_to_{r}", "video", os.path.basename(out))
    print("wrote", out, f"[{time.time() - T0:.0f}s]", flush=True)
print("DONE", f"{time.time() - T0:.0f}s")
