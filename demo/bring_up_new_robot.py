"""LIVE DEMO: new hardware arrives.

  python3 demo/bring_up_new_robot.py --links 0.55,0.5,0.45,0.3 --base -0.75,0.6 --theta -0.6 --modality polar

1. Library: the fleet's trained world models (v2 recipe, seed 3 cache from experiments/main.py) are exported into a KeyRing.
2. The NEW robot (any link lengths / base / sensor you pass) plays randomly for a minute — no rewards,
   no labels, no hazard contact needed — and trains its own world model.
3. It runs the standard calibration routine (its own IK to 1,024 + 1,000 task-space poses).
4. One closed-form rotation (Plato's Key) maps its world latent into the ring. Read-back gate decides deploy.
5. Zero-shot: it plans with its own world model + the ring's value and hot-plate heads.
   Compared against the same robot with a random-rotation key (control) and a straight-line controller.
Writes demo/out/<time>/{summary.json, episodes.gif}.
"""
import sys, os, time, json, argparse, datetime
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np

from robokey.env import Robot, ZOO, make_robot, play_data, task_episodes
from robokey.wm import train_world_model
from robokey.pipeline import build_robot, flat_states, CALIB_TRAIN_SEED
from robokey.env import calibration_set, anchor_obs
from robokey.keyring import KeyRing
from robokey.key import fit_key
from robokey.control import run_mpc, run_straight
from robokey.render import animate_panels

ap = argparse.ArgumentParser()
ap.add_argument("--links", default="0.55,0.5,0.45,0.3")
ap.add_argument("--base", default="-0.75,0.6")
ap.add_argument("--theta", type=float, default=-0.6)
ap.add_argument("--gain", type=float, default=1.0)
ap.add_argument("--modality", default="polar", choices=["cart", "polar", "heat"])
ap.add_argument("--library", default="A2,B3,C4,D5,E3,F6")
ap.add_argument("--library_seed", type=int, default=3)
ap.add_argument("--streams", type=int, default=2)
ap.add_argument("--cache", default="runs/_cache_main")
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--episodes", type=int, default=100)
ap.add_argument("--gif_episodes", type=int, default=3)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

out = os.path.join(ROOT, "demo", "out", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
os.makedirs(out, exist_ok=True)
say = lambda *a: print(*a, flush=True)
T0 = time.time()

# 1. library -> keyring
say("== 1. Loading the library fleet and exporting each robot's key into the ring")
import torch
ring_path = os.path.join(ROOT, args.cache, f"keyring_{args.library.replace(',', '')}_s{args.library_seed}_streams{args.streams}.pt")
if os.path.exists(ring_path):
    ring = torch.load(ring_path, weights_only=False)
    say(f"[keyring] loaded cached ring {os.path.basename(ring_path)}; members {ring.accepted}; leave-one-out read-back "
        + ", ".join(f"{n}={v:.3f}" for n, v in ring.loo.items()))
else:
    ring = KeyRing()
    for nm in args.library.split(","):
        R = build_robot(nm, args.library_seed, zdim=32, iso=1.0, steps=3000, cache_dir=os.path.join(ROOT, args.cache),
                        split=True, zw=8, balanced=True, calib_white=True, streams=args.streams)
        ring.export(nm, R["model"], R["robot"], flat_states(R["data"]))
    ring.build(log=say)
    torch.save(ring, ring_path)
say(f"   ring ready in {time.time()-T0:.0f}s")

# 2. the new robot
links = [float(x) for x in args.links.split(",")]
base = [float(x) for x in args.base.split(",")]
new = Robot("NEW", links, base, args.theta, args.gain, args.modality)
say(f"== 2. New robot: {len(links)} links {links}, base {base}, theta {args.theta:.2f}, sensor '{args.modality}'")
rng = np.random.default_rng(args.seed)
t = time.time()
data = play_data(new, 1000, 40, rng)
calib_obs = anchor_obs(new, calibration_set(2048, seed=CALIB_TRAIN_SEED), np.random.default_rng(args.seed + 99))[0]
say(f"   collected {1000*40} reward-free play transitions in {time.time()-t:.1f}s; training its world model ({args.steps} steps)...")
t = time.time()
model, info = train_world_model(data, new.n, zdim=32, iso=1.0, steps=args.steps, seed=args.seed, split=2 * new.n, zw=8,
                                groups=new.groups, calib_obs=calib_obs, streams=args.streams)
say(f"   world model trained in {time.time()-t:.0f}s (final training rollout loss {info['pred']:.4f}, normalised units)")

# 3+4. calibration + key
say("== 3. Calibration routine + Plato's Key (closed form)")
key, rep = ring.fit_new(model, new)
say(f"   calibration {rep['calibration_seconds']:.1f}s, key fit {rep['key_fit_ms']:.1f} ms, IK ok {rep['ik_ok']:.3f}")
say(f"   read-back error {rep['readback']:.3f} (gate {ring.gate}) -> {'DEPLOY' if rep['deploy'] else 'DO NOT DEPLOY (collect labels instead)'}")

# 5. zero-shot task
ep = task_episodes(args.episodes, seed=4242 + args.seed); ep_hard_share = float(ep["hard"].mean())
if not rep["deploy"]:
    say("   !! The gate REFUSED this key. The runs below are a diagnostic simulation of what would happen, not a deployment.")
say(f"== 4. Zero-shot task: reach the green goal, never touch the hot plate ({args.episodes} episodes, {ep_hard_share:.0%} with the plate in the way)")
conds = {
    "keyed (Plato's Key)": ring.heads_for(key, model.zw),
    "random-rotation key (control)": ring.heads_for(fit_key("random_rot", ring._anchors(model, new)[0][:ring.n_fit], ring.M, np.random.default_rng(1)), model.zw),
}
res = {}
for name, h in conds.items():
    o = run_mpc(new, model, h, ep, np.random.default_rng(args.seed), lam=10.0, margin=0.08, record=True)
    res[name] = o
    say(f"   {name:32s} success {o['success'].mean():.2f}  hot-plate hits {o['hazard_hit'].mean():.2f}  (hard episodes: {o['success'][ep['hard']].mean():.2f})")
st = run_straight(new, ep, np.random.default_rng(args.seed))
say(f"   {'straight line (knows goal, no plate)':32s} success {st['success'].mean():.2f}  hot-plate hits {st['hazard_hit'].mean():.2f}")

summary = dict(robot=dict(links=links, base=base, theta=args.theta, gain=args.gain, modality=args.modality),
               library=args.library, ring_members=ring.accepted, ring_loo_readback=ring.loo, key=rep, wm_info=info,
               results={k: dict(success=float(v["success"].mean()), hazard_hit=float(v["hazard_hit"].mean()),
                                hard_success=float(v["success"][ep["hard"]].mean())) for k, v in res.items()},
               straight=dict(success=float(st["success"].mean()), hazard_hit=float(st["hazard_hit"].mean())),
               episodes=args.episodes, total_seconds=time.time() - T0)
json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)

# GIF of a few hard episodes
say("== 5. Rendering episodes.gif")
hard_idx = np.where(ep["hard"])[0][:args.gif_episodes]
frames = []
for e in hard_idx:
    panels = []
    for name, color in [("keyed (Plato's Key)", "#257de0"), ("random-rotation key (control)", "#9c9c9c")]:
        o = res[name]; T = int(o["steps"][e]) + 1
        status = ["" for _ in range(T)]
        status[-1] = "SUCCESS" if o["success"][e] else ("TOUCHED HOT PLATE" if o["hazard_hit"][e] else "timeout")
        panels.append(dict(robot=new, q=o["q"][e, :T], traj=o["traj"][e, :T], goal=ep["goal"][e], haz=ep["haz"][e],
                           title=name, color=color, status=status))
    sup = "New robot, zero task labels: own world model + keyed knowledge" + ("" if rep["deploy"] else "  [GATE REFUSED: diagnostic only]")
    animate_panels(panels, os.path.join(out, f"episode_{e}.gif"), suptitle=sup)
say(f"done in {time.time()-T0:.0f}s -> {out}")
