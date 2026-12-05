"""Exploratory (PREREGISTRATION.md addendum D): robots that never existed, keyed into the cached v2 KeyRing.

  python3 experiments/random_robot_sweep.py launch <ring.pt> <n_robots> <workers> <episodes>
  python3 experiments/random_robot_sweep.py worker <run_dir> <ring.pt> <i> <episodes>
Robot i is drawn from np.random.default_rng(7000 + i): 2-6 links, random lengths / base / heading / gain, sensor
cart / polar / heat. Each trains its own v2 world model on reward-free play, runs the calibration routine, fits one
closed-form key into the ring, and is scored zero-shot (keyed heads vs random-rotation key vs straight line)."""
import sys, os, time, json, subprocess
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np


def draw_robot(i):
    rng = np.random.default_rng(7000 + i)
    n = int(rng.integers(2, 7))
    phi = rng.uniform(0, 2 * np.pi); d = rng.uniform(0.75, 1.0)
    reach = rng.uniform(max(1.35, (d + 0.64) / 0.95), 1.95)
    links = (reach * rng.dirichlet(np.full(n, 3.0))).round(3).tolist()
    return dict(links=links, base=[round(d * np.cos(phi), 3), round(d * np.sin(phi), 3)],
                theta=round(float(phi + np.pi + rng.uniform(-0.4, 0.4)), 3), gain=round(float(rng.uniform(0.8, 1.2)), 3),
                modality=str(rng.choice(["cart", "polar", "heat"])))


if sys.argv[1] == "launch":
    from robokey.runlog import new_run, log_event
    import torch
    ring_path, N, W, E = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    run = new_run(os.path.join(ROOT, "runs"), config=dict(stage="random_robot_sweep", n_robots=N, workers=W, episodes=E, ring=os.path.basename(ring_path),
                                                          robot_seed_base=7000, task_seed_base=5000, wm_steps=3000, mpc=dict(lam=10.0, margin=0.08),
                                                          compute=os.environ.get("COMPUTE", "laptop"), code_commit=os.environ.get("CODE_COMMIT", ""),
                                                          torch=torch.__version__, cpu_count=os.cpu_count(), threads_per_worker=int(os.environ.get("NT", "4"))))
    print("RUN", run, flush=True)
    todo, procs = list(range(N)), []
    while todo or procs:
        while todo and len(procs) < W:
            i = todo.pop(0)
            procs.append(subprocess.Popen([sys.executable, __file__, "worker", run, ring_path, str(i), str(E)],
                                          stdout=open(os.path.join(run, f"log_robot{i:02d}.txt"), "w"), stderr=subprocess.STDOUT))
        time.sleep(5)
        procs = [p for p in procs if p.poll() is None]
    print("all done", flush=True)
    sys.exit(0)

import torch
torch.set_num_threads(int(os.environ.get("NT", "4")))
from robokey.env import Robot, play_data, task_episodes, calibration_set, anchor_obs
from robokey.wm import train_world_model
from robokey.pipeline import CALIB_TRAIN_SEED
from robokey.key import fit_key
from robokey.control import run_mpc, run_straight

run, ring_path, i, E = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
spec = draw_robot(i); robot = Robot(f"R{i:02d}", **spec)
ring = torch.load(ring_path, weights_only=False)
t0 = time.time(); rng = np.random.default_rng(7000 + i)
data = play_data(robot, 1000, 40, rng)
calib_obs = anchor_obs(robot, calibration_set(2048, seed=CALIB_TRAIN_SEED), np.random.default_rng(7000 + i + 99))[0]
model, info = train_world_model(data, robot.n, zdim=32, iso=1.0, steps=3000, seed=i, split=2 * robot.n, zw=8,
                                groups=robot.groups, calib_obs=calib_obs, streams=2)
wm_s = time.time() - t0
key, rep = ring.fit_new(model, robot)
ep = task_episodes(E, seed=5000 + i)
rk = fit_key("random_rot", ring._anchors(model, robot)[0][:ring.n_fit], ring.M, np.random.default_rng(1))
row = dict(robot=i, n_links=robot.n, modality=spec["modality"], spec=json.dumps(spec), wm_train_s=wm_s,
           calibration_s=rep["calibration_seconds"], key_fit_ms=rep["key_fit_ms"], ik_ok=rep["ik_ok"],
           readback=rep["readback"], deploy=bool(rep["deploy"]), episodes=E, hard_share=float(ep["hard"].mean()))
for name, h in [("keyed", ring.heads_for(key, model.zw)), ("random_rot", ring.heads_for(rk, model.zw))]:
    o = run_mpc(robot, model, h, ep, np.random.default_rng(i), lam=10.0, margin=0.08)
    row[f"{name}_success"] = float(o["success"].mean()); row[f"{name}_hazard"] = float(o["hazard_hit"].mean())
    row[f"{name}_hard_success"] = float(o["success"][ep["hard"]].mean())
st = run_straight(robot, ep, np.random.default_rng(i))
row["straight_success"] = float(st["success"].mean()); row["straight_hazard"] = float(st["hazard_hit"].mean())
row["total_s"] = time.time() - t0
import csv
p = os.path.join(run, "csv", f"robot{i:02d}.csv")
with open(p, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerow(row)
print(json.dumps(row), flush=True)
