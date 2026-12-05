"""Exploratory recipe ablation on fresh seeds (PREREGISTRATION.md addendum C). Swap test only.
Three recipes x seeds, one worker process per (recipe, seed), all in ONE environment (run on Antioch).

  python3 experiments/ablation_swap.py launch 5 6        # creates runs/<id>/, starts 6 workers, waits
  python3 experiments/ablation_swap.py worker <run_dir> <recipe> <seed>
Same swap test as experiments/pilot_swap.py (keys fitted on 512 calibration poses seed 111, scored on 1,000 poses seed 222)."""
import sys, os, time, itertools, subprocess, platform, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

RECIPES = {  # name: (split, zw, balanced, calib_white, streams)
    "plain": (False, 8, False, False, 0),
    "v1": (True, 8, True, True, 0),
    "v2": (True, 8, True, True, 2),
}

if sys.argv[1] == "launch":
    from robokey.runlog import new_run, log_event
    seeds = [int(s) for s in sys.argv[2:]]
    import torch
    run = new_run(os.path.join(ROOT, "runs"), config=dict(stage="ablation_swap", seeds=seeds, recipes=RECIPES, zdim=32, iso=1.0, steps=3000,
                                                          calib_fit_seed=111, calib_test_seed=222, compute=os.environ.get("COMPUTE", "laptop"),
                                                          code_commit=os.environ.get("CODE_COMMIT", ""), torch=torch.__version__,
                                                          cpu_count=os.cpu_count(), threads_per_worker=int(os.environ.get("NT", "4"))))
    print("RUN", run, flush=True)
    procs = [subprocess.Popen([sys.executable, __file__, "worker", run, r, str(s)],
                              stdout=open(os.path.join(run, f"log_{r}_seed{s}.txt"), "w"), stderr=subprocess.STDOUT)
             for r in RECIPES for s in seeds]
    codes = [p.wait() for p in procs]
    log_event(run, "launch", "worker_exit_codes", json.dumps(codes))
    print("exit codes", codes, flush=True)
    sys.exit(max(codes))

import numpy as np, pandas as pd, torch
torch.set_num_threads(int(os.environ.get("NT", "4")))
from robokey.env import ZOO, calibration_set
from robokey.pipeline import build_robot, flat_states, anchors, train_head, head_np, r2
from robokey.key import fit_key
from robokey.runlog import log_event

run, recipe, seed = sys.argv[2], sys.argv[3], int(sys.argv[4])
split, zw, bal, cw, st = RECIPES[recipe]
t0 = time.time(); cache = os.path.join(ROOT, "runs", "_cache_ablation")
R = {nm: build_robot(nm, seed, zdim=32, iso=1.0, steps=3000, cache_dir=cache, split=split, zw=zw, balanced=bal, calib_white=cw, streams=st) for nm in ZOO}
log_event(run, f"{recipe}_seed{seed}", "fleet_built_s", round(time.time() - t0, 1))
cal_fit, cal_test = calibration_set(512, seed=111), calibration_set(1000, seed=222)
world_test = np.concatenate([cal_test["goal"], cal_test["haz"], cal_test["ee"]], 1)
Zfit, Ztest, probes = {}, {}, {}
for nm in ZOO:
    Zfit[nm], _ = anchors(R[nm], cal_fit, 1, world_only=split)
    Ztest[nm], _ = anchors(R[nm], cal_test, 2, world_only=split)
    fs = flat_states(R[nm]["data"]); Zs = R[nm]["model"].encode_np(fs["obs"])
    if split: Zs = Zs[:, :R[nm]["model"].zw]
    probes[nm] = train_head(Zs, fs["world"], steps=2000, seed=seed)
rows = []
for d, r in itertools.permutations(ZOO, 2):
    for kind in ["procrustes", "ridge", "random_rot", "shuffled"]:
        key = fit_key(kind, Zfit[d], Zfit[r], np.random.default_rng(seed))
        pred = head_np(probes[r], key(Ztest[d]))
        err = np.linalg.norm((pred - world_test).reshape(-1, 3, 2), axis=2)
        rows.append(dict(recipe=recipe, seed=seed, donor=d, recipient=r, method=kind, r2=r2(world_test, pred),
                         err_goal=err[:, 0].mean(), err_haz=err[:, 1].mean(), err_ee=err[:, 2].mean()))
for r in ZOO:
    pred = head_np(probes[r], Ztest[r]); err = np.linalg.norm((pred - world_test).reshape(-1, 3, 2), axis=2)
    rows.append(dict(recipe=recipe, seed=seed, donor=r, recipient=r, method="self", r2=r2(world_test, pred),
                     err_goal=err[:, 0].mean(), err_haz=err[:, 1].mean(), err_ee=err[:, 2].mean()))
pd.DataFrame(rows).to_csv(os.path.join(run, "csv", f"swap_{recipe}_seed{seed}.csv"), index=False)
log_event(run, f"{recipe}_seed{seed}", "total_s", round(time.time() - t0, 1))
print("done", recipe, seed, f"{time.time()-t0:.0f}s", flush=True)
