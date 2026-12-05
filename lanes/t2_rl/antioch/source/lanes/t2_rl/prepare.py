"""Prepare a single-source transfer using the repo's v2 recipe and held-out gate."""
import argparse
import os
import hashlib
import json
import platform
import sys
from pathlib import Path
from datetime import datetime
from time import perf_counter, sleep

import numpy as np
import pandas as pd
import torch
from filelock import FileLock

LANE = Path(__file__).resolve().parent
sys.path.insert(0, str(LANE.parents[1]))
from robokey.env import calibration_set, make_robot
from robokey.key import fit_key
from robokey.pipeline import anchors, build_robot, flat_states, head_np, train_head
from robokey.runlog import log_event, new_run, save_table

RECIPE = dict(split=True, zw=8, balanced=True, calib_white=True, streams=2,
              n_traj=1000, T=40, steps=3000)


def start(stage, seed, target, phase=None, **settings):
    cache = LANE / ".cache"
    cache.mkdir(exist_ok=True)
    # Core run IDs have second resolution. Serialize allocation across seed workers.
    with FileLock(str(cache / "run-id.lock")):
        while (LANE / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")).exists():
            sleep(0.1)
        return Path(new_run(LANE / "runs", dict(lane="t2_rl", stage=stage, seed=seed,
                phase=phase or ("pilot" if seed == 20 else "gpu_rerun"), target=target,
                compute="antioch", device="cuda", gpu=torch.cuda.get_device_name(0), source_commit=os.environ.get("T2_SOURCE_COMMIT", "unknown"), execution_note="Post-freeze GPU rerun; regenerated A2 donor, original seed and budget", machine=platform.machine(), python=platform.python_version(),
                torch=torch.__version__, numpy=np.__version__, **settings)))


def fit(name, seed, run):
    start_time = perf_counter()
    def record(progress):
        log_event(run, name, "world_model_step", progress["step"])
        print(f"{name} step {progress['step']} after {perf_counter() - start_time:.0f}s", flush=True)

    built = build_robot(name, seed, cache_dir=LANE / ".cache" / "world", log=record, **RECIPE)
    states = flat_states(built["data"])
    model = built["model"]
    z = model.encode_np(states["obs"])[:, :model.zw]
    head = train_head(z, states["v"], steps=1500, seed=seed)
    log_event(run, name, "fit_seconds", perf_counter() - start_time)
    return built, head


def library_for(seed, run):
    # Each target on this seed uses exactly the same A2 model and labelled head.
    cache = LANE / ".cache"
    model_file = cache / "world" / f"A2_s{seed}_z32_iso1.0_n1000_st3000_split1_zw8_bal1_cw1_st2.pt"
    if model_file.is_file():
        for bundle_path in sorted(cache.glob("*.pt")):
            config_path = LANE / "runs" / bundle_path.stem / "config.json"
            cfg = json.loads(config_path.read_text())["config"]
            if (cfg["stage"] == "prepare" and cfg["seed"] == seed and cfg["target"] == "D5"
                    and cfg["source"] == "A2" and cfg["recipe"] == RECIPE
                    and cfg["head_steps"] == 1500):
                model = torch.load(model_file, weights_only=False, map_location="cuda")["model"]
                bundle = torch.load(bundle_path, weights_only=False, map_location="cuda")
                log_event(run, "A2", "reused_source_from", bundle_path.stem)
                return dict(robot=make_robot("A2"), model=model), bundle["transferred"]
    return fit("A2", seed, run)


def prepare(seed, target):
    source = "A2"
    run = start("prepare", seed, target, source=source, recipe=RECIPE,
                head_steps=1500, fit_seed=333, test_seed=444, gate_threshold=0.10)
    print(f"Preparing {source} -> {target} in {run}", flush=True)
    library, transferred = library_for(seed, run)
    recipient, own = fit(target, seed, run)
    cal = calibration_set(1024, 333)
    heldout = calibration_set(1000, 444)
    lib_z, lib_ok = anchors(library, cal, 1, True)
    tgt_z, tgt_ok = anchors(recipient, cal, 1, True)
    test_z, test_ok = anchors(recipient, heldout, 2, True)
    valid = (lib_ok & tgt_ok)[:512]
    x, y = tgt_z[:512][valid], lib_z[:512][valid]
    key = fit_key("procrustes", x, y)
    random = fit_key("random_rot", x, y, np.random.default_rng(seed))
    def world(c):
        return np.concatenate([c["goal"], c["haz"], c["ee"]], axis=1)
    probe = train_head(lib_z[lib_ok], world(cal)[lib_ok], steps=1500, seed=seed)
    error = (head_np(probe, key(test_z)) - world(heldout)).reshape(-1, 3, 2)
    distances = np.linalg.norm(error, axis=-1)
    rows = pd.DataFrame(distances, columns=["goal_error", "hazard_error", "ee_error"])
    rows["ik_ok"] = test_ok
    save_table(run, "readback", rows)
    score = np.median(distances, axis=0).max()
    accepted = bool(np.isfinite(score) and score <= 0.1)
    save_table(run, "gate", pd.DataFrame([dict(seed=seed, source=source, target=target,
               pairs=len(x), gate=score, accepted=accepted)]))
    if accepted:
        cache = LANE / ".cache"
        cache.mkdir(exist_ok=True)
        torch.save(dict(model=recipient["model"], transferred=transferred, own=own,
                        key=key, random=random, prepare_run=run.name, seed=seed, target=target),
                   cache / f"{run.name}.pt")
    print(f"Gate {score:.4f}, accepted={accepted}, run={run.name}", flush=True)
    return run, accepted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=range(20, 30))
    parser.add_argument("--target", choices=["D5", "B3", "F6"], default="D5")
    args = parser.parse_args()
    torch.set_num_threads(1)
    prepare(args.seed, args.target)
