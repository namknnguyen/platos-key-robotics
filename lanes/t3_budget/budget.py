"""Measure how much reward-free play a new simulated arm needs to reuse a fixed keyring.

From the repository root: python -m lanes.t3_budget.budget --mode pilot
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from robokey.control import KeyedHeads, run_mpc
from robokey.env import task_episodes
from robokey.keyring import KeyRing
from robokey.pipeline import build_robot, flat_states, head_np, r2, train_head
from robokey.runlog import log_event, new_run, save_json, save_table

LANE = Path(__file__).resolve().parent
DONORS = ("A2", "B3")
TARGETS = ("D5", "F6")
BUDGETS = (25, 50, 100, 250, 500, 1000)
RECIPE = dict(split=True, zw=8, balanced=True, calib_white=True, streams=2)


def build_library(seed, cfg):
    ring = KeyRing(seed=seed, head_steps=cfg["head_steps"])
    for name in DONORS:
        robot = build_robot(name, seed, n_traj=cfg["donor_budget"],
                            T=40, steps=cfg["wm_steps"], **RECIPE)
        ring.export(name, robot["model"], robot["robot"], flat_states(robot["data"]))
    return ring.build()


def evaluate(ring, target, budget, seed, episodes, cfg):
    target_run = build_robot(target, seed, n_traj=budget, T=40, steps=cfg["wm_steps"], **RECIPE)
    robot, model = target_run["robot"], target_run["model"]
    key, gate = ring.fit_new(model, robot)
    train = flat_states(target_run["data"])
    test = flat_states(target_run["test"])
    z_train = model.encode_w_np(train["obs"])
    z_test = model.encode_w_np(test["obs"])
    value, clearance = [train_head(z_train, train[label], steps=cfg["head_steps"], seed=seed)
                        for label in ("v", "clr")]
    conditions = (
        ("keyed", ring.heads_for(key, model.zw), key(z_test), 0),
        ("own_labels", KeyedHeads(value, clearance, zw=model.zw), z_test, len(z_train)),
    )
    summaries, trials = [], []
    for method, heads, features, labels in conditions:
        prediction = head_np(heads.v, features)
        outcome = run_mpc(robot, model, heads, episodes, np.random.default_rng(seed),
                          n_cand=cfg["candidates"], T=80, H=3, lam=10, margin=0.08)
        identifiers = dict(seed=seed, target=target, budget=budget, method=method)
        trials.append(pd.DataFrame(dict(**identifiers, episode=np.arange(len(episodes["hard"])),
                                        hard=episodes["hard"], **outcome)))
        summaries.append(dict(**identifiers, transitions=40 * budget, target_labels=labels,
                              key_readback=gate["readback"], key_gate=gate["deploy"],
                              value_r2=r2(test["v"], prediction), success=outcome["success"].mean(),
                              hazard_hit=outcome["hazard_hit"].mean()))
    return pd.DataFrame(summaries), pd.concat(trials, ignore_index=True)


def summarize(frame, cfg, run):
    index = ["seed", "target", "budget"]
    keyed = frame[frame.method == "keyed"].set_index(index).copy()
    own = frame[frame.method == "own_labels"].set_index(index)
    keyed["success_gap"] = keyed.success - own.success
    keyed["works"] = (keyed.key_gate & (keyed.value_r2 >= 0.80) &
                      (keyed.success >= 0.50) & (keyed.success_gap >= -0.10 - 1e-12))
    save_table(run, "paired", keyed.reset_index())
    per_budget = keyed.groupby("budget").works.all().sort_index()
    sustained = per_budget.iloc[::-1].cummin().iloc[::-1]
    passing = sustained[sustained].index
    if cfg["mode"] == "confirmatory":
        minimum = int(passing.min()) if len(passing) else None
        save_json(run, "verdict", dict(minimum_tested_trajectories=minimum,
                                       transitions=None if minimum is None else minimum * 40))

    fig, axes = plt.subplots(1, len(TARGETS), figsize=(8, 3.6), sharey=True, layout="constrained")
    for target, ax in zip(TARGETS, axes):
        for method, sample in frame[frame.target == target].groupby("method"):
            means = sample.groupby("budget").success.mean()
            ax.plot(means.index, means, marker="o", label=method.replace("_", " "))
        ax.set(title=target, xlabel="Play trajectories (40 steps each)", ylim=(-0.04, 1.04),
               xscale="log", xticks=cfg["budgets"], xticklabels=cfg["budgets"])
    axes[0].set_ylabel("Fraction reaching goal safely")
    axes[-1].legend()
    fig.suptitle(f"Simulated arm budget curve ({cfg['mode']})")
    fig.savefig(Path(run) / "budget_curve.png", dpi=160)
    plt.close(fig)


def evaluate_cell(ring, seed, target, budget, cfg):
    torch.set_num_threads(cfg["threads"])
    episodes = task_episodes(cfg["episodes"], seed=555 + seed * 100 + TARGETS.index(target))
    return evaluate(ring, target, budget, seed, episodes, cfg)


def library_worker(seed, cfg):
    torch.set_num_threads(cfg["threads"])
    ring = build_library(seed, cfg)
    # All fitted heads and calibration transforms are retained. New-robot
    # evaluation no longer needs the individual donor training samples.
    ring.members.clear()
    return ring


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "confirmatory"), required=True)
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 5),
                        help="Independent one-thread training/evaluation processes (default: 1)")
    args = parser.parse_args()
    pilot = args.mode == "pilot"
    cfg = dict(lane="t3_budget", mode=args.mode, donors=DONORS, targets=TARGETS,
               seeds=[30] if pilot else [31, 32], budgets=[25, 50] if pilot else BUDGETS,
               donor_budget=50 if pilot else 1000, wm_steps=40 if pilot else 3000,
               head_steps=40 if pilot else 3000, episodes=8 if pilot else 200,
               candidates=32 if pilot else 256, recipe=RECIPE, torch=str(torch.__version__),
               compute="local CPU", workers=args.workers, threads=1, horizon=3, max_steps=80, penalty=10, margin=0.08)
    torch.set_num_threads(cfg["threads"])
    base = LANE / "runs"
    base.mkdir(exist_ok=True)
    # Stage the timestamped run first so concurrent launches cannot overwrite another config.
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        staged = Path(new_run(tmp, config=cfg))
        run = base / staged.name
        staged.rename(run)
    print(f"{args.mode} simulated-arm run: {run}", flush=True)
    tables = []
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        libraries = {pool.submit(library_worker, seed, cfg): seed for seed in cfg["seeds"]}
        cells = {}
        for future in as_completed(libraries):
            seed = libraries[future]
            ring = future.result()
            save_json(run, f"library_{seed}", dict(members=ring.accepted, donor_readback=ring.loo))
            for target in TARGETS:
                for budget in cfg["budgets"]:
                    cell = f"{seed}_{target}_{budget}"
                    cells[pool.submit(evaluate_cell, ring, seed, target, budget, cfg)] = cell
        for future in as_completed(cells):
            cell = cells[future]
            summary, trials = future.result()
            save_table(run, f"episodes_{cell}", trials)
            save_table(run, f"metrics_{cell}", summary)
            log_event(run, "complete_cell", "cell", cell)
            print(f"Completed {cell}", flush=True)
            tables.append(summary)
    summarize(pd.concat(tables, ignore_index=True), cfg, run)
    log_event(run, "end", "status", "complete")


if __name__ == "__main__":
    main()
