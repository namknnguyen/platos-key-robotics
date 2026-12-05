"""Post-freeze D5 stretch. Distill the keyed cost into PPO's critic before practice."""
import argparse
import json
import zlib
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ppo import ENVS, ROLLOUT, potential, task_bank, train
from prepare import LANE, RECIPE, start
from robokey.env import make_robot, play_data
from robokey.runlog import log_event, save_table


def initialize_critic(policy, bundle, robot, seed):
    # Regenerate the same play bank the frozen encoder already used (pipeline.build_robot).
    rng = np.random.default_rng(1000 * seed + zlib.crc32(robot.name.encode()) % 997)
    play = play_data(robot, RECIPE["n_traj"], RECIPE["T"], rng)
    all_obs = play["obs"].reshape(-1, robot.obs_dim)
    indices = np.random.default_rng(seed + 8100).choice(len(all_obs), 8192, replace=False)
    obs = all_obs[indices]
    target = torch.from_numpy(potential(obs, "keyed", bundle))
    x = torch.from_numpy(obs)
    opt = torch.optim.Adam(policy.critic.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(seed + 8101)
    for _ in range(500):
        idx = torch.randint(len(x), (256,), generator=generator)
        loss = (policy.critic(x[idx]).squeeze(-1) - target[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


def run_stretch(prepare_id):
    bundle = torch.load(LANE / ".cache" / f"{prepare_id}.pt", weights_only=False)
    seed, target = bundle["seed"], bundle["target"]
    if seed not in (21, 22, 23) or target != "D5":
        raise ValueError("The stretch is registered for D5 seeds 21–23")
    protocol = json.loads((LANE / "protocol.json").read_text())
    order = ["scratch", "critic_init"] if seed % 2 else ["critic_init", "scratch"]
    run = start("critic_stretch", seed, target, phase="exploratory", prepare_run=prepare_id,
                variants=order, updates=protocol["updates"], learning_rate=protocol["learning_rate"],
                envs=ENVS, rollout=ROLLOUT, threshold=0.8, test_tasks=128, device="cpu",
                distill_steps=500, distill_states=8192, distill_minibatch=256, distill_lr=0.001)
    print(f"Stretch seed {seed}, run {run.name}", flush=True)
    robot = make_robot(target)
    training = task_bank(robot, 1024, seed * 10000 + 101)
    evaluation = task_bank(robot, 128, seed * 10000 + 201)
    timing = []
    for variant in order:
        initialize = None
        if variant == "critic_init":
            def initialize(policy):
                initialize_critic(policy, bundle, robot, seed)
        began = perf_counter()
        train(run, seed, target, variant, protocol["updates"], protocol["learning_rate"],
              training, evaluation, None, initialize=initialize)
        curve = pd.read_csv(run / "csv" / f"curve_{variant}.csv")
        crossing = curve[curve.success >= 0.8]
        timing.append(dict(seed=seed, target=target, variant=variant, seconds=perf_counter()-began,
                           gpu_minutes=0, success=curve.success.iloc[-1], hazard_rate=curve.hazard_rate.iloc[-1],
                           steps_to_80=crossing.env_steps.min(), seconds_to_80=crossing.seconds.min()))
    save_table(run, "timing", pd.DataFrame(timing))
    log_event(run, "stretch", "complete", True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("preparations", nargs="+", help="Accepted D5 preparation run IDs")
    args = p.parse_args()
    torch.set_num_threads(1)
    for preparation in args.preparations:
        run_stretch(preparation)
