"""Paired PPO learning curves in the planar, kinematic ArmWorld simulator."""
import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.distributions import Normal

from prepare import LANE, start
from robokey.env import GOAL_TOL, HAZ_R, make_robot, task_episodes
from robokey.pipeline import head_np
from robokey.runlog import log_event, save_table

ENVS, ROLLOUT, HORIZON = 32, 64, 80
GAMMA, GAE = 0.99, 0.95
VARIANTS = ("scratch", "keyed", "random", "own")


def task_bank(robot, n, seed):
    episodes = task_episodes(n, seed)
    initial, ok = robot.ik(episodes["start"], np.random.default_rng(seed + 1))
    # Keep the evaluation denominator fixed. Unreachable starts invalidate this run.
    if not ok.all():
        retry = np.random.default_rng(seed + 2)
        for _ in range(4):
            missing = ~ok
            initial[missing], ok[missing] = robot.ik(episodes["start"][missing], retry)
            if ok.all():
                break
    if not ok.all():
        raise RuntimeError(f"IK failed on {(~ok).sum()} prescribed starts")
    return initial, episodes["goal"], episodes["haz"]


def outcome(robot, q, goal, hazard):
    ee = robot.fk(q)
    hit = np.linalg.norm(ee - hazard, axis=1) < HAZ_R
    success = (~hit) & (np.linalg.norm(ee - goal, axis=1) < GOAL_TOL)
    return success, hit


class Batch:
    def __init__(self, robot, bank, seed):
        self.robot, self.bank = robot, bank
        self.rng = np.random.default_rng(seed)
        self.index = np.arange(ENVS)
        self.q = bank[0][self.index].copy()
        self.age = np.zeros(ENVS, int)

    def obs(self):
        _, goals, hazards = self.bank
        return self.robot.observe(self.q, goals[self.index], hazards[self.index], self.rng)

    def step(self, action):
        starts, goals, hazards = self.bank
        self.q = self.robot.step(self.q, action)
        self.age += 1
        success, hit = outcome(self.robot, self.q, goals[self.index], hazards[self.index])
        done = success | hit | (self.age == HORIZON)
        self.index[done] = self.rng.integers(len(starts), size=done.sum())
        self.q[done] = starts[self.index[done]]
        self.age[done] = 0
        reward = np.where(success, 1.0, np.where(hit, -1.0, -0.005)).astype(np.float32)
        return self.obs(), reward, done


def network(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
                         nn.Linear(64, outputs))


class Policy(nn.Module):
    def __init__(self, robot):
        super().__init__()
        self.actor = network(robot.obs_dim, robot.n)
        self.critic = network(robot.obs_dim, 1)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((robot.n,), -0.35))

    def distribution(self, obs):
        return Normal(self.actor(obs), self.log_std.exp())


@torch.no_grad()
def evaluate(policy, robot, bank, seed):
    q, goals, hazards = bank
    q = q.copy()
    rng = np.random.default_rng(seed)
    success = np.zeros(len(q), bool)
    hit = np.zeros_like(success)
    for _ in range(HORIZON):
        live = ~(success | hit)
        obs = robot.observe(q, goals, hazards, rng)
        action = policy.actor(torch.from_numpy(obs).cuda()).tanh().cpu().numpy()
        q = robot.step(q, action * live[:, None])
        s, h = outcome(robot, q, goals, hazards)
        success |= live & s
        hit |= live & h
    return success, hit


def potential(obs, variant, bundle):
    if variant == "scratch":
        return np.zeros(len(obs), np.float32)
    z = bundle["model"].encode_w_np(obs)
    if variant == "own":
        return -head_np(bundle["own"], z)[:, 0]
    key = bundle["key" if variant == "keyed" else "random"]
    return -head_np(bundle["transferred"], key(z))[:, 0]


def collect(policy, batch, obs, phi, variant, bundle):
    states, actions, logps, values, rewards, masks = [], [], [], [], [], []
    with torch.no_grad():
        for _ in range(ROLLOUT):
            state = torch.from_numpy(obs).cuda()
            dist = policy.distribution(state)
            raw = dist.sample()
            states.append(state)
            actions.append(raw)
            logps.append(dist.log_prob(raw).sum(-1))
            values.append(policy.critic(state).squeeze(-1))
            obs, reward, done = batch.step(raw.tanh().cpu().numpy())
            following = potential(obs, variant, bundle)
            # Absorbing potential is zero, including the finite-horizon terminal.
            rewards.append(torch.from_numpy(reward + GAMMA * (~done) * following - phi).cuda())
            masks.append(torch.from_numpy((~done).astype(np.float32)).cuda())
            phi = following
        following_v = policy.critic(torch.from_numpy(obs).cuda()).squeeze(-1)
        trace = torch.zeros(ENVS, device="cuda")
        advantages = torch.empty((ROLLOUT, ENVS), device="cuda")
        for t in reversed(range(ROLLOUT)):
            delta = rewards[t] + GAMMA * masks[t] * following_v - values[t]
            trace = delta + GAMMA * GAE * masks[t] * trace
            advantages[t] = trace
            following_v = values[t]
    adv = advantages.flatten()
    returns = adv + torch.cat(values)
    return obs, phi, (torch.cat(states), torch.cat(actions), torch.cat(logps),
                      (adv - adv.mean()) / (adv.std() + 1e-8), returns)


def update(policy, optimizer, rollout):
    states, actions, old_logp, adv, returns = rollout
    for _ in range(4):
        for idx in torch.randperm(len(states)).split(256):
            dist = policy.distribution(states[idx])
            # tanh is shared by both policies, so its Jacobian cancels in the ratio.
            ratio = (dist.log_prob(actions[idx]).sum(-1) - old_logp[idx]).exp()
            gain = torch.minimum(ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx])
            residual = policy.critic(states[idx]).squeeze(-1) - returns[idx]
            loss = -gain.mean() + 0.5 * residual.square().mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()


def train(run, seed, target, variant, updates, lr, train_bank, test_bank, bundle, initialize=None):
    robot = make_robot(target)
    torch.manual_seed(seed)
    policy = Policy(robot).cuda()
    assert next(policy.parameters()).is_cuda
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    batch = Batch(robot, train_bank, seed + 5000)
    obs = batch.obs()
    reward_variant = variant if initialize is None else "scratch"
    phi = potential(obs, reward_variant, bundle)
    rows, episodes = [], []
    started = perf_counter()
    if initialize is not None:
        initialize(policy)
        log_event(run, variant, "critic_initialization_seconds", perf_counter() - started)
    for it in range(updates + 1):
        if it % 8 == 0 or it == updates:
            success, hit = evaluate(policy, robot, test_bank, seed + 6000)
            common = dict(seed=seed, target=target, variant=variant, env_steps=it*ENVS*ROLLOUT)
            rows.append(dict(**common, success=success.mean(), hazard_rate=hit.mean(),
                             seconds=perf_counter() - started))
            episodes.append(pd.DataFrame(dict(**common, episode=np.arange(len(hit)),
                                              success=success, hazard_hit=hit)))
            save_table(run, f"curve_{variant}", pd.DataFrame(rows))
            save_table(run, f"episodes_{variant}", pd.concat(episodes, ignore_index=True))
            torch.save(dict(policy=policy.state_dict(), optimizer=optimizer.state_dict(), seed=seed, target=target, variant=variant, env_steps=it*ENVS*ROLLOUT, device="cuda", note="Policy/optimizer export; not a full RNG/environment resume checkpoint"), run / f"policy_{variant}.pt")
        if it < updates:
            obs, phi, rollout = collect(policy, batch, obs, phi, reward_variant, bundle)
            update(policy, optimizer, rollout)
    save_table(run, f"episodes_{variant}", pd.concat(episodes, ignore_index=True))
    log_event(run, variant, "completed_steps", updates * ENVS * ROLLOUT)
    print(variant, rows[-1], flush=True)


def experiment(seed, target, updates, lr, variants, prepared=None):
    bundle = None
    if any(v != "scratch" for v in variants):
        bundle = torch.load(LANE / ".cache" / f"{prepared}.pt", weights_only=False, map_location="cuda")
        if (bundle["seed"], bundle["target"]) != (seed, target):
            raise ValueError("Prepared seed or target differs from PPO run")
    run = start("ppo", seed, target, prepare_run=prepared, learning_rate=lr, updates=updates,
                variants=variants, envs=ENVS, horizon=HORIZON, rollout=ROLLOUT, gamma=GAMMA,
                gae=GAE, epochs=4, minibatch=256, train_tasks=1024, test_tasks=128)
    robot = make_robot(target)
    train_bank = task_bank(robot, 1024, 10000 * seed + 101)
    test_bank = task_bank(robot, 128, 10000 * seed + 201)
    for variant in variants:
        train(run, seed, target, variant, updates, lr, train_bank, test_bank, bundle)
    return run


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=range(20, 30), required=True)
    p.add_argument("--target", default="D5", choices=["D5", "B3", "F6"])
    p.add_argument("--prepare-run")
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    p.add_argument("--updates", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.0003)
    args = p.parse_args()
    torch.set_num_threads(1)
    experiment(args.seed, args.target, args.updates, args.lr, args.variants, args.prepare_run)
