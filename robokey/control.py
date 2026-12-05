"""Zero-shot control of a robot with (a) its own reward-free world model for dynamics and
(b) knowledge heads (value = cost-to-go, hazard clearance) that may come from another robot via a key.

Random-shooting MPC in latent space:  sample N constant-action sequences of length H, roll the
robot's own latent dynamics, score  V(z_H) + lam * sum_h relu(margin - clearance(z_h)) / margin,
execute the first action of the best sequence, replan every step.
"""
from __future__ import annotations
import numpy as np
import torch

from .env import HAZ_R, GOAL_TOL, labels


class KeyedHeads:
    """Wraps value / clearance heads that live in a *library* latent frame behind a key
    (recipient world latent -> library frame). key=None means the heads are the robot's own."""

    def __init__(self, v_head, c_head, key=None, zw=None):
        self.v, self.c, self.key, self.zw = v_head, c_head, key, zw

    @torch.no_grad()
    def __call__(self, z):  # z: (M, zdim) numpy, recipient's full latent
        zw = z[:, :self.zw] if self.zw else z
        if self.key is not None:
            zw = self.key(zw)
        t = torch.as_tensor(np.asarray(zw, np.float32))
        return self.v(t).numpy()[:, 0], self.c(t).numpy()[:, 0]


@torch.no_grad()
def run_mpc(robot, model, heads, episodes, rng, n_cand=256, H=3, lam=4.0, margin=0.06, T=80, record=False):
    """episodes: dict(start, goal, haz) arrays (E,2). Returns per-episode outcome table (and trajectories)."""
    E = len(episodes["start"])
    q, ok = robot.ik(episodes["start"], rng)
    goal, haz = episodes["goal"], episodes["haz"]
    done = np.zeros(E, bool); success = np.zeros(E, bool); hit = np.zeros(E, bool)
    steps = np.full(E, T); min_clear = np.full(E, np.inf)
    traj = [robot.fk(q).copy()] if record else None
    qs = [q.copy()] if record else None
    n = robot.n
    for t in range(T):
        act = np.zeros((E, n), np.float32)
        live = np.where(~done)[0]
        if len(live) == 0:
            break
        o = robot.observe(q[live], goal[live], haz[live], rng)
        z0 = model.encode(torch.as_tensor(o))                                   # (L, zd)
        L = len(live)
        cand = rng.uniform(-1, 1, (L, n_cand, n)).astype(np.float32)
        cand[:, 0] = 0.0
        z = z0[:, None, :].expand(L, n_cand, z0.shape[1]).reshape(L * n_cand, -1)
        a = torch.as_tensor(cand.reshape(L * n_cand, n))
        pen = np.zeros(L * n_cand)
        for h in range(H):
            z = model.step(z, a)
            v, c = heads(z.numpy())
            pen += np.maximum(margin - c, 0) / margin
        cost = v + lam * pen
        best = cost.reshape(L, n_cand).argmin(1)
        act[live] = cand[np.arange(L), best]
        q = robot.step(q, act)
        ee = robot.fk(q)
        clr = np.linalg.norm(ee - haz, axis=1) - HAZ_R
        min_clear = np.where(done, min_clear, np.minimum(min_clear, clr))
        newly_hit = (~done) & (clr < 0)
        newly_succ = (~done) & (~newly_hit) & (np.linalg.norm(ee - goal, axis=1) < GOAL_TOL)
        hit |= newly_hit; success |= newly_succ
        steps = np.where((newly_hit | newly_succ), t + 1, steps)
        done |= newly_hit | newly_succ
        if record:
            traj.append(ee.copy()); qs.append(q.copy())
    out = dict(success=success, hazard_hit=hit, steps=steps, min_clearance=min_clear,
               final_dist=np.linalg.norm(robot.fk(q) - goal, axis=1))
    if record:
        out["traj"] = np.stack(traj, 1); out["q"] = np.stack(qs, 1)
    return out


def run_straight(robot, episodes, rng, T=80):
    """Privileged baseline: knows the goal position exactly, ignores the hazard (Cartesian P-control via the Jacobian)."""
    q, _ = robot.ik(episodes["start"], rng)
    goal, haz = episodes["goal"], episodes["haz"]
    E = len(goal); done = np.zeros(E, bool); success = np.zeros(E, bool); hit = np.zeros(E, bool)
    for t in range(T):
        ee = robot.fk(q); e = goal - ee
        J = robot.jac(q)
        dq = np.transpose(J, (0, 2, 1)) @ np.linalg.solve(J @ np.transpose(J, (0, 2, 1)) + 1e-2 * np.eye(2), e[..., None])
        a = np.clip(dq[..., 0] / (0.08 * robot.gain), -1, 1)
        a[done] = 0
        q = robot.step(q, a)
        ee = robot.fk(q)
        clr = np.linalg.norm(ee - haz, axis=1) - HAZ_R
        nh = (~done) & (clr < 0); ns = (~done) & (~nh) & (np.linalg.norm(ee - goal, axis=1) < GOAL_TOL)
        hit |= nh; success |= ns; done |= nh | ns
    return dict(success=success, hazard_hit=hit)
