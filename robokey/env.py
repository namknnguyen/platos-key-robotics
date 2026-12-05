"""ArmWorld: a fleet of different planar robot arms sharing one world.

Every robot sees the same world (a goal marker and a circular hazard, e.g. a hot plate) but
through its own body and its own sensors:
  * different number of links (2-6), link lengths, joint gains and base pose,
  * proprioception = sin/cos of its joint angles + its end-effector (EE) position in its base frame,
  * exteroception (goal + hazard positions in its *own* base frame) through one of three
    sensor modalities: 'cart' (x, y), 'polar' (range, sin/cos bearing) or 'heat' (a 6x6 RBF
    population code, a stand-in for a coarse camera heat-map).
So observation vectors differ in size, frame and encoding across robots, and action spaces
differ in dimension (one joint-velocity command per joint).

Everything is vectorised over a batch of environments with numpy.
"""
from __future__ import annotations
import numpy as np

WS = 0.45          # task workspace is the square [-WS, WS]^2 in world coordinates
HAZ_R = 0.15       # hazard (hot-plate) radius
HAZ_INFLATE = 0.03 # value labels plan around a slightly inflated hazard
GOAL_TOL = 0.06    # success: EE within this distance of the goal
DQ = 0.08          # rad per step at |action| = 1 and gain = 1
OBS_NOISE = 0.01


def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


class Robot:
    def __init__(self, name, links, base, theta, gain, modality, jlim=2.8):
        self.name = name
        self.L = np.asarray(links, float)
        self.n = len(links)
        self.base = np.asarray(base, float)
        self.theta = float(theta)
        self.gain = float(gain)
        self.modality = modality
        self.lo = np.full(self.n, -jlim); self.hi = np.full(self.n, jlim)
        self.lo[0], self.hi[0] = -np.pi, np.pi  # base joint wraps
        self.R_wb = rot(self.theta)            # base -> world
        # heat-map sensor grid (in base frame): covers the workspace as seen from the base
        gx = np.linspace(0.2, 1.6, 6); gy = np.linspace(-0.75, 0.75, 6)
        self.grid = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
        self.sig = 0.22

    # ---------------- kinematics ----------------
    def fk_all(self, q):
        """q: (B, n) -> joint positions (B, n+1, 2) in world frame (index 0 = base)."""
        phi = self.theta + np.cumsum(q, axis=1)
        seg = self.L[None, :, None] * np.stack([np.cos(phi), np.sin(phi)], -1)
        pts = np.concatenate([np.zeros((q.shape[0], 1, 2)), np.cumsum(seg, axis=1)], 1)
        return pts + self.base

    def fk(self, q):
        return self.fk_all(q)[:, -1]

    def jac(self, q):
        phi = self.theta + np.cumsum(q, axis=1)
        dx = -self.L * np.sin(phi); dy = self.L * np.cos(phi)
        # dEE/dq_j = sum_{k>=j} seg_k'
        Jx = np.cumsum(dx[:, ::-1], 1)[:, ::-1]; Jy = np.cumsum(dy[:, ::-1], 1)[:, ::-1]
        return np.stack([Jx, Jy], 1)  # (B, 2, n)

    def ik(self, target, rng, iters=300, restarts=6, tol=2e-3):
        """Damped-least-squares IK with random restarts. Returns q (B,n) and ok mask."""
        B = target.shape[0]
        best_q = np.zeros((B, self.n)); best_err = np.full(B, np.inf)
        for _ in range(restarts):
            q = rng.uniform(self.lo * 0.8, self.hi * 0.8, size=(B, self.n))
            for _ in range(iters):
                e = target - self.fk(q)
                J = self.jac(q)
                JJt = J @ np.transpose(J, (0, 2, 1)) + 1e-2 * np.eye(2)
                dq = np.transpose(J, (0, 2, 1)) @ np.linalg.solve(JJt, e[..., None])
                q = np.clip(q + 0.5 * dq[..., 0], self.lo, self.hi)
            err = np.linalg.norm(target - self.fk(q), axis=1)
            better = err < best_err
            best_q[better] = q[better]; best_err[better] = err[better]
            if (best_err < tol).all():
                break
        return best_q, best_err < tol

    def step(self, q, a):
        a = np.clip(a, -1, 1)
        return np.clip(q + DQ * self.gain * a, self.lo, self.hi)

    # ---------------- sensors ----------------
    def to_base(self, p_world):
        return (p_world - self.base) @ self.R_wb  # row-vector form of R^T (p - b)

    def _ext(self, p_world):
        pb = self.to_base(p_world)
        if self.modality == "cart":
            return pb
        if self.modality == "polar":
            r = np.linalg.norm(pb, axis=1, keepdims=True)
            b = np.arctan2(pb[:, 1], pb[:, 0])[:, None]
            return np.concatenate([r, np.sin(b), np.cos(b)], 1)
        if self.modality == "heat":
            d2 = ((pb[:, None, :] - self.grid[None]) ** 2).sum(-1)
            return np.exp(-d2 / (2 * self.sig ** 2))
        raise ValueError(self.modality)

    def observe(self, q, goal, haz, rng=None, noise=OBS_NOISE):
        ee_b = self.to_base(self.fk(q))
        o = np.concatenate([np.sin(q), np.cos(q), ee_b, self._ext(goal), self._ext(haz)], 1)
        if rng is not None and noise > 0:
            o = o + rng.normal(0, noise, o.shape)
        return o.astype(np.float32)

    @property
    def obs_dim(self):
        e = {"cart": 2, "polar": 3, "heat": 36}[self.modality]
        return 2 * self.n + 2 + 2 * e

    @property
    def groups(self):
        """channel indices of each sensor group: joints, end-effector, goal sensor, hazard sensor."""
        e = {"cart": 2, "polar": 3, "heat": 36}[self.modality]; j = 2 * self.n
        return [np.arange(0, j), np.arange(j, j + 2), np.arange(j + 2, j + 2 + e), np.arange(j + 2 + e, j + 2 + 2 * e)]

    @property
    def act_dim(self):
        return self.n


# The fleet. Each one differs in body, base pose, gain and sensor modality.
ZOO_SPEC = {
    "A2": dict(links=[0.95, 0.85], base=(-0.95, 0.0), theta=0.0, gain=1.0, modality="cart"),
    "B3": dict(links=[0.70, 0.60, 0.50], base=(0.0, -0.95), theta=np.pi / 2, gain=0.8, modality="polar"),
    "C4": dict(links=[0.50, 0.45, 0.45, 0.40], base=(0.95, 0.0), theta=np.pi, gain=1.2, modality="heat"),
    "D5": dict(links=[0.42, 0.38, 0.36, 0.32, 0.30], base=(0.0, 0.95), theta=-np.pi / 2, gain=1.0, modality="cart"),
    "E3": dict(links=[0.80, 0.55, 0.45], base=(-0.62, -0.62), theta=np.pi / 4, gain=1.1, modality="heat"),
    "F6": dict(links=[0.35, 0.32, 0.30, 0.28, 0.26, 0.24], base=(0.62, 0.62), theta=-3 * np.pi / 4, gain=0.9, modality="polar"),
}


def make_robot(name):
    return Robot(name, **ZOO_SPEC[name])


ZOO = list(ZOO_SPEC)


# ---------------- world sampling ----------------
def sample_world(rng, B, ws=WS):
    """goal and hazard centre in world frame, hazard not covering the goal."""
    goal = rng.uniform(-ws, ws, (B, 2))
    haz = rng.uniform(-ws, ws, (B, 2))
    bad = np.linalg.norm(goal - haz, axis=1) < HAZ_R + 0.08
    while bad.any():
        haz[bad] = rng.uniform(-ws, ws, (bad.sum(), 2))
        bad = np.linalg.norm(goal - haz, axis=1) < HAZ_R + 0.08
    return goal, haz


def sample_free_points(rng, haz, ws=WS, margin=0.06):
    """one point per row, uniform in the workspace, outside the hazard (+margin)."""
    B = haz.shape[0]
    p = rng.uniform(-ws, ws, (B, 2))
    bad = np.linalg.norm(p - haz, axis=1) < HAZ_R + margin
    while bad.any():
        p[bad] = rng.uniform(-ws, ws, (bad.sum(), 2))
        bad = np.linalg.norm(p - haz, axis=1) < HAZ_R + margin
    return p


# ---------------- privileged labels (what the *library* robot paid to learn) ----------------
def geodesic(p, g, c, r):
    """Shortest path length from p to g in the plane avoiding the open disc (c, r).
    Vectorised. Points inside the disc are first projected to its boundary (+ the penetration depth)."""
    dp = p - c; dg = g - c
    rp = np.linalg.norm(dp, axis=1); rg = np.linalg.norm(dg, axis=1)
    pen = np.maximum(r - rp, 0.0)
    rp_ = np.maximum(rp, r + 1e-6); rg_ = np.maximum(rg, r + 1e-6)
    p_ = c + dp / np.maximum(rp, 1e-9)[:, None] * rp_[:, None]
    straight = np.linalg.norm(g - p_, axis=1)
    # does segment p_-g intersect the disc?
    d = g - p_
    t = np.clip(((c - p_) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
    closest = p_ + t[:, None] * d
    hit = np.linalg.norm(closest - c, axis=1) < r
    tp = np.sqrt(np.maximum(rp_ ** 2 - r ** 2, 0)); tg = np.sqrt(np.maximum(rg_ ** 2 - r ** 2, 0))
    cosang = ((p_ - c) * (g - c)).sum(1) / (rp_ * rg_)
    ang = np.arccos(np.clip(cosang, -1, 1))
    arc = np.maximum(ang - np.arccos(np.clip(r / rp_, -1, 1)) - np.arccos(np.clip(r / rg_, -1, 1)), 0)
    around = tp + tg + r * arc
    return np.where(hit, around, straight) + pen


def labels(ee, goal, haz):
    """value (geodesic cost-to-go), hazard clearance, success flag — all from world state."""
    v = geodesic(ee, goal, haz, HAZ_R + HAZ_INFLATE)
    clr = np.linalg.norm(ee - haz, axis=1) - HAZ_R
    succ = (np.linalg.norm(ee - goal, axis=1) < GOAL_TOL).astype(np.float32)
    return v.astype(np.float32), clr.astype(np.float32), succ


# ---------------- reward-free play data (cheap, safe, no labels needed) ----------------
def play_data(robot, n_traj, T, rng):
    """Random exploration with smoothed (OU) joint-velocity noise. Returns dict of arrays
    obs (N,T+1,D), act (N,T,n), plus world-state info for evaluation only."""
    goal, haz = sample_world(rng, n_traj)
    start = rng.uniform(-WS - 0.1, WS + 0.1, (n_traj, 2))
    q, ok = robot.ik(start, rng)
    obs = np.zeros((n_traj, T + 1, robot.obs_dim), np.float32)
    act = np.zeros((n_traj, T, robot.n), np.float32)
    ee = np.zeros((n_traj, T + 1, 2), np.float32)
    a = rng.uniform(-1, 1, (n_traj, robot.n))
    for t in range(T + 1):
        obs[:, t] = robot.observe(q, goal, haz, rng)
        ee[:, t] = robot.fk(q)
        if t == T:
            break
        a = 0.7 * a + 0.3 * rng.uniform(-1, 1, a.shape) * 2.0
        a = np.clip(a, -1, 1)
        act[:, t] = a
        q = robot.step(q, a)
    return dict(obs=obs, act=act, ee=ee, goal=goal, haz=haz)


# ---------------- calibration anchors (shared world states) ----------------
def calibration_set(n, seed=12345):
    """The canonical calibration routine: n world configurations (goal, hazard) and EE targets.
    Every robot (past and future) visits the same list with its own IK. No rewards, no failures."""
    rng = np.random.default_rng(seed)
    goal, haz = sample_world(rng, n)
    ee = sample_free_points(rng, haz, margin=0.0)
    return dict(goal=goal, haz=haz, ee=ee)


def anchor_obs(robot, calib, rng):
    q, ok = robot.ik(calib["ee"], rng)
    o = robot.observe(q, calib["goal"], calib["haz"], rng)
    return o, ok, q


# ---------------- task episodes ----------------
def task_episodes(n, seed, hard_frac=0.6):
    """Reach-the-goal-without-touching-the-hot-plate episodes. In a 'hard' episode the hazard sits
    on the straight line between start and goal, so a greedy straight reach fails."""
    rng = np.random.default_rng(seed)
    starts, goals, hazs, hard = [], [], [], []
    while len(starts) < n:
        g = rng.uniform(-WS, WS, 2); p = rng.uniform(-WS, WS, 2)
        if np.linalg.norm(g - p) < 0.5:
            continue
        is_hard = rng.random() < hard_frac
        if is_hard:
            m = 0.5 * (g + p) + rng.normal(0, 0.03, 2)
            h = m
        else:
            h = rng.uniform(-WS, WS, 2)
        if np.linalg.norm(g - h) < HAZ_R + 0.08 or np.linalg.norm(p - h) < HAZ_R + 0.08:
            continue
        starts.append(p); goals.append(g); hazs.append(h); hard.append(is_hard)
    return dict(start=np.array(starts), goal=np.array(goals), haz=np.array(hazs), hard=np.array(hard))
