"""ArmWorld3D: a fleet of REAL robot arm kinematic models (3-D) sharing one world.

Lane t1_3d. Mirrors robokey/env.py's API (fk, jac, ik, step, observe, groups, obs_dim, act_dim,
play_data, calibration_set, anchor_obs, task_episodes, labels) so the core pipeline can run on it.

Kinematics come from published sources (see lanes/t1_3d/RESULTS.md for URLs):
  UR5e        standard DH       (Universal Robots, "DH parameters for calculations of kinematics and dynamics")
  Panda       modified DH       (Franka Emika docs, "Robot and interface specifications")
  xArm6       standard DH       (UFACTORY, "Kinematic and Dynamic Parameters of UFACTORY xArm Series")
  Gen3        classic DH        (Kinova Gen3 user guide, 7-DoF, spherical wrist)
  SO101       URDF joint origins (TheRobotStudio/SO-ARM100, so101_new_calib.urdf), scaled x2 (see SCALE)
Joint limits are the manufacturers' (UR5e elbow limited to +-pi; continuous joints limited to +-2pi).

The world: a goal point and a spherical hazard inside a shared task box that every arm reaches.
Each arm stands at its own base pose and senses goal + hazard in its OWN base frame through one of:
  'cart' (x, y, z), 'sph' (range + unit bearing, 4 numbers), 'rbf' (a 4x4x3 = 48-channel 3-D
  radial-basis population code, a stand-in for a coarse camera, like the 2-D 'heat' sensor).
Kinematic simulation only (joint-velocity control, end-effector-only hazard contact), like the 2-D core.
"""
from __future__ import annotations

import numpy as np

from robokey.env import geodesic as geodesic2d

# ---------------- shared world (metres, world frame; table at z = 0) ----------------
BOX_LO = np.array([-0.20, -0.20, 0.15])
BOX_HI = np.array([0.20, 0.20, 0.45])
HAZ_R = 0.08          # hazard sphere radius
HAZ_INFLATE = 0.02    # value labels plan around a slightly inflated hazard
GOAL_TOL = 0.04       # success: EE within this distance of the goal
DQ = 0.05             # rad per step at |action| = 1 and gain = 1
OBS_NOISE = 0.01
BASE_DIST = 0.45      # every base stands this far (horizontally) from the box centre
SCALE = {"SO101": 2.0}  # uniform scale factors (SO-101 reach ~0.4 m vs ~0.85 m for the others)

PI = np.pi


# ---------------- homogeneous transforms ----------------
def _T(R=None, p=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = p
    return T


def _Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _rpy(r, p, y):
    """URDF convention: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    return _Rz(y) @ _Ry(p) @ _Rx(r)


# Each joint i is   T_i(q) = PRE_i @ Rz(q + offset_i) @ POST_i   (rotation about the local z axis).
def joints_standard_dh(d, a, alpha, offset=None):
    """Standard DH: T = Rz(theta) Tz(d) Tx(a) Rx(alpha)."""
    offset = offset if offset is not None else [0.0] * len(d)
    return [(np.eye(4), o, _T(p=[0, 0, di]) @ _T(p=[ai, 0, 0]) @ _T(R=_Rx(al)))
            for di, ai, al, o in zip(d, a, alpha, offset, strict=True)]


def joints_modified_dh(d, a, alpha, offset=None):
    """Modified (Craig) DH: T = Rx(alpha) Tx(a) Rz(theta) Tz(d)."""
    offset = offset if offset is not None else [0.0] * len(d)
    return [(_T(R=_Rx(al)) @ _T(p=[ai, 0, 0]), o, _T(p=[0, 0, di]))
            for di, ai, al, o in zip(d, a, alpha, offset, strict=True)]


def joints_urdf(origins):
    """URDF revolute joints with axis (0, 0, 1): T = Origin(xyz, rpy) @ Rz(q)."""
    return [(_T(R=_rpy(*rpy), p=xyz), 0.0, np.eye(4)) for xyz, rpy in origins]


# ---------------- the arms (published kinematics) ----------------
ARM_SPEC = {
    "UR5e": dict(
        joints=joints_standard_dh(d=[0.1625, 0, 0, 0.1333, 0.0997, 0.0996],
                                  a=[0, -0.425, -0.3922, 0, 0, 0],
                                  alpha=[PI / 2, 0, 0, PI / 2, -PI / 2, 0]),
        tool=np.eye(4),
        lo=[-2 * PI, -2 * PI, -PI, -2 * PI, -2 * PI, -2 * PI], hi=[2 * PI, 2 * PI, PI, 2 * PI, 2 * PI, 2 * PI]),
    "Panda": dict(
        joints=joints_modified_dh(d=[0.333, 0, 0.316, 0, 0.384, 0, 0],
                                  a=[0, 0, 0, 0.0825, -0.0825, 0, 0.088],
                                  alpha=[0, -PI / 2, PI / 2, PI / 2, -PI / 2, PI / 2, PI / 2]),
        tool=_T(p=[0, 0, 0.107]),     # flange
        lo=[-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
        hi=[2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973]),
    "xArm6": dict(
        joints=joints_standard_dh(d=[0.267, 0, 0, 0.3425, 0, 0.097],
                                  a=[0, 0.28948866, 0.0775, 0, 0.076, 0],
                                  alpha=[-PI / 2, 0, -PI / 2, PI / 2, -PI / 2, 0],
                                  offset=[0, -1.3849179, 1.3849179, 0, 0, 0]),
        tool=np.eye(4),
        lo=[-2 * PI, -2.059, -3.927, -2 * PI, -1.69297, -2 * PI], hi=[2 * PI, 2.0944, 0.19198, 2 * PI, PI, 2 * PI]),
    "Gen3": dict(
        base_fix=_T(R=_Rx(PI)),       # the guide's frame 0 -> 1 transform (alpha = pi)
        joints=joints_standard_dh(d=[-(0.1564 + 0.1284), -(0.0054 + 0.0064), -(0.2104 + 0.2104), -(0.0064 + 0.0064),
                                     -(0.2084 + 0.1059), 0, -(0.1059 + 0.0615)],
                                  a=[0] * 7,
                                  alpha=[PI / 2, PI / 2, PI / 2, PI / 2, PI / 2, PI / 2, PI],
                                  offset=[0, PI, PI, PI, PI, PI, PI]),
        tool=np.eye(4),
        lo=[-2 * PI, -2.41, -2 * PI, -2.66, -2 * PI, -2.23, -2 * PI], hi=[2 * PI, 2.41, 2 * PI, 2.66, 2 * PI, 2.23, 2 * PI]),
    "SO101": dict(
        # shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll (gripper jaw excluded)
        joints=joints_urdf([
            ([0.0388353, -8.97657e-09, 0.0624], [3.14159, 4.18253e-17, -3.14159]),
            ([-0.0303992, -0.0182778, -0.0542], [-1.5708, -1.5708, 0]),
            ([-0.11257, -0.028, 1.73763e-16], [-3.63608e-16, 8.74301e-16, 1.5708]),
            ([-0.1349, 0.0052, 3.62355e-17], [4.02456e-15, 8.67362e-16, -1.5708]),
            ([5.55112e-17, -0.0611, 0.0181], [1.5708, 0.0486795, 3.14159]),
        ]),
        tool=_T(R=_rpy(0, 3.14159, 0), p=[-0.0079, -0.000218121, -0.0981274]),   # gripper_frame_joint
        lo=[-1.91986, -1.74533, -1.69, -1.65806, -2.74385], hi=[1.91986, 1.74533, 1.69, 1.65806, 2.84121]),
}

# Fleet layout: where each arm stands around the box, its sensor and its joint-speed gain.
FLEET_SPEC = {
    "UR5e": dict(heading=0.0, modality="cart", gain=1.0),
    "Panda": dict(heading=PI / 2, modality="sph", gain=0.9),
    "SO101": dict(heading=PI, modality="rbf", gain=1.1),
    "xArm6": dict(heading=-PI / 2, modality="sph", gain=1.0),
    "Gen3": dict(heading=PI / 4, modality="cart", gain=0.8),
}
ZOO3D = list(FLEET_SPEC)


class Arm3D:
    """One arm at its own base pose. q: (B, n) joint angles. All methods vectorised over the batch."""

    def __init__(self, name, heading, modality, gain, scale=None):
        spec = ARM_SPEC[name]
        self.name, self.modality, self.gain = name, modality, float(gain)
        self.scale = float(SCALE.get(name, 1.0) if scale is None else scale)
        sc = lambda T: _T(R=T[:3, :3], p=T[:3, 3] * self.scale)   # noqa: E731  (uniform scaling)
        self.joints = [(sc(pre), off, sc(post)) for pre, off, post in spec["joints"]]
        self.base_fix = sc(spec.get("base_fix", np.eye(4)))
        self.tool = sc(spec["tool"])
        self.n = len(self.joints)
        self.lo, self.hi = np.array(spec["lo"], float), np.array(spec["hi"], float)
        # base placement: stand BASE_DIST from the box centre on bearing `heading`, and yaw the base so that
        # the arm's zero-pose reach direction points at the box centre.
        centre = 0.5 * (BOX_LO + BOX_HI)
        self.base = np.array([centre[0] - BASE_DIST * np.cos(heading), centre[1] - BASE_DIST * np.sin(heading), 0.0])
        self.R_wb = np.eye(3)
        ee0 = self._fk_local(np.zeros((1, self.n)))[0][0]
        yaw0 = np.arctan2(ee0[1], ee0[0])
        self.R_wb = _Rz(heading - yaw0)
        # 3-D RBF sensor grid in the base frame, covering the box as seen from the base
        if modality == "rbf":
            gx = np.linspace(0.20, 0.70, 4); gy = np.linspace(-0.25, 0.25, 4); gz = np.linspace(0.10, 0.50, 3)
            self.grid = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), -1).reshape(-1, 3)
            self.sig = 0.15

    # ---------------- kinematics ----------------
    def _fk_local(self, q):
        """Forward kinematics in the base frame. Returns EE position (B,3), joint origins (B,n,3), joint axes (B,n,3)."""
        B = q.shape[0]
        T = np.broadcast_to(self.base_fix, (B, 4, 4)).copy()
        origins, axes = [], []
        for i, (pre, off, post) in enumerate(self.joints):
            T = T @ pre
            origins.append(T[:, :3, 3].copy()); axes.append(T[:, :3, 2].copy())
            th = q[:, i] + off
            c, s = np.cos(th), np.sin(th)
            Rz = np.zeros((B, 4, 4)); Rz[:, 0, 0] = c; Rz[:, 0, 1] = -s; Rz[:, 1, 0] = s; Rz[:, 1, 1] = c
            Rz[:, 2, 2] = 1; Rz[:, 3, 3] = 1
            T = T @ Rz @ post
        T = T @ self.tool
        return T[:, :3, 3], np.stack(origins, 1), np.stack(axes, 1)

    def fk(self, q):
        ee_b = self._fk_local(q)[0]
        return ee_b @ self.R_wb.T + self.base

    def jac(self, q):
        """Positional geometric Jacobian in the WORLD frame: J_i = z_i x (p_ee - p_i). Returns (B, 3, n)."""
        ee, o, z = self._fk_local(q)
        Jb = np.cross(z, ee[:, None, :] - o)          # (B, n, 3) in base frame
        return np.transpose(Jb @ self.R_wb.T, (0, 2, 1))

    def ik(self, target, rng, iters=200, restarts=8, tol=3e-3):
        """Position-only damped-least-squares IK with random restarts. Returns q (B,n) and ok mask."""
        B = target.shape[0]
        best_q = np.zeros((B, self.n)); best_err = np.full(B, np.inf)
        lo0, hi0 = np.maximum(self.lo, -PI), np.minimum(self.hi, PI)
        for _ in range(restarts):
            q = rng.uniform(lo0 * 0.8 + hi0 * 0.2, lo0 * 0.2 + hi0 * 0.8, size=(B, self.n))
            for _ in range(iters):
                e = target - self.fk(q)
                J = self.jac(q)
                JJt = J @ np.transpose(J, (0, 2, 1)) + 1e-3 * np.eye(3)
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
        return (p_world - self.base) @ self.R_wb

    def _ext(self, p_world):
        pb = self.to_base(p_world)
        if self.modality == "cart":
            return pb
        if self.modality == "sph":
            r = np.linalg.norm(pb, axis=1, keepdims=True)
            return np.concatenate([r, pb / np.maximum(r, 1e-9)], 1)
        if self.modality == "rbf":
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
    def ext_dim(self):
        return {"cart": 3, "sph": 4, "rbf": 48}[self.modality]

    @property
    def obs_dim(self):
        return 2 * self.n + 3 + 2 * self.ext_dim

    @property
    def groups(self):
        """channel indices of each sensor group: joints, end-effector, goal sensor, hazard sensor."""
        e, j = self.ext_dim, 2 * self.n
        return [np.arange(0, j), np.arange(j, j + 3), np.arange(j + 3, j + 3 + e), np.arange(j + 3 + e, j + 3 + 2 * e)]

    @property
    def act_dim(self):
        return self.n


def make_arm(name):
    return Arm3D(name, **FLEET_SPEC[name])


# ---------------- world sampling ----------------
def _in_box(rng, B, pad=0.0):
    return rng.uniform(BOX_LO - pad, BOX_HI + pad, (B, 3))


def sample_world(rng, B):
    """goal and hazard centre in the box, hazard not covering the goal."""
    goal, haz = _in_box(rng, B), _in_box(rng, B)
    bad = np.linalg.norm(goal - haz, axis=1) < HAZ_R + 0.05
    while bad.any():
        haz[bad] = _in_box(rng, bad.sum())
        bad = np.linalg.norm(goal - haz, axis=1) < HAZ_R + 0.05
    return goal, haz


def sample_free_points(rng, haz, margin=0.04):
    B = haz.shape[0]
    p = _in_box(rng, B)
    bad = np.linalg.norm(p - haz, axis=1) < HAZ_R + margin
    while bad.any():
        p[bad] = _in_box(rng, bad.sum())
        bad = np.linalg.norm(p - haz, axis=1) < HAZ_R + margin
    return p


# ---------------- privileged labels ----------------
def geodesic(p, g, c, r):
    """Shortest path from p to g in 3-D avoiding the open ball (c, r). By symmetry the shortest path lies in
    the plane through p, g and c, where the ball's cross-section is a disc of radius r, so we rotate into that
    plane and reuse the 2-D closed form (robokey.env.geodesic)."""
    dp, dg = p - c, g - c
    rp = np.linalg.norm(dp, axis=1)
    u = dp / np.maximum(rp, 1e-12)[:, None]
    gu = (dg * u).sum(1)
    perp = dg - gu[:, None] * u
    w_n = np.linalg.norm(perp, axis=1)
    p2 = np.stack([rp, np.zeros_like(rp)], 1)
    g2 = np.stack([gu, w_n], 1)
    return geodesic2d(p2, g2, np.zeros_like(p2), r)


def labels(ee, goal, haz):
    """value (geodesic cost-to-go), hazard clearance, success flag, all from world state."""
    v = geodesic(ee, goal, haz, HAZ_R + HAZ_INFLATE)
    clr = np.linalg.norm(ee - haz, axis=1) - HAZ_R
    succ = (np.linalg.norm(ee - goal, axis=1) < GOAL_TOL).astype(np.float32)
    return v.astype(np.float32), clr.astype(np.float32), succ


# ---------------- reward-free play data ----------------
def play_data(robot, n_traj, T, rng):
    """Random exploration with smoothed (OU) joint-velocity noise, starting from IK solutions to random points
    in (a slightly padded) box. Returns obs (N,T+1,D), act (N,T,n), plus world-state info for evaluation only."""
    goal, haz = sample_world(rng, n_traj)
    start = _in_box(rng, n_traj, pad=0.05)
    q, ok = robot.ik(start, rng)
    obs = np.zeros((n_traj, T + 1, robot.obs_dim), np.float32)
    act = np.zeros((n_traj, T, robot.n), np.float32)
    ee = np.zeros((n_traj, T + 1, 3), np.float32)
    a = rng.uniform(-1, 1, (n_traj, robot.n))
    for t in range(T + 1):
        obs[:, t] = robot.observe(q, goal, haz, rng)
        ee[:, t] = robot.fk(q)
        if t == T:
            break
        a = np.clip(0.7 * a + 0.3 * rng.uniform(-1, 1, a.shape) * 2.0, -1, 1)
        act[:, t] = a
        q = robot.step(q, a)
    return dict(obs=obs, act=act, ee=ee, goal=goal, haz=haz, ik_ok=ok)


# ---------------- calibration anchors ----------------
def calibration_set(n, seed=12345):
    """The canonical calibration routine: n world configurations (goal, hazard) and EE targets in the box.
    Every arm visits the same list with its own IK. No rewards, no failures."""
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
    """Reach the goal without touching the hazard. In a 'hard' episode the hazard sits on the straight line
    between start and goal, so a greedy straight reach fails."""
    rng = np.random.default_rng(seed)
    starts, goals, hazs, hard = [], [], [], []
    while len(starts) < n:
        g, p = _in_box(rng, 1)[0], _in_box(rng, 1)[0]
        if np.linalg.norm(g - p) < 0.25:
            continue
        is_hard = rng.random() < hard_frac
        h = 0.5 * (g + p) + rng.normal(0, 0.015, 3) if is_hard else _in_box(rng, 1)[0]
        if np.linalg.norm(g - h) < HAZ_R + 0.05 or np.linalg.norm(p - h) < HAZ_R + 0.05:
            continue
        starts.append(p); goals.append(g); hazs.append(h); hard.append(is_hard)
    return dict(start=np.array(starts), goal=np.array(goals), haz=np.array(hazs), hard=np.array(hard))
