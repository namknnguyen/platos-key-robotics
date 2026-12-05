"""Sanity checks for env3d (lane t1_3d). Prints facts; asserts the ones we rely on.

  1. zero-pose forward kinematics vs published reference positions (validates each DH / URDF table)
  2. Jacobian vs finite differences
  3. IK reachability of the shared task box for every arm (calibration + play starts)
  4. 3-D geodesic: equals the minimum over many planes through p and g (brute force), and never < straight line

    python lanes/t1_3d/check_env3d.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import env3d as E
from robokey.env import geodesic as g2d

np.set_printoptions(precision=4, suppress=True)
ok_all = True

# 1. zero-pose FK in each arm's own base frame (unscaled, no tool for UR5e/xArm6) vs published values
REF = {
    "UR5e": [-0.8172, -0.2329, 0.0628],   # UR: a2+a3 along -x, d4+d6 along -y, d1-d5 up
    "Panda": [0.088, 0.0, 0.926],         # Franka: flange at q=0 (0.333+0.316+0.384-0.107)
}
print("1. zero-pose FK (base frame, unscaled)")
for nm in E.ZOO3D:
    arm = E.Arm3D(nm, **E.FLEET_SPEC[nm], scale=1.0)
    ee0 = arm._fk_local(np.zeros((1, arm.n)))[0][0]
    ref = REF.get(nm)
    tag = ""
    if ref is not None:
        err = np.linalg.norm(ee0 - np.array(ref))
        tag = f"  ref {ref}  err {err * 1000:.1f} mm"
        ok_all &= err < 2e-3
    print(f"   {nm:6s} n={arm.n}  EE(q=0) = {ee0}{tag}")

# 2. Jacobian vs finite differences
print("2. Jacobian vs finite differences")
rng = np.random.default_rng(0)
for nm in E.ZOO3D:
    arm = E.make_arm(nm)
    q = rng.uniform(np.maximum(arm.lo, -2), np.minimum(arm.hi, 2), (5, arm.n))
    J = arm.jac(q)
    Jn = np.zeros_like(J)
    for i in range(arm.n):
        dq = np.zeros(arm.n); dq[i] = 1e-6
        Jn[:, :, i] = (arm.fk(q + dq) - arm.fk(q - dq)) / 2e-6
    err = np.abs(J - Jn).max()
    ok_all &= err < 1e-6
    print(f"   {nm:6s} max |J - J_fd| = {err:.2e}")

# 3. reachability of the box
print("3. IK reachability of the shared box (300 random points, plus the 8 corners)")
corners = np.array([[x, y, z] for x in (E.BOX_LO[0], E.BOX_HI[0]) for y in (E.BOX_LO[1], E.BOX_HI[1])
                    for z in (E.BOX_LO[2], E.BOX_HI[2])])
for nm in E.ZOO3D:
    arm = E.make_arm(nm)
    pts = np.concatenate([E._in_box(rng, 300), corners])
    q, ok = arm.ik(pts, rng)
    reach = np.linalg.norm(arm.fk(q) - pts, axis=1)
    print(f"   {nm:6s} scale {arm.scale:.1f}  base {arm.base}  sensor {arm.modality:4s}  obs_dim {arm.obs_dim:3d}"
          f"  IK ok {ok.mean() * 100:5.1f}%  corners ok {ok[-8:].sum()}/8  worst err {reach.max() * 1000:.1f} mm")
    ok_all &= ok.mean() > 0.97

# 4. geodesic in 3-D
print("4. 3-D geodesic vs brute force over planes through p and g")
errs, below = [], 0
for _ in range(200):
    c = rng.uniform(-0.1, 0.1, 3); r = 0.1
    while True:
        p, g = rng.uniform(-0.3, 0.3, 3), rng.uniform(-0.3, 0.3, 3)
        if np.linalg.norm(p - c) > r + 0.01 and np.linalg.norm(g - c) > r + 0.01:
            break
    a = E.geodesic(p[None], g[None], c[None], r)[0]
    below += a < np.linalg.norm(g - p) - 1e-9
    # brute force: rotate a plane about the p-g line; in each plane the obstacle is a disc
    d = (g - p) / np.linalg.norm(g - p)
    n0 = np.cross(d, [0.0, 0.0, 1.0]); n0 = n0 / np.linalg.norm(n0) if np.linalg.norm(n0) > 1e-6 else np.cross(d, [1.0, 0, 0])
    best = np.inf
    for ang in np.linspace(0, np.pi, 721):
        nrm = np.cos(ang) * n0 + np.sin(ang) * np.cross(d, n0)
        e1 = d; e2 = np.cross(nrm, e1)
        h = (c - p) @ nrm                       # distance of the centre from this plane
        if abs(h) >= r:                         # the ball does not cut this plane: straight line is free
            best = min(best, np.linalg.norm(g - p)); continue
        cc = p + (c - p) - h * nrm              # disc centre in the plane
        rr = np.sqrt(r * r - h * h)
        P2 = lambda x: np.array([(x - p) @ e1, (x - p) @ e2])  # noqa: E731
        best = min(best, g2d(P2(p)[None], P2(g)[None], P2(cc)[None], rr)[0])
    errs.append(abs(a - best))
print(f"   max |closed form - brute force| over 200 cases: {max(errs):.2e}; closed form below straight line: {below}")
ok_all &= max(errs) < 2e-3 and below == 0

print("ALL CHECKS PASS" if ok_all else "SOME CHECKS FAILED")
