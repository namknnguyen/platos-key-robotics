"""Real data for the film's key animation: world latents of two fleet robots (v2 recipe, seed 3, cached models)
on the same 512 key-fit calibration poses (seed 333), plus the closed-form Procrustes key between them.
usage: python3 showcase/film/latents.py A2 C4  ->  showcase/film/latents_A2_C4.npz"""
import sys, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from robokey.pipeline import build_robot
from robokey.env import calibration_set, anchor_obs

src, tgt = sys.argv[1], sys.argv[2]
cal = calibration_set(512, seed=333)
Z = {}
for nm in (src, tgt):
    R = build_robot(nm, 3, zdim=32, iso=1.0, steps=3000, cache_dir=os.path.join(ROOT, "runs", "_cache_main"),
                    split=True, zw=8, balanced=True, calib_white=True, streams=2)
    o, ok, _ = anchor_obs(R["robot"], cal, np.random.default_rng(1))
    Z[nm] = R["model"].encode_np(o)[:, :R["model"].zw]
A, B = Z[src], Z[tgt]
ma, mb = A.mean(0), B.mean(0); Ac, Bc = A - ma, B - mb
U, _, Vt = np.linalg.svd(Ac.T @ Bc); Rot = U @ Vt; s = np.linalg.norm(Bc) / np.linalg.norm(Ac)
pred = mb + s * Ac @ Rot
r2 = 1 - ((pred - B) ** 2).sum() / ((B - mb) ** 2).sum()
out = os.path.join(ROOT, "showcase", "film", f"latents_{src}_{tgt}.npz")
np.savez(out, A=A, B=B, R=Rot, s=s, ma=ma, mb=mb, goal=cal["goal"], haz=cal["haz"], ee=cal["ee"])
print(f"{src}->{tgt}: latent R² through the key {r2:.3f}; saved {out}")
