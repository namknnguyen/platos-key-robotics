"""Unit tests of the key math on synthetic latents with a known ground-truth map."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from robokey.key import procrustes, ridge, random_rotation, shuffled, gpa, key_residual

rng = np.random.default_rng(0)
d, n = 8, 512
Zd = rng.normal(size=(n, d)) * rng.uniform(0.5, 2, d)
Q, _ = np.linalg.qr(rng.normal(size=(d, d))); s_true, b_true = 2.5, rng.normal(size=d)
Zr = 2.5 * Zd @ Q + b_true
k = procrustes(Zd, Zr)
e1 = np.abs(k(Zd) - Zr).max(); print(f"procrustes exact recovery: max abs err {e1:.2e}"); assert e1 < 1e-9
print(f"recovered scale {np.linalg.norm(k.W, 2):.6f} (true 2.5)")
kr = ridge(Zd, Zr); e2 = np.abs(kr(Zd) - Zr).max(); print(f"ridge recovery max abs err {e2:.2e}"); assert e2 < 1e-2
print(f"random rotation residual {key_residual(random_rotation(Zd, Zr, rng), Zd, Zr):.3f}  shuffled residual {key_residual(shuffled(Zd, Zr, rng), Zd, Zr):.3f}  procrustes residual {key_residual(k, Zd, Zr):.2e}")
# semi-orthogonal map into a larger space
Q2, _ = np.linalg.qr(rng.normal(size=(12, 12))); Zr2 = Zd @ Q2[:d]
e3 = np.abs(procrustes(Zd, Zr2)(Zd) - Zr2).max(); print(f"semi-orthogonal 8->12 recovery {e3:.2e}"); assert e3 < 1e-9
# GPA: three rotated + scaled copies of the same anchors -> keys that agree
Zs = [Zd @ np.linalg.qr(rng.normal(size=(d, d)))[0] * c + rng.normal(size=d) for c in (1.0, 3.0, 0.2)]
keys, M = gpa(Zs)
spread = max(np.abs(keys[i](Zs[i]) - keys[0](Zs[0])).max() for i in range(3)); print(f"GPA member disagreement in universal frame {spread:.2e}"); assert spread < 1e-8
print("PASS")
