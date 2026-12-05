"""Keys: maps between the latent spaces of two robots' world models, fitted on paired anchors.

All maps are written donor -> recipient:   z_recipient ~= key(z_donor).

* procrustes  : Plato's-Key map. One orthogonal rotation R + one global scale s, closed form:
                key(z) = mu_r + s * R (z - mu_d),  R = U V^T from SVD of Zr~^T Zd~,
                s = ||Zr~||_F / ||Zd~||_F   (norm-ratio scale).
* ridge       : affine least squares with an L2 penalty chosen by 5-fold CV on the anchors.
* mlp         : a small MLP adapter trained by gradient descent on the anchors (the "learned stitching" baseline).
* random_rot  : control. Same means and scale, a random orthogonal R.
* shuffled    : control. Procrustes fitted on anchors whose pairing was permuted.
* gpa         : generalised Procrustes over many robots -> one universal frame (the keyring).
"""
from __future__ import annotations
import numpy as np


class AffineKey:
    def __init__(self, W, b, kind):
        self.W, self.b, self.kind = W, b, kind  # z_r = z_d @ W + b

    def __call__(self, z):
        return z @ self.W + self.b

    def inverse(self):
        Wi = np.linalg.pinv(self.W)
        return AffineKey(Wi, -self.b @ Wi, self.kind + "_inv")


def procrustes(Zd, Zr):
    mud, mur = Zd.mean(0), Zr.mean(0)
    A, B = Zd - mud, Zr - mur
    U, S, Vt = np.linalg.svd(A.T @ B, full_matrices=False)  # (dd x dr)
    R = U @ Vt                                              # z_d-row @ R  -> recipient frame
    s = np.linalg.norm(B) / max(np.linalg.norm(A), 1e-12)
    W = s * R
    return AffineKey(W, mur - mud @ W, "procrustes")


def random_rotation(Zd, Zr, rng):
    mud, mur = Zd.mean(0), Zr.mean(0)
    dd, dr = Zd.shape[1], Zr.shape[1]
    Q, _ = np.linalg.qr(rng.normal(size=(max(dd, dr), max(dd, dr))))
    R = Q[:dd, :dr]
    s = np.linalg.norm(Zr - mur) / max(np.linalg.norm(Zd - mud), 1e-12)
    W = s * R
    return AffineKey(W, mur - mud @ W, "random_rot")


def shuffled(Zd, Zr, rng):
    k = procrustes(Zd, Zr[rng.permutation(len(Zr))])
    k.kind = "shuffled"
    return k


def ridge(Zd, Zr, lams=(1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100), folds=5, seed=0):
    n = len(Zd)
    X = np.concatenate([Zd, np.ones((n, 1))], 1)

    def fit(Xa, Ya, lam):
        reg = lam * np.eye(Xa.shape[1]); reg[-1, -1] = 0
        return np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ Ya)

    best = lams[0]
    if n >= 2 * folds:
        idx = np.random.default_rng(seed).permutation(n); parts = np.array_split(idx, folds)
        errs = []
        for lam in lams:
            e = 0.0
            for p in parts:
                tr = np.setdiff1d(idx, p)
                Wb = fit(X[tr], Zr[tr], lam); e += ((X[p] @ Wb - Zr[p]) ** 2).sum()
            errs.append(e)
        best = lams[int(np.argmin(errs))]
    else:
        best = 1.0
    Wb = fit(X, Zr, best)
    k = AffineKey(Wb[:-1], Wb[-1], "ridge"); k.lam = best
    return k


class MLPKey:
    kind = "mlp"

    def __init__(self, Zd, Zr, hid=128, steps=2000, seed=0):
        import torch, torch.nn as nn
        torch.manual_seed(seed)
        self.mud, self.sdd = Zd.mean(0), Zd.std(0) + 1e-6
        self.mur, self.sdr = Zr.mean(0), Zr.std(0) + 1e-6
        X = torch.as_tensor((Zd - self.mud) / self.sdd, dtype=torch.float32)
        Y = torch.as_tensor((Zr - self.mur) / self.sdr, dtype=torch.float32)
        self.net = nn.Sequential(nn.Linear(X.shape[1], hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, Y.shape[1]))
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(steps):
            loss = ((self.net(X) - Y) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        self.torch = torch

    def __call__(self, z):
        with self.torch.no_grad():
            y = self.net(self.torch.as_tensor((z - self.mud) / self.sdd, dtype=self.torch.float32)).numpy()
        return y * self.sdr + self.mur


def fit_key(kind, Zd, Zr, rng=None):
    rng = rng or np.random.default_rng(0)
    if kind == "procrustes":
        return procrustes(Zd, Zr)
    if kind == "ridge":
        return ridge(Zd, Zr)
    if kind == "mlp":
        return MLPKey(Zd, Zr)
    if kind == "random_rot":
        return random_rotation(Zd, Zr, rng)
    if kind == "shuffled":
        return shuffled(Zd, Zr, rng)
    raise ValueError(kind)


def gpa(Zs, iters=20):
    """Generalised Procrustes analysis. Zs: list of (K, d) anchor-latent matrices (same anchors, same d).
    Returns (keys into the universal frame, consensus anchors)."""
    cent = [Z - Z.mean(0) for Z in Zs]
    cent = [C / np.linalg.norm(C) for C in cent]
    M = cent[0].copy()
    for _ in range(iters):
        rots = []
        for C in cent:
            U, _, Vt = np.linalg.svd(C.T @ M, full_matrices=False)
            rots.append(C @ (U @ Vt))
        M_new = np.mean(rots, 0); M_new /= np.linalg.norm(M_new)
        if np.linalg.norm(M_new - M) < 1e-8:
            M = M_new; break
        M = M_new
    keys = [procrustes(Z, M) for Z in Zs]
    return keys, M


def key_residual(key, Zd, Zr):
    """Held-out anchor alignment error, normalised by the recipient's spread (0 = perfect, ~1.4 = random)."""
    P = key(Zd)
    return float(np.linalg.norm(P - Zr) / np.linalg.norm(Zr - Zr.mean(0)))
