"""World model for 3-D arms (lane t1_3d). A COPY of robokey/wm.py (WorldModel + train_world_model) with one change:

  * the end-effector stream has `ee_dim` channels (3 in 3-D) instead of the hard-coded 2. In robokey/wm.py the
    per-stream encoder reads on[..., sp:sp+2]; in 3-D that would drop the EE's z coordinate.

Everything else (losses, calibration whitening, sensor-group balancing) is unchanged. Core file untouched.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn

from robokey.wm import eval_world_model, isotropy_loss, mlp  # noqa: F401  (re-exported, unchanged)


class WorldModel3D(nn.Module):
    def __init__(self, obs_dim, act_dim, zdim=32, hid=256, split=None, zw=12, streams=0, ee_dim=3):
        super().__init__()
        self.obs_dim, self.act_dim, self.zdim, self.split, self.zw = obs_dim, act_dim, zdim, split, (zw if split else zdim)
        self.streams, self.ee_dim = streams, ee_dim
        if split and streams:
            self.enc_ee = mlp(ee_dim, hid // 2, streams)
            self.enc_ext = mlp(obs_dim - split - ee_dim, hid, zw - streams)
            self.dec_ee = mlp(streams, hid // 2, ee_dim)
            self.dec_ext = mlp(zw - streams, hid, obs_dim - split - ee_dim)
            self.enc_b = mlp(split, hid, zdim - zw)
            self.dec_b = mlp(zdim - zw, hid, split)
        elif split:
            self.enc_w = mlp(obs_dim - split, hid, zw)
            self.enc_b = mlp(split, hid, zdim - zw)
            self.dec_w = mlp(zw, hid, obs_dim - split)
            self.dec_b = mlp(zdim - zw, hid, split)
        else:
            self.enc = mlp(obs_dim, hid, zdim)
            self.dec_ = mlp(zdim, hid, obs_dim)
        self.dyn = mlp(zdim + act_dim, hid, zdim)
        self.register_buffer("o_mu", torch.zeros(obs_dim))
        self.register_buffer("o_sd", torch.ones(obs_dim))

    def encode(self, o):
        on = (o - self.o_mu) / self.o_sd
        if self.split and self.streams:
            sp, e = self.split, self.ee_dim
            return torch.cat([self.enc_ee(on[..., sp:sp + e]), self.enc_ext(on[..., sp + e:]), self.enc_b(on[..., :sp])], -1)
        if self.split:
            return torch.cat([self.enc_w(on[..., self.split:]), self.enc_b(on[..., :self.split])], -1)
        return self.enc(on)

    def dec(self, z):
        if self.split and self.streams:
            k = self.streams
            return torch.cat([self.dec_b(z[..., self.zw:]), self.dec_ee(z[..., :k]), self.dec_ext(z[..., k:self.zw])], -1)
        if self.split:
            return torch.cat([self.dec_b(z[..., self.zw:]), self.dec_w(z[..., :self.zw])], -1)
        return self.dec_(z)

    def step(self, z, a):
        return z + self.dyn(torch.cat([z, a], -1))

    @torch.no_grad()
    def encode_np(self, o, bs=8192):
        return np.concatenate([self.encode(torch.as_tensor(o[i:i + bs])).numpy() for i in range(0, len(o), bs)], 0)


def train_world_model(data, act_dim, zdim=32, iso=1.0, steps=3000, bs=512, K=3, lr=1e-3, seed=0, log=None,
                      split=None, zw=12, groups=None, calib_obs=None, streams=0, ee_dim=3):
    """Identical to robokey.wm.train_world_model except for WorldModel3D(ee_dim=...)."""
    torch.manual_seed(seed); np.random.seed(seed)
    obs = torch.as_tensor(data["obs"]); act = torch.as_tensor(data["act"])
    N, T1, D = obs.shape; T = T1 - 1
    m = WorldModel3D(D, act_dim, zdim, split=split, zw=zw, streams=streams, ee_dim=ee_dim)
    flat = obs.reshape(-1, D)
    m.o_mu.copy_(flat.mean(0)); m.o_sd.copy_(flat.std(0) + 1e-3)
    on = (obs - m.o_mu) / m.o_sd
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    t0 = time.time(); hist = []
    if groups is None:
        groups = [np.arange(D)]
    gidx = [torch.as_tensor(gg) for gg in groups]
    if calib_obs is not None:
        cal = torch.as_tensor(calib_obs); cal_n = (cal - m.o_mu) / m.o_sd

    def mse(a, b):
        return sum(((a[..., gg] - b[..., gg]) ** 2).mean() for gg in gidx) / len(gidx)

    for it in range(steps):
        i = torch.randint(0, N, (bs,), generator=g); t = torch.randint(0, T - K + 1, (bs,), generator=g)
        o0 = obs[i, t]
        z = m.encode(o0)
        rec = mse(m.dec(z), on[i, t])
        pred, cons = 0.0, 0.0
        zk = z
        for k in range(1, K + 1):
            zk = m.step(zk, act[i, t + k - 1])
            pred = pred + mse(m.dec(zk), on[i, t + k])
            with torch.no_grad():
                zt = m.encode(obs[i, t + k])
            cons = cons + ((zk - zt) ** 2).mean()
        loss = rec + pred / K + 0.5 * cons / K
        if calib_obs is not None:
            j = torch.randint(0, len(cal), (bs,), generator=g)
            zc = m.encode(cal[j])
            loss = loss + mse(m.dec(zc), cal_n[j])
            il = isotropy_loss(zc[:, :m.zw]) + (isotropy_loss(z[:, m.zw:]) if m.split else 0.0)
        else:
            il = isotropy_loss(z[:, :m.zw]) + (isotropy_loss(z[:, m.zw:]) if m.split else 0.0)
        if iso > 0:
            loss = loss + iso * il
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 500 == 0 or it == steps - 1:
            hist.append(dict(step=it, loss=float(loss), rec=float(rec), pred=float(pred / K), cons=float(cons / K), iso=float(il)))
            if log:
                log(hist[-1])
    m.eval()
    return m, dict(train_seconds=time.time() - t0, **hist[-1])
