"""Per-robot latent world model trained only on reward-free play data.

enc: obs -> z,  dyn: (z, a) -> z' (residual),  dec: z -> obs.
Loss = reconstruction + K-step latent rollout (decoded obs + latent consistency)
       + optional *isotropy* term ||Cov(z) - I||^2 / d  (the "key-ready" recipe: whitened latents).
"""
from __future__ import annotations
import time
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)


def mlp(i, h, o, n=2):
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h), nn.SiLU()]; d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class WorldModel(nn.Module):
    """If `split` is given (n_joint_dims), the latent is factorised:
         z = [z_w | z_b],  z_w = enc_w(task-space + exteroceptive channels),  z_b = enc_b(joint channels).
       z_w is the part that gets keyed across robots; z_b (the body) is never transferred."""

    def __init__(self, obs_dim, act_dim, zdim=32, hid=256, split=None, zw=8, streams=0):
        super().__init__()
        self.obs_dim, self.act_dim, self.zdim, self.split, self.zw = obs_dim, act_dim, zdim, split, (zw if split else zdim)
        self.streams = streams  # >0: per-stream world encoders; first `streams` latent dims encode the EE stream only
        if split and streams:
            self.enc_ee = mlp(2, hid // 2, streams)
            self.enc_ext = mlp(obs_dim - split - 2, hid, zw - streams)
            self.dec_ee = mlp(streams, hid // 2, 2)
            self.dec_ext = mlp(zw - streams, hid, obs_dim - split - 2)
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
            sp = self.split
            return torch.cat([self.enc_ee(on[..., sp:sp + 2]), self.enc_ext(on[..., sp + 2:]), self.enc_b(on[..., :sp])], -1)
        if self.split:
            # z = [z_w | z_b]
            return torch.cat([self.enc_w(on[..., self.split:]), self.enc_b(on[..., :self.split])], -1)
        return self.enc(on)

    def dec(self, z):  # -> normalised obs, in the original channel order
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
        out = [self.encode(torch.as_tensor(o[i:i + bs], device=next(self.parameters()).device)).cpu().numpy() for i in range(0, len(o), bs)]
        return np.concatenate(out, 0)

    @torch.no_grad()
    def encode_w_np(self, o):
        return self.encode_np(o)[:, :self.zw]


def isotropy_loss(z):
    zc = z - z.mean(0, keepdim=True)
    C = zc.T @ zc / (z.shape[0] - 1)
    I = torch.eye(z.shape[1], device=z.device)
    return ((C - I) ** 2).sum() / z.shape[1]


def train_world_model(data, act_dim, zdim=32, iso=1.0, steps=4000, bs=512, K=3, lr=1e-3, seed=0, log=None, split=None, zw=8, groups=None, calib_obs=None, streams=0):
    """data: dict(obs (N,T+1,D), act (N,T,n)). Returns trained model and a dict of final losses.
    groups: optional list of channel-index arrays (one per sensor group). If given, the reconstruction
    loss is the mean over groups of each group's MSE, so a 72-channel heat-map does not drown out a
    2-channel end-effector reading (the "sensor-group-balanced" part of the key-ready recipe).
    calib_obs: optional (M, D) observations of the robot visiting the standard calibration states.
    If given, the isotropy (whitening) term for the world latent is computed on these states, so every
    robot whitens under the SAME reference distribution of world states ("calibration whitening"),
    and they are also reconstructed (self-supervised; no labels)."""
    torch.manual_seed(seed); np.random.seed(seed)
    obs = torch.as_tensor(data["obs"], device="cuda"); act = torch.as_tensor(data["act"], device="cuda")
    N, T1, D = obs.shape; T = T1 - 1
    m = WorldModel(D, act_dim, zdim, split=split, zw=zw, streams=streams).cuda()
    flat = obs.reshape(-1, D)
    m.o_mu.copy_(flat.mean(0)); m.o_sd.copy_(flat.std(0) + 1e-3)
    on = (obs - m.o_mu) / m.o_sd
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    t0 = time.time(); hist = []
    if groups is None:
        groups = [np.arange(D)]
    gidx = [torch.as_tensor(g, device="cuda") for g in groups]
    if calib_obs is not None:
        cal = torch.as_tensor(calib_obs, device="cuda"); cal_n = (cal - m.o_mu) / m.o_sd

    def mse(a, b):
        return sum(((a[..., g] - b[..., g]) ** 2).mean() for g in gidx) / len(gidx)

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


@torch.no_grad()
def eval_world_model(m, data):
    """1-step and 3-step decoded-observation MSE (normalised units) on held-out play data."""
    obs = torch.as_tensor(data["obs"], device="cuda"); act = torch.as_tensor(data["act"], device="cuda")
    on = (obs - m.o_mu) / m.o_sd
    z = m.encode(obs[:, 0])
    out = {"rec_mse": float(((m.dec(z) - on[:, 0]) ** 2).mean())}
    for k in range(1, 4):
        z = m.step(z, act[:, k - 1])
        out[f"pred{k}_mse"] = float(((m.dec(z) - on[:, k]) ** 2).mean())
    return out
