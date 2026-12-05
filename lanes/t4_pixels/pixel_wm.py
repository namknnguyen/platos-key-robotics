"""Reward-free pixel world model adapted from the repository's robokey/wm.py."""
import numpy as np
import torch
from torch import nn

from robokey.wm import WorldModel


class ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.SiLU(),
        )
        self.readout = nn.Linear(32 * 4 * 4, 6)

    def forward(self, pixels):
        images = pixels.reshape(-1, 32, 32, 3).permute(0, 3, 1, 2)
        features = self.conv(images).flatten(1)
        return self.readout(features).reshape(*pixels.shape[:-1], 6)


class PixelWorldModel(WorldModel):
    """First 2 latent coordinates encode EE, next 6 encode RGB, last 24 encode joints."""
    def __init__(self, joints):
        split = 2 * joints
        super().__init__(split + 2 + 32 * 32 * 3, joints, zdim=32, hid=128,
                         split=split, zw=8, streams=2)
        self.enc_ext = ImageEncoder()

    @torch.no_grad()
    def fit_normalization(self, observations):
        flat = observations.reshape(-1, self.obs_dim)
        start = self.split + 2
        proprio = flat[:, :start]
        rgb = flat[:, start:].reshape(-1, 3)
        self.o_mu.copy_(torch.cat((proprio.mean(0), rgb.mean(0).repeat(1024))))
        self.o_sd.copy_(torch.cat((proprio.std(0), rgb.std(0).repeat(1024))) + 1e-3)

    @torch.no_grad()
    def encode_np(self, observations, bs=256):
        encoded = []
        for start in range(0, len(observations), bs):
            batch = torch.as_tensor(observations[start:start + bs], device=self.o_mu.device,
                                    dtype=self.o_mu.dtype)
            encoded.append(self.encode(batch).cpu().numpy())
        return np.concatenate(encoded) if encoded else np.empty((0, self.zdim), np.float32)

    def group_errors(self, prediction, target):
        """Per-sample normalized MSE for joints, end effector and RGB."""
        error = (prediction - target).square()
        groups = error.split([self.split, 2, self.obs_dim - self.split - 2], dim=-1)
        return torch.stack([group.mean(dim=-1) for group in groups], dim=-1)


def covariance_penalty(z):
    centered = z - z.mean(0)
    covariance = centered.T @ centered / (len(z) - 1)
    identity = torch.eye(z.shape[-1], device=z.device, dtype=z.dtype)
    return (covariance - identity).square().sum() / z.shape[-1]


def train(model, observations, actions, calibration, config, progress):
    horizon = config["rollout"]
    steps = config["steps"]
    batch_size = config["batch_size"]
    device = observations.device
    rng = torch.Generator(device=device).manual_seed(config["seed"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    weight = model.enc_ext.conv[0].weight
    initial = weight.detach().clone()
    history = []
    model.train()
    offsets = torch.arange(horizon + 1, device=device)
    for step in range(1, steps + 1):
        episode = torch.randint(len(actions), (batch_size,), device=device, generator=rng)
        start = torch.randint(actions.size(1) - horizon + 1, (batch_size,), device=device, generator=rng)
        times = start[:, None] + offsets
        window = observations[episode[:, None], times]
        target = (window - model.o_mu) / model.o_sd
        z = model.encode(window[:, 0])
        rec = model.group_errors(model.dec(z), target[:, 0]).mean()
        with torch.no_grad():
            future = model.encode(window[:, 1:])
        predicted = z
        rollout = consistency = 0.0
        for k in range(horizon):
            predicted = model.step(predicted, actions[episode, times[:, k]])
            rollout += model.group_errors(model.dec(predicted), target[:, k + 1]).mean() / horizon
            consistency += (predicted - future[:, k]).square().mean() / horizon
        idx = torch.randint(len(calibration), (batch_size,), device=device, generator=rng)
        anchors = calibration[idx]
        anchor_z = model.encode(anchors)
        anchor_rec = model.group_errors(model.dec(anchor_z), (anchors - model.o_mu) / model.o_sd).mean()
        whitening = covariance_penalty(anchor_z[:, :model.zw]) + covariance_penalty(z[:, model.zw:])
        loss = rec + rollout + 0.5 * consistency + anchor_rec + whitening
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step == 1 or step % 100 == 0 or step == steps:
            row = {"step": step, "loss": loss.item(), "rec": rec.item(), "rollout": rollout.item(),
                   "consistency": consistency.item(), "calibration_rec": anchor_rec.item(),
                   "whitening": whitening.item(), "cnn_weight_delta": (weight - initial).abs().max().item()}
            if not all(np.isfinite(list(row.values()))):
                raise FloatingPointError(f"Nonfinite loss or parameter update at step {step}")
            if step == 1 and row["cnn_weight_delta"] == 0:
                raise RuntimeError("First optimizer step left CNN weights unchanged")
            progress(row)
            history.append(row)
    model.eval()
    return history


@torch.no_grad()
def evaluate(model, observations, actions):
    """Average over all common three-step windows, preserving the episode axis."""
    windows = actions.size(1) - 2
    initial = observations[:, :windows]
    current = (initial - model.o_mu) / model.o_sd
    z = model.encode(initial)
    scores = {}
    for horizon in range(4):
        targets = observations[:, horizon:horizon + windows]
        targets = (targets - model.o_mu) / model.o_sd
        for label, prediction in (("model", model.dec(z)), ("persistence", current)):
            scores[label, horizon] = model.group_errors(prediction, targets).mean(1).cpu().numpy()
        if horizon < 3:
            z = model.step(z, actions[:, horizon:horizon + windows])
    return scores
