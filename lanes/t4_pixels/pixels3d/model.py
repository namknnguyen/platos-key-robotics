"""Extend the planar T4 image model to accept a three-coordinate end effector."""

import torch
from lanes.t4_pixels.pixel_wm import PixelWorldModel

from robokey.wm import mlp


class PixelWorldModel3D(PixelWorldModel):
    def __init__(self, joints):
        super().__init__(joints)
        self.obs_dim += 1
        self.zw = 9
        self.streams = 3
        self.enc_ee = mlp(3, 64, 3)
        self.dec_ee = mlp(3, 64, 3)
        self.enc_b = mlp(self.split, 128, self.zdim - self.zw)
        self.dec_b = mlp(self.zdim - self.zw, 128, self.split)
        self.register_buffer("o_mu", torch.zeros(self.obs_dim))
        self.register_buffer("o_sd", torch.ones(self.obs_dim))

    def encode(self, observations):
        normalized = (observations - self.o_mu) / self.o_sd
        start = self.split
        rgb = start + 3
        return torch.cat(
            [
                self.enc_ee(normalized[..., start:rgb]),
                self.enc_ext(normalized[..., rgb:]),
                self.enc_b(normalized[..., :start]),
            ],
            dim=-1,
        )

    @torch.no_grad()
    def fit_normalization(self, observations):
        flattened = observations.reshape(-1, self.obs_dim)
        start = self.split + 3
        proprio, rgb = flattened[:, :start], flattened[:, start:].reshape(-1, 3)
        self.o_mu.copy_(torch.cat((proprio.mean(0), rgb.mean(0).repeat(1024))))
        self.o_sd.copy_(torch.cat((proprio.std(0), rgb.std(0).repeat(1024))) + 1e-3)

    def group_errors(self, prediction, target):
        errors = (prediction - target).square()
        groups = errors.split((self.split, 3, self.obs_dim - self.split - 3), dim=-1)
        return torch.stack([group.mean(-1) for group in groups], dim=-1)
