"""KeyRing: the pipeline stage.

  ring = KeyRing(calib_n=512)
  ring.export(name, world_model, robot, labelled_states)   # after training any robot: deposit its knowledge
  ring.build()                                              # GPA -> universal frame, pooled heads (value, clearance, success)
  key, report = ring.fit_new(world_model, robot)            # new robot: run calibration routine, closed-form key
  heads = ring.heads_for(key)                               # plug-in heads for the new robot's planner

The ring stores, per exported robot, only its anchor latents on the standard calibration routine and
its labelled world-latents. Nothing about the new robot's body is needed beyond running the same
calibration routine (its own IK to the same task-space poses).
"""
from __future__ import annotations
import time
import numpy as np
import torch

from .env import calibration_set, anchor_obs
from .key import gpa, procrustes, fit_key, key_residual
from .pipeline import train_head
from .control import KeyedHeads

CALIB_FIT_SEED = 333
CALIB_CHECK_SEED = 444


class KeyRing:
    def __init__(self, calib_n=512, head_steps=3000, seed=0):
        self.calib = calibration_set(calib_n, seed=CALIB_FIT_SEED)
        self.check = calibration_set(256, seed=CALIB_CHECK_SEED)
        self.members = {}
        self.head_steps, self.seed = head_steps, seed

    def _anchors(self, model, robot, calib, seed):
        o, ok, _ = anchor_obs(robot, calib, np.random.default_rng(seed))
        return model.encode_np(o)[:, :model.zw], ok

    def export(self, name, model, robot, states):
        """states: dict(obs, v, clr, succ) — the robot's labelled experience (the expensive part)."""
        A, ok = self._anchors(model, robot, self.calib, 1)
        Zw = model.encode_np(states["obs"])[:, :model.zw]
        self.members[name] = dict(A=A, Zw=Zw, v=states["v"], clr=states["clr"], succ=states["succ"])

    def build(self):
        names = list(self.members)
        self.keys_in, self.M = gpa([self.members[n]["A"] for n in names])
        Z = np.concatenate([self.keys_in[i](self.members[n]["Zw"]) for i, n in enumerate(names)])
        cat = lambda k: np.concatenate([self.members[n][k] for n in names])
        self.v = train_head(Z, cat("v"), steps=self.head_steps, seed=self.seed)
        self.c = train_head(Z, cat("clr"), steps=self.head_steps, seed=self.seed)
        self.s = train_head(Z, cat("succ"), steps=self.head_steps, seed=self.seed)
        # consensus on the check set (for the new robot's held-out key residual)
        self.check_A = {n: None for n in names}
        return self

    def fit_new(self, model, robot, method="procrustes", n=None):
        t0 = time.time()
        A, ok = self._anchors(model, robot, self.calib, 1)
        n = n or len(A)
        key = fit_key(method, A[:n], self.M[:n])
        # transferability score: leave-anchors-out residual (fit on half, test on the other half)
        half = len(A) // 2
        k2 = fit_key(method, A[:half], self.M[:half]) if method != "mlp" else None
        resid = key_residual(k2, A[half:], self.M[half:]) if k2 is not None else float("nan")
        return key, dict(method=method, n_anchors=n, ik_ok=float(ok.mean()), heldout_residual=resid, fit_seconds=time.time() - t0)

    def heads_for(self, key, zw):
        return KeyedHeads(self.v, self.c, key, zw)
