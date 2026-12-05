"""KeyRing: the pipeline stage ("every robot you train leaves a key behind").

  ring = KeyRing()
  ring.export(name, world_model, robot, labelled_states)   # after training any robot: deposit its knowledge
  ring.build()                                              # gated GPA -> universal frame, pooled heads
  key, report = ring.fit_new(world_model, robot)            # new robot: run calibration routine, closed-form key + gate
  heads = ring.heads_for(key, zw)                           # plug-in heads (value, hazard clearance) for its planner

Per member the ring stores only (a) its world-latent anchors on the standard calibration routine and
(b) its labelled world-latents (the expensive experience). The new robot only has to run the same
calibration routine with its own IK. Same logic as experiments/main.py (gate = calibration read-back).
"""
from __future__ import annotations
import time
import numpy as np

from .env import calibration_set, anchor_obs
from .key import gpa, procrustes, fit_key
from .pipeline import train_head, head_np
from .control import KeyedHeads

CALIB_FIT_SEED, CALIB_BIG_N, CALIB_CHECK_SEED = 333, 1024, 444


def world_of(c):
    return np.concatenate([c["goal"], c["haz"], c["ee"]], 1)


class KeyRing:
    def __init__(self, n_fit=512, gate=0.10, head_steps=3000, seed=0):
        self.big = calibration_set(CALIB_BIG_N, seed=CALIB_FIT_SEED)
        self.check = calibration_set(1000, seed=CALIB_CHECK_SEED)
        self.n_fit, self.gate, self.head_steps, self.seed = n_fit, gate, head_steps, seed
        self.members = {}

    def _anchors(self, model, robot):
        ob, okb, _ = anchor_obs(robot, self.big, np.random.default_rng(1))
        oc, okc, _ = anchor_obs(robot, self.check, np.random.default_rng(2))
        return model.encode_np(ob)[:, :model.zw], model.encode_np(oc)[:, :model.zw], float(min(okb.mean(), okc.mean()))

    def export(self, name, model, robot, states):
        """states: dict(obs, v, clr, succ) — the robot's labelled experience."""
        Ab, Ac, ok = self._anchors(model, robot)
        self.members[name] = dict(Ab=Ab, Ac=Ac, Zw=model.encode_np(states["obs"])[:, :model.zw],
                                  v=states["v"], clr=states["clr"], succ=states["succ"], ik_ok=ok)

    def _ring(self, names):
        keys, M = gpa([self.members[n]["Ab"][:self.n_fit] for n in names])
        Zcal = np.concatenate([keys[i](self.members[n]["Ab"]) for i, n in enumerate(names)])
        probe = train_head(Zcal, np.tile(world_of(self.big), (len(names), 1)), steps=2000, seed=self.seed)
        return keys, M, probe

    def readback(self, key, Ac, probe):
        pred = head_np(probe, key(Ac))
        err = np.linalg.norm((pred - world_of(self.check)).reshape(-1, 3, 2), axis=2)
        return float(np.median(err, axis=0).max())

    def build(self, log=print):
        names = list(self.members)
        self.loo = {}
        for n in names:
            rest = [x for x in names if x != n]
            _, M_r, probe_r = self._ring(rest)
            self.loo[n] = self.readback(procrustes(self.members[n]["Ab"][:self.n_fit], M_r), self.members[n]["Ac"], probe_r)
        self.accepted = [n for n in names if self.loo[n] <= self.gate]
        log(f"[keyring] leave-one-out read-back: " + ", ".join(f"{n}={self.loo[n]:.3f}" for n in names)
            + f"  -> members {self.accepted}")
        if len(self.accepted) < 2:
            # fail closed (experiments/main.py v1 fell back to all candidates; see ERRATA 3)
            raise RuntimeError("no eligible ring: fewer than 2 library robots pass the leave-one-out read-back gate")
        self.keys, self.M, self.probe = self._ring(self.accepted)
        Z = np.concatenate([self.keys[i](self.members[n]["Zw"]) for i, n in enumerate(self.accepted)])
        cat = lambda k: np.concatenate([self.members[n][k] for n in self.accepted])
        self.v = train_head(Z, cat("v"), steps=self.head_steps, seed=self.seed)
        self.c = train_head(Z, cat("clr"), steps=self.head_steps, seed=self.seed)
        return self

    def fit_new(self, model, robot, method="procrustes", rng=None):
        t0 = time.time()
        Ab, Ac, ok = self._anchors(model, robot)
        t1 = time.time()
        key = fit_key(method, Ab[:self.n_fit], self.M, rng or np.random.default_rng(0))
        t2 = time.time()
        rb = self.readback(key, Ac, self.probe)
        return key, dict(method=method, n_anchors=self.n_fit, ik_ok=ok, readback=rb, deploy=rb <= self.gate,
                         calibration_seconds=t1 - t0, key_fit_ms=1000 * (t2 - t1))

    def heads_for(self, key, zw):
        return KeyedHeads(self.v, self.c, key, zw)
