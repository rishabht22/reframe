"""Synthetic problem with a known optimum for the mean-shift learner.

Generator: identity (a = x reshaped [H, da]).  Environment: observation s ~ N(0, I_ds) fixed per episode (plus a tiny
time-dependent offset), decision reward r = -0.5 ||a_flat - c(s)||^2 with c(s) = W s.  With U = I, T = id, the policy
z = mu(s) + eps gives  E[r | s] = -0.5 ||mu(s) - c(s)||^2 - D/2, so the optimal mean shift is mu*(s) = c(s) (return -D/2).
"""
from __future__ import annotations

import numpy as np
import torch

from reframe.envs.chunk import ChunkTransition


class ToySpec:
    def __init__(self, ds=3, da=2, H=2):
        self.obs_dim, self.action_dim, self.horizon = ds, da, H
        self.noise_dim = da * H


class ToyGenerator:
    """Duck-typed frozen generator (no parameters)."""

    def __init__(self, ds=3, da=2, H=2):
        self.spec = ToySpec(ds, da, H)
        self.checkpoint_sha256 = "toy"
        self.env_kwargs = dict(ds=ds, da=da, H=H)

    def normalize_obs(self, o): return o

    @torch.no_grad()
    def decode(self, s, x):
        sp = self.spec
        return torch.as_tensor(x, dtype=torch.float32).reshape(-1, sp.horizon, sp.action_dim)

    def manifest(self): return dict(toy=True, checkpoint_sha256="toy")


def target_matrix(ds, D):
    return np.random.default_rng(123).standard_normal((D, ds)) * 0.8


class ToyEnv:
    def __init__(self, ds=3, da=2, H=2, ep_decisions=1, gamma=0.99, he=None, truncate=False, substeps=None, **_):
        self.ds, self.da, self.H = ds, da, H
        self.he = he or H
        self.W = target_matrix(ds, self.he * da)
        self.L, self.gamma, self.truncate, self.substeps = ep_decisions, gamma, truncate, substeps
        self.s = np.zeros(ds); self.t = 0; self.train_steps = 0; self.eval_mode = False; self._saved = None
        self.done = True

    def c(self, s): return self.W @ s

    def _obs(self): return self.s + 0.1 * self.t

    def reset(self, seed):
        self.s = np.random.default_rng(seed).standard_normal(self.ds)
        self.t, self.done = 0, False
        return self._obs().copy()

    def step_chunk(self, chunk):
        assert not self.done
        chunk = np.asarray(chunk)[: self.he]
        r = -0.5 * float(((chunk.reshape(-1) - self.c(self.s)) ** 2).sum())
        m = self.he if self.substeps is None else self.substeps
        self.t += 1
        end = self.t >= self.L
        term, trunc = (end and not self.truncate), (end and self.truncate)
        self.done = end
        if not self.eval_mode:
            self.train_steps += m
        return ChunkTransition(self._obs().copy(), r, self.gamma ** m, m, term, trunc, False, [r])

    def snapshot(self): return dict(s=self.s.copy(), t=self.t, done=self.done, train_steps=self.train_steps)

    def restore(self, sn): self.s, self.t, self.done, self.train_steps = sn["s"].copy(), sn["t"], sn["done"], sn["train_steps"]

    def begin_eval(self): self._saved = self.snapshot(); self.eval_mode = True

    def end_eval(self): self.restore(self._saved); self.eval_mode = False


def make_env(**kw):
    return ToyEnv(**kw)
