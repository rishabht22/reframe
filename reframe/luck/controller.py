"""Noise controllers.  With an orthonormal basis B [D, k] and fresh noise eps ~ N(0, I_D), the frozen policy receives

    w = rest * (I - B B^T) eps + B (mu(s) + sigma * B^T eps).

``mu`` is a small network (or zero), ``sigma`` one number per steered direction, ``rest`` one number for all other directions.  mu = 0,
sigma = 1, rest = 1 is the frozen policy.
"""
from __future__ import annotations

import numpy as np
import torch


class Controller:
    def __init__(self, B, actor=None, normalize=None, rest: float = 1.0, log_std=None):
        self.B = torch.as_tensor(np.asarray(B), dtype=torch.float32)
        k = self.B.shape[1]
        if (self.B.T @ self.B - torch.eye(k)).abs().max() > 1e-4:
            raise ValueError("basis is not orthonormal")
        self.actor, self.normalize, self.rest = actor, normalize, float(rest)
        self.spent, self.decisions = 0.0, 0          # nats spent since the last reset: KL(noise of the controller || N(0, I)), summed over decisions
        self.fixed_log_std = None if log_std is None else torch.as_tensor(np.broadcast_to(np.asarray(log_std, dtype=np.float32), (k,)).copy())

    @torch.no_grad()
    def act(self, obs, eps):
        """obs [m, ds] raw, eps [m, D] -> (noise w [m, D], steered coordinates z [m, k])."""
        eps = torch.as_tensor(eps, dtype=torch.float32)
        own = eps @ self.B
        if self.actor is None:
            mu, ls = torch.zeros_like(own), torch.zeros(own.shape[1])
        else:
            mu, ls = self.actor(self.normalize(torch.as_tensor(obs, dtype=torch.float32))), self.actor.std_log()
        if self.fixed_log_std is not None:
            ls = self.fixed_log_std
        z = mu + ls.exp() * own
        D, k = self.B.shape
        with np.errstate(divide="ignore"):
            r = (D - k) * 0.5 * (self.rest ** 2 - 1 - 2 * np.log(self.rest))
        self.spent += float((0.5 * mu ** 2).sum() + len(own) * ((0.5 * (ls.exp() ** 2 - 1) - ls).sum() + r))
        self.decisions += len(own)
        return self.rest * (eps - own @ self.B.T) + z @ self.B.T, z

    def rule(self):
        """For ``rollout.run_episodes``."""
        return lambda obs, eps, first: self.act(obs, eps)[0].numpy()
