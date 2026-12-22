"""Residual baseline: correct the actions directly instead of steering the noise.

    action = f(s, eps) + scale * r,    r ~ N(mu(s), I),    in the policy's normalised action units

``eps`` stays the policy's own random noise.  Only ``r`` is learned, by the same PPO learner with the same networks, reward and
step size as every steering interface.  To reuse that code, the wrapper presents ``[eps, r]`` as one longer noise vector and
``residual_basis`` lets the learner shift only its second half.  ``r`` has to be random during training for the learner to explore,
which adds jitter of size ``scale`` to every action.  Evaluation uses the mean correction, r = mu(s), so before training the evaluated
controller is exactly the frozen policy (``AdaptRun._eval_noise``).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch


class ResidualGenerator:
    def __init__(self, base, scale: float):
        if not scale > 0:
            raise ValueError("scale must be positive")
        self.base, self.scale, self.d = base, float(scale), base.spec.noise_dim
        s = base.spec
        self.spec = SimpleNamespace(noise_dim=2 * self.d, horizon=s.horizon, action_dim=s.action_dim, obs_dim=s.obs_dim)
        self.checkpoint_sha256 = base.checkpoint_sha256

    def normalize_obs(self, o): return self.base.normalize_obs(o)

    @torch.no_grad()
    def decode(self, s, x):
        x = torch.as_tensor(x, dtype=torch.float32)
        a = self.base.decode_normalized(self.base.normalize_obs(torch.as_tensor(s, dtype=torch.float32)), x[:, :self.d])
        a = a + self.scale * x[:, self.d:].reshape(a.shape)
        return self.base.unnormalize_action(a.clamp(-1.0, 1.0))

    def manifest(self): return self.base.manifest() | dict(residual_scale=self.scale)


def residual_basis(d: int) -> np.ndarray:
    """[2d, d]: the learner shifts r and leaves eps alone."""
    return np.concatenate([np.zeros((d, d)), np.eye(d)])
