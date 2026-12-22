"""Residual-action baseline: same frozen policy underneath, corrections only in the action."""
import numpy as np
import pytest
import torch

from reframe.generators import load_generator
from reframe.generators.registry import CHECKPOINTS, CKPT_ROOT
from reframe.phase.residual import ResidualGenerator, residual_basis
from reframe.steering.policy import LatentSteering


def test_residual_adds_scaled_corrections_to_the_frozen_actions():
    ckpt = "can_dppo_e5000"
    if not (CKPT_ROOT / CHECKPOINTS[ckpt][1]).exists():
        pytest.skip("checkpoints missing")
    base = load_generator(ckpt, ddim_steps=8)
    gen = ResidualGenerator(base, 0.1)
    s, eps = (base.obs_min + base.obs_max) / 2 + torch.zeros(5, 23), torch.randn(5, 28, generator=torch.Generator().manual_seed(0))
    zero = torch.zeros(5, 28)
    assert torch.equal(gen.decode(s, torch.cat([eps, zero], 1)), base.unnormalize_action(base.decode_normalized(base.normalize_obs(s), eps).clamp(-1, 1)))
    a0 = base.decode_normalized(base.normalize_obs(s), eps)
    r = torch.randn(5, 28, generator=torch.Generator().manual_seed(1))
    want = base.unnormalize_action((a0 + 0.1 * r.reshape(5, 4, 7)).clamp(-1, 1))
    assert torch.allclose(gen.decode(s, torch.cat([eps, r], 1)), want)


def test_learner_shifts_only_the_correction():
    st = LatentSteering(torch.as_tensor(residual_basis(28)))
    eps, mu = torch.randn(3, 56), torch.ones(3, 28)
    z, _ = st.compose(mu, torch.zeros(28), eps)
    assert torch.equal(z[:, :28], eps[:, :28]) and torch.allclose(z[:, 28:], eps[:, 28:] + 1)
    assert np.allclose(residual_basis(28).T @ residual_basis(28), np.eye(28))
