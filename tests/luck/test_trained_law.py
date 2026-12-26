"""The judge of a PPO controller is the shift that the controller applies."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from reframe.luck.controller import Controller
from reframe.paths import CKPT_ROOT
from reframe.steering.networks import build_networks

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))


@pytest.mark.skipif(not (CKPT_ROOT / "dppo_drive/can/can_state_5000.pt").exists(), reason="checkpoint not downloaded")
def test_shift_and_score_match_the_controller():
    from trained_law import score, shift

    from reframe.generators.registry import load_generator
    gen, r = load_generator("can_dppo_e5000"), np.random.default_rng(0)
    B = np.linalg.qr(r.standard_normal((28, 4)))[0]
    actor, _ = build_networks(gen.spec.obs_dim, 4, 3)
    torch.nn.init.normal_(list(actor.parameters())[-2 if list(actor.parameters())[-1].ndim == 1 else -1], std=0.5, generator=torch.Generator().manual_seed(0))
    mu = shift(dict(actor=actor.state_dict(), B=B, config=dict(learn_std=False, sigma=1.0, rest=1.0)), gen)
    obs, x = r.standard_normal((7, gen.spec.obs_dim)).astype(np.float32), r.standard_normal((7, 28)).astype(np.float32)
    c = Controller(B, actor, gen.normalize_obs)
    w, _ = c.act(obs, x)
    assert np.abs(mu(obs)).max() > 1e-3 and np.allclose(w.numpy(), x + mu(obs), atol=1e-4)
    row = np.array([0, 0, 0, 1, 1, 2, 2])
    Z, var = score(mu, dict(obs=obs, noise=x, row=row, score=np.zeros(3)))
    assert np.allclose(Z, [(mu(obs)[row == e] * x[row == e]).sum() for e in range(3)], atol=1e-4)
    assert np.isclose(var / 2, c.spent / 3, rtol=1e-4)


def test_signed_prediction_mirrors_the_law():
    from trained_law import signed

    from reframe.luck.law import predicted
    assert signed(0.3, 0.02, 1) == predicted(0.3, 0.02, 1) > 0.3
    assert abs((0.5 - signed(0.5, -0.02, 1)) - (predicted(0.5, 0.02, 1) - 0.5)) < 1e-9
    assert 0 <= signed(0.02, -0.5, 3) < 0.02
