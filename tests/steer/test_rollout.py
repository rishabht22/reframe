import os

import numpy as np
import pytest
import torch

from reframe.generators.registry import CHECKPOINTS, CKPT_ROOT
from reframe.steer.rollout import Policy

have = lambda c: (CKPT_ROOT / CHECKPOINTS[c][1]).exists()


@pytest.mark.parametrize("ckpt", ["lift_dppo_e5000", "can_dppo_e5000", "square_dppo_td20_e8000", "square_dsrl_td100_e3000"])
def test_fast_decoder_matches_torch(ckpt):
    if not have(ckpt):
        pytest.skip("released checkpoint not downloaded")
    p, rng = Policy(ckpt), np.random.default_rng(0)
    lo, hi = p.gen.obs_min.numpy(), p.gen.obs_max.numpy()
    obs, w = rng.uniform(lo, hi, size=(6, lo.size)), rng.normal(size=(6, p.D))
    a, env = p.decode(obs, w)
    ref = p.gen.decode(torch.as_tensor(obs), torch.as_tensor(w)).numpy()
    np.testing.assert_allclose(env, ref, atol=2e-5)
    np.testing.assert_allclose(p.decode(obs[2], w[2])[1][0], ref[2], atol=2e-5)
