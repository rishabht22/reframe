"""PDF p.13 row 'Generator': checkpoint reload, identical inputs/noise, normalisation, inference mode."""
import numpy as np
import pytest
import torch

from reframe.generators import CHECKPOINTS, load_generator
from reframe.generators.diffusion_mlp import sha256_file

from .reference import DPPO_ORIG, DSRL_FORK, load_reference

NAMES = list(CHECKPOINTS)
pytestmark = pytest.mark.reference


def _inputs(gen, B=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    lo, hi = gen.obs_min, gen.obs_max
    s = lo + (hi - lo) * torch.rand(B, gen.spec.obs_dim, generator=g)
    x = torch.randn(B, gen.spec.noise_dim, generator=g)
    return s, x


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("ddim", [8, 10])
def test_parity_with_dsrl_fork(name, ddim):
    gen = load_generator(name, ddim_steps=ddim)
    ref = load_reference(DSRL_FORK, gen.spec, gen.checkpoint_path)
    s, x = _inputs(gen)
    s_norm = gen.normalize_obs(s)
    with torch.no_grad():
        a_ref = ref(cond={"state": s_norm, "noise_action": x.view(-1, gen.spec.horizon, gen.spec.action_dim)},
                    deterministic=True).trajectories
    a_ours = gen.decode_normalized(s_norm, x)
    assert (a_ours - a_ref).abs().max().item() < 1e-5


@pytest.mark.parametrize("name", NAMES)
def test_parity_with_original_dppo_same_noise(name):
    """Original DPPO samples x_T = torch.randn first; feed the identical draw to ours."""
    gen = load_generator(name, ddim_steps=10, weights="model")  # original DiffusionEval loads checkpoint['model']
    ref = load_reference(DPPO_ORIG, gen.spec, gen.checkpoint_path)
    s, _ = _inputs(gen)
    s_norm = gen.normalize_obs(s)
    torch.manual_seed(123)
    with torch.no_grad():
        a_ref = ref(cond={"state": s_norm}, deterministic=True).trajectories
    torch.manual_seed(123)
    x = torch.randn(s.shape[0], gen.spec.horizon, gen.spec.action_dim).reshape(s.shape[0], -1)
    a_ours = gen.decode_normalized(s_norm, x)
    assert (a_ours - a_ref).abs().max().item() < 1e-5


def test_frozen_eval_and_hash():
    gen = load_generator("can_dppo_e5000")
    assert not gen.training
    assert all(not p.requires_grad for p in gen.parameters())
    gen.train(True)
    assert not gen.training
    assert gen.checkpoint_sha256 == sha256_file(gen.checkpoint_path)
    s, x = _inputs(gen, 4)
    a = gen.decode(s, x)
    assert a.shape == (4, 4, 7) and not a.requires_grad
    assert gen.epoch == 5000


def test_deterministic_and_batch_independent():
    gen = load_generator("can_dppo_e5000")
    s, x = _inputs(gen, 16)
    a1, a2 = gen.decode(s, x), gen.decode(s, x)
    assert torch.equal(a1, a2)
    a_single = torch.cat([gen.decode(s[i:i + 1], x[i:i + 1]) for i in range(16)])
    assert (a1 - a_single).abs().max() < 1e-5


def test_normalisation_roundtrip_and_noise_not_clipped():
    gen = load_generator("can_dppo_e5000")
    s, x = _inputs(gen, 8)
    n = gen.normalize_obs(gen.obs_min)
    assert torch.allclose(n, -torch.ones_like(n), atol=1e-4)
    a_n = torch.linspace(-1, 1, 7)
    raw = gen.unnormalize_action(a_n)
    assert torch.allclose(raw[0], gen.action_min[0], atol=1e-6)
    assert torch.allclose(raw[-1], gen.action_max[-1], atol=1e-6)
    # an extreme noise value (|x|=8 > randn_clip 3) must change the output: x is used as given
    x2 = x.clone(); x2[:, 0] = 8.0
    x3 = x.clone(); x3[:, 0] = 3.0
    assert (gen.decode(s, x2) - gen.decode(s, x3)).abs().max() > 0


def test_decoder_shapes_all():
    for n in NAMES:
        gen = load_generator(n)
        s, x = _inputs(gen, 3)
        assert gen.decode(s, x).shape == (3, 4, 7) and gen.spec.noise_dim == 28
