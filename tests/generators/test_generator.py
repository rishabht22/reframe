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


def test_normalisation_endpoints():
    gen = load_generator("can_dppo_e5000")
    n_lo, n_hi = gen.normalize_obs(gen.obs_min), gen.normalize_obs(gen.obs_max)
    assert torch.allclose(n_lo, -torch.ones_like(n_lo), atol=1e-4) and torch.allclose(n_hi, torch.ones_like(n_hi), atol=1e-4)
    d = gen.spec.action_dim
    assert torch.allclose(gen.unnormalize_action(-torch.ones(d)), gen.action_min)
    assert torch.allclose(gen.unnormalize_action(torch.ones(d)), gen.action_max)
    assert torch.allclose(gen.unnormalize_action(torch.zeros(d)), (gen.action_min + gen.action_max) / 2)


@pytest.mark.parametrize("name", ["can_dppo_e5000", "square_dsrl_td100_e3000"])
def test_extreme_noise_is_used_unclipped_and_matches_reference(name):
    """|x| in [5, 8] (beyond randn_clip_value=3): the released code must not clip x_T, and neither do we."""
    gen = load_generator(name)
    ref = load_reference(DSRL_FORK, gen.spec, gen.checkpoint_path)
    s, x = _inputs(gen, 32, seed=3)
    x = torch.sign(x) * (5.0 + 3.0 * torch.rand_like(x))
    s_norm = gen.normalize_obs(s)
    with torch.no_grad():
        a_ref = ref(cond={"state": s_norm, "noise_action": x.view(-1, 4, 7)}, deterministic=True).trajectories
        a_clip3 = ref(cond={"state": s_norm, "noise_action": x.clamp(-3, 3).view(-1, 4, 7)}, deterministic=True).trajectories
    a = gen.decode_normalized(s_norm, x)
    assert (a - a_ref).abs().max().item() < 1e-5
    assert (a_ref - a_clip3).abs().max().item() > 1e-3  # clipping would have changed the output, so it is not happening


def test_decoder_shapes_all():
    for n in NAMES:
        gen = load_generator(n)
        s, x = _inputs(gen, 3)
        sp = gen.spec
        assert gen.decode(s, x).shape == (3, sp.horizon, sp.action_dim) and sp.noise_dim == sp.horizon * sp.action_dim
        if n in ("can_dppo_e5000", "can_dppo_e8000", "square_dppo_td20_e8000", "square_dsrl_td100_e3000", "lift_dppo_e5000", "lift_dppo_e8000"):
            assert (sp.horizon, sp.action_dim) == (4, 7)


def test_quiet_policy_is_the_same_policy_with_scaled_noise():
    from reframe.generators.registry import max_episode_steps, task_of
    a, b = load_generator("can_dppo_e5000"), load_generator("can_dppo_e5000@0.5")
    s, x = _inputs(a, 5)
    assert torch.equal(b.decode(s, x), a.decode(s, 0.5 * x)) and not torch.equal(b.decode(s, x), a.decode(s, x))
    assert task_of("can_dppo_e5000@0.5") == "can" and max_episode_steps("can_dppo_e5000@0.5") == 300 and a.checkpoint_sha256 == b.checkpoint_sha256
