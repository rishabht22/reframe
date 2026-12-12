"""At mu = 0 every method (all choices of (U, T)) has the same action distribution as the frozen base policy.

Architectural argument: the code path is z = eps + U mu with mu == 0 exactly (zero final actor layer), so z == eps
bit for bit for every U, and the action is f(s, T(eps)); T preserves N(0, I) by construction (pair rotations with
angles independent of the rotated angle), hence T(eps) ~ N(0, I) and the action law equals the native law.
Here: the bit-exactness, plus diagnostics (KS tests per action coordinate against native noise, moments, radius) at a
fixed set of real states with the released Lift checkpoint.  Diagnostics detect bugs; they are not the proof.
"""
import numpy as np
import pytest
import torch
from scipy import stats

from reframe.steering import LatentSteering, build_networks
from reframe.transforms import GaussianPairMap, random_nonlinear_map

D = 28


def U_rand(k, seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((D, k)))
    return torch.as_tensor(q, dtype=torch.float32)


METHODS = {
    "full_mean": lambda: LatentSteering(torch.eye(D)),
    "random_k": lambda: LatentSteering(U_rand(8, 1)),
    "pss_like_k": lambda: LatentSteering(U_rand(8, 2)),
    "reward_linear_k": lambda: LatentSteering(U_rand(8, 3)),
    "reframe_k_untrained_identity_T": lambda: LatentSteering(U_rand(8, 3), GaussianPairMap(D, seed=4)),
    "random_nonlinear": lambda: LatentSteering(U_rand(8, 3), random_nonlinear_map(D, seed=5)),
}


@pytest.mark.parametrize("name", list(METHODS))
def test_zero_mean_gives_prior_noise_exactly(name):
    st = METHODS[name]()
    actor, _ = build_networks(19, st.k, 0)
    obs = torch.randn(256, 19)
    eps = torch.randn(256, D, generator=torch.Generator().manual_seed(0))
    z, y = st.compose(actor(obs), actor.std_log(), eps)
    assert torch.equal(z, eps)                 # identical stream, identical bits, for every (U, k)


@pytest.fixture(scope="module")
def gen_and_states():
    from reframe.generators import load_generator
    from reframe.generators.registry import CKPT_ROOT, CHECKPOINTS
    if not (CKPT_ROOT / CHECKPOINTS["lift_dppo_e5000"][1]).exists():
        pytest.skip("checkpoint missing")
    from reframe.envs import RobomimicLowdimEnv
    env = RobomimicLowdimEnv("lift")
    states = np.stack([env.reset(seed=s) for s in (1, 2, 3)])
    return load_generator("lift_dppo_e5000"), states


def test_action_distributions_equal_native_at_zero_mean(gen_and_states):
    gen, states = gen_and_states
    n = 3000
    g = torch.Generator().manual_seed(11)
    pvals = []
    for si, s in enumerate(states):
        S = torch.as_tensor(np.tile(s, (n, 1)), dtype=torch.float32)
        native = gen.decode(S, torch.randn(n, D, generator=g)).reshape(n, -1).numpy()
        for name, mk in METHODS.items():
            st = mk()
            actor, _ = build_networks(19, st.k, 0)
            eps = torch.randn(n, D, generator=g)
            z, _ = st.compose(actor(gen.normalize_obs(S)), actor.std_log(), eps)
            a = gen.decode(S, st.native(z)).reshape(n, -1).numpy()
            assert np.abs(a.mean(0) - native.mean(0)).max() < 6 * native.std(0).max() / np.sqrt(n) * 1.5
            for j in range(a.shape[1]):
                if native[:, j].std() < 1e-6:
                    continue
                pvals.append(stats.ks_2samp(a[:, j], native[:, j]).pvalue)
    pvals = np.array(pvals)
    # diagnostics: no coordinate is wildly off (Bonferroni-style floor), and the p-values are not piled near zero
    assert pvals.min() > 1e-4 and np.mean(pvals < 0.05) < 0.15


@pytest.mark.parametrize("name", ["reframe_k_untrained_identity_T", "random_nonlinear"])
def test_map_preserves_prior_moments_and_radius(name):
    st = METHODS[name]()
    n = 200000
    z = torch.randn(n, D, generator=torch.Generator().manual_seed(5))
    x = st.native(z)
    se = 1 / np.sqrt(n)
    assert x.mean(0).abs().max() < 5 * se
    assert (torch.cov(x.T) - torch.eye(D)).abs().max() < 12 * se
    assert abs(((x ** 2).sum(1).mean() - D).item()) < 6 * np.sqrt(2 * D / n)
    assert not torch.allclose(x, z) or name != "random_nonlinear"      # the nonlinear map really moves points
