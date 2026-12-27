"""The DSRL-style baseline: density, learning on a problem with a known answer, and resuming."""
import math

import numpy as np
import pytest
import torch

from reframe.luck import dsrl_sac as ds


def test_density_of_the_squashed_gaussian():
    out = torch.tensor([[0.3, -0.5]])                               # one dimension: mean 0.3, log standard deviation -0.5
    a = torch.linspace(-0.999, 0.999, 4001)[:, None]
    u = torch.atanh(a)
    noise = (u - 0.3) / math.exp(-0.5)
    b, lp = ds.squashed(out.expand(len(a), 2), noise)
    assert torch.allclose(a, b, atol=1e-5)
    assert abs(float(torch.trapezoid(lp.exp(), a[:, 0])) - 1) < 1e-2


def test_learns_which_noise_is_good():
    c = ds.Config(policy="none", seed=0, budget=0, eval_every=1)
    sac, g = ds.SAC(2, 3, c, 0.99, 0), torch.Generator().manual_seed(0)
    x, a = torch.randn(4000, 2, generator=g), 2 * torch.rand(4000, 3, generator=g) - 1
    good = torch.stack([0.6 * torch.sign(x[:, 0]), torch.zeros(4000), torch.zeros(4000)], -1)
    r = -20 * ((a - good)[:, :1] ** 2).sum(-1)                      # only the first dimension matters, and its best value depends on the state
    for _ in range(1500):
        j = torch.randint(4000, (256,), generator=g)
        sac.update(x[j], a[j], r[j], torch.ones(256), x[j])
    with torch.no_grad():
        q = ds.squashed(sac.actor(x)[0], torch.randn(4000, 3, generator=g))[0]
    assert float(q[x[:, 0] > 0.3, 0].mean()) > 0.35 and float(q[x[:, 0] < -0.3, 0].mean()) < -0.35 and abs(float(q[:, 1].mean())) < 0.15


def test_cost_of_a_controller_is_the_divergence():
    """A narrow Gaussian around zero, almost unchanged by the limit: KL(N(0, s^2) || N(0, 1)) = (s^2 - 1) / 2 - log s."""
    class A(torch.nn.Module):
        def forward(self, x):
            return torch.cat([torch.zeros(len(x), 2), torch.full((len(x), 2), math.log(0.05))], -1)[None]
    rule = ds.Rule(A(), lambda x: x, 1.0)
    rule.act(np.zeros((20000, 3)), np.random.default_rng(0).standard_normal((20000, 2)))
    assert abs(rule.spent / 20000 - 2 * ((0.05 ** 2 - 1) / 2 - math.log(0.05))) < 0.03


@pytest.mark.slow
@pytest.mark.parametrize("save_every", [600, 0])                     # 0: after every decision, so the run also stops in the middle of an interval
def test_resumed_training_is_identical(tmp_path, monkeypatch, save_every):
    from reframe.fastsim.rollout import make
    try:
        gen, sim = make("lift_dppo_e5000", 4)
    except (FileNotFoundError, OSError) as e:
        pytest.skip(f"released checkpoint is not here: {e}")
    c = ds.Config(policy="lift_dppo_e5000", seed=399, budget=5000, eval_every=2000, eval_episodes=8, first_steps=1500, updates_per_step=0.1)
    whole, f, calls, evaluate = ds.train(gen, sim, c), tmp_path / "run.pt", [], ds.evaluate

    class Stop(Exception):
        pass

    def dies(*a):
        calls.append(1)
        if len(calls) == 3:
            raise Stop
        return evaluate(*a)
    monkeypatch.setattr(ds, "evaluate", dies)
    with pytest.raises(Stop):
        ds.train(gen, sim, c, resume=f, save_every=save_every)
    monkeypatch.setattr(ds, "evaluate", evaluate)
    gen, sim = make("lift_dppo_e5000", 4)
    again = ds.train(gen, sim, c, resume=f, save_every=save_every)
    assert again["evals"] == whole["evals"] and again["episodes"] == whole["episodes"] and again["updates"] == whole["updates"] > 0
