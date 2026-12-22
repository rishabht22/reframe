"""The learner on problems with a known answer."""
import math

import torch

from reframe.phase.sac import SAC, Actor, Replay


def test_log_probability_matches_numerical_change_of_variables():
    torch.manual_seed(0)
    a = Actor(3, 1, 16, 1).double()
    x = torch.randn(1, 3, dtype=torch.float64)
    grid = torch.linspace(-9, 9, 200001, dtype=torch.float64)[:, None]
    z, lp = a(x.expand(len(grid), 3), grid)
    mass = torch.trapezoid(lp.exp(), z[:, 0])                               # the density over z integrates to one
    assert abs(mass.item() - 1) < 1e-3


def _train(sac, rb, steps, batch=128):
    for _ in range(steps):
        out = sac.update(*rb.sample(batch))
    return out


def test_learns_a_state_dependent_target_in_a_one_step_problem():
    """reward = -|z - g(x)|^2, so the best action is g(x)."""
    g = torch.Generator().manual_seed(0)
    x = torch.rand(3000, 2, generator=g) * 2 - 1
    z = torch.rand(3000, 2, generator=g) * 2 - 1
    goal = lambda s: 0.6 * s.flip(-1)
    rb = Replay(3000, 2, 2, 0)
    for i in range(3000):
        rb.add(x[i], z[i], -4 * ((z[i] - goal(x[i])) ** 2).sum(), 0.0, x[i])
    sac = SAC(2, 2, hidden=64, layers=2, lr=1e-3, seed=0)
    _train(sac, rb, 1500)
    t = torch.rand(500, 2, generator=g) * 2 - 1
    err = (sac.act(t, torch.zeros(500, 2)) - goal(t)).abs().mean().item()
    assert err < 0.12, err


def test_discount_zero_stops_bootstrapping_and_gamma_propagates_value():
    """Two states: 0 -> 1 (reward 0, discount 0.5), 1 -> end (reward 1).  Q(1) = 1 and Q(0) = 0.5 without entropy."""
    s0, s1 = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
    rb = Replay(400, 2, 1, 0)
    g = torch.Generator().manual_seed(0)
    for _ in range(200):
        rb.add(s0, torch.rand(1, generator=g) * 2 - 1, 0.0, 0.5, s1)
        rb.add(s1, torch.rand(1, generator=g) * 2 - 1, 1.0, 0.0, s0)
    sac = SAC(2, 1, hidden=32, layers=2, lr=3e-3, tau=0.05, init_alpha=1e-8, seed=0)
    sac.opt_alpha.param_groups[0]["lr"] = 0.0
    _train(sac, rb, 800, 64)
    q = lambda s: sac.critic(torch.cat([s, torch.zeros(1)])[None]).mean().item()
    assert math.isclose(q(s1), 1.0, abs_tol=0.07) and math.isclose(q(s0), 0.5, abs_tol=0.07)


def test_saved_state_resumes_exactly():
    g = torch.Generator().manual_seed(0)
    def make():
        rb = Replay(256, 3, 2, 5)
        sac = SAC(3, 2, hidden=16, layers=2, seed=1)
        return sac, rb
    a, ra = make()
    for _ in range(200):
        ra.add(torch.randn(3, generator=g), torch.rand(2, generator=g), 0.1, 0.9, torch.randn(3, generator=g))
    _train(a, ra, 20, 32)
    b, rb = make()
    b.load_state_dict(a.state_dict()); rb.load_state_dict(ra.state_dict())
    _train(a, ra, 20, 32); _train(b, rb, 20, 32)
    assert all(torch.equal(p, q) for p, q in zip(a.actor.parameters(), b.actor.parameters()))
    assert all(torch.equal(p, q) for p, q in zip(a.target.parameters(), b.target.parameters()))
