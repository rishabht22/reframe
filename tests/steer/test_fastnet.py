"""The C++ learner must reproduce the PyTorch reference."""
import numpy as np
import pytest
import torch

from reframe.steer.agent import Agent, AgentConfig, Replay, draw
from reframe.steer.fast import FastAgent, _flat

torch.set_num_threads(1)


def _replay(k, n=300, da=6, seed=0, ds=5, phases=()):
    rng = np.random.default_rng(seed)
    rep = Replay(ds, k, da, 3)

    def state():
        s = rng.normal(size=ds)
        if phases:
            s[24:28] = np.eye(4)[rng.choice(phases)]
        return s
    for _ in range(n):
        rep.add(s=state(), z=rng.normal(size=k), a=rng.normal(size=da), r=rng.random() < 0.3, disc=0.9 * (rng.random() < 0.8),
                s2=state(), zc=rng.normal(size=(3, k)), ac=rng.normal(size=(3, da)))
    return rep


@pytest.mark.parametrize("actor", ["prior", "squash"])
@pytest.mark.parametrize("critic", ["noise", "aliased"])
@pytest.mark.parametrize("hidden,layers,k", [(48, 2, 3), (37, 3, 20)])
def test_same_parameters_as_reference(actor, critic, hidden, layers, k):
    cfg = AgentConfig(actor=actor, critic=critic, hidden=hidden, layers=layers, batch=37, lr=1e-3, alpha_lr=1e-2, n_cached=3)
    ref, fast, rep, rng = Agent(5, k, 6, cfg, 1), FastAgent(5, k, 6, cfg, 1), _replay(k), np.random.default_rng(2)
    for n in range(30):
        d = draw(rep, rng, cfg, k)
        a, b = ref.step(rep, *d, critic_only=n < 5), fast.step(rep, *d, critic_only=n < 5)
        for key in a:
            assert b[key] == pytest.approx(a[key], rel=2e-3, abs=1e-4)
    q = np.concatenate([_flat([W[m] for W in ref.q.W], [v[m] for v in ref.q.b]) for m in range(2)])
    np.testing.assert_allclose(fast.arr["q"][:q.size], q, atol=1e-3)
    s, xi = rng.normal(size=5), rng.normal(size=k)
    np.testing.assert_allclose(fast.act(s, xi), ref.act(s, xi), atol=3e-3)
    np.testing.assert_allclose(fast.act(s, None), ref.act(s, None), atol=3e-3)
    x = torch.as_tensor(np.concatenate([rep.data["s"][:9], rep.data["z"][:9]], 1))
    np.testing.assert_allclose(fast.value(rep.data["s"][:9], rep.data["z"][:9]), ref.q(x).min(0).values.detach().numpy(), atol=3e-3)


def test_one_temperature_per_phase():
    cfg = AgentConfig(critic="aliased", hidden=48, batch=64, lr=3e-3, alpha_lr=3e-2, alpha_init=0.01, n_cached=3, phase_alpha=True, kl_target=0.5)
    ref, fast, rep, rng = Agent(30, 3, 6, cfg, 1), FastAgent(30, 3, 6, cfg, 1), _replay(3, ds=30, phases=(0, 1, 3)), np.random.default_rng(2)
    for _ in range(40):
        d = draw(rep, rng, cfg, 3)
        a, b = ref.step(rep, *d), fast.step(rep, *d)
        assert b["cost"] == pytest.approx(a["cost"], rel=1e-2, abs=1e-4)
    np.testing.assert_allclose(fast.log_alpha[:4], ref.log_alpha.detach().numpy(), atol=2e-3)
    assert fast.log_alpha[2] == np.log(0.01) and len(set(fast.log_alpha[[0, 1, 3]].round(6))) == 3     # phase 2 never occurred
    for _ in range(1500):
        fast.update(rep, rng)
    mu, ls = np.split(ref_forward(fast, rep.data["s"][:rep.n]), 2, axis=1)
    kl, ph = 0.5 * (mu ** 2 + np.exp(2 * ls) - 1 - 2 * ls).sum(1), rep.data["s"][:rep.n, 24:28].argmax(1)
    assert all(kl[ph == p].mean() == pytest.approx(0.5, abs=0.15) for p in (0, 1, 3))


def ref_forward(agent, s):
    from reframe.steer.fast import _p, lib
    out = np.empty((len(s), 2 * agent.k), np.float32)
    lib().net_forward(agent.ds, agent.cfg.hidden, agent.cfg.layers, 2 * agent.k, 0, _p(agent.arr["pi"]), _p(np.ascontiguousarray(s, np.float32)), len(s), _p(out))
    return out


def test_state_round_trip():
    cfg = AgentConfig(hidden=32, batch=16, n_cached=3)
    a, b, rep, rng = FastAgent(5, 4, 6, cfg, 1), FastAgent(5, 4, 6, cfg, 2), _replay(4), np.random.default_rng(0)
    for _ in range(4):
        a.update(rep, rng)
    b.load(a.state())
    d = draw(rep, rng, cfg, 4)
    assert a.step(rep, *d) == b.step(rep, *d)


def test_subnormal_second_moment():
    """The second moment of a weight without gradient decays into the subnormal range in long runs. It must not give NaN."""
    k = 4
    cfg = AgentConfig(hidden=16, batch=32)
    fast, rep = FastAgent(5, k, 6, cfg, 0), _replay(k)
    rep.data["s"][:] = 0
    n = fast.arr["pi"].size // 3
    fast.t[:] = 100_000
    for v in (1e-37, 1e-39, 1e-45):
        fast.arr["pi"][2 * n:] = v
        fast.update(rep, np.random.default_rng(0))
        assert np.isfinite(fast.arr["pi"]).all()
