"""The C++ learner must reproduce the PyTorch reference."""
import numpy as np
import pytest
import torch

from reframe.steer.agent import Agent, AgentConfig, Replay, draw
from reframe.steer.fast import FastAgent, _flat

torch.set_num_threads(1)


def _replay(k, n=300, da=6, seed=0):
    rng = np.random.default_rng(seed)
    rep = Replay(5, k, da, 3)
    for _ in range(n):
        rep.add(s=rng.normal(size=5), z=rng.normal(size=k), a=rng.normal(size=da), r=rng.random() < 0.3, disc=0.9 * (rng.random() < 0.8),
                s2=rng.normal(size=5), zc=rng.normal(size=(3, k)), ac=rng.normal(size=(3, da)))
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


def test_state_round_trip():
    cfg = AgentConfig(hidden=32, batch=16, n_cached=3)
    a, b, rep, rng = FastAgent(5, 4, 6, cfg, 1), FastAgent(5, 4, 6, cfg, 2), _replay(4), np.random.default_rng(0)
    for _ in range(4):
        a.update(rep, rng)
    b.load(a.state())
    d = draw(rep, rng, cfg, 4)
    assert a.step(rep, *d) == b.step(rep, *d)
