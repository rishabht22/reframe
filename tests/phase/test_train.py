"""The steering interface and the runner, on a toy pick-and-place task that needs no simulator."""
import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from reframe.phase.interface import SteeringInterface
from reframe.phase.labels import PhaseRule
from reframe.phase.train import SteeringRun, TrainConfig

RULE = PhaseRule(target_xy=(0.2, 0.4), rest_z=0.86, lift=0.02, near=0.06, hold=0.10, place=0.12)
D = 8


class ToyGenerator:
    """The chunk is the noise itself: 2 steps of 4 numbers."""
    spec = SimpleNamespace(obs_dim=23, noise_dim=D, horizon=2, action_dim=4)

    def normalize_obs(self, o):
        return o

    def decode(self, s, w):
        return torch.as_tensor(np.asarray(w), dtype=torch.float32).reshape(-1, 2, 4)


class ToyEnv:
    """The gripper moves with the first two action entries; success when it comes within 0.25 of the goal."""

    def __init__(self):
        self.done, self.resets = True, []

    def _obs(self):
        o = np.zeros(23)
        o[:2], o[9:12] = self.pos, (0.0, 0.0, 0.86)
        return o

    def reset(self, seed):
        self.resets.append(seed)
        self.pos = np.random.default_rng(seed).uniform(-1, 1, 2)
        self.t, self.done, self.success_seen = 0, False, False
        return self._obs()

    def step(self, a):
        assert not self.done
        self.pos = np.clip(self.pos + 0.1 * np.asarray(a[:2]), -2, 2); self.t += 1
        ok = bool(np.linalg.norm(self.pos - [1.0, 1.0]) < 0.25)
        self.success_seen |= ok
        self.done = ok or self.t >= 40
        return SimpleNamespace(obs=self._obs(), success=ok, terminated=ok, reward=float(ok))


def _bases(k, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([np.linalg.qr(rng.normal(size=(D, D)))[0][:, :k] for _ in range(4)])


def _cfg(tmp_path, itf, **kw):
    p = tmp_path / f"itf{itf.sha256()[:8]}.npz"
    itf.save(p)
    base = dict(ckpt="toy", method="m", interface=str(p), seed=1, budget_steps=1200, warmup_steps=200, eval_every=400, eval_episodes=5,
                final_eval_episodes=8, updates_per_decision=1, batch=32, hidden=16, checkpoint_every=100)
    return TrainConfig(**{**base, **kw})


def _run(cfg, path):
    return SteeringRun(cfg, path, ToyGenerator(), ToyEnv())


def test_noise_controls_exactly_k_directions():
    itf, rng = SteeringInterface(_bases(3), RULE), np.random.default_rng(0)
    eps, z = rng.normal(size=D), rng.uniform(-1, 1, 3)
    for p in range(4):
        U, w = itf.U[p], itf.noise(z, p, eps)
        np.testing.assert_allclose(U.T @ w, 1.5 * z, atol=1e-12)
        np.testing.assert_allclose(w - U @ U.T @ w, eps - U @ U.T @ eps, atol=1e-12)
        small = 0.1 * eps
        np.testing.assert_allclose(itf.noise(itf.frozen_z(p, small), p, small), small, atol=1e-12)


def test_interface_round_trip_and_checks(tmp_path):
    a = SteeringInterface(_bases(3), RULE, 1.2, dict(kind="x"))
    a.save(tmp_path / "a.npz")
    b = SteeringInterface.load(tmp_path / "a.npz")
    assert a.sha256() == b.sha256() and b.meta == a.meta and b.rule == RULE
    with pytest.raises(ValueError):
        SteeringInterface(2 * _bases(3), RULE)


def test_methods_share_initial_states_and_the_frozen_start(tmp_path):
    runs = []
    for i, itf in enumerate((SteeringInterface.full(D, RULE), SteeringInterface(_bases(2), RULE))):
        r = _run(_cfg(tmp_path, itf), tmp_path / f"r{i}")
        s = r.run()
        runs.append((r.env.resets[:5], s["evals"][0]["outcomes"], {q for q in r.env.resets}))
    assert runs[0][:2] == runs[1][:2]
    n = min(len(runs[0][2]), len(runs[1][2]))
    assert len(runs[0][2] & runs[1][2]) == n                               # the longer run only adds episodes


def test_resume_reproduces_an_uninterrupted_run(tmp_path):
    cfg = _cfg(tmp_path, SteeringInterface(_bases(2), RULE))
    whole = _run(cfg, tmp_path / "a").run()
    for stop in (300, 750, 1000):
        assert _run(cfg, tmp_path / "b").run(stop_after_steps=stop) is None
    parts = _run(cfg, tmp_path / "b").run()
    assert whole["evals"] == parts["evals"] and whole["steps"] == parts["steps"]
    drop = lambda f: [json.loads(x) for x in f.read_text().splitlines()]
    assert drop(tmp_path / "a/episodes.jsonl") == drop(tmp_path / "b/episodes.jsonl")
    with pytest.raises(RuntimeError):                                       # a directory belongs to one configuration
        _run(dataclasses.replace(cfg, batch=16), tmp_path / "a2").run(stop_after_steps=100)
        _run(cfg, tmp_path / "a2").run()


def test_steering_learns_the_toy_task(tmp_path):
    cfg = _cfg(tmp_path, SteeringInterface.full(D, RULE), budget_steps=8000, warmup_steps=1000, eval_every=4000, updates_per_decision=2,
               eval_episodes=30, final_eval_episodes=60, batch=64, hidden=64, lr=1e-3)
    s = _run(cfg, tmp_path / "l").run()
    assert s["start_success"] < 0.4 and s["final_success"] > 0.9, (s["start_success"], s["final_success"])
