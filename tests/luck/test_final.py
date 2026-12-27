"""The evaluation of final controllers loads every kind of controller so that it acts exactly as in its own training script."""
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from final import load  # noqa: E402

from reframe.fastsim.rollout import make, run_episodes  # noqa: E402

pytestmark = pytest.mark.skipif(not (Path(__file__).resolve().parents[2] / "artifacts/checkpoints").exists(), reason="needs the released checkpoints")
SEED, N = 399, 6


@pytest.fixture(scope="module")
def world():
    return make("can_dppo_e5000", 2)


def outcomes(world, rule):
    return [(float(r["score"]), int(r["length"])) for r in run_episodes(*world, SEED, range(N), rule)]


def test_ppo(world, tmp_path):
    from reframe.luck.train import TrainConfig, evaluate, train
    gen, sim = world
    c = TrainConfig(policy="can_dppo_e5000", seed=SEED, budget=2000, eval_every=2000, eval_episodes=N, n_envs=2, decisions_per_update=128, minibatch=64)
    r = train(gen, sim, np.eye(gen.spec.noise_dim), c, save=tmp_path / "a.pt")
    got = outcomes(world, load(gen, "ppo", tmp_path / "a.pt"))
    assert "".join(str(int(s)) for s, _ in got) == r["evals"][-1]["outcomes"] and np.mean([n for _, n in got]) == pytest.approx(r["evals"][-1]["length"])
    assert evaluate is not None


def test_dsrl(world, tmp_path):
    from reframe.luck.dsrl_sac import Config, train
    gen, sim = world
    c = Config(policy="can_dppo_e5000", seed=SEED, variant="na", magnitude=1.5, budget=2000, eval_every=2000, first_steps=1500, eval_episodes=N, n_envs=2, hidden=32, updates_per_step=0.05)
    r = train(gen, sim, c, save=tmp_path / "a.pt")
    got = outcomes(world, load(gen, "dsrl", tmp_path / "a.pt"))
    assert r["updates"] > 0 and "".join(str(int(s)) for s, _ in got) == r["evals"][-1]["outcomes"] and np.mean([n for _, n in got]) == pytest.approx(r["evals"][-1]["length"])
    assert dataclasses.is_dataclass(c)


def test_untrained_steering_is_the_frozen_policy_with_a_choice_among_equal_candidates(world, tmp_path):
    from reframe.fastsim.rollout import make as _  # noqa: F401
    from reframe.generators.registry import max_episode_steps
    from reframe.luck.select import Selector
    gen, _ = world
    torch.save(Selector(max_episode_steps("can_dppo_e5000"), 4, shift=True), tmp_path / "a.pt")
    a, b = (outcomes(world, load(gen, "steering", tmp_path / "a.pt")) for _ in range(2))
    assert a == b and len(a) == N
    assert outcomes(world, load(gen, "scaled", None, 1.0)) == outcomes(world, load(gen, "frozen", None))


def test_noise_of_a_finished_controller(tmp_path):
    from reframe.luck.select import Selector
    s = Selector(10, 4, np.zeros(2, np.float32), np.ones(2, np.float32))
    torch.save(s, tmp_path / "a.pt")
    s.spread = 0.7
    torch.save(s, tmp_path / "b.pt")
    assert load(None, "steering", tmp_path / "a.pt").spread == 1.0 and load(None, "steering", tmp_path / "b.pt").spread == 0.7
    assert load(None, "steering", tmp_path / "a.pt", 0.5).spread == 0.5
