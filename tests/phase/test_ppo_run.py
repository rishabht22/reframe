"""The PPO learner inside the matrix: learns, resumes to the same result, and refuses phase-dependent bases."""
import json

import numpy as np
import pytest

from reframe.phase import ppo_run
from reframe.phase.interface import SteeringInterface
from reframe.phase.labels import PhaseRule
from tests.experiments.toy import ToyGenerator

RULE = PhaseRule(target_xy=(0.0, 0.0), rest_z=0.8, lift=0.02, near=0.03, hold=0.08, place=0.1)
TRAIN = dict(ckpt="toy", seed=100, budget_steps=1000, n_envs=4, eval_every=500, eval_episodes=8, final_eval_episodes=8, torch_threads=1,
             seed_version=2, backend="serial", env_factory="tests.experiments.toy:make_env",
             ppo=dict(decisions_per_update=128, minibatch=64, kl_mode="target", target_kl=0.05))


def test_run_resumes_to_the_same_summary(tmp_path):
    a, man = ppo_run.run_ppo(dict(TRAIN), tmp_path / "a", generator=ToyGenerator())
    assert ppo_run.run_ppo(dict(TRAIN), tmp_path / "b", generator=ToyGenerator(), max_updates=2) is None
    b, _ = ppo_run.run_ppo(dict(TRAIN), tmp_path / "b", generator=ToyGenerator())
    for s in (a, b):
        s.pop("wall_seconds")
    assert a == b
    assert a["k"] == 4 and a["evals"][0]["steps"] == 0 and a["evals"][-1]["steps"] >= 1000
    assert all(len(e["outcomes"]) == 8 for e in a["evals"])
    assert all(u["kl_update"] <= 0.0551 for u in a["updates"])
    assert "host" not in man["hardware"]


def test_run_stopped_before_its_first_checkpoint_starts_afresh(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "run_start.json").write_text("{}")
    s, _ = ppo_run.run_ppo(dict(TRAIN), tmp_path / "a", generator=ToyGenerator())
    assert s["steps"] >= 1000 and (tmp_path / "a.aborted0" / "run_start.json").exists()


def test_fixed_basis(tmp_path):
    U = np.linalg.qr(np.random.default_rng(0).standard_normal((4, 28, 3)))[0]
    SteeringInterface(np.repeat(U[:1], 4, 0), RULE).save(tmp_path / "fixed.npz")
    SteeringInterface(U, RULE).save(tmp_path / "phase.npz")
    assert np.array_equal(np.load(ppo_run.fixed_basis(tmp_path / "fixed.npz", tmp_path / "u.npy")), U[0])
    with pytest.raises(ValueError):
        ppo_run.fixed_basis(tmp_path / "phase.npz", tmp_path / "v.npy")


def test_untrained_residual_controller_is_evaluated_as_the_frozen_policy(tmp_path):
    from reframe.phase.residual import ResidualGenerator

    class Base(ToyGenerator):
        def decode_normalized(self, s, x): return self.decode(s, x)
        def unnormalize_action(self, a): return a
        def decode(self, s, x): return super().decode(s, x).clamp(-1.0, 1.0)

    ev = []
    for name, extra, gen in (("frozen", {}, Base()),
                             ("residual", dict(residual_scale=0.1, U_path=ppo_run.residual_basis_file(tmp_path / "u.npy", 4)), ResidualGenerator(Base(), 0.1))):
        assert ppo_run.run_ppo(dict(TRAIN) | extra, tmp_path / name, generator=gen, max_updates=1) is None
        rows = [json.loads(x) for x in (tmp_path / name / "eval_episodes.jsonl").read_text().splitlines()]
        ev.append([(r["seed"], r["ret"]) for r in rows if r["update"] == 0])
    assert len(ev[0]) == 8 and ev[0] == ev[1]
