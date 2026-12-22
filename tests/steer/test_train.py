"""Short real adaptation runs on Can: gating, the residual baseline, the frozen policy, and exact continuation."""
import json
import pickle
from dataclasses import replace

import numpy as np
import pytest

from reframe.generators.registry import CHECKPOINTS, CKPT_ROOT
from reframe.steer.agent import AgentConfig
from reframe.steer.interface import ResidualInterface, full, save_interface
from reframe.steer.results import collect
from reframe.steer.train import RunConfig, Runner

CKPT = "can_dppo_e5000"
pytestmark = pytest.mark.skipif(not (CKPT_ROOT / CHECKPOINTS[CKPT][1]).exists(), reason="released checkpoint not downloaded")


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    from reframe.steer.rollout import Policy, base_episode, make_env
    d = tmp_path_factory.mktemp("steer")
    pol = Policy(CKPT)
    env = make_env(pol)
    with open(d / "source.pkl", "wb") as f:
        pickle.dump([base_episode(env, pol, s, 8) for s in (10_000_000, 10_000_001)], f)
    save_interface(d / "full.npz", full(28, 4))
    save_interface(d / "grasp.npz", full(28, 4, [0, 1, 0, 0]))
    save_interface(d / "residual.npz", ResidualInterface("residual", 0.1, [1, 1, 1, 1]))

    def cfg(itf, **kw):
        agent = AgentConfig(hidden=32, batch=32, n_step=15, alpha_init=0.2, alpha_lr=3e-3, **kw.pop("agent", {}))
        return RunConfig(CKPT, "success", str(d / f"{itf}.npz"), 0, source=str(d / "source.pkl"), source_episodes=2, critic_updates=20, actor_updates=20,
                         agent=agent, **{**dict(budget=600, eval_episodes=1, save_every=300), **kw})
    return cfg


@pytest.mark.slow
@pytest.mark.parametrize("itf,agent", [("grasp", {}), ("residual", {}), ("full", dict(actor="squash", critic="aliased"))])
def test_runs_finish_and_are_recorded(setup, tmp_path, itf, agent):
    out = tmp_path / itf / "s0"
    r = Runner(setup(itf, agent=agent), out)
    r.run()
    rec = collect(out)
    assert rec["train"]["steps"][-1] >= 600 and rec["eval"]["steps"] == [0, rec["train"]["steps"][-1]]
    if itf == "grasp":                                    # only grasp decisions reach the learner
        assert rec["kl"][1] > 0 and rec["kl"][0] == rec["kl"][2] == rec["kl"][3] == 0
        assert (r.replay.data["s"][:r.replay.n, -4:] == [0, 1, 0, 0]).all()
        assert sum(p[1] for p in rec["train_phase"]) < r.replay.n < sum(map(sum, rec["train_phase"])) + 2 * 75
    assert np.isfinite(r.replay.data["s"][:r.replay.n]).all()


@pytest.mark.slow
def test_without_source_the_frozen_policy_is_evaluated(setup, tmp_path):
    out = tmp_path / "frozen" / "s0"
    r = Runner(replace(setup("full", budget=0, eval_episodes=2), source=""), out)
    r.run()
    assert len(collect(out)["eval"]["steps"]) == 2 and r.agent.updates == 0 and r.replay.n == 0
    assert np.all(r.agent.act(r.features(r.env.reset(1), 0), None) == 0)


@pytest.mark.slow
def test_interrupted_run_continues_exactly(setup, tmp_path):
    a, b = tmp_path / "a" / "s0", tmp_path / "b" / "s0"
    Runner(setup("grasp"), a).run()

    class Stop(Exception):
        pass
    r = Runner(setup("grasp"), b)
    save = r.save

    def once():                                           # stop at the first save inside the online stage
        save()
        if r.steps:
            raise Stop
    r.save = once
    with pytest.raises(Stop):
        r.run()
    with open(b / "train.jsonl", "a") as f:               # a row written after the save must be dropped
        f.write('{"junk": 1}\n')
    Runner(setup("grasp"), b).run()
    assert (a / "train.jsonl").read_text() == (b / "train.jsonl").read_text()
    assert (a / "eval.jsonl").read_text() == (b / "eval.jsonl").read_text()
    assert np.array_equal(np.load(a / "actor.npz")["pi"], np.load(b / "actor.npz")["pi"])
    assert json.loads((a / "done.json").read_text())["updates"] == json.loads((b / "done.json").read_text())["updates"]


def test_stored_draws_equal_fresh_decoding(setup):
    from reframe.steer.rollout import Policy
    c = setup("full")
    with open(c.source, "rb") as f:
        e = pickle.load(f)[0]
    pol = Policy(CKPT)
    a, _ = pol.decode(e["obs"][e["start"][3]], np.concatenate([e["w"][3:4], e["wx"][3]]))
    np.testing.assert_allclose(a, np.concatenate([e["a"][3:4], e["ax"][3]]), atol=1e-5)


def test_untrained_steering_repeats_the_frozen_episode(setup):
    """Before learning, every noise interface gives the same episode as the frozen policy with the same noise."""
    ep = [Runner(setup(i), "unused").episode(30_000_001, np.random.default_rng(5)) for i in ("full", "grasp")]
    assert ep[0] == ep[1]


def test_reloaded_run_repeats_its_evaluation_and_offsets_move_only_the_object(setup, tmp_path):
    from reframe.steer.rollout import shift_object
    from reframe.steer.train import load_run
    out = tmp_path / "m" / "r0"
    Runner(setup("grasp", budget=0), out).run()
    r, row = load_run(out), json.loads((out / "eval.jsonl").read_text())
    ep = r.episode(r.eval_seeds[0], np.random.default_rng([r.eval_seeds[0], 11]))
    assert all(row[k] == ep[k] for k in ("length", "success", "path", "phase"))
    obs = r.env.reset(3)
    d = np.array([0.01, -0.02, 0.0])
    o = shift_object(obs, d)
    assert np.allclose(o[9:12] - obs[9:12], d) and np.isclose(np.linalg.norm(o[16:19] - obs[16:19]), np.linalg.norm(d))
    assert np.array_equal(np.delete(o, [9, 10, 11, 16, 17, 18]), np.delete(obs, [9, 10, 11, 16, 17, 18]))


@pytest.mark.slow
def test_evaluation_runs_to_the_benchmark_limit_and_training_to_the_objective_limit(setup, tmp_path):
    r = Runner(replace(setup("full"), objective="fast"), tmp_path / "f" / "s0")
    ev = [r.episode(s, np.random.default_rng(s)) for s in range(8)]
    tr = [r.episode(s, np.random.default_rng(s), train=True) for s in range(8)]
    assert max(e["length"] for e in ev) > 200 and max(e["length"] for e in tr) == 200
    for a, b in zip(ev, tr):                               # the same noise gives the same first 200 steps, hence the same outcome
        assert a["objective"] == b["objective"] == float(a["success"] and a["length"] <= 200)
        assert not (b["success"] and not a["success"])
