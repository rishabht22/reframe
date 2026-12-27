"""PPO on the walking robots: rewards in every step, falling ends the episode for the learner."""
import numpy as np
import pytest

from reframe.luck import train as tr


@pytest.mark.slow
def test_training_on_returns_runs_and_resumes(tmp_path, monkeypatch):
    from reframe.fastsim.rollout import make
    try:
        gen, sim = make("walker2d", 8)
    except (FileNotFoundError, OSError) as e:
        pytest.skip(f"released checkpoint is not here: {e}")
    c = tr.TrainConfig(policy="walker2d", seed=399, objective="return", budget=9000, eval_every=3000, eval_episodes=8, decisions_per_update=256)
    B, f, calls, evaluate, seen, gae = np.eye(gen.spec.noise_dim), tmp_path / "run.pt", [], tr.evaluate, [], tr.compute_gae

    def look(rew, disc, term, done, *a):
        seen.append((rew, term, done))
        return gae(rew, disc, term, done, *a)
    monkeypatch.setattr(tr, "compute_gae", look)
    whole = tr.train(gen, sim, B, c)
    assert whole["start"] > 100                                                     # a return, not a success rate
    rew, term, done = (np.concatenate(q) for q in zip(*seen))
    assert 0.02 < rew.mean() < 0.06                                                 # four steps, each about a hundredth
    assert (done >= term).all()

    class Stop(Exception):
        pass

    def dies(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            raise Stop
        return evaluate(*a, **k)
    monkeypatch.setattr(tr, "evaluate", dies)
    with pytest.raises(Stop):
        tr.train(gen, sim, B, c, resume=f)
    monkeypatch.setattr(tr, "evaluate", evaluate)
    gen, sim = make("walker2d", 8)
    again = tr.train(gen, sim, B, c, resume=f)
    assert again["evals"] == whole["evals"] and [q["kl"] for q in again["log"]] == [q["kl"] for q in whole["log"]]
