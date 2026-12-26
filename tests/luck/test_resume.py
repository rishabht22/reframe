"""A run that is stopped and continued must end exactly like one that was never stopped."""
import numpy as np
import pytest

from reframe.luck import train as tr


@pytest.mark.slow
def test_resumed_training_is_identical(tmp_path, monkeypatch):
    from reframe.fastsim.rollout import make
    try:
        gen, sim = make("lift_dppo_e5000", 8)
    except (FileNotFoundError, OSError) as e:
        pytest.skip(f"released checkpoint is not here: {e}")
    c = tr.TrainConfig(policy="lift_dppo_e5000", seed=399, budget=12000, eval_every=4000, eval_episodes=8, decisions_per_update=256)
    B, f = np.eye(gen.spec.noise_dim), tmp_path / "run.pt"
    whole = tr.train(gen, sim, B, c)

    class Stop(Exception):
        pass
    calls = []

    def dies(*a, **k):                                              # the third evaluation never comes back
        calls.append(1)
        if len(calls) == 3:
            raise Stop
        return evaluate(*a, **k)
    evaluate = tr.evaluate
    monkeypatch.setattr(tr, "evaluate", dies)
    with pytest.raises(Stop):
        tr.train(gen, sim, B, c, resume=f)
    monkeypatch.setattr(tr, "evaluate", evaluate)
    assert f.exists()
    gen, sim = make("lift_dppo_e5000", 8)                           # a new process would start like this
    again = tr.train(gen, sim, B, c, resume=f)
    assert again["evals"] == whole["evals"] and again["log"] == whole["log"] and again["episodes"] == whole["episodes"]
    with pytest.raises(AssertionError):
        tr.train(gen, sim, B, tr.TrainConfig(policy="lift_dppo_e5000", seed=398), resume=f)
