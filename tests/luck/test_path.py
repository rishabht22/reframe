"""The rounds are resumed where they stopped, and every step is compared with the prediction written before it."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import path as P  # noqa: E402

CFG = dict(name="toy", family="shift", episodes=64, folds=2, dose=3, rounds=3, seeds=[1], policies=["toy"])


class Fake:
    """Stands in for the simulator and the fit: success rises by 0.1 per round, the score of an episode is half right."""

    def __init__(self, stop=None):
        self.calls, self.stop = [], stop

    def __call__(self, f, jobs, workers):
        if f is P.run_block:
            self.calls.append(jobs[0][1])
            if self.stop is not None and len(self.calls) > self.stop:
                raise KeyboardInterrupt
            p = 0.3 + 0.1 * (jobs[0][1] % 100)
            r = np.random.default_rng(jobs[0][1])
            y = r.random(64) < p
            return [([dict(obs=np.zeros((2, 3)), fresh=np.full((2, 1), 2.0 * y[e] - 1), reward=np.array([0.0, y[e]]), score=float(y[e]), length=2) for e in b[2]], len(b[2]) * 1.0) for b in jobs]
        d = np.load(jobs[0][1])
        z = np.bincount(d["row"], d["noise"][:, 0]) + np.random.default_rng(0).standard_normal(64)
        return [(("judge", len(self.calls)), 4.0), *(np.where(np.arange(64) % 2 == k, z, 0.0) for k in (0, 1))]


def test_resumed_run_equals_an_uninterrupted_one(tmp_path, monkeypatch):
    out = []
    for name, stop in (("a", None), ("b", 2)):
        monkeypatch.setattr(P, "ROOT", tmp_path / name)
        if stop:
            monkeypatch.setattr(P, "spread", Fake(stop))
            with pytest.raises(KeyboardInterrupt):
                P.path(CFG, "toy", 1, 4)
        g = Fake()
        monkeypatch.setattr(P, "spread", g)
        P.path(CFG, "toy", 1, 4)
        out.append(json.loads((tmp_path / name / "results/toy/toy__s1.json").read_text()))
    assert g.calls == [102, 103]                                    # rounds 0 and 1 were not run again
    assert out[0] == out[1] and len(out[0]["rounds"]) == 4 and "predicted" not in out[0]["rounds"][-1]


def test_points_compare_a_step_with_the_prediction_before_it():
    r = dict(policy="p", seed=1, rounds=[dict(round=0, score=0.5, sd=0.5, se=0.03, r2=0.1, predicted=0.7), dict(round=1, score=0.6, sd=0.49, se=0.04, r2=0.0, predicted=0.6), dict(round=2, score=0.55, sd=0.5, se=0.03)])
    a, b = P.points([r])
    assert (a["step"], b["step"]) == (1, 2)
    assert a["predicted_gain"] == pytest.approx(0.4) and a["gain"] == pytest.approx(0.2) and a["se"] == pytest.approx(0.1)
    assert b["predicted_gain"] == 0 and b["gain"] == pytest.approx(-0.05 / 0.49)
