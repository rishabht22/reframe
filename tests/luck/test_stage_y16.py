import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import stage_x59
import stage_y16 as y


def test_the_algorithm_is_the_one_that_was_chosen_on_the_development_policies():
    dev, a = y.read("configs/phase3/x56_final.json"), y.read("configs/phase3/y16_ours.json")
    assert a["settings"]["ours"] == dev["settings"]["final"] and a["common"] == dev["common"] and a == y.ours()
    assert len(a["policies"]) == 14 and not set(a["policies"]) & set(dev["policies"]) and not set(a["seeds"]) & set(dev["seeds"])


def test_every_policy_gets_ppo_with_the_same_steps():
    old, new = y.read("configs/phase3/y14_ppo.json"), y.ppo()
    S = {**old["settings"], **new["settings"]}
    assert {s["policy"] for s in S.values()} == set(y.ours()["policies"]) and len(S) == 28 and all(s["train"]["budget"] == 1_000_000 for s in S.values())


def test_an_ablation_changes_one_thing():
    a, dev = y.read("configs/phase3/x59_ablations.json"), y.read("configs/phase3/x56_final.json")["settings"]["final"]
    assert set(a["settings"]) == set(stage_x59.CHANGES) and all({k: v for k, v in s.items() if k not in dev} == stage_x59.CHANGES[n] and s["learner"] == dev["learner"] for n, s in a["settings"].items())


def test_no_variation_of_the_outcome_means_no_efficiency():
    import numpy as np
    from estimators import correlations
    from steer import defined
    g = np.random.default_rng(0)
    z, c, one = g.normal(size=64), g.normal(size=64) + 1, np.ones(64)
    for y in (np.zeros(64), one):
        r = defined(correlations(z, dict(short=c, full=c), one, y), y)
        assert set(r) == {"short", "full", "episode"} and all(v == (0.0, 0.125) for v in r.values())
    y = (z > 0).astype(float)
    r = correlations(z, dict(short=c), one, y)
    assert defined(r, y) is r


def test_without_any_success_the_next_iteration_gives_the_standard_deviation():
    from judge_y14 import steps
    from steer import frozen_sd
    assert frozen_sd([dict(sd=0.0)]) == 1.0 and frozen_sd([dict(sd=0.0), dict(sd=0.2), dict(sd=0.4)]) == 0.2 and frozen_sd([dict(sd=0.5), dict(sd=0.2)]) == 0.5
    H = [dict(iteration=0, sd=0.0, score=0.0, budget=0.0, predicted=0.0), dict(iteration=1, sd=0.2, score=0.04, budget=3.0, predicted=0.08), dict(iteration=2, sd=0.3, score=0.1, budget=0.0, predicted=0.1)]
    q, = steps([dict(policy="transport_mlp", seed=450, history=H)])
    assert abs(q["predicted"] - 0.2) < 1e-9 and abs(q["measured"] - 0.3) < 1e-9
