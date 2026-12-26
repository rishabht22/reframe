import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from rounds_judge import judge, stop  # noqa: E402


def run(policy, scores, r2, low):
    R = [dict(round=q, score=s, sd=0.5, se=0.01, nats=3.0 * q, steps=100) for q, s in enumerate(scores)]
    for q, r in enumerate(R[:-1]):
        r.update(r2=r2[q], ci=[low[q], r2[q] + 0.01], predicted=scores[q] + 0.9 * (scores[q + 1] - scores[q]))
    return dict(policy=policy, seed=1, rounds=R)


def test_stop_is_the_first_round_whose_interval_includes_zero():
    a = run("a", [0.4, 0.6, 0.7, 0.7], [0.04, 0.02, 0.0], [0.03, 0.01, -0.01])
    assert stop(a["rounds"]) == 2
    assert stop(run("b", [0.4, 0.4], [0.0], [-0.01])["rounds"]) == 0
    assert stop(run("c", [0.4, 0.6], [0.1], [0.05])["rounds"]) == 1


def test_judgement_separates_the_two_groups():
    A = [run(p, [0.4, 0.5 + d, 0.6 + d, 0.7 + 2 * d], [0.04, 0.02, 0.02], [0.03, 0.01, 0.01]) for p, d in (("a", 0.0), ("b", 0.05), ("c", 0.02))]
    B = [run("z", [0.3, 0.31, 0.3, 0.3], [0.0, 0.0, 0.0], [-0.01] * 3)]
    r = judge(A + B, ["a", "b", "c"], ["z"])
    assert r["passed"] == dict(law=True, gain=True) and r["by_policy"]["z"]["at_stop"] == 0
    assert r["by_policy"]["a"]["steps"] == 300 and abs(r["leave"]["value"]) < 1e-9
    assert not judge(B * 2, ["z"], [])["passed"]["gain"]
