import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from budget import compare  # noqa: E402


def run(start, final, nats):
    return dict(start=start, final=final, evals=[dict(cost=0.0), dict(cost=nats)])


def test_pairs_are_compared_and_judged():
    K = [(s, "full", i) for s in ("a", "b") for i in range(4)]
    r = compare({k: run(0.5, 0.5 + 0.01 * k[2], 30.0) for k in K}, {k: run(0.5, 0.3, 400.0) for k in K}, draws=500)
    assert r["passed"] and abs(r["limited_minus_usual"]["value"] - 0.215) < 1e-9 and abs(r["usual_minus_frozen"]["value"] + 0.2) < 1e-9
    assert r["pairs"] == 8 and r["median_nats_limited"] == 30 and r["by_policy"]["a"]["usual"] == 0.3
    same = {k: run(0.5, 0.5 + (0.1 if k[2] % 2 else -0.1), 30.0) for k in K}
    assert not compare(same, {k: run(0.5, 0.5, 30.0) for k in K}, draws=500)["passed"]
