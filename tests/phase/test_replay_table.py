"""Replay summaries pair by seed: with the frozen policy under the same condition, and with the training run under normal conditions."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from replay_table import build  # noqa: E402


def test_pairs_and_extra_seeds():
    cfg = dict(methods=["frozen", "a", "b"], seeds=[1, 2], more_seeds={"frozen": [3], "a": [3]}, conditions={"err": {}})
    score = {("frozen", 1): 0.4, ("frozen", 2): 0.2, ("frozen", 3): 0.3, ("a", 1): 0.5, ("a", 2): 0.3, ("a", 3): 0.4, ("b", 1): 0.6, ("b", 2): 0.4}
    t = build(cfg, lambda c, m, s: score[m, s], lambda m, s: score[m, s] + 0.05)["err"]
    assert t["a"]["n"] == 3 and t["b"]["n"] == 2
    assert t["a"]["minus_frozen"]["mean"] == pytest.approx(0.1) and t["b"]["minus_frozen"]["mean"] == pytest.approx(0.2)
    assert all(t[m]["minus_trained"]["mean"] == pytest.approx(-0.05) for m in t) and "minus_frozen" not in t["frozen"]


def test_named_pairs_are_compared_seed_by_seed():
    cfg = dict(methods=["a", "b"], seeds=[1, 2], conditions={"c": {}}, pairs=[["a", "b"]])
    score = {("a", 1): 0.5, ("a", 2): 0.7, ("b", 1): 0.4, ("b", 2): 0.2}
    t = build(cfg, lambda c, m, s: score[m, s], lambda m, s: 0.0)["c"]
    assert t["a"]["minus_b"]["mean"] == pytest.approx(0.3) and "minus_a" not in t["b"]
