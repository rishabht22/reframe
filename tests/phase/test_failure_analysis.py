"""Every episode gets exactly one outcome, and differences to the frozen policy are paired by seed."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from failure_analysis import OUTCOMES, outcome, table  # noqa: E402

RULE = dict(rest_z=0.86, lift=0.02)
REST, UP = 0.86, 0.95


@pytest.mark.parametrize("success, objective, heights, expected", [
    (True, True, [REST, UP, REST], "met"), (True, False, [REST, UP, REST], "missed"), (False, False, [REST, UP, UP], "held"),
    (False, False, [REST, UP, REST], "dropped"), (False, False, [REST, 0.87, REST], "not lifted")])
def test_outcome(success, objective, heights, expected):
    assert outcome(dict(success=success, objective=objective), heights, RULE["rest_z"], RULE["lift"]) == expected


def test_table():
    def seed(*episodes):
        paths = {}
        for e, h in enumerate(episodes):
            paths[f"ep{e:03d}"] = np.zeros((len(h), 23)); paths[f"ep{e:03d}"][:, 11] = h
        return [dict(success=False, objective=False)] * len(episodes), paths
    held, not_lifted = [REST, UP], [REST, REST]
    t = table({"frozen": {"1": seed(held, not_lifted), "2": seed(not_lifted, not_lifted)}, "a": {"1": seed(held, held), "2": seed(held, not_lifted)}}, RULE)
    assert t["a"]["held"]["minus_frozen"]["mean"] == 0.5 and t["a"]["held"]["minus_frozen"]["std"] == 0
    assert all(abs(sum(t[m][k]["mean"] for k in OUTCOMES) - 1) < 1e-12 for m in t)
