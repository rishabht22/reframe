"""Acting with and without the noise in the steered directions: pairing by seed and the choice of the better mode."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from own_noise import compare  # noqa: E402


def test_better_mode_is_chosen_per_method_and_differences_are_paired():
    sampled = {"a": {1: 0.6, 2: 0.5, 3: 0.9}, "b": {1: 0.5, 2: 0.4}}                # seed 3 was not replayed
    own = {"a": {1: 0.8, 2: 0.7}, "b": {1: 0.1, 2: 0.2}}
    r = compare(sampled, own, {"a": {1: 0.7, 2: 0.6}}, {1: 0.4, 2: 0.3}, "a", "b")
    assert r["methods"]["a"]["better_mode"] == "without_own" and r["methods"]["b"]["better_mode"] == "sampled"
    assert r["methods"]["a"]["change"]["mean"] == pytest.approx(0.2) and r["methods"]["b"]["change"]["mean"] == pytest.approx(-0.3)
    d = r["ours_minus_reference"]
    assert [d[k]["mean"] for k in ("sampled", "without_own", "better_mode")] == pytest.approx([0.1, 0.6, 0.3])
    assert r["methods"]["a"]["controller_minus_frozen_both_without"]["mean"] == pytest.approx(0.1) and r["methods"]["a"]["frozen_change"]["mean"] == pytest.approx(0.3)
    assert "frozen_change" not in r["methods"]["b"]
