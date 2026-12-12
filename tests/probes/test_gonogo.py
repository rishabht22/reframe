import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from probe_gonogo_power import one


def test_oracle_map_verdicts_follow_planted_gain():
    assert all(one("flip", 0.0, s, oracle=True)["verdict"] == "no-go" for s in range(3))
    o = one("flip", 0.04, 0, oracle=True)
    assert o["gain"]["est"] > 0.2 and o["gain"]["lo"] > 0 and o["blocks_positive"] == 3 and o["linear_energy"]["lo"] > 0


def test_sensitivity_exclusion_changes_only_the_reported_sensitivity_line():
    ex = [0, 1, 2, 3, 4, 5, 6, 7, 9]
    a = one("flip", 0.04, 3, oracle=True)
    b = one("flip", 0.04, 3, oracle=True, exclude_test=ex)
    assert a["verdict"] == b["verdict"] and a["gain"] == b["gain"] and a["linear_energy"] == b["linear_energy"]
    assert "sensitivity_without_states" not in a
    s = b["sensitivity_without_states"]
    assert s["excluded"] == ex and s["n_kept"] == 128 - len(ex) and s["gain"]["est"] != a["gain"]["est"]
