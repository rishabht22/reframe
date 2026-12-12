import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from probe_gonogo_power import one


def test_oracle_map_verdicts_follow_planted_gain():
    assert all(one(0.04, 0.0, s, 0, oracle=True)["verdict"] == "no-go" for s in range(3))
    o = one(0.04, 0.55, 0, 0, oracle=True)
    assert o["verdict"] == "go" and o["gain"]["lo"] > 0 and o["blocks_positive"] == 3
    assert o["linear_energy"]["lo"] > 0
