import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from probe_gonogo_power import one


def test_oracle_map_verdicts_follow_planted_gain():
    assert all(one("flip", 0.0, s, oracle=True)["verdict"] == "no-go" for s in range(3))
    o = one("flip", 0.04, 0, oracle=True)
    assert o["gain"]["est"] > 0.2 and o["gain"]["lo"] > 0 and o["blocks_positive"] == 3 and o["linear_energy"]["lo"] > 0
