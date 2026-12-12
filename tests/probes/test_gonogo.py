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


def test_random_layouts_vary_and_oracle_reaches_the_target_gain():
    import numpy as np
    from probe_gonogo_power import random_layout, ALIGNED, calibrate
    ls = [random_layout(s) for s in range(40)]
    assert len(set(ls)) > 30 and all(len(set(l)) == 4 for l in ls) and ALIGNED not in ls
    assert len({l[3] for l in ls}) > 15                                  # the context coordinate varies too
    # the true-subspace oracle gain does not depend on the layout: ~ the calibrated target for every one of several layouts
    for structure, rq in (("flip", 0.0138), ("smooth", 0.0169), ("varying", 0.0235)):
        g = [one(structure, rq, 900 + s, oracle=True, true_U=True, layout="random", n_boot=2)["gain"]["est"] for s in range(6)]
        assert abs(np.mean(g) - 0.30) < 0.06 and min(g) > 0.15, (structure, g)


def test_repeat_sensitivity_drops_first_occurrence_repeats_and_keeps_primary_verdict():
    a = one("flip", 0.04, 3, oracle=True, plant_repeats=20, use_mask=False)      # same planted data, no sensitivity option
    b = one("flip", 0.04, 3, oracle=True, plant_repeats=20)
    assert a["verdict"] == b["verdict"] and a["gain"] == b["gain"]            # the primary analysis uses all draws
    s = b["sensitivity_first_occurrence"]
    assert s["n_dropped"] == 20 and "same_verdict" in s and b["reported_verdict"] in ("go", "no-go", "inconclusive")
    assert "sensitivity_first_occurrence" not in a
    from reframe.experiments.source_gonogo import first_occurrence_masks
    import numpy as np
    x = np.random.default_rng(0).standard_normal((3, 4, 5)); y = np.random.default_rng(1).standard_normal((3, 4, 5)); y[1, 2] = x[0, 1]; y[2, 3] = y[2, 0]
    m = first_occurrence_masks({"a": x, "b": y})
    assert m["a"].all() and (~m["b"]).sum() == 2 and not m["b"][1, 2] and not m["b"][2, 3] and m["b"][2, 0]
