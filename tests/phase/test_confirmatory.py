"""The registered primary analysis on made-up numbers."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from confirmatory import analyse, t_interval  # noqa: E402


def spec(seeds_b=None):
    cfg = lambda n, s: dict(name=n, seeds=s, methods={"bal": {}, "raw": {}, "full": {"seeds": [0, 1, 2]}})
    return dict(ours="bal", reference="raw", others=["full"], settings=[dict(name="A", cfg=cfg("a", [0, 1, 2, 3]), metric="success_auc"),
                                                                       dict(name="B", cfg=cfg("b", seeds_b or [0, 1, 2, 3]), metric="success_auc")])


def loader(effect):
    noise = np.random.default_rng(0).normal(0, 0.01, (2, 4))
    return lambda name, m, k: dict(success_auc=0.5 + (effect if m == "bal" else 0) + (noise["ab".index(name), k] if m == "bal" else 0), final_success=0.6, start_success=0.5)


def test_t_interval_matches_a_known_case():
    r = t_interval([1.0, 2.0, 3.0])                               # t(0.975, 2) = 4.3027, standard error 1 / sqrt(3)
    assert r["mean"] == 2.0 and r["ci95"][1] - 2.0 == pytest.approx(4.302653 / np.sqrt(3), rel=1e-5)


@pytest.mark.parametrize("effect,verdict", [(0.1, "supported"), (-0.1, "contradicted"), (0.0, "unresolved")])
def test_verdict_and_pooling(effect, verdict):
    r = analyse(spec(), loader(effect))
    a, b = (r["settings"][n]["difference"]["per_seed"] for n in "AB")
    assert r["primary"]["per_seed"] == pytest.approx({k: (a[k] + b[k]) / 2 for k in a}) and r["primary"]["n"] == 4
    assert r["primary"]["verdict"] == verdict
    assert r["settings"]["A"]["methods"]["full"]["ours_minus_this_auc"]["n"] == 3
    assert r["settings"]["A"]["methods"]["full"]["gain"]["mean"] == pytest.approx(0.1) and r["settings"]["A"]["methods"]["full"]["gain"]["n"] == 3


def test_settings_must_share_seeds():
    with pytest.raises(ValueError):
        analyse(spec([0, 1, 2]), loader(0.0))
