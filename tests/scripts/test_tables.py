import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from make_tables import render_less, render_own  # noqa: E402


def test_own_noise_table_has_one_row_per_method_in_the_right_columns():
    iv = lambda m: dict(mean=m, ci95=[m - 0.1, m + 0.1])
    setting = lambda b: dict(frozen=iv(b), methods={m: dict(frozen_without_this_noise=iv(b + 0.01), sampled=iv(b + 0.02), without_own=iv(b + 0.03)) for m in ("balanced_k4", "raw_k4")})
    text = render_own(dict(D1=setting(0.4), D2=setting(0.6)))
    rows = [r for r in text.splitlines() if r.startswith(("Balanced &", "Raw &"))]
    assert len(rows) == 2
    for r in rows:
        assert [c.split("\\,")[0].strip() for c in r.split("&")[1:]] == ["41.0", "42.0", "43.0", "61.0", "62.0", "63.0"]
        assert r.count("&") == 6 and r.endswith("\\\\")


def test_less_noise_table_uses_the_same_seeds_in_every_row_and_pairs_each_frozen_score_with_its_controller():
    per = lambda *v: dict(per_seed={str(200 + i): x for i, x in enumerate(v)})
    own = dict(D1=dict(frozen=per(0.40, 0.50), methods={m: dict(sampled=per(b, b), without_own=per(b + 0.01, b + 0.01), frozen_without_this_noise=per(b + 0.02, b + 0.02)) for m, b in (("balanced_k4", 0.6), ("raw_k4", 0.5))}))
    silent = dict(D1={m: per(0.1, 0.1, 0.9) for m in ("frozen", "balanced_k4", "raw_k4")})                        # a third seed, which the table must leave out
    scaled = dict(D1=dict(frozen=per(0.2, 0.2), balanced_k4=per(0.3, 0.3), raw_k4=per(0.25, 0.25)))
    rows = [[c.strip(" \\") for c in r.split("&")] for r in render_less(own, silent, scaled).splitlines() if r.count("&") == 3 and not r.startswith("Random")]
    assert [r[1:] for r in rows] == [["45", "60", "50"], ["62", "61", "--"], ["52", "--", "51"], ["20", "30", "25"], ["10", "10", "10"]]
