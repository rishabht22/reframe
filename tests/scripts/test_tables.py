import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from make_tables import render_own  # noqa: E402


def test_own_noise_table_has_one_row_per_method_in_the_right_columns():
    iv = lambda m: dict(mean=m, ci95=[m - 0.1, m + 0.1])
    setting = lambda b: dict(frozen=iv(b), methods={m: dict(frozen_without_this_noise=iv(b + 0.01), sampled=iv(b + 0.02), without_own=iv(b + 0.03)) for m in ("balanced_k4", "raw_k4")})
    text = render_own(dict(D1=setting(0.4), D2=setting(0.6)))
    rows = [r for r in text.splitlines() if r.startswith(("Balanced &", "Raw &"))]
    assert len(rows) == 2
    for r in rows:
        assert [c.split("\\,")[0].strip() for c in r.split("&")[1:]] == ["40.0", "41.0", "42.0", "43.0", "60.0", "61.0", "62.0", "63.0"]
        assert r.count("&") == 8 and r.endswith("\\\\")
