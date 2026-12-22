import importlib.util
import json

from reframe.paths import REPO

spec = importlib.util.spec_from_file_location("summarise_matrix", REPO / "scripts/summarise_matrix.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_pairs_by_seed_and_reports_missing_runs(tmp_path):
    val = {("a", 1): .5, ("a", 2): .6, ("a", 3): .7, ("b", 1): .4, ("b", 2): .5, ("b", 3): .6, ("c", 1): .9}
    for (m, s), v in val.items():
        (tmp_path / f"{m}_s{s}.json").write_text(json.dumps(dict(summary=dict(k=2, start_success=.1, success_auc=v, final_success=v))))
    t = mod.summarise(dict(name="x", methods=dict(a={}, b={}, c={}), seeds=[1, 2, 3]), tmp_path, "b")
    d = t["methods"]["a"]["success_auc"]["minus_reference"]
    assert abs(d["mean"] - .1) < 1e-9 and d["n"] == 3 and d["ci95"] is None          # no interval below 5 seeds
    assert t["missing"] == ["c_s2", "c_s3"]
    c = t["methods"]["c"]["success_auc"]["minus_reference"]
    assert c["seeds"] == [1] and c["only_in_b"] == [2, 3]
