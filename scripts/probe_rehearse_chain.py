"""Rehearsal of select -> freeze -> test on REHEARSAL_* run directories (see probe_make_rehearsal.py).  Checks the refusals, both paths
(map selected / no map selected) and that the reported fields are present and finite.  Rehearsal numbers mean nothing.
  python scripts/probe_rehearse_chain.py --run REHEARSAL_can_v1 --work DIR"""
import argparse, json, math, os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))
import probe_gonogo_real as real
import probe_write_freeze as pwf
from reframe.probes.common import PROBE_ROOT

ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--work", required=True); ap.add_argument("--device", default="cpu")
a = ap.parse_args()
assert a.run.startswith("REHEARSAL_") and real.is_rehearsal(a.run), "rehearsal runs only"
root, work = PROBE_ROOT / a.run, Path(a.work); work.mkdir(parents=True, exist_ok=True)
base = dict(lr=3e-3, lam=1e-3, hidden=64, group_batch=16, weight_decay=0.0, eval_every=50, patience=0, shared=True)
S = {"A": {"gate_passed": True, "settings": {"fast": {**base, "updates": 300}}}, "B": {"gate_passed": False, "settings": {"fast": {**base, "updates": 0}}}}
for k, v in S.items():
    (work / f"settings_{k}.json").write_text(json.dumps(v))
common = ["--run", a.run, "--rehearsal", "--device", a.device, "--n-boot", "200", "--n-perm", "10"]
log = []

def expect_refusal(name, fn):
    try:
        fn()
    except (SystemExit, PermissionError, FileNotFoundError) as e:
        log.append((name, "refused", str(e)[:100])); print("refused as required:", name, "|", str(e)[:100], flush=True); return
    raise AssertionError(f"{name}: expected a refusal")

def reset():                                                  # rehearsal only: allowed because this is a REHEARSAL_* run
    for f in ("freeze.json", "test_opened.json"):
        (root / f).unlink(missing_ok=True)

reset()
# --- refusals before any freeze
expect_refusal("test without freeze", lambda: real.main(["test", "--selection", str(work / "selA"), "--out", str(work / "resA.json")] + common))
expect_refusal("real-run flag misuse", lambda: real.main(["select", "--run", "ext_can_e5000_v1", "--rehearsal", "--settings", str(work / "settings_A.json"), "--out", str(work / "x")]))
expect_refusal("rehearsal run without the flag", lambda: real.main(["select", "--run", a.run, "--settings", str(work / "settings_A.json"), "--out", str(work / "y")]))
selA = real.main(["select", "--settings", str(work / "settings_A.json"), "--out", str(work / "selA")] + common)
selB = real.main(["select", "--settings", str(work / "settings_B.json"), "--out", str(work / "selB")] + common)
print("map selected path A:", not selA["no_map_selected"], "| no-map path B:", selB["no_map_selected"], flush=True)
results = {}
for tag, sel in (("A", selA), ("B", selB)):
    reset()
    d = work / f"sel{tag}"
    pwf.write_freeze(a.run, d, confirmed=True)
    expect_refusal(f"{tag}: freeze overwrite", lambda: pwf.write_freeze(a.run, d, confirmed=True))
    f = d / "settings.json"; orig = f.read_text()
    f.write_text(orig + " ")                                                 # a changed file
    expect_refusal(f"{tag}: changed settings file", lambda: real.main(["test", "--selection", str(d), "--out", str(work / f"res{tag}.json")] + common))
    f.write_text(orig)
    fs = d / "selection.json"; orig2 = fs.read_text(); fs.write_text(orig2 + " ")
    expect_refusal(f"{tag}: changed selection.json", lambda: real.main(["test", "--selection", str(d), "--out", str(work / f"res{tag}.json")] + common))
    fs.write_text(orig2)
    assert not (root / "test_opened.json").exists(), "refusals must happen before the test split is opened"
    res = real.main(["test", "--selection", str(d), "--out", str(work / f"res{tag}.json")] + common)
    expect_refusal(f"{tag}: second run, same result file", lambda: real.main(["test", "--selection", str(d), "--out", str(work / f"res{tag}.json")] + common))
    expect_refusal(f"{tag}: second run, new result file", lambda: real.main(["test", "--selection", str(d), "--out", str(work / f"res{tag}_again.json")] + common))
    results[tag] = res
need = ["verdict", "reported_verdict", "gain", "linear_energy", "pooled", "blocks_positive", "block_differences", "sensitivity_without_states",
        "sensitivity_first_occurrence", "old_analysis_fitted_baseline", "estimator_version", "hermite2_test", "gate_passed", "freeze_commit", "eps", "linear_basis", "linear_candidates_val_rho"]
def walk(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, path + "/" + str(k))
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from walk(v, path + f"/{i}")
    elif isinstance(o, float):
        yield path, o
for tag, res in results.items():
    miss = [k for k in need if k not in res]
    nonfinite = [p for p, v in walk(res) if not math.isfinite(v)]
    print(tag, "verdict", res["verdict"], "reported", res["reported_verdict"], "missing", miss, "non-finite fields", nonfinite)
    if tag == "A":                      # an unbounded gain interval (+-inf, never NaN) is the designed outcome when the denominator energy is not stably positive
        bad = [p for p in nonfinite if not (p.endswith("/lo") or p.endswith("/hi")) or "gain" not in p or any(v != v for pp, v in walk(res) if pp == p)]
        assert not miss and not bad, (miss, bad)
    else:                                                                  # no map selected: only the gain fields may be NaN
        assert not miss and all("/gain/" in p or p.endswith("/gain") or "/pooled/gain/" in p for p in nonfinite), (miss, nonfinite)
        assert res["verdict"] == "no map selected" and res["reported_verdict"] == "inconclusive"
(work / "rehearsal_log.json").write_text(json.dumps(dict(refusals=log, A=dict(verdict=results["A"]["verdict"]), B=dict(verdict=results["B"]["verdict"])), indent=1))
print("REHEARSAL CHAIN OK")
