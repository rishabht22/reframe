"""Rehearsal of the LINEAR-ONLY chain (D-038) on a REHEARSAL_* run: select -> freeze -> test, with the refusals.  Numbers mean nothing.
  python scripts/probe_rehearse_linear.py --run REHEARSAL_can_v6 --work DIR"""
import argparse, json, math, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))
import probe_gonogo_real as real
import probe_write_freeze as pwf
from reframe.probes.common import PROBE_ROOT

ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--work", required=True)
a = ap.parse_args()
assert a.run.startswith("REHEARSAL_") and real.is_rehearsal(a.run)
root, work = PROBE_ROOT / a.run, Path(a.work); work.mkdir(parents=True, exist_ok=True)
common = ["--run", a.run, "--rehearsal", "--linear-only", "--n-boot", "200", "--rand-seeds", "30", "31", "--pss-reps", "2"]
for f in ("freeze.json", "test_opened.json"):
    (root / f).unlink(missing_ok=True)

def refused(name, fn):
    try:
        fn()
    except (SystemExit, PermissionError, FileNotFoundError) as e:
        print("refused as required:", name, "|", str(e)[:110], flush=True); return
    raise AssertionError(f"{name}: expected a refusal")

refused("test without freeze", lambda: real.main(["test", "--selection", str(work / "sel"), "--out", str(work / "res.json")] + common))
sel = real.main(["select", "--out", str(work / "sel")] + common)
d = work / "sel"
pwf.write_freeze(a.run, d, confirmed=True)
for name in ("U_rand_s31.npy", "U_pss.npy", "selection.json", "no_map.txt"):          # a changed file that is NOT the comparator, and others
    f = d / name; orig = f.read_bytes(); f.write_bytes(orig + b" ")
    refused(f"changed {name}", lambda: real.main(["test", "--selection", str(d), "--out", str(work / "res.json")] + common))
    f.write_bytes(orig)
refused("test without the linear-only flag", lambda: real.main(["test", "--run", a.run, "--rehearsal", "--selection", str(d), "--out", str(work / "res.json")]))
assert not (root / "test_opened.json").exists()
res = real.main(["test", "--selection", str(d), "--out", str(work / "res.json")] + common)
refused("second run", lambda: real.main(["test", "--selection", str(d), "--out", str(work / "res2.json")] + common))
bad = []
def walk(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items(): yield from walk(v, p + "/" + k)
    elif isinstance(o, float):
        yield p, o
bad = [p for p, v in walk(res["energies"]) if not math.isfinite(v)]
need = ["U_R", "U_pss", "U_rand_s30", "U_rand_s31", "all_28"] + [f"dir_{i}" for i in range(28)]
miss = [n for n in need if n not in res["energies"]] + [n for n in need if n in res["energies"] and set(res["energies"][n]) != {"validation_objectives", "source_objective", "success_original"}]
assert (d / "validation_arrays.npz").is_file() and (work / "res.test_arrays.npz").is_file()
print("comparator", res["comparator"], "missing", miss, "non-finite", bad)
assert not miss and not bad
print("LINEAR REHEARSAL OK")
