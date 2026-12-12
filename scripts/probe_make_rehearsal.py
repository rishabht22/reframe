"""Builds a REHEARSAL run directory (D-033 follow-up) in the real run format, for rehearsing select -> freeze -> test WITHOUT touching the
sealed states.  It uses ONLY the FIT state files and the BASELINE base episodes of the extension run:
    rehearsal fit = fit_0000..0063, rehearsal validation = fit_0064..0095, rehearsal 'test' = fit_0096..0127   (renamed copies of FIT files)
The real validation states, and every real test file, are neither opened nor copied.  The gains of the rehearsal mean nothing.
  python scripts/probe_make_rehearsal.py --real ext_can_e5000_v1 --name REHEARSAL_can_v1"""
import argparse, json, shutil, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO))
import numpy as np
from reframe.probes.common import PROBE_ROOT, sha256_bytes

ap = argparse.ArgumentParser(); ap.add_argument("--real", required=True); ap.add_argument("--name", required=True)
a = ap.parse_args()
if not a.name.startswith("REHEARSAL_") or a.real.startswith("REHEARSAL_"):
    sys.exit("name must start with REHEARSAL_ and --real must be a real run")
src, dst = PROBE_ROOT / a.real, PROBE_ROOT / a.name
dst.mkdir(parents=True, exist_ok=False)
(dst / "states").mkdir(); (dst / "base").mkdir()
fit_files = [src / "states" / f"fit_{i:04d}.npz" for i in range(128)]          # explicit FIT file names only
assert all(f.name.startswith("fit_") for f in fit_files)
plan = [("fit", fit_files[:64]), ("validation", fit_files[64:96]), ("test", fit_files[96:128])]
for split, files in plan:
    for i, f in enumerate(files):
        shutil.copyfile(f, dst / "states" / f"{split}_{i:04d}.npz")
real_start = json.loads((src / "run_start.json").read_text())
splits = json.loads((src / "splits.json").read_text())["splits"]
for e in splits["baseline"]:
    shutil.copyfile(src / "base" / f"ep_{e:05d}.npz", dst / "base" / f"ep_{e:05d}.npz")
cfg = dict(real_start["config"], name=a.name)
(dst / "run_start.json").write_text(json.dumps(dict(config=cfg, rehearsal=True, derived_from=a.real, started=time.time()), indent=1))
(dst / "splits.json").write_text(json.dumps(dict(splits=dict(baseline=splits["baseline"]), note="rehearsal"), indent=1))
(dst / "REHEARSAL.txt").write_text("REHEARSAL run: renamed copies of FIT states of %s (fit 0-63, validation 64-95, 'test' 96-127) and its baseline episodes.\n"
                                   "Results are meaningless and must not be used for any choice.\n" % a.real)
# own PSS-style stand-in: a random orthonormal 8-frame (the real PSS basis belongs to the real run and is refused for a rehearsal)
pss = dst / "pss"; pss.mkdir()
U = np.linalg.qr(np.random.default_rng(0).standard_normal((28, 8)))[0]
np.save(pss / "U_pss.npy", U)
(pss / "manifest.json").write_text(json.dumps(dict(run=a.name, bases=dict(U_pss=dict(sha256=sha256_bytes((pss / "U_pss.npy").read_bytes())))), indent=1))
print("built", dst, "with", {k: len(v) for k, v in plan})
