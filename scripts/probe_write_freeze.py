"""Writes <run>/freeze.json (D-023 item 3): sha256 of the registry, of the selected basis file, of the selected map file and of the settings file (with its gate_passed field).
Run ONLY after the coordinator has confirmed the freeze.  Refuses to overwrite.
  python scripts/probe_write_freeze.py --run ext_can_e5000_v1 --selection DIR"""
import argparse, hashlib, json, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO))
from reframe.envs.rewards import Registry
from reframe.probes.common import PROBE_ROOT

ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--selection", required=True)
ap.add_argument("--yes-confirmed-by-coordinator", action="store_true", help="required: the freeze was confirmed")
a = ap.parse_args()
if not a.yes_confirmed_by_coordinator:
    sys.exit("refusing: the freeze must be confirmed by the coordinator first (pass --yes-confirmed-by-coordinator)")
root, d = PROBE_ROOT / a.run, Path(a.selection)
f = root / "freeze.json"
if f.exists():
    sys.exit(f"{f} exists; refusing to overwrite")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
sel = json.loads((d / "selection.json").read_text())
reg = Registry.load(REPO / "configs/rewards/registry.yaml")
if sel["U_file_sha256"] != sha(d / "U.npy") or sel["map_file_sha256"] != sha(d / "map.pt") or sel["settings_file_sha256"] != sha(d / "settings.json") or sel["registry_sha256"] != reg.digest():
    sys.exit("selection files or registry changed since `select`")
f.write_text(json.dumps(dict(registry_sha256=reg.digest(), bases_sha256=sha(d / "U.npy"), maps_sha256=sha(d / "map.pt"), settings_sha256=sha(d / "settings.json"),
                             selection_dir=str(d), written=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
print("wrote", f)
