"""Writes <run>/freeze.json (D-023 item 3): sha256 of the registry, of the selected basis file, of the selected map file, of the settings file
(with its gate_passed field), of selection.json and of U_other.npy, plus the git commit.  Refuses with uncommitted code in reframe/ or in
the two final-analysis scripts.  Run ONLY after the coordinator has confirmed the freeze.  Refuses to overwrite.
  python scripts/probe_write_freeze.py --run ext_can_e5000_v1 --selection DIR --yes-confirmed-by-coordinator"""
import argparse, hashlib, json, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))
from reframe.envs.rewards import Registry
from reframe.probes.common import PROBE_ROOT


def write_freeze(run, selection, confirmed=False):
    import probe_gonogo_real as real
    if not confirmed:
        sys.exit("refusing: the freeze must be confirmed by the coordinator first (pass --yes-confirmed-by-coordinator)")
    root, d = PROBE_ROOT / run, Path(selection)
    f = root / "freeze.json"
    if f.exists():
        sys.exit(f"{f} exists; refusing to overwrite")
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    commit, dirty = real.git_state()
    if dirty and not real.lenient_code_check(run):
        sys.exit(f"refusing: uncommitted changes in guarded code: {dirty}")
    sel = json.loads((d / "selection.json").read_text())
    reg = Registry.load(REPO / "configs/rewards/registry.yaml")
    mapf = d / sel.get("map_file_name", "map.pt")
    if (sel["U_file_sha256"] != sha(d / "U.npy") or sel["map_file_sha256"] != sha(mapf) or sel["settings_file_sha256"] != sha(d / "settings.json")
            or sel["registry_sha256"] != reg.digest() or sel.get("run") != run):
        sys.exit("selection files or registry changed since `select`, or the selection belongs to another run")
    other = d / "U_other.npy"
    if other.exists() and sel.get("U_other_file_sha256") != sha(other):
        sys.exit("U_other.npy changed since `select`")
    extra = {}
    if sel.get("mode") == "linear-only":                       # every basis file is covered, with the same hashes as selection.json
        for n_, h_ in sel["basis_files_sha256"].items():
            if sha(d / n_) != h_:
                sys.exit(f"{n_} changed since `select`")
        extra["basis_files_sha256"] = sel["basis_files_sha256"]
    f.write_text(json.dumps(dict(**extra, registry_sha256=reg.digest(), bases_sha256=sha(d / "U.npy"), maps_sha256=sha(mapf), settings_sha256=sha(d / "settings.json"),
                                 selection_sha256=sha(d / "selection.json"), other_basis_sha256=(sha(other) if other.exists() else None), git_commit=commit,
                                 selection_dir=str(d), written=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
    print("wrote", f)
    return f


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--selection", required=True)
    ap.add_argument("--yes-confirmed-by-coordinator", action="store_true", help="required: the freeze was confirmed")
    a = ap.parse_args()
    write_freeze(a.run, a.selection, a.yes_confirmed_by_coordinator)
