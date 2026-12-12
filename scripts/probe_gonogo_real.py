"""Real-data go/no-go analysis of the D-023 extension (D-024, D-029, D-031).  TWO stages with a freeze in between:

  select  reads FIT and VALIDATION states only (roles train / validation).  Chooses eps, the linear basis, and the map (<= 4 candidates:
          the two training settings x the two initialisations, chosen on validation energy).  Writes DIR/{selection.json, U.npy,
          map.pt, settings.json}.  Never touches the test split.
  (freeze) scripts/probe_write_freeze.py writes <run>/freeze.json from the registry, DIR/U.npy and DIR/map.pt.  NOT run by this script.
  test    refuses unless freeze.json exists and matches the files in DIR; then reads the test states ONCE through load_source and writes
          the primary result, the sensitivity lines (D-026: without test_0000..0007 and test_0009; D-029: first occurrence of repeated
          noise vectors) and the Hermite-2 diagnostic (D-024 item 4).

  python scripts/probe_gonogo_real.py select --run ext_can_e5000_v1 --settings configs/probes/gonogo_settings.json --out DIR [--device cuda]
  python scripts/probe_write_freeze.py --run ext_can_e5000_v1 --selection DIR
  python scripts/probe_gonogo_real.py test   --run ext_can_e5000_v1 --selection DIR --out DIR/result.json
"""
import argparse, hashlib, json, os, sys
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as np, torch
from reframe.envs.rewards import Registry
from reframe.generators import max_episode_steps
from reframe.probes.advantage import advantages, fit_baseline, load_source, normalizer, resolve, check_freeze
from reframe.probes.common import PROBE_ROOT
from reframe.experiments.source_fit import FitConfig, make_map
from reframe.experiments.source_gonogo import select_stage, test_stage, first_occurrence_masks, hermite2_energy

TASK = "can"
PSS_DIR = Path("/ICONAS/users/rishabh/reframe/runs/adapt/bases/can_e5000_v1")      # bases built from FIT states only (matched linear comparators)
EXCLUDE_TEST = [0, 1, 2, 3, 4, 5, 6, 7, 9]          # D-026


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare(root, role_split, reg, ids, bl, tcfg, cols):
    """x [S, n_est, D], b [S, n_est, len(cols)] (continuation 0), v [S, len(cols)], ep, obs0, block (estimation draws)."""
    d, W, _ = load_source(root, role_split[0], role_split[1], reg.gamma, tcfg, reg, ids)
    B = advantages(d, W, bl)
    n = d.n_est
    out = dict(x=d.x[:, :n].astype(np.float32), b=B[:, :n, 0, :][..., cols], v=normalizer(B[:, n:, 0, :])[:, cols], ep=d.ep, obs0=d.obs0,
               block=(d.block[:n] if d.block is not None else np.arange(n) * 3 // n))
    return out


def load_pss(run):
    """The saved PSS-style basis, verified against its manifest hash and against the run it was built from."""
    man = json.loads((PSS_DIR / "manifest.json").read_text())
    f = PSS_DIR / "U_pss.npy"
    if man["run"] != run:
        sys.exit(f"{f} was built on run {man['run']}, not {run}")
    if sha_file(f) != man["bases"]["U_pss"]["sha256"]:
        sys.exit(f"{f} does not match the hash in its manifest")
    return np.load(f)


def read_settings(path):
    """settings file: {"gate_passed": bool, "settings": {name: FitConfig fields, at most two}}; gate_passed is REQUIRED (D-028, D-031)."""
    j = json.loads(Path(path).read_text())
    if not isinstance(j.get("gate_passed"), bool) or "settings" not in j:
        sys.exit("settings file needs a boolean `gate_passed` (result of the synthetic gate) and a `settings` dict")
    assert len(j["settings"]) <= 2, "D-024: at most two settings (starting values and the tuned one)"
    return j


def setup(run):
    root = PROBE_ROOT / run
    cfgrun = json.loads((root / "run_start.json").read_text())["config"]
    reg = Registry.load(REPO / "configs/rewards/registry.yaml")
    tcfg = {"progress": reg.progress_cfg(TASK), "extras": dict(reg._cfg["tasks"][TASK].get("extras", {}))}
    ids = reg.ids(TASK, "validation")                                    # train + validation objectives
    cols_tr = [i for i, q in enumerate(ids) if reg.get(q, "validation").split == "train"]
    cols_va = [i for i, q in enumerate(ids) if reg.get(q, "validation").split == "validation"]
    splits = json.loads((root / "splits.json").read_text())["splits"]
    _, crit = resolve(reg, ids, "validation")
    bl = fit_baseline(root, splits["baseline"], reg.gamma, max_episode_steps(cfgrun["ckpt"]), tcfg, crit)
    return root, reg, tcfg, ids, cols_tr, cols_va, bl


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["select", "test"]); ap.add_argument("--run", required=True)
    ap.add_argument("--settings"); ap.add_argument("--selection", help="directory written by `select` (test stage)"); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--variants", nargs="+", default=["identity", "small_random"])
    a = ap.parse_args()
    root, reg, tcfg, ids, cols_tr, cols_va, bl = setup(a.run)
    if a.stage == "select":
        sj = read_settings(a.settings); settings_json = sj["settings"]
        fit = prepare(root, ("fit", "validation"), reg, ids, bl, tcfg, cols_tr)
        val = prepare(root, ("validation", "validation"), reg, ids, bl, tcfg, cols_va)
        out, U, T, eps = select_stage(fit, val, k=a.k, use_agop=False, seed=0, variants=tuple(a.variants),
                                      settings={n: FitConfig(**c) for n, c in settings_json.items()}, device=a.device,
                                      extra_bases={"PSS": load_pss(a.run)})
        d = Path(a.out); d.mkdir(parents=True, exist_ok=False)
        np.save(d / "U.npy", np.asarray(U, dtype=np.float64))
        other = out.pop("other_basis_array")
        if other is not None:
            np.save(d / "U_other.npy", np.asarray(other, dtype=np.float64)); out["U_other_file_sha256"] = sha_file(d / "U_other.npy")
        torch.save(dict(state=T.state_dict(), variant=out["map_variant"]), d / "map.pt")
        (d / "settings.json").write_text(json.dumps(sj, indent=1))
        out.update(run=a.run, objectives=dict(train=[ids[i] for i in cols_tr], validation=[ids[i] for i in cols_va]), registry_sha256=reg.digest(),
                   gate_passed=sj["gate_passed"], linear_basis_scores=out["linear_candidates_val_rho"], settings_file_sha256=sha_file(d / "settings.json"), U_file_sha256=sha_file(d / "U.npy"), map_file_sha256=sha_file(d / "map.pt"), n_states=dict(fit=len(fit["x"]), validation=len(val["x"])))
        (d / "selection.json").write_text(json.dumps(out, indent=1, default=float))
        print(json.dumps({k: out[k] for k in ("map_variant", "map_best_update", "map_val_rho", "variant_val_rho", "linear_basis", "linear_candidates_val_rho", "no_map_selected")}, default=float))
        return
    # ---- test stage: the freeze must exist and match the files
    d = Path(a.selection)
    check_freeze(root, reg)                                               # raises unless freeze.json exists with this registry hash
    fz = json.loads((root / "freeze.json").read_text())
    for key, f in (("bases_sha256", d / "U.npy"), ("maps_sha256", d / "map.pt"), ("settings_sha256", d / "settings.json")):
        if fz[key] != sha_file(f):
            sys.exit(f"freeze.json {key} does not match {f}")
    sel = json.loads((d / "selection.json").read_text())
    U = np.load(d / "U.npy"); sd = torch.load(d / "map.pt")
    sj = json.loads((d / "settings.json").read_text())
    settings = {n: FitConfig(**c) for n, c in sj["settings"].items()}
    sname, kind = sd["variant"].split("/", 1)
    T = make_map(kind, U.shape[0], seed=settings[sname].seed, hidden=settings[sname].hidden, shared=settings[sname].shared, U=U)
    T.load_state_dict(sd["state"]); T.eval()
    fit = prepare(root, ("fit", "validation"), reg, ids, bl, tcfg, cols_tr)       # only for the repeat masks and eps check
    val = prepare(root, ("validation", "validation"), reg, ids, bl, tcfg, cols_va)
    test = prepare(root, ("test", "test"), reg, ids, bl, tcfg, cols_va)
    test["state_idx"] = np.arange(len(test["x"]))
    masks = first_occurrence_masks({"fit": fit["x"], "val": val["x"], "test": test["x"]})
    Uo = None
    if (d / "U_other.npy").exists():
        if sel.get("U_other_file_sha256") != sha_file(d / "U_other.npy"):
            sys.exit("U_other.npy does not match selection.json")
        Uo = np.load(d / "U_other.npy")
    res = test_stage(sel, U, T, sel["eps"], test, U_other=Uo, seed=0, n_boot=2000, exclude_test=EXCLUDE_TEST, test_mask=masks["test"], gate_passed=sj["gate_passed"])
    res["hermite2_test"] = [hermite2_energy(test["x"], test["b"][..., q], n_perm=200) for q in range(test["b"].shape[-1])]
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("verdict", "reported_verdict", "gain", "linear_energy", "blocks_positive")}, default=float))


if __name__ == "__main__":
    main()
