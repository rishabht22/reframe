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
import argparse, hashlib, json, os, sys, time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as np, torch
from reframe.envs.rewards import CHANNELS, Registry
from reframe.generators import max_episode_steps, task_of, load_generator
from reframe.probes.advantage import advantages, fit_baseline, load_source, normalizer, normalizer_baseline, resolve, check_freeze, ESTIMATOR_VERSION
from reframe.probes.common import PROBE_ROOT, atomic_savez
from reframe.experiments.source_fit import FitConfig, make_map
from reframe.experiments.source_gonogo import select_stage, test_stage, first_occurrence_masks, hermite2_energy

PREP_CACHE = Path("/ICONAS/users/rishabh/reframe/cache/gonogo_prep")      # fit / validation arrays only
PSS_DIR = Path("/ICONAS/users/rishabh/reframe/runs/adapt/bases/can_e5000_v1")      # bases built from FIT states only (matched linear comparators)
EXCLUDE_TEST = [0, 1, 2, 3, 4, 5, 6, 7, 9]          # D-026


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare(root, role_split, reg, ids, bl, tcfg, cols, cache=True, old=False, with_old=False, plain_success=False):
    """x [S, n_est, D], b [S, n_est, len(cols)] (continuation 0), v [S, len(cols)], ep, obs0, block (estimation draws).
    Main path (D-034): b = G - mean of the state's independent normaliser draws, v = their sample variance (ddof 1), no fitted baseline
    (`bl` is not used and may be None).  old=True returns instead (and with_old=True returns in addition, as b_old and v_old, from the SAME single read of the states) the previous analysis (fitted baseline V(s) from `bl`, v = mean b^2) for the
    side-by-side report; it is never cached.  Fit and validation arrays are cached on disk, keyed by the estimator version, run, split,
    registry hash, objectives and columns; the TEST split is never cached."""
    cf = None
    if cache and not old and role_split[0] != "test":
        inputs = [ESTIMATOR_VERSION, str(root), role_split, reg.digest(), list(ids), list(cols)]
        if plain_success:
            inputs.append("success_original")
        key = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()[:16]
        cf = PREP_CACHE / f"prep_{ESTIMATOR_VERSION}_{Path(root).name}_{role_split[0]}_{key}.npz"
        if cf.exists():
            print(f"[{root.name}] reading {role_split[0]} analysis cache: {cf}", flush=True)
            with np.load(cf) as z:
                return {k: z[k] for k in z.files}
    print(f"[{root.name}] loading {role_split[0]} states as {role_split[1]}", flush=True)
    d, W, _ = load_source(root, role_split[0], role_split[1], reg.gamma, tcfg, reg, ids)
    n = d.n_est
    if old:
        B = advantages(d, W, bl); b, v = B[:, :n, 0, :][..., cols], normalizer(B[:, n:, 0, :])[:, cols]
    else:
        returns = d.returns(W)[:, :, 0, :][..., cols]
        if plain_success:
            success = d.chan[:, :, 0, CHANNELS.index("success")]
            returns = np.concatenate((returns, success[..., None]), axis=-1)
        b, v = normalizer_baseline(returns, n)
    if with_old:
        B = advantages(d, W, bl); b_old, v_old = B[:, :n, 0, :][..., cols], normalizer(B[:, n:, 0, :])[:, cols]
    out = dict(x=d.x[:, :n].astype(np.float32), b=b, v=v, ep=d.ep, obs0=d.obs0,
               block=(d.block[:n] if d.block is not None else np.arange(n) * 3 // n))
    if with_old:
        out.update(b_old=b_old, v_old=v_old)
    if cf is not None:
        cf.parent.mkdir(parents=True, exist_ok=True); tmp = cf.with_suffix(".tmp.npz"); np.savez(tmp, **out); tmp.rename(cf)
    return out


GUARDED = ["reframe", "scripts/probe_gonogo_real.py", "scripts/probe_write_freeze.py"]      # code that must be committed (and unchanged since the freeze)


def git(*args):
    import subprocess
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()


def git_state():
    """(HEAD commit, list of uncommitted paths under the guarded code)."""
    dirty = [l for l in git("status", "--porcelain", "--", *GUARDED).splitlines() if l.strip()]
    return git("rev-parse", "HEAD"), dirty


def changed_since(commit):
    return [l for l in git("diff", "--name-only", commit, "HEAD", "--", *GUARDED).splitlines() if l.strip()]


def is_rehearsal(run):
    f = PROBE_ROOT / run / "run_start.json"
    return run.startswith("REHEARSAL_") and f.exists() and bool(json.loads(f.read_text()).get("rehearsal"))


def pss_dir_for(run, rehearsal):
    if rehearsal:
        if not is_rehearsal(run):
            sys.exit("--rehearsal is only allowed for a run directory named REHEARSAL_* that is marked as a rehearsal")
        return PROBE_ROOT / run / "pss"
    if run.startswith("REHEARSAL_"):
        sys.exit("a rehearsal run needs --rehearsal")
    return PSS_DIR


def load_pss(run, pss_dir=None):
    """The saved PSS-style basis, verified against its manifest hash and against the run it was built from."""
    pss_dir = Path(pss_dir or PSS_DIR)
    man = json.loads((pss_dir / "manifest.json").read_text())
    f = pss_dir / "U_pss.npy"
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


def setup(run, need_baseline=False):
    root = PROBE_ROOT / run
    cfgrun = json.loads((root / "run_start.json").read_text())["config"]
    TASK = task_of(cfgrun["ckpt"])                                       # the task of the run's checkpoint (can, square)
    reg = Registry.load(REPO / "configs/rewards/registry.yaml")
    tcfg = {"progress": reg.progress_cfg(TASK), "extras": dict(reg._cfg["tasks"][TASK].get("extras", {}))}
    ids = reg.ids(TASK, "validation")                                    # train + validation objectives
    cols_tr = [i for i, q in enumerate(ids) if reg.get(q, "validation").split == "train"]
    cols_va = [i for i, q in enumerate(ids) if reg.get(q, "validation").split == "validation"]
    splits = json.loads((root / "splits.json").read_text())["splits"]
    _, crit = resolve(reg, ids, "validation")
    bl = None if not need_baseline else fit_baseline(root, splits["baseline"], reg.gamma, max_episode_steps(cfgrun["ckpt"]), tcfg, crit)
    return root, reg, tcfg, ids, cols_tr, cols_va, bl


def lenient_code_check(run):
    """Only a marked REHEARSAL_* run may skip the code-state checks (other agents edit reframe/ concurrently); never the real run."""
    return os.environ.get("REFRAME_REHEARSAL_ALLOW_DIRTY") == "1" and is_rehearsal(run)


def verify_freeze(root, reg, d, lenient=False):
    """Everything the test stage depends on must match freeze.json; nothing of the test split is read here."""
    check_freeze(root, reg)                                               # raises unless freeze.json exists with this registry hash
    fz = json.loads((root / "freeze.json").read_text())
    sel_ = json.loads((d / "selection.json").read_text()) if (d / "selection.json").exists() and fz.get("selection_sha256") == sha_file(d / "selection.json") else {}
    pairs = [("bases_sha256", d / "U.npy"), ("maps_sha256", d / sel_.get("map_file_name", "map.pt")), ("settings_sha256", d / "settings.json"),
             ("selection_sha256", d / "selection.json")]
    if fz.get("other_basis_sha256") is not None or (d / "U_other.npy").exists():
        pairs.append(("other_basis_sha256", d / "U_other.npy"))
    if sel_.get("mode") == "linear-only":                               # every basis file of the selection is covered, not only the comparator
        bf = fz.get("basis_files_sha256") or {}
        if sorted(bf) != sorted(sel_["basis_files_sha256"]):
            sys.exit("freeze.json does not cover the basis files of the selection")
        for n_, h_ in bf.items():
            if not (d / n_).exists() or sha_file(d / n_) != h_ or sel_["basis_files_sha256"][n_] != h_:
                sys.exit(f"freeze.json: basis file {n_} does not match")
    for key, f in pairs:
        if not Path(f).exists() or fz.get(key) != sha_file(f):
            sys.exit(f"freeze.json {key} does not match {f}")
    commit, dirty = git_state()
    if dirty and not lenient:
        sys.exit(f"refusing: uncommitted changes in guarded code: {dirty}")
    ch = [] if lenient else changed_since(fz["git_commit"])
    if ch:
        sys.exit(f"refusing: guarded code changed since the freeze commit {fz['git_commit'][:10]}: {ch}")
    return fz


def orth(U):
    q, r = np.linalg.qr(np.asarray(U, dtype=np.float64))
    return q * np.sign(np.diag(r))


def energy_table(x, b, v, ep, U, eps, groups, n_boot, seed=0):
    """Primary (mean over states of e / (v + eps), episode-clustered 95% interval) and pooled (mean e / mean v) energies of the basis U
    (U=None: all 28 directions), per objective group; the all-pairs estimator of D-033, no map."""
    from reframe.experiments.source_gonogo import _rho, pooled_stats
    from reframe.geometry.bases import cluster_boot
    rho = _rho(None, x, b, v, U, eps); e = _rho(None, x, b, v, U, eps, raw=True)
    out = {}
    for g, cols in groups.items():
        m, lo, hi = cluster_boot(rho[:, cols].mean(1), ep, np.mean, n_boot, seed)
        pl = pooled_stats(e[:, cols], None, v[:, cols], ep, max(n_boot // 4, 200), seed)["linear"]
        out[g] = dict(primary=dict(est=float(m), lo=float(lo), hi=float(hi)), pooled=pl)
    return out


def all_energies(data, bases, eps, groups, n_boot):
    D = data["x"].shape[-1]
    res = {n: energy_table(data["x"], data["b"], data["v"], data["ep"], U, eps, groups, n_boot) for n, U in bases.items()}
    res["all_28"] = energy_table(data["x"], data["b"], data["v"], data["ep"], None, eps, groups, n_boot)
    for i in range(D):
        res[f"dir_{i}"] = energy_table(data["x"], data["b"], data["v"], data["ep"], np.eye(D)[:, [i]], eps, groups, n_boot)
    return res


def linear_columns(ids, cols_va, task):
    """Registry columns first. The last group uses the appended plain-success channel."""
    src = ids.index(f"{task}_train_a"); cols = list(cols_va) + [src]
    return cols, {"validation_objectives": list(range(len(cols_va))), "source_objective": [len(cols_va)],
                  "success_original": [len(cols)]}


def require_linear_states(root, cfg, splits):
    for split in splits:
        expected = {f"{split}_{i:04d}.npz" for i in range(cfg["states"][split])}
        actual = {p.name for p in (root / "states").glob(f"{split}_*.npz") if not p.name.endswith(".tmp.npz")}
        if actual != expected:
            sys.exit(f"{root.name}: incomplete or unexpected {split} files ({len(actual)} found, {len(expected)} expected)")


def select_linear_only(a, root, reg, tcfg, ids, cols_tr, cols_va, task):
    """LINEAR ONLY (D-038): fit and validation states only.  Builds U_R (all pairs, D-033/D-034), the PSS-style basis, seeded random frames; chooses the
    comparator on the validation objectives; writes the basis files and selection.json.  No map is trained or loaded."""
    from reframe.experiments.source_gonogo import select_linear
    from reframe.geometry.bases import pss_response_basis, random_k_basis
    cfgrun = json.loads((root / "run_start.json").read_text())["config"]
    if not a.rehearsal:
        require_linear_states(root, cfgrun, ("fit", "validation"))
    cols, groups = linear_columns(ids, cols_va, task)
    fit = prepare(root, ("fit", "validation"), reg, ids, None, tcfg, cols_tr)
    val_all = prepare(root, ("validation", "validation"), reg, ids, None, tcfg, cols, plain_success=True)
    val = dict(val_all, b=val_all["b"][..., :len(cols_va)], v=val_all["v"][:, :len(cols_va)])
    gen = load_generator(cfgrun["ckpt"], ddim_steps=cfgrun.get("ddim_steps", 8))
    pss = pss_response_basis(gen, np.repeat(fit["obs0"], a.pss_reps, 0), a.k, seed=0)
    cands, vscore, best, eps = select_linear(fit, val, k=a.k, use_agop=False, seed=0, extra_bases={"PSS": orth(pss.U.numpy())})
    D = fit["x"].shape[-1]
    bases = {"U_R": orth(cands["U_R"]), "U_pss": orth(cands["PSS"])}
    for s_ in a.rand_seeds:
        bases[f"U_rand_s{s_}"] = random_k_basis(D, a.k, 3000 + s_).numpy()
    d = Path(a.out); d.mkdir(parents=True, exist_ok=False)
    files = {}
    for n, U in bases.items():
        np.save(d / f"{n}.npy", U); files[f"{n}.npy"] = sha_file(d / f"{n}.npy")
    comp = {"U_R": "U_R", "PSS": "U_pss"}[best]
    np.save(d / "U.npy", bases[comp])                                   # comparator (the linear basis chosen on validation states)
    (d / "no_map.txt").write_text("linear only: no map is trained or loaded in this analysis (D-038)\n")
    (d / "settings.json").write_text(json.dumps(dict(mode="linear-only", k=a.k, rand_seeds=list(a.rand_seeds), pss_reps=a.pss_reps, estimator=ESTIMATOR_VERSION), indent=1))
    val_en = all_energies(val_all, bases, eps, groups, a.n_boot)
    atomic_savez(d / "validation_arrays.npz", **val_all)
    out = dict(mode="linear-only", run=a.run, rehearsal=bool(a.rehearsal), map_file_name="no_map.txt", task=task, k=a.k, eps=eps, comparator=comp,
               n_boot=a.n_boot,
               linear_candidates_val_rho=vscore, linear_basis=best, no_map_selected=True,
               objectives=dict(train=[ids[i] for i in cols_tr], validation=[ids[i] for i in cols_va], source=ids[cols[-1]],
                               rl="success_original"), registry_sha256=reg.digest(),
               estimator_version=ESTIMATOR_VERSION, n_states=dict(fit=len(fit["x"]), validation=len(val["x"])), basis_files_sha256=files,
               pss_decoder_calls=int(pss.decoder_calls), validation_energies=val_en, gate_passed=False,
               U_file_sha256=sha_file(d / "U.npy"), map_file_sha256=sha_file(d / "no_map.txt"), settings_file_sha256=sha_file(d / "settings.json"))
    (d / "selection.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(dict(comparator=comp, validation_scores=vscore, eps=eps, pss_decoder_calls=out["pss_decoder_calls"]), default=float))
    return out


def test_linear_only(a, root, reg, tcfg, ids, cols_va, task, d, fz, sel, res_path):
    """ONE read of the test states: energies of every basis and of all 28 directions, per group, primary and pooled.  No map."""
    cols, groups = linear_columns(ids, cols_va, task)
    test = prepare(root, ("test", "test"), reg, ids, None, tcfg, cols, plain_success=True)
    atomic_savez(res_path.with_suffix(".test_arrays.npz"), **test)
    bases = {n[:-4]: np.load(d / n) for n in sel["basis_files_sha256"]}
    res = dict(mode="linear-only", run=a.run, rehearsal=bool(a.rehearsal), comparator=sel["comparator"], eps=sel["eps"], estimator_version=ESTIMATOR_VERSION,
               n_boot=a.n_boot,
               freeze_commit=fz["git_commit"], n_test_states=len(test["x"]), n_episodes=int(len(np.unique(test["ep"]))), objectives=sel["objectives"],
               energies=all_energies(test, bases, sel["eps"], groups, a.n_boot))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["select", "test"]); ap.add_argument("--run", required=True)
    ap.add_argument("--settings"); ap.add_argument("--selection", help="directory written by `select` (test stage)"); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--variants", nargs="+", default=["identity", "small_random"])
    ap.add_argument("--rehearsal", action="store_true", help="only for a run directory REHEARSAL_* marked as a rehearsal; uses its own PSS directory")
    ap.add_argument("--n-boot", type=int, default=2000); ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--linear-only", action="store_true", help="D-038: bases and linear energies only; no map is trained or loaded")
    ap.add_argument("--rand-seeds", type=int, nargs="+", default=[30, 31, 32]); ap.add_argument("--pss-reps", type=int, default=16)
    a = ap.parse_args(argv)
    pss_dir = pss_dir_for(a.run, a.rehearsal)
    root, reg, tcfg, ids, cols_tr, cols_va, bl = setup(a.run, need_baseline=(a.stage == "test" and not a.linear_only))   # the fitted baseline is only for the side-by-side old analysis
    task = task_of(json.loads((root / "run_start.json").read_text())["config"]["ckpt"]) if a.linear_only else None
    if a.linear_only and a.stage == "select":
        return select_linear_only(a, root, reg, tcfg, ids, cols_tr, cols_va, task)
    if a.stage == "select":
        sj = read_settings(a.settings); settings_json = sj["settings"]
        fit = prepare(root, ("fit", "validation"), reg, ids, bl, tcfg, cols_tr)
        val = prepare(root, ("validation", "validation"), reg, ids, bl, tcfg, cols_va)
        out, U, T, eps = select_stage(fit, val, k=a.k, use_agop=False, seed=0, variants=tuple(a.variants),
                                      settings={n: FitConfig(**c) for n, c in settings_json.items()}, device=a.device,
                                      extra_bases={"PSS": load_pss(a.run, pss_dir)})
        d = Path(a.out); d.mkdir(parents=True, exist_ok=False)
        np.save(d / "U.npy", np.asarray(U, dtype=np.float64))
        other = out.pop("other_basis_array")
        if other is not None:
            np.save(d / "U_other.npy", np.asarray(other, dtype=np.float64)); out["U_other_file_sha256"] = sha_file(d / "U_other.npy")
        torch.save(dict(state=T.state_dict(), variant=out["map_variant"]), d / "map.pt")
        (d / "settings.json").write_text(json.dumps(sj, indent=1))
        out.update(run=a.run, objectives=dict(train=[ids[i] for i in cols_tr], validation=[ids[i] for i in cols_va]), registry_sha256=reg.digest(),
                   gate_passed=sj["gate_passed"], linear_basis_scores=out["linear_candidates_val_rho"], settings_file_sha256=sha_file(d / "settings.json"),
                   U_file_sha256=sha_file(d / "U.npy"), map_file_sha256=sha_file(d / "map.pt"), n_states=dict(fit=len(fit["x"]), validation=len(val["x"])),
                   rehearsal=bool(a.rehearsal))
        (d / "selection.json").write_text(json.dumps(out, indent=1, default=float))
        print(json.dumps({k: out[k] for k in ("map_variant", "map_best_update", "map_val_rho", "variant_val_rho", "linear_basis", "linear_candidates_val_rho", "no_map_selected")}, default=float))
        return out
    # ---- test stage.  Order matters: freeze and file checks, code state, "opened once" guard, and only then any test state.
    d = Path(a.selection)
    res_path = Path(a.out)
    if res_path.exists():
        sys.exit(f"refusing: result {res_path} already exists (the test states are opened once)")
    fz = verify_freeze(root, reg, d, lenient=lenient_code_check(a.run))
    sel = json.loads((d / "selection.json").read_text())
    if sel.get("run") != a.run or bool(sel.get("rehearsal")) != bool(a.rehearsal):
        sys.exit("selection.json belongs to another run or to a rehearsal/real mismatch")
    if a.linear_only != (sel.get("mode") == "linear-only"):
        sys.exit("--linear-only does not match the selection")
    if a.linear_only and not a.rehearsal:
        require_linear_states(root, json.loads((root / "run_start.json").read_text())["config"], ("test",))
    marker = root / "test_opened.json"
    try:
        with open(marker, "x") as f:                                      # exclusive create: a second run finds it and refuses
            json.dump(dict(opened=time.strftime("%Y-%m-%d %H:%M:%S"), freeze_commit=fz["git_commit"], result=str(res_path)), f)
    except FileExistsError:
        sys.exit(f"refusing: {marker} exists; the test states of this run were opened already")
    if a.linear_only:
        res = test_linear_only(a, root, reg, tcfg, ids, cols_va, task, d, fz, sel, res_path)
        res_path.write_text(json.dumps(res, indent=1, default=float))
        print(json.dumps({"comparator": res["comparator"], "n_test_states": res["n_test_states"], "all_28": res["energies"]["all_28"]["validation_objectives"]}, default=float))
        return res
    U = np.load(d / "U.npy"); sd = torch.load(d / "map.pt")
    sj = json.loads((d / "settings.json").read_text())
    settings = {n: FitConfig(**c) for n, c in sj["settings"].items()}
    sname, kind = sd["variant"].split("/", 1)
    T = make_map(kind, U.shape[0], seed=settings[sname].seed, hidden=settings[sname].hidden, shared=settings[sname].shared, U=U)
    T.load_state_dict(sd["state"]); T.eval()
    fit = prepare(root, ("fit", "validation"), reg, ids, bl, tcfg, cols_tr)       # only for the repeat masks
    val = prepare(root, ("validation", "validation"), reg, ids, bl, tcfg, cols_va)
    test = prepare(root, ("test", "test"), reg, ids, bl, tcfg, cols_va, with_old=True)       # ONE read of the test states
    np.savez(res_path.with_suffix(".test_arrays.npz"), **test)               # arrays of the single read, so that the result can be audited later
    test["state_idx"] = np.arange(len(test["x"]))
    masks = first_occurrence_masks({"fit": fit["x"], "val": val["x"], "test": test["x"]})
    Uo = np.load(d / "U_other.npy") if (d / "U_other.npy").exists() else None
    excl = [i for i in EXCLUDE_TEST if i < len(test["x"])]
    res = test_stage(sel, U, T, sel["eps"], test, U_other=Uo, seed=0, n_boot=a.n_boot, exclude_test=excl, test_mask=masks["test"], gate_passed=sj["gate_passed"])
    # D-034 item 2: the previous analysis (fitted baseline alone, v = mean b^2) beside the result, same frozen basis, map and eps.  Verdict unchanged.
    old = {k: v for k, v in test.items() if k not in ("b_old", "v_old")}; old.update(b=test["b_old"], v=test["v_old"])
    try:
        r_old = test_stage(sel, U, T, sel["eps"], old, U_other=Uo, seed=0, n_boot=a.n_boot, exclude_test=excl, test_mask=masks["test"], gate_passed=sj["gate_passed"])
        res["old_analysis_fitted_baseline"] = dict(note="D-034 item 2: information only; fitted baseline, v = mean b^2, same frozen U, map and eps; does not change the verdict",
                                                   **{k: r_old.get(k) for k in ("verdict", "reported_verdict", "gain", "linear_energy", "pooled", "blocks_positive", "block_differences")})
    except Exception as e:                                           # never let the side-by-side line block the primary result
        res["old_analysis_fitted_baseline"] = dict(error=repr(e))
    res["estimator_version"] = ESTIMATOR_VERSION
    res["hermite2_test"] = [hermite2_energy(test["x"], test["b"][..., q], n_perm=a.n_perm) for q in range(test["b"].shape[-1])]
    res["freeze_commit"] = fz["git_commit"]; res["rehearsal"] = bool(a.rehearsal)
    res_path.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("verdict", "reported_verdict", "gain", "linear_energy", "blocks_positive")}, default=float))
    return res


if __name__ == "__main__":
    main()
