#!/usr/bin/env python3
"""Source-phase probe driver: base episodes -> episode splits -> stratified states -> branching probes.

    python scripts/run_probe.py run --config configs/probes/pilot_can_e5000.yaml [--resume] [--device cpu]

Output: /ICONAS/users/rishabh/reframe/data/probes/<name>/ (never overwritten; --resume continues the same run
and refuses if the config or any imported source file changed).  Simulator workers run at nice 10, one torch
thread each, at most 12 (host is shared; check `uptime` first).  Decoding is batched over the draws of a state.
GPU decoding: start through scripts/run_gpu3.py and pass --device cuda --workers 1 (12 CUDA contexts do not fit).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse, json, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as np
import yaml

from reframe.probes.common import (PROBE_ROOT, atomic_savez, atomic_write_json, code_state, config_hash, sha256_bytes,
                                   versions)

MAX_WORKERS = 12
CTX = {}


def _init(cfg, device):
    os.nice(10)
    import torch
    torch.set_num_threads(1)
    from reframe.probes.common import set_seeding_version
    set_seeding_version(int(cfg.get("seeding_version", 1)))
    from reframe.envs import ChunkEnv, RobomimicLowdimEnv
    from reframe.envs.rewards import Registry
    from reframe.generators import load_generator, max_episode_steps, task_of
    ck = cfg["ckpt"]
    CTX.update(cfg=cfg, device=device, gen=load_generator(ck, ddim_steps=cfg.get("ddim_steps", 8), device=device),
               task=task_of(ck), maxsteps=max_episode_steps(ck), envs=[], reg=Registry.load(REPO / cfg["registry"]),
               ChunkEnv=ChunkEnv, Env=RobomimicLowdimEnv)
    CTX["pcfg"] = CTX["reg"].progress_cfg(CTX["task"])


def _env(i):
    while len(CTX["envs"]) <= i:
        ce = CTX["ChunkEnv"](CTX["Env"](CTX["task"], max_episode_steps=CTX["maxsteps"], terminate_on_success=True),
                             gamma=CTX["reg"].gamma)
        ce.reset(seed=0)   # snapshots restore into an env that has been reset at least once (observable caches exist)
        CTX["envs"].append(ce)
    return CTX["envs"][i]


def _base_job(args):
    ep, out = args
    from reframe.probes.collect import collect_episode
    p = Path(out) / f"ep_{ep:05d}.npz"
    if p.exists():
        return ep, 0, 0.0
    t0 = time.time()
    a = collect_episode(CTX["gen"], _env(0), CTX["cfg"]["seed"], ep, CTX["pcfg"], CTX["cfg"]["he"], CTX["device"])
    atomic_savez(p, **a)
    return ep, int(a["steps"]), time.time() - t0


def _state_job(args):
    sel, multi, base_dir, out = args
    from reframe.probes.branch import run_state
    p = Path(out) / f"{sel['split']}_{sel['idx']:04d}.npz"
    if p.exists():
        return sel["split"], sel["idx"], 0, 0, 0.0
    with np.load(Path(base_dir) / f"ep_{sel['ep']:05d}.npz") as z:
        ep_data = {k: z[k] for k in z.files}
    cfg = CTX["cfg"]
    K = cfg["branch"]["envs_per_worker"]
    cenvs = [_env(i) for i in range(K)]
    sel = dict(sel, split_id={"fit": 0, "validation": 1, "test": 2}[sel["split"]] * 100000 + sel["idx"])
    bc = dict(cfg["branch"], he=cfg["he"])
    out_d = run_state(CTX["gen"], cenvs, sel, ep_data, bc, CTX["pcfg"], cfg["seed"], multi, CTX["device"])
    atomic_savez(p, **out_d)
    m = json.loads(str(out_d["meta_json"]))
    return sel["split"], sel["idx"], m["steps"], m["decoder_calls"], m["wall_s"]


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument("--resume", action="store_true")
    r.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    r.add_argument("--workers", type=int, default=None)
    r.add_argument("--stage", default="all", choices=["all", "base"], help="base: stop after base episodes + selection")
    a = ap.parse_args()
    code0 = code_state()
    cfg = yaml.safe_load(open(a.config))
    # noise seeding version (D-029): new runs use 2 (numpy 128-bit streams); a resumed run keeps the version of its start; version 1
    # is not written into the config, so that the config hash of existing runs is unchanged
    _sf = PROBE_ROOT / cfg["name"] / "run_start.json"
    sv = int(json.loads(_sf.read_text())["config"].get("seeding_version", 1)) if (a.resume and _sf.exists()) else int(cfg.get("seeding_version", 2))
    if sv != 1:
        cfg["seeding_version"] = sv
    workers = min(a.workers or cfg.get("workers", 12), MAX_WORKERS)
    from reframe.envs.rewards import Registry as _R
    chash = config_hash(dict(cfg, device=a.device, progress_cfg=_R.load(REPO / cfg["registry"]).progress_cfg(
        __import__("reframe.generators", fromlist=["task_of"]).task_of(cfg["ckpt"]))))
    root = PROBE_ROOT / cfg["name"]
    if cfg.get("disjoint_from") and not a.resume:
        from reframe.probes.collect import env_seed, assign_episodes
        mine = {env_seed(cfg["seed"], e) for e in range(sum(cfg["episodes"].values()))}
        for other in cfg["disjoint_from"]:
            oc = json.loads((PROBE_ROOT / other / "run_start.json").read_text())["config"]
            theirs = {env_seed(oc["seed"], e) for e in range(sum(oc["episodes"].values()))}
            if mine & theirs or oc["seed"] == cfg["seed"]:
                sys.exit(f"episode seeds are not disjoint from {other}")
    start_f = root / "run_start.json"
    if a.resume:
        if not start_f.exists():
            sys.exit(f"--resume given but {root} has no run_start.json")
        prev = json.loads(start_f.read_text())
        if prev["config_hash"] != chash:
            sys.exit("refusing to resume: config changed")
        if prev["code"]["resume_sha256_16"] != code0["resume_sha256_16"]:
            ch = sorted(k for k in set(prev["code"]["resume_sha256_16"]) | set(code0["resume_sha256_16"])
                        if prev["code"]["resume_sha256_16"].get(k) != code0["resume_sha256_16"].get(k))
            sys.exit(f"refusing to resume: source changed since run start: {ch}")
    else:
        root.mkdir(parents=True, exist_ok=False)     # never overwrite an existing run directory
        (root / "base").mkdir(); (root / "states").mkdir()
        atomic_write_json(start_f, dict(code=code0, config=cfg, config_hash=chash, started=time.time(), device=a.device))
    import multiprocessing as mp
    from reframe.generators import CHECKPOINTS, load_generator
    from reframe.probes.collect import assign_episodes, select_states
    t_start = time.time()
    # ---- 1. episode splits are fixed BEFORE any episode runs or any state is chosen
    sp_f = root / "splits.json"
    if not sp_f.exists():
        counts = cfg["episodes"]
        splits = assign_episodes(cfg["seed"], counts)
        atomic_write_json(sp_f, dict(splits=splits, seed=cfg["seed"], counts=counts))
    splits = json.loads(sp_f.read_text())["splits"]
    all_eps = sorted(e for v in splits.values() for e in v)
    ctx = mp.get_context("spawn")
    # ---- 2. base episodes
    todo = [e for e in all_eps if not (root / "base" / f"ep_{e:05d}.npz").exists()]
    base_steps_new = 0
    t0 = time.time()
    with ctx.Pool(workers, initializer=_init, initargs=(cfg, a.device)) as pool:
        if todo:
            for i, (ep, st, w) in enumerate(pool.imap_unordered(_base_job, [(e, str(root / "base")) for e in todo])):
                base_steps_new += st
                if i % 20 == 0:
                    print(f"[base] {i + 1}/{len(todo)} eps, {base_steps_new} steps, {time.time() - t0:.0f}s", flush=True)
        t_base = time.time() - t0
        # ---- 3. state selection (after the splits, on whole-episode data)
        sel_f = root / "selection.json"
        if not sel_f.exists():
            sel = {}
            for s in ("fit", "validation", "test"):
                ed = {}
                for e in splits[s]:
                    with np.load(root / "base" / f"ep_{e:05d}.npz") as z:
                        ed[e] = dict(stage_b=z["stage_b"])
                sel[s] = select_states(ed, cfg["states"][s], cfg["n_bins"], cfg["seed"], s)
            atomic_write_json(sel_f, sel)
        sel = json.loads(sel_f.read_text())
        if a.stage == "base":
            print("stopped after base stage"); return
        # ---- 4. branching (only the splits listed in cfg.branch.splits; test states are selected but not branched here)
        bsplits = cfg["branch"]["splits"]
        jobs = []
        for s in bsplits:
            n_multi = int(np.ceil(cfg["branch"]["cont2_fraction"] * len(sel[s]))) if cfg["branch"]["n_cont"] > 1 else 0
            for st in sel[s]:
                jobs.append((st, st["idx"] < n_multi, str(root / "base"), str(root / "states")))
        if cfg["branch"].get("interleave"):      # round-robin by relative position: a partial run stays balanced
            jobs.sort(key=lambda j: ((j[0]["idx"] + 0.5) / len(sel[j[0]["split"]]), j[0]["split"]))
        jobs = [j for j in jobs if not (root / "states" / f"{j[0]['split']}_{j[0]['idx']:04d}.npz").exists()]
        t1 = time.time()
        br_steps_new = calls = 0
        for i, (s, idx, st, nc, w) in enumerate(pool.imap_unordered(_state_job, jobs, chunksize=1)):
            br_steps_new += st; calls += nc
            if i % 8 == 0:
                print(f"[branch] {i + 1}/{len(jobs)} states, {br_steps_new} steps, {time.time() - t1:.0f}s", flush=True)
        t_branch = time.time() - t1
    # ---- 5. manifest (totals recomputed from the files, so resumed runs are exact)
    base_steps = {}
    hashes = {}
    for e in all_eps:
        f = root / "base" / f"ep_{e:05d}.npz"
        with np.load(f) as z:
            base_steps[e] = int(z["steps"])
        hashes[f"base/{f.name}"] = sha256_bytes(f.read_bytes())
    state_steps, state_calls = {}, {}
    for f in sorted((root / "states").glob("*.npz")):
        with np.load(f) as z:
            m = json.loads(str(z["meta_json"]))
        state_steps[f.stem] = m["steps"]; state_calls[f.stem] = m["decoder_calls"]
        hashes[f"states/{f.name}"] = sha256_bytes(f.read_bytes())
    ck = CHECKPOINTS[cfg["ckpt"]]
    g = load_generator(cfg["ckpt"], ddim_steps=cfg.get("ddim_steps", 8))
    man = dict(name=cfg["name"], code=code0, config=cfg, config_hash=chash, registry_sha256=CTX_REG_HASH(cfg),
               seeding_version=int(cfg.get("seeding_version", 1)), checkpoint=g.manifest(), seeds=dict(run_seed=cfg["seed"], streams="numpy SeedSequence(run_seed, spawn_key=(stream, ...)); see reframe/probes/common.py"),
               split_episode_ids=splits, selection_file="selection.json",
               low_level_steps=dict(base_total=sum(base_steps.values()), branch_total=sum(state_steps.values()),
                                    total=sum(base_steps.values()) + sum(state_steps.values()),
                                    branch_by_split={s: sum(v for k, v in state_steps.items() if k.startswith(s)) for s in cfg["branch"]["splits"]}),
               decoder_calls_branching=sum(state_calls.values()), versions=versions(), device=a.device, workers=workers, nice=10,
               wall_s_this_invocation=time.time() - t_start, wall_base_s=t_base, wall_branch_s=t_branch,
               host_load=os.getloadavg(), file_sha256=hashes)
    atomic_write_json(root / "manifest.json", man)
    print(json.dumps({k: man[k] for k in ("low_level_steps", "decoder_calls_branching", "wall_base_s", "wall_branch_s")}, indent=1))


def CTX_REG_HASH(cfg):
    from reframe.envs.rewards import Registry
    return Registry.load(REPO / cfg["registry"]).digest()


if __name__ == "__main__":
    main()
