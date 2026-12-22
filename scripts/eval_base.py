#!/usr/bin/env python3
"""Base-policy evaluation of frozen released checkpoints with native N(0, I) noise.

Protocol (matches released DPPO eval / DSRL): chunk H=4, all 4 actions executed, no termination on
success (episode runs to the time limit), per-episode seeds, deterministic DDIM (eta=0).
Success metrics per episode:
  success_any   : task success observed at any low-level step
  success_dppo  : released DPPO metric, some chunk with success at all H low-level steps
                  (max chunk reward / act_steps >= 1)
Resumable: one JSON line per finished episode in records.jsonl (shared via per-worker shards).
Usage: eval_base.py run --ckpt can_dppo_e5000 --episodes 100 --workers 8
       eval_base.py bench --ckpt can_dppo_e5000 --steps 10000
"""
import argparse, json, math, os, platform, subprocess, sys, time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reframe.paths import RUNS_ROOT  # noqa: E402

RUNS = RUNS_ROOT / "base_eval"


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def run_episode(gen, task, max_steps, ep, seed_base, ddim, env):
    import numpy as np, torch
    seed = seed_base + ep
    g = torch.Generator().manual_seed(seed)
    obs = env.reset(seed=seed)
    H, da, D = gen.spec.horizon, gen.spec.action_dim, gen.spec.noise_dim
    succ_any, succ_dppo, first, ret = False, False, None, 0.0
    t_dec = t_env = 0.0
    t = 0
    while True:
        x = torch.randn(1, D, generator=g)  # native, unclipped N(0, I)
        t0 = time.perf_counter()
        a = gen.decode(torch.as_tensor(obs, dtype=torch.float32)[None], x)[0].numpy()
        t1 = time.perf_counter()
        chunk_succ = 0
        done = False
        for i in range(H):
            res = env.step(a[i])
            t += 1
            ret += res.reward
            chunk_succ += int(res.success)
            if res.success and first is None:
                first = t
            obs = res.obs
            if res.truncated or res.terminated:
                done = True
                break
        t_env += time.perf_counter() - t1
        t_dec += t1 - t0
        succ_any |= chunk_succ > 0
        succ_dppo |= chunk_succ == H
        if done:
            break
    return dict(ep=ep, seed=seed, success_any=bool(succ_any), success_dppo=bool(succ_dppo), first_success_step=first,
                steps=t, ret=ret, decode_s=t_dec, env_s=t_env)


def worker(args):
    name, eps, seed_base, ddim, shard, weights = args
    import torch
    torch.set_num_threads(1)
    from reframe.generators import load_generator, task_of, max_episode_steps
    from reframe.envs import RobomimicLowdimEnv
    gen = load_generator(name, ddim_steps=ddim, weights=weights)
    env = RobomimicLowdimEnv(task_of(name), max_episode_steps=max_episode_steps(name), terminate_on_success=False)
    with open(shard, "a") as f:
        for ep in eps:
            r = run_episode(gen, task_of(name), max_episode_steps(name), ep, seed_base, ddim, env)
            f.write(json.dumps(r) + "\n")
            f.flush()
    return len(eps)


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def code_state():
    """Commit + dirty flag + hashes of the code actually imported, captured at process start."""
    import hashlib
    root = Path(__file__).resolve().parent.parent
    def git(*a):
        return subprocess.check_output(["git", "-C", str(root), *a], text=True)
    try:
        dirty = [l for l in git("status", "--porcelain", "--", "reframe", "scripts/eval_base.py", "pyproject.toml").splitlines()]
    except Exception:
        dirty = None
    files = sorted(list((root / "reframe").rglob("*.py")) + [root / "scripts" / "eval_base.py"])
    h = {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in files}
    return dict(commit=git_commit(), dirty=bool(dirty), dirty_files=dirty, source_sha256_16=h)


def versions():
    import numpy, torch, robosuite, mujoco, scipy
    return dict(python=platform.python_version(), numpy=numpy.__version__, torch=torch.__version__, robosuite=robosuite.__version__,
                mujoco=mujoco.__version__, scipy=scipy.__version__, host=platform.node())


def cmd_run(a):
    code0 = code_state()  # at process start, before any work
    import multiprocessing as mp
    from reframe.generators import load_generator, task_of, max_episode_steps
    out = RUNS / f"{a.ckpt}_ddim{a.ddim}{'' if a.weights == 'ema' else '_' + a.weights}{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    start = out / "run_start.json"
    if start.exists():  # resuming: refuse if the code changed since the run began
        prev = json.loads(start.read_text())["code"]["source_sha256_16"]
        if prev != code0["source_sha256_16"]:
            changed = sorted(k for k in set(prev) | set(code0["source_sha256_16"]) if prev.get(k) != code0["source_sha256_16"].get(k))
            sys.exit(f"refusing to resume {out}: source changed since run start: {changed}; use a new --tag")
    else:
        start.write_text(json.dumps(dict(code=code0, args=vars(a), started=time.time()), indent=1))
    done = set()
    for p in out.glob("shard_*.jsonl"):
        for line in p.read_text().splitlines():
            try:
                done.add(json.loads(line)["ep"])
            except Exception:
                pass
    todo = [e for e in range(a.episodes) if e not in done]
    t0 = time.time()
    if todo:
        chunks = [todo[i::a.workers] for i in range(a.workers)]
        jobs = [(a.ckpt, c, a.seed_base, a.ddim, str(out / f"shard_{i}.jsonl"), a.weights) for i, c in enumerate(chunks) if c]
        with mp.get_context("spawn").Pool(len(jobs)) as pool:
            pool.map(worker, jobs, chunksize=1)
    wall = time.time() - t0
    recs = {}
    for p in sorted(out.glob("shard_*.jsonl")):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            recs[r["ep"]] = r
    recs = [recs[k] for k in sorted(recs) if k < a.episodes]
    with open(out / "records.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    n = len(recs)
    summ = {}
    for key in ("success_any", "success_dppo"):
        k = sum(r[key] for r in recs)
        lo, hi = wilson(k, n)
        summ[key] = dict(k=k, n=n, rate=k / n, wilson95=[lo, hi])
    gen = load_generator(a.ckpt, ddim_steps=a.ddim, weights=a.weights)
    steps = sum(r["steps"] for r in recs)
    man = dict(commit=code0['commit'], code=code0, commit_note='commit/dirty/source hashes captured at process start', ckpt=a.ckpt, task=task_of(a.ckpt), config=dict(vars(a), max_episode_steps=max_episode_steps(a.ckpt),
               protocol="DPPO-eval: H=4 all executed, no success termination, native noise N(0,I) unclipped, eta=0"),
               seeds=dict(base=a.seed_base, env_seed="seed_base+ep", noise_seed="seed_base+ep (torch.Generator)"),
               generator=gen.manifest(), versions=versions(), summary=summ, n_episodes=n, wall_s_this_invocation=wall,
               low_level_steps=steps, decode_s_total=sum(r["decode_s"] for r in recs), env_s_total=sum(r["env_s"] for r in recs),
               cpu_only=True, workers=a.workers, nice=os.nice(0))
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(dict(ckpt=a.ckpt, **summ), indent=1))


def cmd_bench(a):
    import numpy as np, torch, statistics
    torch.set_num_threads(1)
    from reframe.generators import load_generator, task_of, max_episode_steps
    from reframe.envs import RobomimicLowdimEnv
    gen = load_generator(a.ckpt, ddim_steps=a.ddim)
    env = RobomimicLowdimEnv(task_of(a.ckpt), max_episode_steps=max_episode_steps(a.ckpt), terminate_on_success=False)
    g = torch.Generator().manual_seed(0)
    obs, n, ep = env.reset(seed=0), 0, 0
    t_env = t_dec = 0.0
    wall0 = time.perf_counter()
    while n < a.steps:
        t0 = time.perf_counter()
        act = gen.decode(torch.as_tensor(obs, dtype=torch.float32)[None], torch.randn(1, 28, generator=g))[0].numpy()
        t1 = time.perf_counter()
        t_dec += t1 - t0
        for i in range(4):
            res = env.step(act[i]); n += 1; obs = res.obs
            if res.truncated or res.terminated:
                ep += 1; obs = env.reset(seed=ep); break
        t_env += time.perf_counter() - t1
    wall = time.perf_counter() - wall0
    dec_batch = {}
    for B in (1, 16, 64, 256, 1024):
        s = torch.as_tensor(np.tile(obs, (B, 1)), dtype=torch.float32); x = torch.randn(B, 28, generator=g)
        gen.decode(s, x)
        t0 = time.perf_counter()
        for _ in range(5):
            gen.decode(s, x)
        dec_batch[B] = (time.perf_counter() - t0) / 5
    res = dict(ckpt=a.ckpt, ddim=a.ddim, low_level_steps=n, wall_s=wall, steps_per_s=n / wall, env_only_steps_per_s=n / t_env,
               decode_ms_per_call_B1=1e3 * t_dec / (n / 4), decode_s_by_batch_1thread=dec_batch, torch_threads=1, host_load=os.getloadavg())
    outd = RUNS / "throughput"; outd.mkdir(parents=True, exist_ok=True)
    (outd / f"{a.ckpt}_ddim{a.ddim}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def cmd_gpubench(a):
    """CPU vs GPU decode: timing and agreement. Must be started through scripts/run_gpu3.py."""
    import numpy as np, torch
    from reframe.generators import load_generator
    assert torch.cuda.is_available(), "no GPU visible (start via scripts/run_gpu3.py)"
    torch.set_num_threads(8)
    cpu, gpu = load_generator(a.ckpt, ddim_steps=a.ddim), load_generator(a.ckpt, ddim_steps=a.ddim, device="cuda")
    g = torch.Generator().manual_seed(0)
    out = {}
    for B in (1, 16, 64, 256, 1024, 4096):
        s = cpu.obs_min + (cpu.obs_max - cpu.obs_min) * torch.rand(B, cpu.spec.obs_dim, generator=g)
        x = torch.randn(B, 28, generator=g)
        ac = cpu.decode(s, x); ag = gpu.decode(s.cuda(), x.cuda()).cpu()
        row = dict(max_abs_diff=float((ac - ag).abs().max()), max_rel_diff=float(((ac - ag).abs() / (ac.abs() + 1e-6)).max()))
        for name, gen, dev in (("cpu", cpu, "cpu"), ("gpu", gpu, "cuda")):
            ss, xx = s.to(dev), x.to(dev)
            gen.decode(ss, xx)
            if dev == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter(); n = 10 if B < 1024 else 3
            for _ in range(n): gen.decode(ss, xx)
            if dev == "cuda": torch.cuda.synchronize()
            row[f"{name}_s_per_call"] = (time.perf_counter() - t0) / n
        out[B] = row
    out = dict(ckpt=a.ckpt, ddim=a.ddim, cpu_threads=8, peak_gpu_mem_mb=torch.cuda.max_memory_allocated() / 2**20, by_batch=out,
               torch=torch.__version__, cuda=torch.version.cuda)
    d = RUNS / "throughput"; d.mkdir(parents=True, exist_ok=True)
    (d / f"gpu_decode_{a.ckpt}_ddim{a.ddim}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--ckpt", required=True); r.add_argument("--episodes", type=int, default=100)
    r.add_argument("--workers", type=int, default=8); r.add_argument("--ddim", type=int, default=8); r.add_argument("--seed-base", type=int, default=10000)
    r.add_argument("--weights", default="ema", choices=["ema", "model"]); r.add_argument("--tag", default="")
    b = sp.add_parser("bench"); b.add_argument("--ckpt", required=True); b.add_argument("--steps", type=int, default=10000); b.add_argument("--ddim", type=int, default=8)
    gb = sp.add_parser("gpubench"); gb.add_argument("--ckpt", required=True); gb.add_argument("--ddim", type=int, default=8)
    a = ap.parse_args()
    {"run": cmd_run, "bench": cmd_bench, "gpubench": cmd_gpubench}[a.cmd](a)
