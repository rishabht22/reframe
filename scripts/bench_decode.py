"""Decode benchmark and CPU/GPU agreement for the frozen generators (RESEARCH_PLAN RES-01).

Usage: python scripts/bench_decode.py --out DIR [--device cuda] [--batches 1 16 ...]
GPU runs must be started through scripts/run_gpu3.py. Inputs are random; results are timings and
numerical agreement only, not policy performance.
"""
import argparse, json, os, platform, subprocess, time
from pathlib import Path

import torch

from reframe.generators import CHECKPOINTS, load_generator


def inputs(gen, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    lo, hi = gen.obs_min.cpu(), gen.obs_max.cpu()
    return lo + (hi - lo) * torch.rand(n, gen.spec.obs_dim, generator=g), torch.randn(n, gen.spec.noise_dim, generator=g)


def time_decode(gen, s, x, device, seconds):
    s, x = s.to(device), x.to(device)
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    for _ in range(3):
        gen.decode(s, x)
    sync()
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        gen.decode(s, x)
        sync()
        n += 1
    return (time.perf_counter() - t0) / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--batches", type=int, nargs="+", default=[1, 16, 64, 256, 1024, 4096])
    p.add_argument("--seconds", type=float, default=2.0)
    a = p.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")   # never fall back silently
    git = lambda *c: subprocess.run(["git", *c], capture_output=True, text=True).stdout.strip()
    res = {"device": a.device, "commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "-uno")),
           "torch": torch.__version__, "threads": torch.get_num_threads(), "host_load": os.getloadavg(),
           "device_name": torch.cuda.get_device_name(0) if a.device == "cuda" else platform.processor(),
           "visible": os.environ.get("CUDA_VISIBLE_DEVICES"), "started": time.strftime("%FT%T%z"), "checkpoints": {}}
    for name in CHECKPOINTS:
        gen = load_generator(name, device=a.device)
        r = {"sha256": gen.checkpoint_sha256, "ms_per_batch": {}, "decisions_per_s": {}}
        for b in a.batches:
            t = time_decode(gen, *inputs(gen, b), a.device, a.seconds)
            r["ms_per_batch"][b], r["decisions_per_s"][b] = 1e3 * t, b / t
        if a.device == "cuda":
            s, x = inputs(gen, 4096, seed=1)
            d = (gen.decode(s, x).cpu() - load_generator(name).decode(s, x)).abs()
            r["cpu_gpu_abs_diff"] = {"max": d.max().item(), "p99.9": d.flatten().quantile(0.999).item(), "mean": d.mean().item()}
        res["checkpoints"][name] = r
        print(name, json.dumps(r), flush=True)
    if a.device == "cuda":
        res["peak_mem_mib"] = torch.cuda.max_memory_allocated() / 2**20
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"decode_{a.device}_t{res['threads']}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
