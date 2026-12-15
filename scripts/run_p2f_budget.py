"""Finite-pool version of the residual fit. Predictions are the committed config."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reframe.examples.residual import D, eye, reward_mixed, run_adapt
from reframe.geometry.energy import map_loss

spec = importlib.util.spec_from_file_location(
    "p2f", Path(__file__).resolve().parent / "run_p2f_residual.py")
p2f = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p2f)


def git_head():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
            cwd=Path(__file__).resolve().parents[1]).strip()
    except Exception:
        return "unknown"


def train_fixed(seed, sigma, cfg, device):
    torch.manual_seed(10_000 + seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(10_000 + seed)
    x = torch.randn(cfg["n_states"], cfg["n_draws"], D, device=device)
    observed = reward_mixed(x) + sigma * torch.randn(cfg["n_states"], cfg["n_draws"], device=device)
    b = (observed - observed.mean()).unsqueeze(-1)
    layer = p2f.build("aligned", seed, cfg["hidden"]).to(device)
    opt = torch.optim.Adam(layer.parameters(), lr=cfg["lr"])
    layer.train()
    for step in range(1, cfg["train_steps"] + 1):
        loss, _ = map_loss(layer, x, b, eps=cfg["eps"], lam=cfg["lam"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == cfg["train_steps"]:
            layer.eval()
            rho = p2f.heldout_rho(layer, sigma, cfg["eval_n"], device)
            layer.train()
            print(f"train sigma={sigma} seed={seed} step={step} rho={rho:.4f}", flush=True)
    layer.eval()
    rho = p2f.heldout_rho(layer, sigma, cfg["eval_n"], device)
    frozen = p2f.freeze(layer, "aligned", seed, cfg["hidden"])
    adapt = run_adapt(lambda z, layer=frozen: layer(z), eye(), cfg["updates"], cfg["delta_kl"],
                      cfg["adapt_batch"], seed + 1000, cfg["adapt_eval_batch"])
    return {"sigma": sigma, "seed": seed, "rho": rho, "J5": adapt["J"][5],
            "J40": adapt["J"][40], "J": adapt["J"]}


def score(rows, checks):
    out = []
    for c in checks:
        group = [r for r in rows if r["sigma"] == c["sigma"]]
        value = sum(r[c["field"]] for r in group) / len(group)
        if "min" in c:
            ok = value >= c["min"]
        else:
            ok = value <= c["max"]
        item = {"id": c["id"], "pass": ok, "value": value}
        out.append(item)
        print(f"check {c['id']} pass={ok} value={value:.4f}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to reuse {args.out}")
    if not torch.cuda.is_available():
        raise SystemExit("refusing to train on CPU; launch through scripts/run_gpu3.py")
    cfg = json.loads(args.config.read_text())
    args.out.mkdir(parents=True)
    device = torch.device("cuda")
    torch.set_num_threads(1)
    rows = []
    for spec in cfg["trains"]:
        for seed in spec["seeds"]:
            rows.append(train_fixed(seed, spec["sigma"], cfg, device))
    checks = score(rows, cfg["checks"])
    payload = {
        "config": cfg,
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "git_head": git_head(),
        "rows": rows,
        "checks": checks,
        "n_pass": sum(c["pass"] for c in checks),
        "n_checks": len(checks),
        "device": torch.cuda.get_device_name(0),
    }
    (args.out / "result.json").write_text(json.dumps(payload, indent=2))
    print(f"wrote {args.out / 'result.json'} {payload['n_pass']}/{payload['n_checks']}", flush=True)


if __name__ == "__main__":
    main()
