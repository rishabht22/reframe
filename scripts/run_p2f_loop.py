"""Closed-loop mixed thrust. Predictions are the committed config."""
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

from reframe.examples.residual import D, identity_apply, residual_step
from reframe.examples.tracking import run_tracker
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


def train_pool(seed, cfg, device):
    torch.manual_seed(30_000 + seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(30_000 + seed)
    x = torch.randn(cfg["n_states"], cfg["n_draws"], D, device=device)
    observed = (identity_apply(x)[..., 0] + torch.sign(x[..., 2]) * x[..., 1]
                + cfg["sigma"] * torch.randn(cfg["n_states"], cfg["n_draws"], device=device))
    b = (observed - observed.mean()).unsqueeze(-1)
    layer = p2f.build("aligned", seed, cfg["hidden"]).to(device)
    opt = torch.optim.Adam(layer.parameters(), lr=cfg["lr"])
    layer.train()
    for step in range(1, cfg["train_steps"] + 1):
        loss, _ = map_loss(layer, x, b, eps=cfg["eps"], lam=cfg["lam"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step == cfg["train_steps"] or step % 500 == 0:
            layer.eval()
            rho = p2f.heldout_rho(layer, cfg["sigma"], cfg["eval_n"], device)
            layer.train()
            print(f"train seed={seed} step={step} rho={rho:.4f}", flush=True)
    layer.eval()
    rho = p2f.heldout_rho(layer, cfg["sigma"], cfg["eval_n"], device)
    return p2f.freeze(layer, "aligned", seed, cfg["hidden"]), rho


def adapt(apply, seed, cfg):
    eye = torch.eye(D, dtype=torch.float64)
    return run_tracker(apply, "mixed", eye, torch.zeros(D, dtype=torch.float64),
                       cfg["updates"], cfg["delta_kl"], cfg["adapt_batch"], seed,
                       cfg["adapt_eval_batch"], horizon=cfg.get("horizon", 16),
                       beta=cfg.get("beta", 0.5), target=cfg.get("target", 1.0))


def mean_at(rows, interface, index):
    vals = [r["J"][index] for r in rows if r["interface"] == interface]
    return sum(vals) / len(vals)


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
    for name, apply in (("identity", identity_apply), ("residual", residual_step)):
        for seed in cfg["oracle_seeds"]:
            print(f"adapt {name} seed={seed}", flush=True)
            curve = adapt(apply, seed, cfg)
            rows.append({"interface": name, "seed": seed, "rho": None,
                         "J5": curve["J"][5], "J40": curve["J"][40], "J": curve["J"]})
    learned = []
    for seed in cfg["train_seeds"]:
        frozen, rho = train_pool(seed, cfg, device)
        print(f"adapt learned seed={seed}", flush=True)
        curve = adapt(lambda z, layer=frozen: layer(z), seed + 1000, cfg)
        row = {"interface": "learned", "seed": seed, "rho": rho,
               "J5": curve["J"][5], "J40": curve["J"][40], "J": curve["J"]}
        rows.append(row)
        learned.append(row)
    specs = cfg.get("score") or [
        {"id": "C0", "kind": "abs0", "max": 0.05},
        {"id": "C5", "kind": "gap", "hi": "residual", "lo": "identity", "index": 5, "min": 0.05},
        {"id": "L5", "kind": "gap", "hi": "learned", "lo": "identity", "index": 5, "min": 0.03},
    ]
    checks = []
    for spec in specs:
        if spec["kind"] == "abs0":
            value = abs(mean_at(rows, "residual", 0) - mean_at(rows, "identity", 0))
            ok = value <= spec["max"]
        else:
            value = mean_at(rows, spec["hi"], spec["index"]) - mean_at(rows, spec["lo"], spec["index"])
            ok = value >= spec["min"]
        item = {"id": spec["id"], "pass": ok, "value": value}
        checks.append(item)
        print(f"check {item['id']} pass={item['pass']} value={item['value']:.4f}", flush=True)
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
