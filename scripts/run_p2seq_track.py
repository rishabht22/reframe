"""Closed-loop tracker. Predictions live in the committed config. Do not edit them after the run."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reframe.examples.controlled import D, eye_basis, reward_sign, step_map
from reframe.examples.tracking import feature_apply, run_tracker
from reframe.geometry.energy import map_loss
from reframe.transforms import PairRotationLayer


def git_head():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
            cwd=Path(__file__).resolve().parents[1]).strip()
    except Exception:
        return "unknown"


def center(b):
    return b - b.mean()


def ridge_basis():
    u = torch.zeros(D, 1, dtype=torch.float64)
    u[0, 0] = u[2, 0] = 1.0 / math.sqrt(2.0)
    return u


def interfaces():
    return (
        ("identity_full", "identity", eye_basis()),
        ("identity_ridge", "identity", ridge_basis()),
        ("step_full", "step", eye_basis()),
    )


@torch.no_grad()
def heldout_rho(layer, n, device):
    x = torch.randn(1, n, 3, device=device, dtype=torch.float32)
    b = center(reward_sign(x)).unsqueeze(-1)
    _, stats = map_loss(layer, x, b, eps=0.0, lam=0.0)
    return float(stats["rho_hat"])


@torch.no_grad()
def leading_direction(layer, n, device):
    x = torch.randn(n, 3, device=device, dtype=torch.float32)
    b = center(reward_sign(x))
    z = layer.inverse(x)
    g = (z * b.unsqueeze(-1)).mean(0)
    nrm = torch.linalg.vector_norm(g)
    direction = (g / nrm).detach().to(dtype=torch.float64, device="cpu")
    return direction.reshape(3, 1), float(nrm)


def train_one(seed, cfg, device):
    torch.manual_seed(seed)
    layer = PairRotationLayer(3, [(0, 1)], [2], hidden=cfg["hidden"], zero_init=True, seed=seed).to(device)
    opt = torch.optim.Adam(layer.parameters(), lr=cfg["lr"])
    layer.train()
    for step in range(1, cfg["train_steps"] + 1):
        x = torch.randn(1, cfg["train_batch"], 3, device=device)
        observed = reward_sign(x) + cfg["sigma"] * torch.randn(1, cfg["train_batch"], device=device)
        loss, _ = map_loss(layer, x, center(observed).unsqueeze(-1), eps=cfg["eps"], lam=cfg["lam"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == cfg["train_steps"]:
            layer.eval()
            rho = heldout_rho(layer, cfg["eval_n"], device)
            layer.train()
            print(f"train seed={seed} step={step} rho={rho:.4f}", flush=True)
    layer.eval()
    rho = heldout_rho(layer, cfg["eval_n"], device)
    frozen = PairRotationLayer(3, [(0, 1)], [2], hidden=cfg["hidden"], zero_init=True, seed=seed).double()
    cast = {}
    for key, value in layer.state_dict().items():
        value = value.detach().cpu()
        cast[key] = value.double() if value.is_floating_point() else value
    frozen.load_state_dict(cast)
    frozen.eval()
    for p in frozen.parameters():
        p.requires_grad_(False)
    # The steering axis is the source-reward score. The tracker reward is not used here.
    U, gnorm = leading_direction(layer, cfg["eval_n"], device)
    return frozen, rho, U, gnorm


def mean_j(rows, plant, interface, index):
    vals = [r["J"][index] for r in rows if r["plant"] == plant and r["interface"] == interface]
    if not vals:
        raise RuntimeError((plant, interface, index))
    return sum(vals) / len(vals), vals


def score(rows, checks):
    out = []
    for c in checks:
        item = {"id": c["id"], "pass": False}
        try:
            if c["kind"] == "absdiff":
                a, _ = mean_j(rows, c["plant"], c["a"], c["index"])
                b, _ = mean_j(rows, c["plant"], c["b"], c["index"])
                item.update(value=abs(a - b), a=a, b=b)
                item["pass"] = item["value"] <= c["max"]
            elif c["kind"] == "gap":
                hi, _ = mean_j(rows, c["plant"], c["hi"], c["index"])
                lo, _ = mean_j(rows, c["plant"], c["lo"], c["index"])
                item.update(value=hi - lo, hi=hi, lo=lo)
                item["pass"] = item["value"] >= c["min"]
            elif c["kind"] == "min":
                vals = [r[c["field"]] for r in rows
                        if r["plant"] == c["plant"] and r["interface"] == c["interface"]]
                item["value"] = sum(vals) / len(vals)
                item["pass"] = item["value"] >= c["min"]
            else:
                raise KeyError(c["kind"])
        except Exception as exc:
            item["error"] = str(exc)
        out.append(item)
        print(f"check {item['id']} pass={item['pass']} value={item.get('value')}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to reuse {args.out}")
    cfg = json.loads(args.config.read_text())
    args.out.mkdir(parents=True)
    device = torch.device("cpu")
    torch.set_num_threads(1)
    rows = []
    common = dict(n_updates=cfg["updates"], delta=cfg["delta_kl"], batch=cfg["batch"],
                  eval_batch=cfg["eval_batch"], horizon=cfg["horizon"], beta=cfg["beta"],
                  target=cfg["target"])
    # The source fit sees only the one-step sign reward. Both plants then share that frozen map.
    trained = []
    for seed in cfg["train_seeds"]:
        print(f"train seed={seed}", flush=True)
        frozen, rho, U, gnorm = train_one(seed, cfg, device)
        trained.append((seed, frozen, rho, U, gnorm))
    plant_salt = {name: 1000 * (i + 1) for i, name in enumerate(cfg["plants"])}
    for plant in cfg["plants"]:
        for name, map_name, U in interfaces():
            apply = feature_apply(map_name)
            mu0 = torch.zeros(U.shape[1], dtype=torch.float64)
            for seed in cfg["oracle_seeds"]:
                print(f"adapt {plant} {name} seed={seed}", flush=True)
                curve = run_tracker(apply, plant, U, mu0, seed=seed + plant_salt[plant], **common)
                rows.append({"plant": plant, "interface": name, "seed": seed,
                             "rho": None, "direction": None,
                             "J5": curve["J"][5], "J40": curve["J"][40], **curve})
        for seed, frozen, rho, U, gnorm in trained:
            print(f"adapt {plant} learned seed={seed}", flush=True)
            curve = run_tracker(lambda z, layer=frozen: layer(z), plant, U,
                                torch.zeros(1, dtype=torch.float64),
                                seed=seed + plant_salt[plant], **common)
            rows.append({"plant": plant, "interface": "learned", "seed": seed, "rho": rho,
                         "g_norm": gnorm, "direction": [float(x) for x in U[:, 0]],
                         "J5": curve["J"][5], "J40": curve["J"][40], **curve})
    checks = score(rows, cfg["checks"])
    payload = {
        "config": cfg,
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "git_head": git_head(),
        "rows": rows,
        "checks": checks,
        "n_pass": sum(c["pass"] for c in checks),
        "n_checks": len(checks),
    }
    (args.out / "result.json").write_text(json.dumps(payload, indent=2))
    print(f"wrote {args.out / 'result.json'} {payload['n_pass']}/{payload['n_checks']}", flush=True)


if __name__ == "__main__":
    main()
