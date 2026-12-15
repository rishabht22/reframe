"""Same residual fit in a caller-chosen dimension. Predictions are the committed config."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reframe.examples.residual import reward_mixed, run_adapt
from reframe.geometry.energy import map_loss
from reframe.transforms import GaussianPairMap, PairRotationLayer


def git_head():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
            cwd=Path(__file__).resolve().parents[1]).strip()
    except Exception:
        return "unknown"


def build(kind, seed, hidden, dim):
    if kind == "aligned":
        return PairRotationLayer(dim, [(1, 3)], [2], hidden=hidden, zero_init=True, seed=seed)
    if kind == "schedule":
        return GaussianPairMap(dim, n_layers=4, hidden=hidden, seed=seed, zero_init=True, shared=True)
    raise KeyError(kind)


@torch.no_grad()
def heldout_rho(layer, n, device, dim):
    x = torch.randn(1, n, dim, device=device, dtype=torch.float32)
    b = (reward_mixed(x) - reward_mixed(x).mean()).unsqueeze(-1)
    _, stats = map_loss(layer, x, b, eps=0.0, lam=0.0)
    return float(stats["rho_hat"])


def freeze(layer, kind, seed, hidden, dim):
    fresh = build(kind, seed, hidden, dim).double()
    cast = {}
    for key, value in layer.state_dict().items():
        value = value.detach().cpu()
        cast[key] = value.double() if value.is_floating_point() else value
    fresh.load_state_dict(cast)
    fresh.eval()
    for p in fresh.parameters():
        p.requires_grad_(False)
    return fresh


def train_one(kind, seed, cfg, device):
    dim = cfg["dim"]
    torch.manual_seed(20_000 + seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(20_000 + seed)
    x = torch.randn(cfg["n_states"], cfg["n_draws"], dim, device=device)
    observed = reward_mixed(x) + cfg["sigma"] * torch.randn(cfg["n_states"], cfg["n_draws"], device=device)
    columns = [observed - observed.mean()]
    if cfg.get("preserve_linear"):
        linear = x[..., 0]
        columns.append(linear - linear.mean())
    b = torch.stack(columns, dim=-1)
    layer = build(kind, seed, cfg["hidden"], dim).to(device)
    opt = torch.optim.Adam(layer.parameters(), lr=cfg["lr"])
    layer.train()
    for step in range(1, cfg["train_steps"] + 1):
        loss, _ = map_loss(layer, x, b, eps=cfg["eps"], lam=cfg["lam"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == cfg["train_steps"]:
            layer.eval()
            rho = heldout_rho(layer, cfg["eval_n"], device, dim)
            layer.train()
            print(f"train {kind} seed={seed} step={step} rho={rho:.4f}", flush=True)
    layer.eval()
    rho = heldout_rho(layer, cfg["eval_n"], device, dim)
    frozen = freeze(layer, kind, seed, cfg["hidden"], dim)
    U = torch.eye(dim, dtype=torch.float64)
    adapt = run_adapt(lambda z, layer=frozen: layer(z), U, cfg["updates"], cfg["delta_kl"],
                      cfg["adapt_batch"], seed + 1000, cfg["adapt_eval_batch"], dim=dim)
    row = {"kind": kind, "seed": seed, "rho": rho, "J5": adapt["J"][5],
           "J40": adapt["J"][40], "J": adapt["J"]}
    if cfg.get("audit"):
        row["audit"] = displacement(frozen, dim)
        row["state_dict"] = {k: v.detach().cpu() for k, v in frozen.state_dict().items()}
    return row


@torch.no_grad()
def displacement(layer, dim):
    """How far a frozen map is from the identity, and whether its inverse rounds back."""
    z = torch.randn(65536, dim, dtype=torch.float64)
    y = layer(z)
    delta = (y - z).norm(dim=-1)
    back = layer.inverse(y)
    _, angles = layer(z, return_angles=True)
    modules = list(layer.maps) if hasattr(layer, "maps") else [layer]
    max_w3 = 0.0
    for module in modules:
        max_w3 = max(max_w3, float(module.mlp.W3.detach().abs().max()))
    return {
        "mean_disp": float(delta.mean()),
        "max_disp": float(delta.max()),
        "p99_disp": float(torch.quantile(delta, 0.99)),
        "max_inverse_roundtrip": float((back - z).norm(dim=-1).max()),
        "max_angle": max(float(a.abs().max()) for a in angles),
        "max_abs_W3": max_w3,
    }


def score(rows, checks):
    out = []
    for c in checks:
        group = [r for r in rows if r["kind"] == c["kind_name"]]
        if c["reduce"] == "mean":
            value = sum(r[c["field"]] for r in group) / len(group)
            chosen = None
        elif c["reduce"] == "seed":
            match = next(r for r in group if r["seed"] == c["seed"])
            value = match[c["field"]]
            chosen = c["seed"]
        else:
            best = max(group, key=lambda r: r["rho"])
            value = best[c["field"]]
            chosen = best["seed"]
        ok = True
        if "min" in c:
            ok = ok and value >= c["min"]
        if "max" in c:
            ok = ok and value <= c["max"]
        item = {"id": c["id"], "pass": ok, "value": value, "seed": chosen}
        out.append(item)
        print(f"check {c['id']} pass={ok} value={value:.4f} seed={chosen}", flush=True)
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
            row = train_one(spec["kind"], seed, cfg, device)
            state = row.pop("state_dict", None)
            if state is not None:
                torch.save(state, args.out / f"{row['kind']}_seed{row['seed']}.pt")
            rows.append(row)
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
