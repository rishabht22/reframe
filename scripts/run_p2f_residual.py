"""Mixed-reward residual map. Predictions are the committed config. Requires CUDA."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reframe.examples.residual import (D, axis0, exact_path, eye, identity_apply,
                                       residual_step, reward_mixed, run_adapt)
from reframe.geometry.energy import map_loss
from reframe.transforms import GaussianPairMap, PairRotationLayer


def git_head():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
            cwd=Path(__file__).resolve().parents[1]).strip()
    except Exception:
        return "unknown"


def center(b):
    return b - b.mean()


def build(kind, seed, hidden):
    if kind == "aligned":
        return PairRotationLayer(D, [(1, 3)], [2], hidden=hidden, zero_init=True, seed=seed)
    if kind == "schedule":
        return GaussianPairMap(D, n_layers=4, hidden=hidden, seed=seed, zero_init=True, shared=True)
    raise KeyError(kind)


@torch.no_grad()
def heldout_rho(layer, sigma_unused, n, device):
    del sigma_unused
    x = torch.randn(1, n, D, device=device, dtype=torch.float32)
    b = center(reward_mixed(x)).unsqueeze(-1)
    _, stats = map_loss(layer, x, b, eps=0.0, lam=0.0)
    return float(stats["rho_hat"])


def freeze(layer, kind, seed, hidden):
    fresh = build(kind, seed, hidden).double()
    cast = {}
    for key, value in layer.state_dict().items():
        value = value.detach().cpu()
        cast[key] = value.double() if value.is_floating_point() else value
    fresh.load_state_dict(cast)
    fresh.eval()
    for p in fresh.parameters():
        p.requires_grad_(False)
    return fresh


def train_one(kind, seed, sigma, cfg, device):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)
    layer = build(kind, seed, cfg["hidden"]).to(device)
    opt = torch.optim.Adam(layer.parameters(), lr=cfg["lr"])
    layer.train()
    for step in range(1, cfg["train_steps"] + 1):
        x = torch.randn(1, cfg["train_batch"], D, device=device)
        observed = reward_mixed(x) + sigma * torch.randn(1, cfg["train_batch"], device=device)
        loss, _ = map_loss(layer, x, center(observed).unsqueeze(-1), eps=cfg["eps"], lam=cfg["lam"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == cfg["train_steps"]:
            layer.eval()
            rho = heldout_rho(layer, sigma, cfg["eval_n"], device)
            layer.train()
            print(f"train {kind} sigma={sigma} seed={seed} step={step} rho={rho:.4f}", flush=True)
    layer.eval()
    rho = heldout_rho(layer, sigma, cfg["eval_n"], device)
    frozen = freeze(layer, kind, seed, cfg["hidden"])
    adapt = run_adapt(lambda z, layer=frozen: layer(z), eye(), cfg["updates"], cfg["delta_kl"],
                      cfg["adapt_batch"], seed + 1000, cfg["adapt_eval_batch"])
    return {"kind": kind, "sigma": sigma, "seed": seed, "rho": rho,
            "J5": adapt["J"][5], "J40": adapt["J"][40], "J": adapt["J"],
            "final_kl": adapt["final_kl"]}


def mean_of(rows, **kw):
    vals = [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
    if not vals:
        raise RuntimeError(kw)
    return vals


def score(rows, oracle, checks):
    out = []
    for c in checks:
        item = {"id": c["id"], "pass": False}
        try:
            if c["kind"] == "oracle_gap":
                hi = sum(r["J"][c["index"]] for r in oracle if r["interface"] == c["hi"]) / 5
                lo = sum(r["J"][c["index"]] for r in oracle if r["interface"] == c["lo"]) / 5
                item.update(value=hi - lo, hi=hi, lo=lo)
                item["pass"] = item["value"] >= c["min"]
            elif c["kind"] == "mean_min":
                group = mean_of(rows, kind=c["kind_name"], sigma=c["sigma"])
                item["value"] = sum(r[c["field"]] for r in group) / len(group)
                item["pass"] = item["value"] >= c["min"]
            elif c["kind"] == "selected_min":
                group = mean_of(rows, kind=c["kind_name"], sigma=c["sigma"])
                best = max(group, key=lambda r: r["rho"])
                item["value"] = best[c["field"]]
                item["seed"] = best["seed"]
                item["rho"] = best["rho"]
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
    if not torch.cuda.is_available():
        raise SystemExit("refusing to train on CPU; launch through scripts/run_gpu3.py")
    cfg = json.loads(args.config.read_text())
    args.out.mkdir(parents=True)
    device = torch.device("cuda")
    torch.set_num_threads(1)
    oracle = []
    for name, apply, U in (
            ("identity_full", identity_apply, eye()),
            ("identity_e0", identity_apply, axis0()),
            ("residual", residual_step, eye())):
        for seed in cfg["oracle_seeds"]:
            print(f"adapt {name} seed={seed}", flush=True)
            curve = run_adapt(apply, U, cfg["updates"], cfg["delta_kl"],
                              cfg["adapt_batch"], seed, cfg["adapt_eval_batch"])
            oracle.append({"interface": name, "seed": seed, "J5": curve["J"][5],
                           "J40": curve["J"][40], "J": curve["J"]})
    rows = []
    for spec in cfg["trains"]:
        for seed in spec["seeds"]:
            rows.append(train_one(spec["kind"], seed, spec["sigma"], cfg, device))
    checks = score(rows, oracle, cfg["checks"])
    payload = {
        "config": cfg,
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "git_head": git_head(),
        "exact_identity_J40": exact_path("identity", cfg["updates"])[-1],
        "exact_residual_J40": exact_path("residual", cfg["updates"])[-1],
        "oracle": oracle,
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
