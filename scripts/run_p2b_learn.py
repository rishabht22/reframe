"""P2-B: learn one pair rotation with the cross-fitted energy, then adapt.

The map is trained at mu = 0 on noisy rewards and frozen before the KL-target
updates. Same-objective only. Requires a CUDA device; the launcher sets it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reframe.examples.controlled import REWARDS, run_sampled
from reframe.geometry.energy import map_loss
from reframe.transforms import PairRotationLayer


def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                        cwd=Path(__file__).resolve().parents[1]).strip()
    except Exception:
        return "unknown"


def center(b):
    return b - b.mean()


@torch.no_grad()
def heldout_rho(layer, reward, n, device):
    """Cross-fitted normalized energy of a frozen map. Unbiased for fixed weights."""
    x = torch.randn(1, n, 3, device=device, dtype=torch.float32)
    b = center(reward(x)).unsqueeze(-1)
    loss, stats = map_loss(layer, x, b, eps=0.0, lam=0.0)
    del loss
    return float(stats["rho_hat"])


@torch.no_grad()
def leading_direction(layer, reward, n, device):
    x = torch.randn(n, 3, device=device, dtype=torch.float32)
    b = center(reward(x))
    z = layer.inverse(x)
    g = (z * b.unsqueeze(-1)).mean(0)
    nrm = torch.linalg.vector_norm(g)
    if float(nrm) < 1e-8:
        u = torch.zeros(3, 1, dtype=torch.float64)
        u[0, 0] = 1.0
        return u, 0.0
    direction = (g / nrm).detach().to(dtype=torch.float64, device="cpu")
    return direction.reshape(3, 1), float(nrm)


def train_one(reward_name, sigma, seed, cfg, device):
    reward = REWARDS[reward_name]
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)
    layer = PairRotationLayer(3, [(0, 1)], [2], hidden=cfg["hidden"], zero_init=True, seed=seed).to(device)
    opt = torch.optim.Adam(layer.parameters(), lr=cfg["lr"])
    curve = []
    layer.eval()
    curve.append({"step": 0, "rho": heldout_rho(layer, reward, cfg["eval_n"], device)})
    layer.train()
    for step in range(1, cfg["steps"] + 1):
        x = torch.randn(1, cfg["batch"], 3, device=device)
        observed = reward(x) + sigma * torch.randn(1, cfg["batch"], device=device)
        b = center(observed).unsqueeze(-1)
        loss, stats = map_loss(layer, x, b, eps=cfg["eps"], lam=cfg["lam"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step == cfg["steps"] or step % 100 == 0:
            layer.eval()
            curve.append({"step": step, "rho": heldout_rho(layer, reward, cfg["eval_n"], device),
                          "batch_rho": stats["rho_hat"]})
            layer.train()
            print(f"train {reward_name} sigma={sigma} seed={seed} step={step} rho={curve[-1]['rho']:.4f}",
                  flush=True)
    layer.eval()
    frozen = PairRotationLayer(3, [(0, 1)], [2], hidden=cfg["hidden"], zero_init=True, seed=seed).double()
    cast = {}
    for key, value in layer.state_dict().items():
        value = value.detach().cpu()
        cast[key] = value.double() if value.is_floating_point() else value
    frozen.load_state_dict(cast)
    frozen.eval()
    for p in frozen.parameters():
        p.requires_grad_(False)
    rows = []
    for adapt_name in cfg.get("adapt_rewards") or [reward_name]:
        areward = REWARDS[adapt_name]
        rho = heldout_rho(layer, areward, cfg["eval_n"], device)
        U, gnorm = leading_direction(layer, areward, cfg["direction_n"], device)
        adapt = run_sampled("learned", adapt_name, U, torch.zeros(1, dtype=torch.float64),
                            lambda z, frozen=frozen: frozen(z), cfg["adapt_updates"], cfg["delta_kl"],
                            cfg["adapt_batch"], seed + 1000, cfg["adapt_eval_batch"])
        rows.append({"reward": adapt_name, "train_reward": reward_name, "sigma": sigma,
                     "batch": cfg["batch"], "seed": seed,
                     "rho": rho, "g_norm": gnorm, "direction": [float(x) for x in U[:, 0]],
                     "rho_curve": curve, "J5": adapt["J"][5], "J40": adapt["J"][40], "J": adapt["J"],
                     "kl_from_start": adapt["kl_from_start"]})
    return rows


def score(rows, checks):
    out = []

    def grab(reward, sigma, field, batch=None):
        vals = [r[field] for r in rows
                if r["reward"] == reward and r["sigma"] == sigma
                and (batch is None or r.get("batch") == batch)]
        if not vals:
            raise RuntimeError(f"no rows for {reward} sigma={sigma} batch={batch}")
        return sum(vals) / len(vals), vals

    for c in checks:
        item = {"id": c["id"], "pass": False}
        try:
            if c.get("kind") == "below":
                hi, _ = grab(c["reward"], c["hi_sigma"], c["field"], c.get("batch"))
                lo, _ = grab(c["reward"], c["lo_sigma"], c["field"], c.get("batch"))
                item.update(hi=hi, lo=lo)
                item["pass"] = lo < hi
            else:
                got, vals = grab(c["reward"], c["sigma"], c["field"], c.get("batch"))
                item.update(got=got, n=len(vals))
                ok = True
                if "min" in c:
                    item["min"] = c["min"]
                    ok = ok and got > c["min"]
                if "max" in c:
                    item["max"] = c["max"]
                    ok = ok and got < c["max"]
                if "min" not in c and "max" not in c:
                    raise RuntimeError("check needs min or max")
                item["pass"] = ok
        except Exception as exc:
            item["error"] = str(exc)
        out.append(item)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("P2-B requires CUDA. Launch it through scripts/run_gpu3.py.")
    device = torch.device("cuda")
    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for batch in cfg.get("batches", [cfg["batch"]]):
        local = dict(cfg)
        local["batch"] = int(batch)
        for reward in cfg["rewards"]:
            for sigma in cfg["sigmas"]:
                for seed in cfg["seeds"]:
                    rows.extend(train_one(reward, float(sigma), int(seed), local, device))
    checks = score(rows, cfg["checks"])
    payload = {"study": cfg["study"], "git": git_head(),
               "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
               "device": torch.cuda.get_device_name(0), "checks": checks,
               "n_pass": sum(c["pass"] for c in checks), "n_checks": len(checks), "rows": rows}
    (out / "result.json").write_text(json.dumps(payload))
    print(f"checks {payload['n_pass']}/{payload['n_checks']}")
    for c in checks:
        print(("PASS " if c["pass"] else "FAIL ") + c["id"] + " " +
              str({k: c[k] for k in c if k not in ("id", "pass")}))
    failed = [c["id"] for c in checks if not c["pass"]]
    print("PREDICTION_FAILED" if failed else "PREDICTIONS_HELD", failed)


if __name__ == "__main__":
    main()
