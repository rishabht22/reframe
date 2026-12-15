"""Source-only reflection discovery on the mixed reward. Predictions are the committed config."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reframe.examples.discover import reflect, run_adapt, select_reflections


def git_head():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
            cwd=Path(__file__).resolve().parents[1]).strip()
    except Exception:
        return "unknown"


def make_layout(dim, kind, seed):
    generator = torch.Generator().manual_seed(seed)
    if kind == "aligned":
        return kind, None
    if kind == "permuted":
        return kind, torch.randperm(dim, generator=generator)
    if kind == "rotated":
        raw = torch.randn(dim, dim, generator=generator, dtype=torch.float64)
        q, _ = torch.linalg.qr(raw)
        if torch.det(q) < 0:
            q = q.clone()
            q[:, 0] *= -1
        return kind, q
    raise KeyError(kind)


def action_of(z, kind, param):
    if kind == "aligned":
        return z
    if kind == "permuted":
        return z[..., param.to(z.device)]
    return z @ param.T.to(device=z.device, dtype=z.dtype)


def reward_of(z, kind, param, family):
    action = action_of(z, kind, param)
    if family == "mixed":
        sign = torch.where(action[..., 2] < 0, -torch.ones_like(action[..., 2]), torch.ones_like(action[..., 2]))
        return action[..., 0] + sign * action[..., 1]
    if family == "linear":
        return action[..., 0]
    raise KeyError(family)


def one_cell(cfg, dim, layout, family, seed, device):
    kind, param = make_layout(dim, layout, 10_000 + seed + 17 * dim)
    torch.manual_seed(30_000 + seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(30_000 + seed)
    z = torch.randn(cfg["n_states"], cfg["n_draws"], dim, device=device, dtype=torch.float64)
    noise = cfg["sigma"] * torch.randn(cfg["n_states"], cfg["n_draws"], device=device, dtype=torch.float64)

    def clean(u):
        return reward_of(u, kind, param, family)

    # Selection sees one noisy source sample. It does not re-query the reward.
    observed = clean(z) + noise
    selected = select_reflections(
        z, observed, se_mult=cfg["se_mult"], energy_margin=cfg["energy_margin"],
        val_fraction=cfg["val_fraction"])
    flips = selected["flips"]

    def reward_after(eps):
        return clean(reflect(eps, flips))

    def reward_identity(eps):
        return clean(eps)

    learned = run_adapt(reward_after, dim, cfg["updates"], cfg["delta_kl"], cfg["adapt_batch"],
                        40_000 + seed, cfg["adapt_eval_batch"])
    identity = run_adapt(reward_identity, dim, cfg["updates"], cfg["delta_kl"], cfg["adapt_batch"],
                         40_000 + seed, cfg["adapt_eval_batch"])
    row = {
        "dim": dim, "layout": layout, "reward": family, "seed": seed,
        "flips": flips, "protected": selected["protected"],
        "n_candidates": selected["n_candidates"],
        "val_energy": selected["val_energy"],
        "identity_val_energy": selected["identity_val_energy"],
        "J40": learned["J"][40], "J5": learned["J"][5],
        "identity_J40": identity["J"][40], "identity_J5": identity["J"][5],
    }
    print(
        f"dim={dim} layout={layout} reward={family} seed={seed} flips={flips} "
        f"J40={row['J40']:.3f} id={row['identity_J40']:.3f}",
        flush=True)
    return row


def score(rows, checks):
    out = []
    for c in checks:
        group = [r for r in rows if r["dim"] == c["dim"] and r["layout"] == c["layout"] and r["reward"] == c["reward"]]
        if c["field"] == "mean_J40":
            value = sum(r["J40"] for r in group) / len(group)
        elif c["field"] == "max_abs_gap":
            value = max(abs(r["J40"] - r["identity_J40"]) for r in group)
        elif c["field"] == "n_flips":
            value = max(len(r["flips"]) for r in group)
        else:
            raise KeyError(c["field"])
        ok = True
        if "min" in c:
            ok = ok and value >= c["min"]
        if "max" in c:
            ok = ok and value <= c["max"]
        item = {"id": c["id"], "pass": bool(ok), "value": value}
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
    for dim in cfg["dims"]:
        for layout in cfg["layouts"]:
            for family in cfg["rewards"]:
                if layout != "aligned" and family == "linear":
                    continue
                for seed in cfg["seeds"]:
                    rows.append(one_cell(cfg, dim, layout, family, seed, device))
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
