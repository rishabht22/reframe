"""Directional sign scan on the mixed reward. Predictions are the committed config."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reframe.examples.discover import reflect_plane, run_adapt, select_direction

_spec = importlib.util.spec_from_file_location(
    "run_p2f_discover", Path(__file__).resolve().parent / "run_p2f_discover.py")
_discover = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_discover)
action_of = _discover.action_of
git_head = _discover.git_head
make_layout = _discover.make_layout
reward_of = _discover.reward_of
score = _discover.score


def one_cell(cfg, dim, layout, family, seed, device):
    kind, param = make_layout(dim, layout, 10_000 + seed + 17 * dim)
    torch.manual_seed(50_000 + seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(50_000 + seed)
    z = torch.randn(cfg["n_states"], cfg["n_draws"], dim, device=device, dtype=torch.float64)
    noise = cfg["sigma"] * torch.randn(cfg["n_states"], cfg["n_draws"], device=device, dtype=torch.float64)

    def clean(u):
        return reward_of(u, kind, param, family)

    observed = clean(z) + noise
    selected = select_direction(
        z, observed, n_random=cfg["n_random"], energy_margin=cfg["energy_margin"],
        val_fraction=cfg["val_fraction"], se_mult=cfg["se_mult"],
        refine_rounds=cfg.get("refine_rounds", 6), refine_scale=cfg.get("refine_scale", 0.2),
        refine_scale_late=cfg.get("refine_scale_late"), refine_samples=cfg.get("refine_samples", 32),
        min_ratio=cfg.get("min_ratio"))
    direction = selected["direction"]
    if direction is not None:
        # Adaptation draws on CPU. The search ran on the training device.
        direction = (direction[0].detach().cpu(), direction[1].detach().cpu())

    def reward_after(eps):
        if direction is None:
            return clean(eps)
        u, v = direction
        return clean(reflect_plane(eps, u, v))

    def reward_identity(eps):
        return clean(eps)

    learned = run_adapt(reward_after, dim, cfg["updates"], cfg["delta_kl"], cfg["adapt_batch"],
                        60_000 + seed, cfg["adapt_eval_batch"])
    identity = run_adapt(reward_identity, dim, cfg["updates"], cfg["delta_kl"], cfg["adapt_batch"],
                         60_000 + seed, cfg["adapt_eval_batch"])
    row = {
        "dim": dim, "layout": layout, "reward": family, "seed": seed,
        "accepted": direction is not None,
        "u": None if direction is None else [float(x) for x in direction[0].detach().cpu()],
        "v": None if direction is None else [float(x) for x in direction[1].detach().cpu()],
        "val_energy": selected["val_energy"],
        "identity_val_energy": selected["identity_val_energy"],
        "val_score": selected["val_score"],
        "J40": learned["J"][40], "J5": learned["J"][5],
        "identity_J40": identity["J"][40], "identity_J5": identity["J"][5],
        # The coordinate scorer reads flips and n_flips. An accepted direction counts as one.
        "flips": [] if direction is None else [[0, 1]],
    }
    print(
        f"dim={dim} layout={layout} reward={family} seed={seed} accepted={row['accepted']} "
        f"J40={row['J40']:.3f} id={row['identity_J40']:.3f}",
        flush=True)
    return row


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
