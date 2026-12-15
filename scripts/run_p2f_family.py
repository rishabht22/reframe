"""Sign, product, and noisy mixed rewards for the directional scan. Predictions are the committed config."""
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
    "run_p2f_direction", Path(__file__).resolve().parent / "run_p2f_direction.py")
_direction = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_direction)
action_of = _direction.action_of
git_head = _direction.git_head
make_layout = _direction.make_layout


def family_reward(z, kind, param, family):
    action = action_of(z, kind, param)
    if family == "mixed":
        sign = torch.where(action[..., 2] < 0, -torch.ones_like(action[..., 2]), torch.ones_like(action[..., 2]))
        return action[..., 0] + sign * action[..., 1]
    if family == "sign":
        sign = torch.where(action[..., 2] < 0, -torch.ones_like(action[..., 2]), torch.ones_like(action[..., 2]))
        return sign * action[..., 0]
    if family == "product":
        return action[..., 0] * action[..., 2]
    raise KeyError(family)


def one_cell(cfg, cell, seed, device):
    dim, layout, family = cell["dim"], cell["layout"], cell["reward"]
    kind, param = make_layout(dim, layout, 80_000 + seed + 19 * dim)
    torch.manual_seed(70_000 + seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(70_000 + seed)
    z = torch.randn(cfg["n_states"], cfg["n_draws"], dim, device=device, dtype=torch.float64)
    noise = cell["sigma"] * torch.randn(cfg["n_states"], cfg["n_draws"], device=device, dtype=torch.float64)

    def clean(u):
        return family_reward(u, kind, param, family)

    selected = select_direction(
        z, clean(z) + noise, n_random=cfg["n_random"], energy_margin=cfg["energy_margin"],
        val_fraction=cfg["val_fraction"], se_mult=cfg["se_mult"],
        refine_rounds=cfg.get("refine_rounds", 6), refine_scale=cfg.get("refine_scale", 0.2),
        refine_samples=cfg.get("refine_samples", 32))
    direction = selected["direction"]
    if direction is not None:
        direction = (direction[0].detach().cpu(), direction[1].detach().cpu())

    def reward_after(eps):
        if direction is None:
            return clean(eps)
        return clean(reflect_plane(eps, direction[0], direction[1]))

    learned = run_adapt(reward_after, dim, cfg["updates"], cfg["delta_kl"], cfg["adapt_batch"],
                        80_000 + seed, cfg["adapt_eval_batch"])
    identity = run_adapt(clean, dim, cfg["updates"], cfg["delta_kl"], cfg["adapt_batch"],
                         80_000 + seed, cfg["adapt_eval_batch"])
    row = {
        "cell": cell["id"], "dim": dim, "layout": layout, "reward": family, "sigma": cell["sigma"],
        "seed": seed, "accepted": direction is not None,
        "val_energy": selected["val_energy"], "identity_val_energy": selected["identity_val_energy"],
        "val_score": selected["val_score"],
        "J5": learned["J"][5], "J40": learned["J"][40],
        "identity_J5": identity["J"][5], "identity_J40": identity["J"][40],
    }
    print(
        f"{cell['id']} seed={seed} accepted={row['accepted']} J40={row['J40']:.3f} id={row['identity_J40']:.3f}",
        flush=True)
    return row


def score(rows, checks):
    out = []
    for c in checks:
        group = [r for r in rows if r["cell"] == c["cell"]]
        value = sum(r["J40"] for r in group) / len(group)
        ok = value >= c["min"]
        out.append({"id": c["id"], "pass": bool(ok), "value": value})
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
    for cell in cfg["cells"]:
        for seed in cfg["seeds"]:
            rows.append(one_cell(cfg, cell, seed, device))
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
