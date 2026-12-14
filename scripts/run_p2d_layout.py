"""P2-D: sign reward in D=6, aligned pair versus the default multi-layer schedule.

The reward is sign(x_w) x_v. An aligned layer rotates (v, v+1) conditioned on w.
The schedule is the usual four-layer Gaussian-preserving map, whose pairing is
seeded and is not told which coordinates carry the reward. Extra coordinates
are inert under this reward.
"""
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

from reframe.examples.controlled import Phi, kl_step, phi
from reframe.geometry.energy import map_loss
from reframe.transforms import GaussianPairMap, PairRotationLayer


def make_reward(v, w):
    def reward(x):
        return torch.sign(x[..., w]) * x[..., v]
    return reward


def build_layer(layout, dim, v, w, hidden, seed):
    if layout == "aligned":
        partner = 1 if v == 0 else 0
        return PairRotationLayer(dim, [(v, partner)], [w], hidden=hidden, zero_init=True, seed=seed)
    if layout == "schedule":
        return GaussianPairMap(dim, n_layers=4, hidden=hidden, seed=seed, zero_init=True, shared=True)
    raise KeyError(layout)


def center(b):
    return b - b.mean()


@torch.no_grad()
def heldout_rho(layer, reward, n, device):
    x = torch.randn(1, n, layer_dim(layer), device=device, dtype=torch.float32)
    b = center(reward(x)).unsqueeze(-1)
    _, stats = map_loss(layer, x, b, eps=0.0, lam=0.0)
    return float(stats["rho_hat"])


def layer_dim(layer):
    return int(getattr(layer, "dim", layer.pairs.max().item() + 1 if hasattr(layer, "pairs") else 6))


@torch.no_grad()
def leading_direction(layer, reward, n, device, dim):
    x = torch.randn(n, dim, device=device, dtype=torch.float32)
    b = center(reward(x))
    z = layer.inverse(x)
    g = (z * b.unsqueeze(-1)).mean(0)
    nrm = torch.linalg.vector_norm(g)
    if float(nrm) < 1e-8:
        u = torch.zeros(dim, 1, dtype=torch.float64)
        u[0, 0] = 1.0
        return u, 0.0
    direction = (g / nrm).detach().to(dtype=torch.float64, device="cpu")
    return direction.reshape(dim, 1), float(nrm)


def freeze(layer, layout, dim, v, w, hidden, seed):
    fresh = build_layer(layout, dim, v, w, hidden, seed).double()
    cast = {}
    for key, value in layer.state_dict().items():
        value = value.detach().cpu()
        cast[key] = value.double() if value.is_floating_point() else value
    fresh.load_state_dict(cast)
    fresh.eval()
    for p in fresh.parameters():
        p.requires_grad_(False)
    return fresh


def adapt(apply, reward, U, n_updates, batch, eval_batch, delta, seed):
    dim = U.shape[0]
    mu = torch.zeros(U.shape[1], dtype=torch.float64)
    gen = torch.Generator().manual_seed(seed)
    curve = []

    def value(mu_):
        eps = torch.randn(eval_batch, dim, generator=gen, dtype=torch.float64)
        return float(reward(apply(eps + (U @ mu_).unsqueeze(0))).mean())

    def grad(mu_):
        eps = torch.randn(batch, dim, generator=gen, dtype=torch.float64)
        z = eps + (U @ mu_).unsqueeze(0)
        r = reward(apply(z))
        h = r.shape[0] // 2
        rc = torch.empty_like(r)
        rc[:h] = r[:h] - r[h:].mean()
        rc[h:] = r[h:] - r[:h].mean()
        g = (eps * rc.unsqueeze(-1)).mean(0)
        return U.T @ g

    curve.append(value(mu))
    for _ in range(n_updates):
        mu, _ = kl_step(mu, grad(mu), delta)
        curve.append(value(mu))
    return curve


def identity_ridge(dim, v, w, n_updates, delta, mu_start):
    """Exact natural gradient along (e_v + e_w)/sqrt(2), started slightly off zero."""
    U = torch.zeros(dim, 1, dtype=torch.float64)
    U[v, 0] = U[w, 0] = 1.0 / math.sqrt(2.0)
    mu = torch.tensor([mu_start], dtype=torch.float64)
    curve = []
    for _ in range(n_updates + 1):
        m = (U @ mu).reshape(-1)
        gap = 2.0 * Phi(m[w]) - 1.0
        J = m[v] * gap
        g = torch.zeros(dim, dtype=torch.float64)
        g[v] = gap
        g[w] = m[v] * 2.0 * phi(m[w])
        curve.append(float(J))
        if len(curve) <= n_updates:
            mu, _ = kl_step(mu, U.T @ g, delta)
    return curve


def train_one(layout, seed, cfg, device, reward):
    dim, v, w = cfg["dim"], cfg["reward_v"], cfg["reward_w"]
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)
    layer = build_layer(layout, dim, v, w, cfg["hidden"], seed).to(device)
    opt = torch.optim.Adam(layer.parameters(), lr=cfg["lr"])
    layer.train()
    last = None
    for step in range(1, cfg["steps"] + 1):
        x = torch.randn(1, cfg["batch"], dim, device=device)
        b = center(reward(x)).unsqueeze(-1)
        loss, _ = map_loss(layer, x, b, eps=cfg["eps"], lam=cfg["lam"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step == cfg["steps"] or step % 200 == 0:
            layer.eval()
            last = heldout_rho(layer, reward, cfg["eval_n"], device)
            layer.train()
            print(f"train {layout} seed={seed} step={step} rho={last:.4f}", flush=True)
    layer.eval()
    rho = heldout_rho(layer, reward, cfg["eval_n"], device)
    U, gnorm = leading_direction(layer, reward, cfg["direction_n"], device, dim)
    frozen = freeze(layer, layout, dim, v, w, cfg["hidden"], seed)
    curve = adapt(lambda z, frozen=frozen: frozen(z), reward, U, cfg["adapt_updates"],
                  cfg["adapt_batch"], cfg["adapt_eval_batch"], cfg["delta_kl"], seed + 1000)
    return {"layout": layout, "seed": seed, "rho": rho, "g_norm": gnorm,
            "direction": [float(x) for x in U[:, 0]], "J5": curve[5], "J40": curve[-1], "J": curve}


def score(rows, checks):
    out = []
    for c in checks:
        item = {"id": c["id"], "pass": False}
        pool = [r for r in rows if r["layout"] == c["layout"]]
        if not pool:
            item["error"] = "no rows"
            out.append(item)
            continue
        if c.get("select") == "max_rho":
            best = max(pool, key=lambda r: r["rho"])
            got = best[c["field"]]
            item["selected_seed"] = best["seed"]
            item["selected_rho"] = best["rho"]
            vals = [got]
        else:
            vals = [r[c["field"]] for r in pool]
            got = sum(vals) / len(vals)
        item.update(got=got, n=len(vals))
        ok = True
        if "min" in c:
            ok = ok and got > c["min"]
        if "max" in c:
            ok = ok and got < c["max"]
        item["pass"] = bool(ok)
        out.append(item)
    return out


def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                        cwd=Path(__file__).resolve().parents[1]).strip()
    except Exception:
        return "unknown"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("P2-D requires CUDA. Launch it through scripts/run_gpu3.py.")
    device = torch.device("cuda")
    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    reward = make_reward(cfg["reward_v"], cfg["reward_w"])
    ridge = identity_ridge(cfg["dim"], cfg["reward_v"], cfg["reward_w"],
                           cfg["adapt_updates"], cfg["delta_kl"], cfg["ridge_start"])
    rows = [{"layout": "identity_ridge", "seed": None, "rho": 0.0,
             "J5": ridge[5], "J40": ridge[-1], "J": ridge}]
    print(f"identity ridge J5={ridge[5]:.4f} J40={ridge[-1]:.4f}", flush=True)
    for layout in cfg["layouts"]:
        for seed in cfg["seeds"]:
            rows.append(train_one(layout, int(seed), cfg, device, reward))
    checks = score(rows, cfg["checks"])
    payload = {"study": cfg["study"], "git": git_head(),
               "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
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
