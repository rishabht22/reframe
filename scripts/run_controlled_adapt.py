"""P2-A: mean-shift adaptation of behaviorally equivalent Gaussian interfaces.

Writes only under the output directory. Does not read robot probes.
Predictions and pass/fail rules are the committed config; this script does not
change them. A failed check is recorded and is not a process error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reframe.examples.controlled import (D, REWARDS, action_moments, axis_basis,
                                         eye_basis, run_analytic, run_sampled,
                                         saddle_basis, smooth_map, step_map)
from reframe.transforms import FixedOrthogonalMap, PairRotationLayer


def basis(name: str) -> torch.Tensor:
    if name == "I":
        return eye_basis()
    if name == "e0":
        return axis_basis(0)
    if name == "saddle":
        return saddle_basis()
    if name == "ridge":
        # Best second-order axis of J = m0*(2*Phi(m2)-1): equal weight on e0 and e2.
        u = torch.zeros(D, 1, dtype=torch.float64)
        u[0, 0] = u[2, 0] = 1.0 / math.sqrt(2.0)
        return u
    raise KeyError(name)


def make_apply(spec, seed: int, slope: float):
    kind = spec["map"]
    if kind == "identity":
        return lambda z: z
    if kind == "step":
        return step_map
    if kind == "smooth":
        return lambda z, slope=slope: smooth_map(z, slope)
    if kind == "orthogonal":
        Q = FixedOrthogonalMap(D, seed=2000 + seed).Q
        return lambda z, Q=Q: z @ Q.T.to(dtype=z.dtype)
    if kind == "random_layer":
        layer = PairRotationLayer(D, [(0, 1)], [2], zero_init=False, last_scale=1.0,
                                  seed=1000 + seed).double().eval()
        for p in layer.parameters():
            p.requires_grad_(False)
        return lambda z, layer=layer: layer(z)
    raise KeyError(kind)


def initial_mu(spec, U: torch.Tensor) -> torch.Tensor:
    if "mu0" in spec:
        mu = torch.tensor(spec["mu0"], dtype=torch.float64)
        if mu.shape != (U.shape[1],):
            raise ValueError(f"{spec['name']}: mu0 has shape {tuple(mu.shape)}, expected {(U.shape[1],)}")
        return mu
    return torch.zeros(U.shape[1], dtype=torch.float64)


def expression(text, n, delta):
    if text == "n*sqrt(2*delta)":
        return n * math.sqrt(2.0 * delta)
    if text == "n*sqrt(4*delta/pi)":
        return n * math.sqrt(4.0 * delta / math.pi)
    return float(text)


def select(rows, reward, interface, protocol):
    return [r for r in rows if r["reward"] == reward and r["interface"] == interface and r["protocol"] == protocol]


def at(rows, index, reduce):
    vals = [r["J"][index] for r in rows]
    if reduce == "mean":
        return sum(vals) / len(vals), vals
    if len(vals) != 1:
        raise RuntimeError(f"expected one curve, found {len(vals)}")
    return vals[0], vals


def score(rows, checks, n, delta):
    out = []
    for c in checks:
        item = {"id": c["id"], "pass": False}
        try:
            if c.get("kind") == "gap":
                hi, _ = at(select(rows, c["reward"], c["hi"], c["protocol"]), c["index"], "mean")
                lo, _ = at(select(rows, c["reward"], c["lo"], c["protocol"]), c["index"], "mean")
                gap = hi - lo
                item.update(gap=gap, hi=hi, lo=lo, min_gap=c["min_gap"])
                item["pass"] = gap > c["min_gap"]
            else:
                got, vals = at(select(rows, c["reward"], c["interface"], c["protocol"]),
                               c["index"], c.get("reduce", "one"))
                item.update(got=got, n_curves=len(vals))
                ok = True
                if "expect" in c:
                    target = expression(c["expect"], n, delta)
                    item["target"] = target
                    if "tol_abs" in c:
                        ok = abs(got - target) <= c["tol_abs"]
                    else:
                        scale = max(abs(target), 1e-12)
                        ok = abs(got - target) / scale <= c["tol_rel"]
                if "min" in c:
                    item["min"] = c["min"]
                    ok = ok and got > c["min"]
                if "max" in c:
                    item["max"] = c["max"]
                    ok = ok and got < c["max"]
                if "below_interface" in c:
                    other, _ = at(select(rows, c["reward"], c["below_interface"], c["protocol"]), c["index"], "one")
                    item["other"] = other
                    ok = ok and got < other - c["below_by"]
                item["pass"] = bool(ok)
        except Exception as exc:  # a broken selector is a failed check, not a crash of the others
            item["error"] = str(exc)
            item["pass"] = False
        out.append(item)
    return out


def plot(rows, path: Path, delta: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def curves(reward, interface, protocol):
        return select(rows, reward, interface, protocol)

    def draw(ax, reward, protocol, names, title, xlabel):
        for name, color in names:
            group = curves(reward, name, protocol)
            if not group:
                continue
            xs = list(range(len(group[0]["J"]))) if xlabel == "update" else None
            ys = [r["J"] for r in group]
            if xlabel == "kl":
                xs_each = [r["kl_from_start"] for r in group]
            mean = [sum(col) / len(col) for col in zip(*ys)]
            if xlabel == "update":
                x = xs
            else:
                x = [sum(col) / len(col) for col in zip(*xs_each)]
            ax.plot(x, mean, color=color, label=name, lw=1.8)
            if len(ys) > 1:
                lo = [min(col) for col in zip(*ys)]
                hi = [max(col) for col in zip(*ys)]
                ax.fill_between(x, lo, hi, color=color, alpha=0.15)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("update" if xlabel == "update" else "latent KL from the start")
        ax.set_ylabel("expected reward")
        ax.axhline(0, color="0.6", lw=0.6)
        ax.legend(fontsize=7, frameon=False)

    sign_exact = [
        ("identity_full", "#4C78A8"),
        ("identity_full_perturbed", "#54A24B"),
        ("step_full", "#F58518"),
        ("step_k1", "#E45756"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.4))
    draw(axes[0, 0], "sign", "analytic", sign_exact, "Sign reward, exact natural gradient", "update")
    draw(axes[0, 1], "product", "analytic",
         [("identity_full", "#4C78A8"), ("step_full", "#F58518")],
         "Product reward, exact natural gradient", "update")
    draw(axes[0, 2], "linear", "analytic",
         [("identity_full", "#4C78A8"), ("step_full", "#F58518")],
         "Linear reward (null), exact natural gradient", "update")
    draw(axes[1, 0], "sign", "stochastic",
         [("identity_full", "#4C78A8"), ("step_full", "#F58518"), ("orthogonal", "#72B7B2")],
         "Sign reward, stochastic KL target (min–max)", "update")
    draw(axes[1, 1], "sign", "analytic", sign_exact, "Sign reward vs KL from the start", "kl")
    draw(axes[1, 2], "linear", "stochastic",
         [("identity_full", "#4C78A8"), ("step_full", "#F58518")],
         "Linear reward, stochastic KL target (min–max)", "update")
    fig.suptitle(f"Same N(0, I) action law at update 0. Each nonzero step spends latent KL {delta}.", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)


def moments(slope: float):
    n, seed = 200_000, 1
    specs = {
        "identity": lambda z: z,
        "step": step_map,
        "smooth10": lambda z: smooth_map(z, slope),
        "orthogonal": lambda z, Q=FixedOrthogonalMap(D, seed=7).Q: z @ Q.T,
    }
    layer = PairRotationLayer(D, [(0, 1)], [2], zero_init=False, last_scale=1.0, seed=11).double().eval()
    specs["random_layer"] = lambda z, layer=layer: layer(z)
    out = {}
    eye = torch.eye(D, dtype=torch.float64)
    for name, apply in specs.items():
        mean, cov = action_moments(apply, n, seed)
        out[name] = {
            "mean_abs_max": float(mean.abs().max()),
            "cov_abs_max": float((cov - eye).abs().max()),
            "n": n,
        }
    return out


def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                                        text=True).strip()
    except Exception:
        return "unknown"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    delta = float(cfg["delta_kl"])
    n_updates = int(cfg["n_updates"])
    slope = float(cfg["smooth_slope"])
    rows = []
    for spec in cfg["interfaces"]:
        U = basis(spec["U"])
        mu0 = initial_mu(spec, U)
        protocols = spec.get("protocols", ["analytic", "stochastic"])
        for reward in cfg["rewards"]:
            if "analytic" in protocols:
                rec = run_analytic(spec["map"], reward, U, mu0, n_updates, delta, atol=cfg["grad_atol"])
                rows.append({"reward": reward, "interface": spec["name"], "map": spec["map"],
                             "protocol": "analytic", "seed": None, **rec})
            seeds = cfg["seeds"] if "stochastic" in protocols or "population" in protocols else []
            if "stochastic" in protocols:
                for seed in seeds:
                    apply = make_apply(spec, seed, slope)
                    rec = run_sampled(spec["map"], reward, U, mu0, apply, n_updates, delta,
                                      cfg["stochastic_batch"], seed, cfg["eval_batch"],
                                      atol=cfg["grad_atol"], protocol="stochastic")
                    rows.append({"reward": reward, "interface": spec["name"], "map": spec["map"],
                                 "protocol": "stochastic", "seed": seed, **rec})
            if "population" in protocols:
                apply = make_apply(spec, cfg["seeds"][0], slope)
                rec = run_sampled(spec["map"], reward, U, mu0, apply, n_updates, delta,
                                  cfg["population_batch"], cfg["seeds"][0], cfg["eval_batch"],
                                  atol=cfg["grad_atol"], protocol="population")
                rows.append({"reward": reward, "interface": spec["name"], "map": spec["map"],
                             "protocol": "population", "seed": cfg["seeds"][0], **rec})
    checks = score(rows, cfg["checks"], n_updates, delta)
    mom = moments(slope)
    payload = {
        "study": cfg["study"],
        "git": git_head(),
        "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "delta_kl": delta,
        "n_updates": n_updates,
        "moments_at_mu0": mom,
        "checks": checks,
        "n_pass": sum(c["pass"] for c in checks),
        "n_checks": len(checks),
        "rows": rows,
    }
    for row in rows:
        if len(row["J"]) != n_updates + 1:
            raise RuntimeError(f"curve length {len(row['J'])} != {n_updates + 1}")
    (out / "result.json").write_text(json.dumps(payload))
    print(f"checks {payload['n_pass']}/{payload['n_checks']}")
    for c in checks:
        flag = "PASS" if c["pass"] else "FAIL"
        detail = {k: c[k] for k in c if k not in ("id", "pass")}
        print(f"{flag} {c['id']} {detail}")
    print("moments", json.dumps(mom))
    failed = [c["id"] for c in checks if not c["pass"]]
    print("PREDICTION_FAILED" if failed else "PREDICTIONS_HELD", failed)
    try:
        plot(rows, out / "learning_curves.pdf", delta)
    except Exception as exc:
        print("PLOT_FAILED", exc)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
