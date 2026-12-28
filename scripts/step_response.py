#!/usr/bin/env python3
"""How much does one step of the algorithm gain as a function of its size?  Takes the newest critic of a recorded iteration, applies it with several budgets and evaluates every version on the same new initial states.

    python scripts/step_response.py configs/phase3/<name>.json [--workers 1] [--points can_dppo_e5000:0 ...]

The configuration: {"name", "seed", "run": folder pattern with {policy}, "points": [[policy, iteration], ...], "nats": [0, 3, ...], "rollouts": {policy: number}}.
With "algorithm": "steer" the runs are those of scripts/steer.py: the step is L <- (1 - lambda b) L + lambda Q, and its proposals are those that the run used; lambda is at most 1 / b, so a budget may not be used up.
The step belongs to controller q + 1 = controller q + lambda * critic; only lambda changes.  0 nats is controller q itself.  Results: results/<name>/<policy>__q<iteration>.json, one entry per budget; finished ones are skipped.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np  # noqa: E402
from iterate import block, certain, spread  # noqa: E402
from reframe.luck.law import predicted, predicted_score  # noqa: E402


def rescaled(controller, members, lam):
    """The controller with the step size ``lam`` for its newest critic of ``members`` networks."""
    controller.weights = controller.weights.copy()
    controller.weights[-members:] = lam / members
    return controller


def sizes(a):
    """Step sizes for the budgets, from the rollouts of iteration q, and the one that the run itself used."""
    import torch

    from reframe.generators.registry import load_generator
    from reframe.luck import select as se
    torch.set_num_threads(1)
    policy, folder, q, budgets, members = a
    gen = load_generator(policy)
    now, after = [torch.load(f"{folder}/controller_{j:02d}.pt", weights_only=False) for j in (q, q + 1)]
    now.gen = gen
    t = dict(np.load(f"{folder}/rollouts_{q:02d}.npz"))
    S = now.state(t["obs"], t["step"] * gen.spec.execute)
    x = now.candidates(t["fresh"], S)[0]
    m, n = x.shape[:2]
    a = now.actions(np.repeat(t["obs"], n, 0), x.reshape(m * n, -1)).reshape(m, n, -1)
    phi = np.zeros((m, n)) if now.nets is None else now.phi(now.nets, now.weights, S, a, x, linear=not now.shift)
    p = np.exp(phi - phi.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    B, shift = se.parts(after.newest(members), now, S, a, x, p)
    return [se.step_size(B, p, len(t["score"]), c, shift) for c in budgets], float(after.weights[-members:].sum())


def towards(now, after, members, lam, b):
    """The controller of scripts/steer.py after a step ``lam`` from ``now`` with the newest critic of ``after``."""
    after.weights = np.r_[now.weights * np.float32(1 - lam * b), np.full(members, lam / members, np.float32)].astype(np.float32)
    return after


def sizes_steer(a):
    """``sizes`` for a run of scripts/steer.py; ``b``: value of a nat."""
    import torch

    from reframe.generators.registry import load_generator
    from reframe.luck import select as se
    from reframe.luck import td
    torch.set_num_threads(1)
    policy, folder, q, budgets, members, b = a
    gen = load_generator(policy)
    now, after = [torch.load(f"{folder}/controller_{j:02d}.pt", weights_only=False) for j in (q, q + 1)]
    now.gen = after.gen = gen
    t = dict(np.load(f"{folder}/rollouts_{q:02d}.npz"))
    S = now.state(t["obs"], t["step"] * gen.spec.execute)
    x = now.candidates(t["fresh"], S)[0]
    m, n = x.shape[:2]
    a = now.actions(np.repeat(t["obs"], n, 0), x.reshape(m * n, -1)).reshape(m, n, -1)
    p, L = td.probabilities(now.phi(now.nets, now.weights, S, a, x)), now.level(S, a)
    k = len(after.weights) - members
    newest = after.weights.copy()
    newest[:k] = 0
    lam = float(newest.sum())
    after.weights = newest / lam
    D = after.level(S, a) - b * L
    D -= (p * D).sum(1, keepdims=True)
    return [min(se.step_size(D, p, len(t["score"]), c), 1 / b) for c in budgets], lam


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("--workers", type=int, default=1); ap.add_argument("--points", nargs="*")
    a = ap.parse_args()
    cfg, t0 = json.loads(Path(a.config).read_text()), time.time()
    steer = cfg.get("algorithm") == "steer"
    for policy, q in [(v.split(":")[0], int(v.split(":")[1])) for v in a.points] if a.points else cfg["points"]:
        folder, name = ROOT / cfg["run"].format(policy=policy), f"{policy}__q{q}"
        out, work = ROOT / "results" / cfg["name"] / f"{name}.json", ROOT / "artifacts/phase3" / cfg["name"] / name
        work.mkdir(parents=True, exist_ok=True)
        done = json.loads(out.read_text()) if out.exists() else None
        if done is None:
            hist = json.loads((folder / "history.json").read_text())
            h, first = hist[q], hist[0]
            b = (first["sd"] if h["binary"] else 1.0) / (2 * cfg["per_r2"]) ** 0.5 if steer else None
            budgets = [h["budget"], *(c for c in cfg["nats"] if c > 0)]
            lams, own = spread(sizes_steer, [(policy, str(folder), q, budgets, 3, b)], 1)[0] if steer else spread(sizes, [(policy, str(folder), q, budgets, 3)], 1)[0]
            assert abs(lams[0] / own - 1) < 0.02, f"the step size of the run ({own}) is not reproduced ({lams[0]})"
            if steer:
                h = h | dict(noise=h["r_se"][0] ** 2)
            r2 = max(h["used"] - h.get("noise", 1 / h["rollouts"]), 0.0)
            done = dict(policy=policy, iteration=q, run=str(folder.relative_to(ROOT)), seed=cfg["seed"], efficiency=r2, budget=h["budget"], score=h["score"], sd=h["sd"], first_sd=first["sd"], binary=h["binary"], **(dict(b=b) if steer else {}),
                        lams=dict(zip(map(str, [c for c in cfg["nats"] if c > 0]), lams[1:])), certain=certain(h["score"], r2) if h["binary"] else None, results={})
        for c in cfg["nats"]:
            if str(c) in done["results"]:
                continue
            state = folder / f"controller_{q:02d}.pt"
            if c > 0:
                state = work / f"controller_{c}.pt"
                now, after = (torch.load(folder / f"controller_{j:02d}.pt", weights_only=False) for j in (q, q + 1))
                torch.save(towards(now, after, 3, done["lams"][str(c)], done["b"]) if steer else rescaled(after, 3, done["lams"][str(c)]), state)
            N = cfg["rollouts"][policy]
            res = spread(block, [(policy, cfg["seed"], b, str(state), False) for b in np.array_split(np.arange(N), 4 * a.workers)], a.workers)
            y = np.array([r["score"] for part, _ in res for r in part], float)
            law = predicted(done["score"], done["efficiency"], c) if done["binary"] else predicted_score(done["score"], done["sd"] ** 2, done["efficiency"], c)
            done["results"][str(c)] = dict(score=float(y.mean()), se=float(y.std(ddof=1) / N ** 0.5), total=sum(z for _, z in res) / N, law=law, steps=int(sum(r["length"] for part, _ in res for r in part)), outcomes=[round(float(v), 2) for v in y])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(done))
            print(f"{name}: {c} nats: {y.mean():.3f} ± {y.std(ddof=1) / N ** 0.5:.3f}, the law says {law:.3f}  [{(time.time() - t0) / 60:.0f} min]", flush=True)


if __name__ == "__main__":
    main()
