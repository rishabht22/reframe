#!/usr/bin/env python3
"""A benchmark for critics: how much of the outcome does a critic predict on many new rollouts?  Development policies only (X54).

    python scripts/critic_bench.py record --run x47_newest/hopper__pull__s351 --iteration 5     # 1,024 new rollouts of the controller of iteration 5 (seed 359)
    python scripts/critic_bench.py test --run x47_newest/hopper__pull__s351 --iteration 5 --critic td --set steps=40000 hidden=128

``test`` trains a critic from the rollouts of the run, iterations 0 to ``iteration`` (with --before: without the last of them), for the controller of that iteration, and measures its efficiency on the recorded test rollouts, as in
scripts/estimators.py.  The critic starts from nothing every time, so that designs are compared at equal conditions.
Writes results/x54_critics/<run>__q<iteration>.json: one entry for every tested critic.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np  # noqa: E402
import torch  # noqa: E402
from estimators import correlations, sums  # noqa: E402
from iterate import block  # noqa: E402
from path import spread, table  # noqa: E402

from reframe.generators.registry import load_generator  # noqa: E402
from reframe.luck import select as se  # noqa: E402
from reframe.luck import td  # noqa: E402
from reframe.luck.value import gae  # noqa: E402

SEED = 359


def proposals(now, d, fresh):
    """Actions [m, n, .] (standardised), noise and probabilities of the candidates of every decision in ``d``, for the controller ``now`` (scripts/iterate.py) that made it, and G(s) . x."""
    x = now.candidates(fresh, d.S)[0]
    m, n = x.shape[:2]
    a = np.concatenate([now.actions(np.repeat(d.obs[j:j + 512], n, 0), x[j:j + 512].reshape(-1, x.shape[2])).reshape(-1, n, d.a.shape[1]) for j in range(0, m, 512)])
    phi = np.zeros((m, n)) if now.nets is None else now.phi(now.nets, now.weights, d.S, a, x, linear=False)
    G = now.mean(d.S)
    return a.astype(np.float16), x.astype(np.float16), td.probabilities(phi).astype(np.float32), np.zeros((m, x.shape[2]), np.float32) if np.isscalar(G) else G


def record(run, q, rollouts):
    policy, folder = Path(run).name.split("__")[0], ROOT / "artifacts/phase3" / run
    out = ROOT / "artifacts/phase3/x54_critics" / f"{run.replace('/', '__')}__q{q}.npz"
    if out.exists():
        return
    res = spread(block, [(policy, SEED * 100 + q, e, str(folder / f"controller_{q:02d}.pt"), False) for e in np.array_split(np.arange(rollouts), 16)], 1)
    rows = [r for part, _ in res for r in part]
    now = torch.load(folder / f"controller_{q:02d}.pt", weights_only=False)
    now.gen = load_generator(policy)
    t = table(rows) | {k: np.concatenate([r[k] for r in rows]).astype(np.float32) for k in ("noise", "fresh")}
    d = se.Rollouts([t | dict(action=now.actions(t["obs"], t["noise"]))], now, now.gen.spec.execute)
    a, x, p, _ = proposals(now, d, t["fresh"])
    c = se.Settings(value_steps=4000)
    V, last = se.values(d, c, 0), d.end == np.arange(len(d.row))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, S=d.S, a=a, x=x, p=p, choice=np.abs(x.astype(np.float32) - d.x[:, None]).max(2).argmin(1), row=d.row, score=d.score, V=V, reward=d.reward, last=last, unit=d.unit)
    print(out.name, "score", d.score.mean(), "rollouts", d.episodes, "decisions", len(d.row), "value function explains", round(1 - np.var(d.y - V) / np.var(d.y), 3), flush=True)


def test(run, q, critic, options, before):
    policy, folder = Path(run).name.split("__")[0], ROOT / "artifacts/phase3" / run
    f, t0 = np.load(ROOT / "artifacts/phase3/x54_critics" / f"{run.replace('/', '__')}__q{q}.npz"), time.time()
    s, gen = json.loads((ROOT / "results" / f"{run}.json").read_text()), load_generator(policy)
    he, use = gen.spec.execute, q if before else q + 1
    states = [torch.load(folder / f"controller_{j:02d}.pt", weights_only=False) for j in range(q + 1)]
    for z in states:
        z.gen = gen
    now, T = states[q], [dict(np.load(folder / f"rollouts_{j:02d}.npz")) for j in range(use)]
    d = se.Rollouts(T, now, he)
    if critic == "gae":
        c = se.Settings(**s["learner"] | options)
        net, = se.fit(d, now, c, 0, ["mix"])
        k = c.members
        score = lambda S, a, x: np.concatenate([now.phi(net, np.full(k, 1 / k, np.float32), S[j:j + 4096], a[j:j + 4096].astype(np.float32), x[j:j + 4096].astype(np.float32)) for j in range(0, len(S), 4096)])  # noqa: E731
    else:
        c, known = td.Settings(**options), ROOT / "artifacts/phase3/x54_critics" / f"{run.replace('/', '__')}__q{q}_{use}.npz"
        if not known.exists():                                      # the same for every design
            logs, cand = [], []
            for j in range(use):
                sub = se.Rollouts([T[j]], now, he)
                a, x, _, G = proposals(states[j], sub, T[j]["fresh"])
                mean = now.mean(sub.S)
                level = np.zeros(a.shape[:2]) if now.nets is None else now.phi(now.nets, now.weights, sub.S, a.astype(np.float32), x.astype(np.float32), linear=False)
                logs.append(level + np.einsum("md,mnd->mn", (0.0 if np.isscalar(mean) else mean) - G, x.astype(np.float32)))
                cand.append(((a.astype(np.float32) - now.a_mean) / now.a_std).astype(np.float16))
            tmp = known.with_name(f"{known.stem}.{os.getpid()}.npz")
            np.savez(tmp, p=td.probabilities(np.concatenate(logs)), cand=np.concatenate(cand)); os.replace(tmp, known)
        g = np.load(known)
        p, cand, last = g["p"], g["cand"], d.end == np.arange(len(d.row))
        assert len(p) == len(d.row)
        net = td.TD(d.S.shape[1] + d.a.shape[1], c, he, 0)
        net.train(c.steps, d.S, ((d.a - now.a_mean) / now.a_std).astype(np.float32), d.reward, last, cand, np.cumsum(p, 1))
        score = lambda S, a, x: net.score(S, ((a.astype(np.float32) - now.a_mean) / now.a_std).astype(np.float32))  # noqa: E731
    D = score(f["S"], f["a"], f["x"])
    p, row, n, y = f["p"], f["row"], len(f["score"]), f["score"] / float(f["unit"])
    D = D - (p * D).sum(1, keepdims=True)
    A = {k: gae(f["V"], f["reward"], f["last"], v) for k, v in dict(short=0.95 ** (he / 4), full=1.0).items()}
    v = sums(D[np.arange(len(D)), f["choice"]], A, row, n)
    r = correlations(v["z"], {k: v[k] for k in A}, np.full(n, np.sqrt((p * D ** 2).sum() / n)), y)
    out = ROOT / "results/x54_critics" / f"{run.replace('/', '__')}__q{q}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(out.read_text()) if out.exists() else []
    done.append(dict(critic=critic, options=options, before=before, r=r, minutes=(time.time() - t0) / 60))
    out.write_text(json.dumps(done, indent=1))
    print(f"{policy} q{q} {critic} {options}{' before' if before else ''}:", " ".join(f"{k} {a:.3f}±{b:.3f}" for k, (a, b) in r.items()), f"[{(time.time() - t0) / 60:.1f} min]", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=("record", "test")); ap.add_argument("--run", required=True); ap.add_argument("--iteration", type=int, required=True); ap.add_argument("--rollouts", type=int, default=1024)
    ap.add_argument("--critic", choices=("gae", "td"), default="td"); ap.add_argument("--set", nargs="*", default=[]); ap.add_argument("--before", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    if a.part == "record":
        record(a.run, a.iteration, a.rollouts)
    else:
        test(a.run, a.iteration, a.critic, {k: json.loads(v) for k, v in (q.split("=") for q in a.set)}, a.before)


if __name__ == "__main__":
    main()
