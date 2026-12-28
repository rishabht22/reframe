#!/usr/bin/env python3
"""How far can the measured efficiency be trusted?  Recorded runs of scripts/iterate.py, no new simulation (X51).

    python scripts/estimators.py x47_newest/hopper__pull__s351 [more runs]

For every iteration with a step or without one, except undone ones: the critic is fitted again, fold by fold, exactly as in the run (same data, same seeds), and the efficiency of the direction D = Q - b L_k is measured on the rollouts that were left
out, in three ways:

  short    the estimate that the algorithm uses: Cov(y, Z) = E sum_t D_t A_t, A_t the advantage estimate with factor 0.95.  It leans on the value function, from which the critic has also learned.
  full     the same with factor 1: A_t = (score still to come) - V(s_t).  Its mean is right for every V (THEORY.md, section 12), an error of V only adds noise.
  episode  the plain correlation of Z and y.  Right as well, with the most noise.

The same three numbers for each of the three networks alone (factors 0.5, 0.8 and 0.95 of their training targets).  Writes results/x51_estimators/<run>.json, one entry per iteration; a stopped run goes on where it was.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np  # noqa: E402

FACTORS = dict(short=0.95, full=1.0)


def sums(D, A, row, n):
    """Per rollout: Z = sum of D_t, and sum of D_t A_t for every advantage estimate."""
    return dict(z=np.bincount(row, D, n), **{k: np.bincount(row, D * a, n) for k, a in A.items()})


def correlations(z, C, scale, y):
    """``z`` [n], ``C`` {name: [n]}, ``scale`` [n]: standard deviation of the summed score, y [n] -> {name: (r, standard error)}"""
    sd, n = max(float(y.std()), 1e-9), len(y)
    out = {k: (float((c / scale).mean() / sd), float((c / scale).std() / sd / n ** 0.5)) for k, c in C.items()}
    r = float(np.corrcoef(z / scale, y)[0, 1]) if y.std() > 0 else 0.0
    return out | dict(episode=(r, n ** -0.5))


def iteration(folder, q, s, seed, first_sd, binary):
    import torch

    from reframe.generators.registry import load_generator
    from reframe.luck import select as se
    from reframe.luck.value import gae
    torch.set_num_threads(1)
    c, gen = se.Settings(**s["learner"]), load_generator(folder.name.split("__")[0])
    now = torch.load(folder / f"controller_{q:02d}.pt", weights_only=False)
    now.gen = gen
    d = se.Rollouts([dict(np.load(folder / f"rollouts_{j:02d}.npz")) for j in range(q + 1)], now, gen.spec.execute)
    V, last = se.values(d, c, seed * 1000 + q), d.end == np.arange(len(d.row))
    i = np.flatnonzero(d.iteration == q)
    A = {k: gae(V, d.reward, last, f)[i] for k, f in FACTORS.items()}
    x = now.candidates(np.load(folder / f"rollouts_{q:02d}.npz")["fresh"], d.S[i])[0]
    m, n = x.shape[:2]
    a = np.concatenate([now.actions(np.repeat(d.obs[i[j:j + 512]], n, 0), x[j:j + 512].reshape(-1, x.shape[2])).reshape(-1, n, d.a.shape[1]) for j in range(0, m, 512)])
    phi = np.zeros((m, n)) if now.nets is None else now.phi(now.nets, now.weights, d.S[i], a, x, linear=not now.shift)
    p = np.exp(phi - phi.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    choice = np.abs(x - d.x[i][:, None]).max(2).argmin(1)
    assert np.abs(x[np.arange(m), choice] - d.x[i]).max() < 1e-4, "the candidates do not belong to these rollouts"
    b, K = (first_sd if binary else 1.0) / (2 * s["per_r2"]) ** 0.5, s["folds"]
    new = np.arange(d.episodes - d.sizes[-1], d.episodes)
    row, N = d.row[i] - new[0], len(new)
    heads = ["critic", *(f"network{v}" for v in c.gae)]
    Z, C, scale = ({h: np.zeros(N) for h in heads} for _ in range(3))
    C = {h: {k: np.zeros(N) for k in A} for h in heads}
    for k in range(K):
        out = np.arange(N) % K == k
        net, = se.fit(d, now, c, seed * 1000 + q, ["mix"], out=new[out], init=now.newest(c.members) if c.keep_critic else None)
        use = out[row]
        for j, h in enumerate(heads):
            D = se.direction(net if j == 0 else single(net, j - 1), now, d.S[i[use]], a[use], x[use], p[use], b)
            sd = np.sqrt((p[use] * D ** 2).sum() / out.sum())
            v = sums(D[np.arange(len(D)), choice[use]], {t: w[use] for t, w in A.items()}, row[use], N)
            Z[h][out], scale[h][out] = v["z"][out], sd
            for t in A:
                C[h][t][out] = v[t][out]
    y = d.score[new] / d.unit
    return {h: correlations(Z[h], C[h], scale[h], y) for h in heads}


def single(net, j):
    """The critic that consists of network j alone."""
    import copy

    from torch import nn
    c = copy.deepcopy(net)
    for part in (c.q, c.g):
        for name in ("w", "b"):
            setattr(part, name, nn.ParameterList([nn.Parameter(u.data[j:j + 1].clone(), requires_grad=False) for u in getattr(part, name)]))
    return c


def main():
    for name in sys.argv[1:]:
        folder, out, t0 = ROOT / "artifacts/phase3" / name, ROOT / "results/x51_estimators" / f"{name.replace('/', '__')}.json", time.time()
        s = json.loads((ROOT / "results" / f"{name}.json").read_text())
        h, done = s["history"], json.loads(out.read_text()) if out.exists() else []
        for g in h[:-1]:
            q = g["iteration"]
            if g.get("undone") or q in [e["iteration"] for e in done] or not g.get("r"):
                continue
            e = dict(iteration=q, rollouts=g["rollouts"], score=g["score"], in_the_run=(g["r"][0], g["r_se"][0]), budget=g["budget"], **iteration(folder, q, s, s["seed"], h[0]["sd"], g["binary"]))
            done.append(e)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp"); tmp.write_text(json.dumps(done, indent=1)); os.replace(tmp, out)
            print(f"{name} iteration {q}: in the run {g['r'][0]:.3f}", {k: f"{v[0]:.3f} ± {v[1]:.3f}" for k, v in e["critic"].items()}, f"[{(time.time() - t0) / 60:.0f} min]", flush=True)


if __name__ == "__main__":
    main()
