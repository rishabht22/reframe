"""Steering score: how much success would rise if the noise were steered in one phase only, read from the frozen policy's rollouts.

Critics Q(s, a) are fitted to the outcomes of some source episodes. On *other* episodes we ask whether the policy's own noise
draws that the critics like were followed by a rise of the expected outcome more often than the ones they dislike. With

    A_t = Q(s_t, a_t) - mean over further noise draws of Q(s_t, decode(s_t, w)),

steering that prefers noise in proportion to exp(b A) raises the success rate at the rate

    d success / d b = E[ sum over decisions t in phase p of A_t R_t ]        (policy gradient at b = 0),

where R_t is the outcome of the episode minus any baseline V(s_t). The estimate is unbiased for critics fitted on other episodes, and useless
critics score zero. Because one outcome is a very noisy judge of one decision, R_t is a generalised advantage estimate (Schulman et al.,
2016): the changes of V over the following decisions, weighted by (gamma lam)^l. V is fitted on episodes that neither the critics nor
the scored episode belong to. Otherwise the shared errors of V and Q would look like an effect.

We report the first-order gain at a fixed steering strength: b is set so that the mean KL divergence to the noise prior is ``kl`` nats
per steered decision, b = sqrt(2 kl / mean variance of A).
"""
from __future__ import annotations

import ctypes as ct

import numpy as np

from .phases import N_PHASES


def fit(x, y, updates, hidden=128, layers=2, lr=3e-4, decay=1e-2, batch=256, seed=0):
    """Least-squares MLP with LayerNorm. Returns a function of features [..., d]."""
    from .fast import _p, lib
    x, y = np.ascontiguousarray(x, np.float32), np.ascontiguousarray(y, np.float32)
    rng, dims, d = np.random.default_rng([seed, 7]), [x.shape[1]] + [hidden] * layers + [1], x.shape[1]
    p = np.concatenate([w for a, o in zip(dims[:-1], dims[1:]) for w in (rng.uniform(-1, 1, a * o) / np.sqrt(a), np.zeros(o))])
    p = np.concatenate([p, np.zeros(2 * p.size)]).astype(np.float32)
    lib().mlp_fit(d, hidden, layers, _p(p), _p(x), _p(y), ct.c_long(len(x)), batch, ct.c_long(updates), ct.c_float(lr), ct.c_float(decay), ct.c_ulong(seed))

    def f(q):
        q = np.ascontiguousarray(q, np.float32)
        out = np.empty(q.shape[:-1], np.float32)
        lib().net_forward(d, hidden, layers, 1, 1, _p(p), _p(q.reshape(-1, d)), out.size, _p(out.reshape(-1)))
        return out
    return f


def advantages(episodes: list, folds=4, critics=4, updates=3000, values=3, value_updates=1500, lam=0.8, gamma=0.99, seed=0) -> None:
    """Add cross-fitted ``adv`` (A_t), ``var`` (its variance over noise draws) and ``res`` (R_t) to every episode.

    Every episode is a dict with ``s`` [T, ds], ``a`` [T, D] (executed chunks), ``ax`` [T, n, D] (further decoded draws), ``y`` (outcome)
    and ``g`` [T] (outcome discounted to every decision). Fold k is scored with V from fold k + 1 and Q from the remaining folds."""
    fold = np.random.default_rng([seed, 3]).permutation(len(episodes)) % folds
    cat = lambda L, q: np.concatenate([e[q] for e in L])
    for k in range(folds):
        ev = [e for e, f in zip(episodes, fold) if f == (k + 1) % folds]
        eq = [e for e, f in zip(episodes, fold) if f not in (k, (k + 1) % folds)]
        V = [fit(cat(ev, "s"), cat(ev, "g"), value_updates, lr=1e-3, seed=1000 * seed + 100 * k + m) for m in range(values)]
        sa, g = np.concatenate([cat(eq, "s"), cat(eq, "a")], 1), cat(eq, "g")
        Q = [fit(sa, g, updates, seed=1000 * seed + 100 * k + 50 + m) for m in range(critics)]
        mean = lambda F, x: np.mean([f(x) for f in F], 0)
        for e, f in zip(episodes, fold):
            if f != k:
                continue
            n = e["ax"].shape[1]
            q = mean(Q, np.concatenate([np.repeat(e["s"][:, None], n, 1), e["ax"]], 2))
            e["adv"], e["var"] = mean(Q, np.concatenate([e["s"], e["a"]], 1)) - q.mean(1), q.var(1, ddof=1)
            v = mean(V, e["s"])
            r, acc = np.append(gamma * v[1:], e["y"]) - v, 0.0
            for t in range(len(r) - 1, -1, -1):
                r[t] = acc = r[t] + gamma * lam * acc
            e["res"] = r


def contributions(episodes: list, kl=1.0) -> np.ndarray:
    """What every episode adds to the score of every phase, [episodes, phases], after ``advantages``."""
    count = lambda q: np.stack([np.bincount(e["phase"], weights=q(e), minlength=N_PHASES) for e in episodes])
    n, var = count(lambda e: None).sum(0), count(lambda e: e["var"]).sum(0)
    return np.sqrt(2 * kl * n / np.maximum(var, 1e-12)) * count(lambda e: e["adv"] * e["res"])


def steering_score(episodes: list, kl=1.0, repeats=3, boot=1000, seed=0, **kw) -> dict:
    """First-order gain in success for steering each phase alone, averaged over ``repeats`` random fold assignments, with an
    episode-bootstrap standard error.

    The bootstrap keeps the networks fixed, and networks of different folds share training episodes, so the error is somewhat too
    small. Where it matters we compare independent sets of source rollouts instead."""
    parts = []
    for r in range(repeats):
        advantages(episodes, seed=10 * seed + r, **kw)
        parts.append(contributions(episodes, kl))
    C = np.mean(parts, 0)
    rng = np.random.default_rng([seed, 4])
    B = np.stack([C[rng.integers(len(C), size=len(C))].mean(0) for _ in range(boot)])
    return dict(score=C.mean(0), se=B.std(0), lo=np.quantile(B, 0.025, 0), hi=np.quantile(B, 0.975, 0), repeats=np.stack([p.mean(0) for p in parts]))
