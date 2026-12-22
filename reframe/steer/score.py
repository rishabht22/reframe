"""Steering score: how much success would rise if the noise were steered in one phase only, read from the frozen policy's rollouts.

A critic Q(s, a) is fitted to the outcomes of some source episodes. On *other* episodes we ask whether the policy's own noise
draws that the critic likes were followed by success more often than the ones it dislikes. With

    A_t = Q(s_t, a_t) - mean over further noise draws of Q(s_t, decode(s_t, w)),

steering that prefers noise in proportion to exp(b A) raises the success rate at the rate

    d success / d b = E[ sum over decisions t in phase p of A_t (G_t - V(s_t)) ]        (policy gradient at b = 0),

where G_t is the observed discounted outcome and V any baseline. The estimate is unbiased for any critic that was fitted on other episodes.
A useless critic scores zero. We report the first-order gain at a fixed steering strength: b is set so that the mean KL divergence
to the noise prior is ``kl`` nats per steered decision, b = sqrt(2 kl / mean variance of A).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .phases import N_PHASES


def fit(x, y, updates=3000, hidden=128, lr=3e-4, weight_decay=1e-2, batch=256, seed=0):
    """Least-squares MLP. Returns a function of features [..., d]."""
    g = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(x.shape[1], hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
                            nn.ReLU(), nn.Linear(hidden, 1))
    x, y = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(updates):
        i = torch.randint(len(x), (batch,), generator=g)
        loss = ((net(x[i]).squeeze(-1) - y[i]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()

    @torch.no_grad()
    def f(q):
        return net(torch.as_tensor(np.asarray(q, np.float32))).squeeze(-1).numpy()
    return f


def advantages(episodes: list, folds=4, updates=3000, value_updates=1500, seed=0) -> None:
    """Add cross-fitted ``adv`` (A_t), ``var`` (its variance over noise draws) and ``res`` (G_t - V(s_t)) to every episode.

    Every episode is a dict with ``s`` [T, ds], ``a`` [T, D] (executed chunks), ``ax`` [T, n, D] (further decoded draws), ``g`` [T]."""
    fold = np.random.default_rng([seed, 3]).permutation(len(episodes)) % folds
    cat = lambda L, q: np.concatenate([e[q] for e in L])
    for k in range(folds):
        tr = [e for e, f in zip(episodes, fold) if f != k]
        s, g = cat(tr, "s"), cat(tr, "g")
        value = fit(s, g, value_updates, lr=1e-3, seed=seed + 10 * k)
        critic = fit(np.concatenate([s, cat(tr, "a")], 1), g, updates, seed=seed + 10 * k + 1)
        for e, f in zip(episodes, fold):
            if f == k:
                n = e["ax"].shape[1]
                q = critic(np.concatenate([np.repeat(e["s"][:, None], n, 1), e["ax"]], 2))
                e["adv"] = critic(np.concatenate([e["s"], e["a"]], 1)) - q.mean(1)
                e["var"], e["res"] = q.var(1, ddof=1), e["g"] - value(e["s"])


def steering_score(episodes: list, kl=1.0, boot=1000, seed=0) -> dict:
    """First-order gain in success for steering each phase alone, with an episode-bootstrap standard error.

    The bootstrap keeps the critics fixed, and critics of different folds share training episodes, so the error is somewhat too
    small. Where it matters we compare independent sets of source rollouts instead."""
    ph = [e["phase"] for e in episodes]
    G = np.stack([np.bincount(p, weights=e["adv"] * e["res"], minlength=N_PHASES) for p, e in zip(ph, episodes)])
    V = np.stack([np.bincount(p, weights=e["var"], minlength=N_PHASES) for p, e in zip(ph, episodes)])
    n = np.stack([np.bincount(p, minlength=N_PHASES) for p in ph])
    b = lambda i: np.sqrt(2 * kl * n[i].sum(0) / np.maximum(V[i].sum(0), 1e-12))
    gain = lambda i: b(i) * G[i].mean(0)
    rng = np.random.default_rng([seed, 4])
    B = np.stack([gain(rng.integers(len(G), size=len(G))) for _ in range(boot)])
    g = gain(np.arange(len(G)))
    return dict(score=g, se=B.std(0), lo=np.quantile(B, 0.025, 0), hi=np.quantile(B, 0.975, 0))
