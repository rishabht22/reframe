"""Value function and advantages for iterative noise steering.

Value: an ensemble of small networks, each trained on a random 60% of the rollouts to predict the outcome (logistic regression for success, least squares for returns).  The value of a decision is the average over the
networks that did not see its rollout.  Advantage: generalised advantage estimation (Schulman et al., 2016) without discount, with "V = outcome" after the last decision.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class Networks(nn.Module):
    """n small networks evaluated together: [B, d] or [n, B, d] -> [n, B, out]."""

    def __init__(self, n, d, h, out=1, act=nn.functional.silu, zero=False):
        super().__init__()
        s, self.act = [d, h, h, out], act
        self.w = nn.ParameterList([nn.Parameter(torch.empty(n, a, b).uniform_(-1, 1) / a ** 0.5) for a, b in zip(s[:-1], s[1:])])
        self.b = nn.ParameterList([nn.Parameter(torch.empty(n, 1, b).uniform_(-1, 1) / a ** 0.5) for a, b in zip(s[:-1], s[1:])])
        if zero:
            self.w[-1].data.zero_(); self.b[-1].data.zero_()

    def forward(self, x):
        x = x.expand(len(self.w[0]), *x.shape) if x.dim() == 2 else x
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = torch.baddbmm(b, x, w)
            x = self.act(x) if i < 2 else x
        return x


def value(S, row, y, fit, members=10, hidden=64, steps=1500, batch=512, lr=1e-3, decay=1e-4, seed=0, ask=None):
    """Expected remaining score of every decision.  S [N, d], row [N] rollout, y [N] score still to come, fit [N] bool: decisions that may be used for training.  ``ask`` [N, d]: inputs for the answer, if they differ from S."""
    mean, std = S[fit].mean(0), S[fit].std(0).clip(1e-2)
    scale_in = lambda q: np.clip((q - mean) / std, -10, 10).astype(np.float32)  # noqa: E731     without this, training is far too slow
    S = scale_in(S)
    ids = np.unique(row[fit])
    g = np.random.default_rng(seed)
    seen = np.zeros((members, int(row.max()) + 1), bool)
    for m in range(members):
        seen[m, g.permutation(ids)[: max(1, int(0.6 * len(ids)))]] = True
    seen = seen[:, row]
    binary = bool(np.isin(y[fit], (0, 1)).all())
    shift, scale = (0.0, 1.0) if binary else (float(y[fit].mean()), float(y[fit].std()) + 1e-6)
    X, T, index = torch.as_tensor(S), torch.as_tensor(((y - shift) / scale).astype(np.float32)), [np.flatnonzero(s) for s in seen]
    torch.manual_seed(seed)
    net = Networks(members, S.shape[1], hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        b = torch.as_tensor(np.stack([i[g.integers(len(i), size=batch)] for i in index]))
        q, t = net(X[b])[..., 0], T[b]
        loss = (nn.functional.binary_cross_entropy_with_logits(q, t, reduction="none") if binary else (q - t) ** 2).mean(1).sum()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    X = X if ask is None else torch.as_tensor(scale_in(ask))
    with torch.no_grad():
        q = torch.cat([net(X[i:i + 65536])[..., 0] for i in range(0, len(X), 65536)], 1)
        q = (torch.sigmoid(q) if binary else q * scale + shift).numpy()
    unseen = ~seen
    unseen |= ~unseen.any(0)                                        # a rollout that every network has seen gets the average of all
    return (q * unseen).sum(0) / unseen.sum(0)


def gae(V, reward, last, lam):
    """V, reward, last [N]: value and reward of every decision, and whether it is the last one of its rollout."""
    delta = reward + np.where(last, 0.0, np.r_[V[1:], 0.0]) - V
    A, acc = np.zeros(len(V)), 0.0
    for i in range(len(V) - 1, -1, -1):
        acc = delta[i] + (0.0 if last[i] else lam * acc)
        A[i] = acc
    return A.astype(np.float32)
