"""Success probability of the frozen policy as a function of state and time, learned from its own episodes.

It replaces the long continuations of ``fastsim.branch``: the effect of a noise draw is read off the state right after the chunk, so one draw
costs a few simulator steps instead of a whole episode.  Members of the ensemble are trained on different episodes; a state is always judged by
members that did not see its episode.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class SuccessCritic:
    def __init__(self, folds: int = 4, hidden: int = 256, seed: int = 0):
        self.folds, self.hidden, self.seed, self.nets = folds, hidden, seed, []

    def _features(self, obs, t):
        x = (np.asarray(obs, dtype=np.float32) - self.mean) / self.std
        return torch.as_tensor(np.concatenate([x, np.asarray(t, dtype=np.float32)[:, None] / self.horizon * 2 - 1], 1))

    def fit(self, obs, t, episode, success, horizon: int, epochs: int = 12, batch: int = 512, lr: float = 1e-3, decay: float = 1e-4, log=None):
        """obs [N, ds], t [N] step in the episode, episode [N], success [N] outcome of that episode."""
        obs = np.asarray(obs, dtype=np.float32)
        self.mean, self.std, self.horizon = obs.mean(0), obs.std(0) + 1e-6, float(horizon)
        X, y, fold = self._features(obs, t), torch.as_tensor(np.asarray(success, dtype=np.float32)), np.asarray(episode) % self.folds
        self.held_out = {}
        for f in range(self.folds):
            torch.manual_seed(self.seed * 100 + f)
            net = nn.Sequential(nn.Linear(X.shape[1], self.hidden), nn.SiLU(), nn.Linear(self.hidden, self.hidden), nn.SiLU(), nn.Linear(self.hidden, 1))
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay)
            tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            n = epochs * (len(tr) // batch)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n)
            r = np.random.default_rng(self.seed * 100 + f)
            for _ in range(epochs):
                p = r.permutation(tr)
                for i in range(0, len(p) - batch + 1, batch):
                    b = p[i:i + batch]
                    loss = nn.functional.binary_cross_entropy_with_logits(net(X[b]).squeeze(1), y[b])
                    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            net.eval()
            with torch.no_grad():
                q = torch.sigmoid(net(X[te]).squeeze(1)).numpy()
            yt = y[te].numpy()
            self.held_out[f] = dict(brier=float(np.mean((q - yt) ** 2)), base=float(yt.mean() * (1 - yt.mean())))
            self.nets.append(net)
            if log:
                log(f"fold {f}: held-out squared error {self.held_out[f]['brier']:.4f}, constant guess {self.held_out[f]['base']:.4f}")
        return self

    @torch.no_grad()
    def __call__(self, obs, t, episode=None) -> np.ndarray:
        """Success probability.  With ``episode``, only by members that were not trained on it."""
        X = self._features(obs, t)
        P = np.stack([torch.sigmoid(n(X).squeeze(1)).numpy() for n in self.nets])
        if episode is None:
            return P.mean(0)
        e = np.broadcast_to(np.asarray(episode), (X.shape[0],))
        return P[e % self.folds, np.arange(len(e))]
