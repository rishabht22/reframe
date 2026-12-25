"""Steering energy: how much a noise controller can gain, measured from ordinary episodes of the frozen policy.

Every decision t of every episode e drew x ~ N(0, I_D).  For features phi(s) in R^m (whitened, E[phi phi^T] = I) consider controllers
mu(s) = W^T phi(s).  Their value gradient at W = 0 is

    G = E_decisions[ phi(s) x^T (y - b(s)) ]      (m x D, any baseline b),

which is the initial policy gradient.  A shift with mean KL delta per decision gains at most sqrt(2 delta) ||G||_F per decision to first order, so

    energy(U) = || G U ||_F^2

is what the controllers that steer only the directions U can use.  It is estimated from pairs of *different episodes* (U-statistic): noise does not
count as energy and the estimate may be negative.  With N decisions of training data, a step along the estimated gradient keeps about

    speed(U) = energy(U) / sqrt(energy(U) + k m v / N),      v = E (y - b)^2,

of the ideal gain: directions help by their energy and cost by their number.
"""
from __future__ import annotations

import numpy as np


def whiten(phi):
    """Rotate and scale features to E[phi phi^T] = I, dropping directions without variation."""
    w, V = np.linalg.eigh(phi.T @ phi / len(phi))
    ok = w > 1e-8 * w[-1]
    return phi @ (V[:, ok] / np.sqrt(w[ok]))


def random_features(obs, m: int, seed: int = 0):
    """The hidden layer of a two-layer tanh network at initialisation, as in the actor whose learning we want to predict, plus a constant."""
    r = np.random.default_rng(seed)
    x = np.asarray(obs, dtype=np.float64)
    d = x.shape[1]

    def layer(a, b):
        M = r.standard_normal((max(a, b), min(a, b)))
        q = np.linalg.qr(M)[0]
        return np.sqrt(2.0) * (q.T if a > b else q).reshape(b, a) if a >= b else np.sqrt(2.0) * q.reshape(b, a)

    h = np.tanh(np.tanh(x @ layer(d, m).T) @ layer(m, m).T)
    return np.concatenate([np.ones((len(x), 1)), h], 1)


class Gradient:
    """Per-episode sums v_e = sum_t phi_t x_t^T r_t, kept so that any subspace, bootstrap or split can be evaluated later."""

    def __init__(self, phi, x, r, episode):
        phi, x, r, episode = np.asarray(phi, np.float64), np.asarray(x, np.float64), np.asarray(r, np.float64), np.asarray(episode)
        ids, inv = np.unique(episode, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        cut = np.searchsorted(inv[order], np.arange(len(ids) + 1))
        self.m, self.D, self.E, self.N = phi.shape[1], x.shape[1], len(ids), len(x)
        self.v = np.empty((self.E, self.m, self.D))
        for e in range(self.E):
            i = order[cut[e]:cut[e + 1]]
            self.v[e] = (phi[i] * r[i, None]).T @ x[i]
        self.noise = float(np.mean(r ** 2))

    def gram(self, counts=None):
        """Unbiased estimate of G^T G (D x D), per decision.  ``counts`` [E] weights the episodes, for a bootstrap: only pairs of different
        original episodes enter, because an episode paired with its own copy would count its noise as energy."""
        c, T = np.ones(self.E) if counts is None else np.asarray(counts, np.float64), self.N / self.E
        s = np.einsum("e,emi->mi", c, self.v)
        own = np.einsum("e,emi,emj->ij", c ** 2, self.v, self.v, optimize=True)
        return (s.T @ s - own) / (c.sum() ** 2 - (c ** 2).sum()) / T ** 2

    def resample(self, r):
        return self.gram(r.multinomial(self.E, np.full(self.E, 1 / self.E)))


def energy(gram, U=None) -> float:
    return float(np.trace(gram) if U is None else np.einsum("ij,ik,kj->", U, gram, U))


def speed(e: float, k: int, m_eff: float, v: float, N: float) -> float:
    return e / np.sqrt(max(e, 0.0) + k * m_eff * v / N)
