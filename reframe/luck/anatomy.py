"""The outcome of an episode, split into the parts that its start and its noise decide.

A frozen diffusion policy draws x_t ~ N(0, I_D) at every decision t.  Let V(s) be its success probability from state s and
A(s, x) = E[success | s, x] - V(s) the effect of drawing x now.  The A(s_t, x_t) are martingale differences, so

    Var(success) = Var V(s_0) + sum_t E[ Var_x A(s_t, x) ]            (start luck + noise luck).

Expanding A(s, .) in Hermite polynomials splits the noise luck of a state by order:

    Var_x A = |g|^2 + |H|_F^2 / 2 + (orders >= 3),   g = E[x A] ,   H = E[(x x^T - I) A].

g is the gradient of the value with respect to a shift of the noise mean at zero shift, H with respect to a change of its covariance.  A
controller that moves the mean by mu(s) at a KL cost of |mu|^2 / 2 gains E[g . mu] to first order.  With a total KL of kappa per episode and
the shift restricted to the subspace U, the best first-order gain is sqrt(2 kappa * T * E|U^T g|^2).

All estimates use pairs of different draws only (U-statistics), so estimation noise does not appear as energy.
"""
from __future__ import annotations

import numpy as np


def _centred(y):
    """y [n, c] outcomes -> mean outcome per draw, minus the state's mean."""
    m = np.asarray(y, dtype=np.float64).mean(1)
    return m - m.mean()


def value(y) -> float:
    return float(np.mean(y))


def noise_variance(y) -> float:
    """Variance of the outcome that the current draw causes: covariance of two continuations that share only this draw."""
    a = np.asarray(y, dtype=np.float64)
    return float(np.cov(a[:, 0], a[:, 1])[0, 1])


def pair_gram(phi, y) -> np.ndarray:
    """Estimate of c c^T for c = E[phi(x) A(x)], from different draws only.  phi [n, m] has zero mean and unit variance under the prior."""
    r = _centred(y)
    n = len(r)
    v = phi * r[:, None]
    s = v.sum(0)
    return (np.outer(s, s) - v.T @ v) / (n * (n - 3))              # n - 3: centring with the same draws costs two more degrees of freedom


def pair_energy(phi, y) -> float:
    """Trace of ``pair_gram`` without forming the matrix."""
    r = _centred(y)
    n = len(r)
    s = r @ phi
    return float((s @ s - (r ** 2 * (phi ** 2).sum(1)).sum()) / (n * (n - 3)))


def second_order(x) -> np.ndarray:
    """Orthonormal Hermite features of order two: (x_a^2 - 1)/sqrt(2) and x_a x_b for a < b."""
    a, b = np.triu_indices(x.shape[1], 1)
    return np.concatenate([(x ** 2 - 1) / np.sqrt(2), x[:, a] * x[:, b]], 1)


def size_feature(x) -> np.ndarray:
    """The one second-order feature that says "all noise larger": (|x|^2 - D) / sqrt(2 D).  A negative coefficient asks for less noise."""
    D = x.shape[1]
    return ((x ** 2).sum(1, keepdims=True) - D) / np.sqrt(2 * D)


def coefficient(phi, y) -> np.ndarray:
    """E[phi A], unbiased."""
    r = _centred(y)
    return r @ phi / (len(r) - 1)


def state_summary(x, y) -> dict:
    x = np.asarray(x, dtype=np.float64)
    return dict(value=value(y), noise_var=noise_variance(y), first=pair_energy(x, y), second=pair_energy(second_order(x), y),
                size=float(coefficient(size_feature(x), y)[0]), g=coefficient(x, y), diag=coefficient((x ** 2 - 1) / np.sqrt(2), y),
                gram=pair_gram(x, y))


def captured(U, gram) -> float:
    """First-order energy inside the subspace U (orthonormal columns)."""
    return float(np.einsum("ij,ik,kj->", U, gram, U))


def mean_and_se(v) -> tuple[float, float]:
    v = np.asarray(v, dtype=np.float64)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))
