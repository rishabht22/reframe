#!/usr/bin/env python
"""Experiment A: analytical and synthetic controls for the REFRAME framework.

DIAGNOSTIC / VALIDATION ONLY.  These are synthetic bandits with an identity decoder; they
validate the mathematics and the implementation.  They are not evidence about robot policies.

Sections (select with --parts):
  twist       closed-form twist gradient vs score estimation vs finite differences (D=2, b=x1)
  recovery    trained map undoing a twisted decoder
  d2          nonlinear rewards with zero first-order projection in D=2 (+ parity / harmonic theory)
  separation  D=3 strict separation b = w*v1 (nonlinear map vs every linear subspace), hand-made
              and trained maps, and the stationarity of the identity initialisation
  rotations   orthogonal maps leave the mean-shift family unchanged
  klsteps     natural-gradient / exact local-KL steps, O(delta) remainder
  highdim     D=28, k=8, mixed linear+quadratic advantage, source -> held-out rewards

Usage:  python scripts/run_experiment_a.py --config configs/experiment_a/default.json [--parts a,b]
Raw results + manifest go to <out_root>/<run_id>/ (outside the repo).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import numpy as np
import scipy
import torch
from scipy import integrate, stats

REPO = Path(__file__).resolve().parents[1]
try:
    import reframe  # noqa: F401
except ImportError:
    sys.path.insert(0, str(REPO))
torch.set_num_threads(min(6, int(os.environ["OMP_NUM_THREADS"])))

from torch import nn

from reframe.geometry import (cross_energy, crossfit_gradients, eig_bootstrap, gradient_estimate, inverse_noise,
                              linear_matrix, local_kl_gain, map_loss, second_moment, split_ab, top_k_eigh)
from reframe.transforms import (Compose, FixedOrthogonalMap, GaussianPairMap, PairRotationLayer, TwistMap,
                                random_nonlinear_map)

F64 = torch.float64
PARTIAL_PATH = None   # set by main(): incremental dump of the high-dim runs


# ----------------------------------------------------------------------------- utilities
def tci(vals, level=0.95):
    v = np.asarray(vals, dtype=float)
    n = len(v)
    m = float(v.mean())
    if n < 2:
        return {"mean": m, "half": float("nan"), "n": n}
    h = float(stats.t.ppf(0.5 + level / 2, n - 1) * v.std(ddof=1) / math.sqrt(n))
    return {"mean": m, "half": h, "n": n, "sd": float(v.std(ddof=1))}


def gen(seed):
    return torch.Generator().manual_seed(int(seed))


def evaluate_energy(T, reward, D, U=None, n_chunk=2 ** 17, n_chunks=8, seed=0, eps=1e-3, dtype=torch.float32,
                    x_fn=None):
    """Held-out cross-fitted energy and rho with MC intervals across independent chunks.
    reward: callable x[..., D] -> advantage [..., Q] (the evaluation uses its own fresh noise)."""
    g = gen(seed)
    es, vs = [], []
    with torch.no_grad():
        for _ in range(n_chunks):
            x = torch.randn(1, n_chunk, D, generator=g, dtype=dtype)
            b = reward(x, g)
            z = inverse_noise(T, x)
            ia, ib = split_ab(n_chunk)
            gA, gB = crossfit_gradients(z, b, ia, ib)
            es.append(cross_energy(gA, gB, U)[0])
            vs.append(second_moment(b)[0])
    es, vs = torch.stack(es).double(), torch.stack(vs).double()
    rho = es / (vs + eps)
    out = []
    for q in range(es.shape[1]):
        out.append({"energy": tci(es[:, q].numpy()), "v": float(vs[:, q].mean()), "rho": tci(rho[:, q].numpy())})
    return out


def train_map(T, sample, U, steps, lr, v_hat, eps=1e-3, lam=1e-3, fd_weight=0.0, eval_every=100, eval_fn=None,
              seed=0, grad_clip=None):
    """Minimise eq. 8 with Adam.  sample(gen) -> (x [G,N,D], b [G,N,Q]).  Returns history."""
    opt = torch.optim.Adam(T.parameters(), lr=lr)
    g = gen(seed)
    hist = []
    if eval_fn is not None:
        hist.append((0, eval_fn(T)))
    for t in range(1, steps + 1):
        x, b = sample(g)
        loss, st = map_loss(T, x, b, U, v_hat=v_hat, eps=eps, lam=lam, fd_weight=fd_weight, generator=g)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(T.parameters(), grad_clip)
        opt.step()
        if eval_fn is not None and (t % eval_every == 0 or t == steps):
            hist.append((t, eval_fn(T)))
    return hist


def rot_pair(z, i, j, alpha):
    c, s = torch.cos(alpha), torch.sin(alpha)
    out = z.clone()
    out[..., i] = c * z[..., i] - s * z[..., j]
    out[..., j] = s * z[..., i] + c * z[..., j]
    return out


class HandAngleLayer(nn.Module):
    """Analytic layer for D=3: rotate (x0, x1) by angle fn(x2) (a function of the untouched block)."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, z, obs=None):
        return rot_pair(z, 0, 1, self.fn(z[..., 2]))

    def inverse(self, x, obs=None):
        return rot_pair(x, 0, 1, -self.fn(x[..., 2]))


class EvenAngleLayer(nn.Module):
    """Wrap a PairRotationLayer so its angle is even in the conditioning block: T becomes odd."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def angles(self, z, obs=None):
        z2 = z.clone()
        z2[:, self.layer.cond] = -z2[:, self.layer.cond]
        return 0.5 * (self.layer.angles(z, obs) + self.layer.angles(z2, obs))

    def forward(self, z, obs=None, return_angles=False):
        a = self.angles(z, obs)
        out = self.layer._rotate(z, a)
        return (out, a) if return_angles else out

    def inverse(self, x, obs=None, return_angles=False):
        a = self.angles(x, obs)
        out = self.layer._rotate(x, -a)
        return (out, a) if return_angles else out


# ----------------------------------------------------------------------------- twist
def run_twist(cfg, seeds):
    n = cfg["n"]
    res = {}
    for kappa in cfg["kappas"]:
        T = TwistMap(kappa).double()
        exact = TwistMap.exact_gradient(kappa)
        acc = {k: [] for k in ["score", "inverse_form"] + [f"fd_h{h}" for h in cfg["fd_h"]] + ["fd_richardson"]}
        for sd in seeds:
            g = gen(10_000 * sd + int(round(kappa * 100)))
            eps = torch.randn(n, 2, generator=g, dtype=F64)
            b = T(eps)[:, 0]                                       # decoder = identity, reward = a_1
            acc["score"].append((eps * b[:, None]).mean(0).numpy())    # E_z[z b(T z)]
            x = torch.randn(n, 2, generator=g, dtype=F64)
            acc["inverse_form"].append((T.inverse(x) * x[:, :1]).mean(0).numpy())   # E_x[T^{-1}(x) b(x)]
            fd = {}
            for h in cfg["fd_h"]:
                d = []
                for i in range(2):
                    e = torch.zeros(2, dtype=F64)
                    e[i] = h
                    d.append(((T(eps + e)[:, 0].mean() - T(eps - e)[:, 0].mean()) / (2 * h)).item())   # CRN
                fd[h] = np.array(d)
                acc[f"fd_h{h}"].append(fd[h])
            h1, h2 = cfg["fd_h"][0], cfg["fd_h"][1]                  # h2 = h1/2
            acc["fd_richardson"].append((4 * fd[h2] - fd[h1]) / 3)
        r = {"exact": list(exact), "exact_norm": float(np.hypot(*exact)), "exact_rho": float(np.hypot(*exact) ** 2)}
        for k, v in acc.items():
            v = np.array(v)
            c0, c1 = tci(v[:, 0]), tci(v[:, 1])
            nrm = tci(np.hypot(v[:, 0], v[:, 1]))
            r[k] = {"g1": c0, "g2": c1, "norm": nrm,
                    "covers_exact": bool(abs(c0["mean"] - exact[0]) <= c0["half"] + 1e-9 and abs(c1["mean"] - exact[1]) <= c1["half"] + 1e-9)}
        res[str(kappa)] = r
    return res


# ----------------------------------------------------------------------------- recovery
def run_recovery(cfg, seeds):
    res = {}
    for kappa in cfg["kappas"]:
        dec = TwistMap(kappa)
        reward = lambda x, g=None, dec=dec: dec(x)[..., :1]
        rhos = []
        for sd in seeds:
            T = GaussianPairMap(2, n_layers=cfg["n_layers"], seed=sd)
            sample = lambda g: (lambda x: (x, reward(x)))(torch.randn(1, cfg["batch"], 2, generator=g))
            train_map(T, sample, None, cfg["steps"], cfg["lr"], v_hat=torch.ones(1, 1), eps=1e-6, lam=0.0, seed=sd)
            r = evaluate_energy(T, reward, 2, None, n_chunk=2 ** 17, n_chunks=4, seed=777 + sd, eps=0.0)[0]
            rhos.append(r["rho"]["mean"])
        ident = evaluate_energy(GaussianPairMap(2), reward, 2, None, n_chunk=2 ** 17, n_chunks=4, seed=5, eps=0.0)[0]
        res[str(kappa)] = {"rho_identity_map": ident["rho"], "rho_trained": tci(rhos), "rho_trained_per_seed": rhos,
                           "rho_closed_form_identity": (1 + kappa ** 2) ** -2}
    return res


# ----------------------------------------------------------------------------- d2
D2_REWARDS = {
    "linear_x1": lambda x: x[..., :1],
    "x1*x2": lambda x: (x[..., 0] * x[..., 1]).unsqueeze(-1),
    "x1^2-x2^2": lambda x: (x[..., 0] ** 2 - x[..., 1] ** 2).unsqueeze(-1),
    "x1^2*x2^2-1 (even quartic)": lambda x: (x[..., 0] ** 2 * x[..., 1] ** 2 - 1).unsqueeze(-1),
    "radial r^2-2": lambda x: ((x ** 2).sum(-1) - 2).unsqueeze(-1),
    "cubic He3(x1) (odd, m=1 content)": lambda x: (x[..., 0] ** 3 - 3 * x[..., 0]).unsqueeze(-1),
}


def cubic_optimum_rho():
    """sup over alpha(r) of rho for b = He3(x1) in D=2: g = E[r f(r) e^{-i alpha(r)}]/2 with
    f(r) = (3/4) r^3 - 3 r (the cos(theta) coefficient).  sup = (E|r f(r)|/2)^2 / E b^2, E b^2 = 6."""
    pdf = lambda r: r * math.exp(-r * r / 2)       # Rayleigh density of r
    num = integrate.quad(lambda r: pdf(r) * r * abs(0.75 * r ** 3 - 3 * r), 0, 40, points=[2.0], limit=200)[0] / 2
    return num ** 2 / 6.0


def run_d2(cfg, seeds):
    res = {"cubic_oracle_rho": cubic_optimum_rho(), "rewards": {}}
    ev = dict(n_chunk=2 ** 17, n_chunks=8, eps=0.0)
    for name, fn in D2_REWARDS.items():
        reward = lambda x, g=None, fn=fn: fn(x)
        r = {}
        r["identity"] = evaluate_energy(GaussianPairMap(2), reward, 2, None, seed=1, **ev)[0]["rho"]
        r["random_nonlinear"] = tci([evaluate_energy(random_nonlinear_map(2, seed=s, last_scale=2.0), reward, 2, None,
                                                     seed=2 + s, **ev)[0]["rho"]["mean"] for s in seeds])
        # antithetic exactness: z, -z pairs with T odd => per-sample contributions cancel exactly
        T = random_nonlinear_map(2, seed=0, last_scale=2.0).double()
        z = torch.randn(1, 4096, 2, dtype=F64)
        zz = torch.cat([z, -z], 1)
        b = reward(T(zz.reshape(-1, 2)).reshape(1, -1, 2))
        r["antithetic_abs_gradient"] = float(torch.einsum("gnd,gnq->gqd", zz, b).abs().max() / zz.shape[1])
        # trained maps (one per seed), energy from identity init, evaluated on fresh noise
        vsq = float(second_moment(reward(torch.randn(1, 2 ** 18, 2)))[0, 0])
        tr = []
        for sd in seeds:
            T = GaussianPairMap(2, n_layers=cfg["n_layers"], seed=sd)
            sample = lambda g: (lambda x: (x, reward(x)))(torch.randn(1, cfg["batch"], 2, generator=g))
            train_map(T, sample, None, cfg["steps"], cfg["lr"], v_hat=torch.full((1, 1), vsq), eps=1e-6, lam=0.0, seed=sd)
            tr.append(evaluate_energy(T, reward, 2, None, seed=50 + sd, **ev)[0]["rho"]["mean"])
        r["trained"] = tci(tr)
        r["trained_per_seed"] = tr
        res["rewards"][name] = r
    return res


# ----------------------------------------------------------------------------- separation
def sep_reward(x, g=None):
    return (x[..., 2] * x[..., 0]).unsqueeze(-1)            # b = w * v1 with (v1, v2, w) = (x0, x1, x2)


def rho_alpha_quadrature(alpha):
    """rho for b = w v1 and the layer rotating (v1, v2) by alpha(w):  |E[w e^{i alpha(w)}]|^2 (E b^2 = 1)."""
    phi = lambda w: math.exp(-w * w / 2) / math.sqrt(2 * math.pi)
    re = integrate.quad(lambda w: w * math.cos(alpha(w)) * phi(w), -12, 12, points=[0.0], limit=400)[0]
    im = integrate.quad(lambda w: w * math.sin(alpha(w)) * phi(w), -12, 12, points=[0.0], limit=400)[0]
    return re * re + im * im


def normal_score_bound(n=4_000_000, seed=0):
    """sup over measure-preserving bijections T of ||E[T^{-1}x b]||^2 / E b^2 (heuristic upper bound):
    monotone rearrangement of b onto a Gaussian coordinate: (E[b * Phi^{-1}(F_b(b))])^2 / E b^2."""
    g = gen(seed)
    x = torch.randn(n, 3, generator=g, dtype=F64)
    b = (x[:, 2] * x[:, 0]).numpy()
    ranks = np.argsort(np.argsort(b)) + 1
    ns = stats.norm.ppf(ranks / (n + 1.0))
    return float((np.mean(b * ns)) ** 2 / np.mean(b ** 2))


def grad_norm_at(layer, n, g):
    x = torch.randn(1, n, 3, generator=g)
    b = sep_reward(x)
    loss, _ = map_loss(layer, x, b, None, v_hat=torch.ones(1, 1), eps=0.0, lam=0.0)
    layer.zero_grad()
    loss.backward()
    return float(torch.sqrt(sum((p.grad ** 2).sum() for p in layer.parameters() if p.grad is not None)))


def run_separation(cfg, seeds):
    res = {}
    # hand-made angles: step and smooth tanh versions
    hand = {"step": rho_alpha_quadrature(lambda w: math.pi if w < 0 else 0.0)}
    for c in cfg["tanh_slopes"]:
        hand[f"pi*tanh({c}*relu(-w))"] = rho_alpha_quadrature(lambda w, c=c: math.pi * math.tanh(c * max(-w, 0.0)))
    # general alpha(w, r): analytic bound (E|w|)^2 = 2/pi; random smooth alphas never exceed it
    rng = np.random.default_rng(0)
    best_random = 0.0
    for _ in range(200):
        a, b_, c_ = rng.normal(size=3) * 3
        best_random = max(best_random, rho_alpha_quadrature(lambda w: math.pi * math.tanh(a * w + b_ * w ** 2 + c_)))
    res["hand_rho"] = hand
    res["two_over_pi"] = 2 / math.pi
    res["best_of_200_random_tanh_alphas"] = best_random
    res["normal_score_upper_bound_all_bijections"] = normal_score_bound()
    # Monte Carlo check of the hand-made step layer through the library estimators
    step = HandAngleLayer(lambda w: math.pi * (w < 0).to(w.dtype))
    ev = evaluate_energy(step, sep_reward, 3, None, n_chunk=2 ** 18, n_chunks=8, seed=3, eps=0.0)[0]
    res["mc_step_layer_rho"] = ev["rho"]
    res["mc_identity_rho"] = evaluate_energy(GaussianPairMap(3), sep_reward, 3, None, n_chunk=2 ** 18, n_chunks=8,
                                             seed=4, eps=0.0)[0]["rho"]
    # linear subspaces: every k <= D has zero energy (population g_I = 0); check random orthogonal maps too
    res["mc_random_orthogonal_rho"] = tci([evaluate_energy(FixedOrthogonalMap(3, seed=s), sep_reward, 3, None,
                                                          n_chunk=2 ** 18, n_chunks=4, seed=9 + s, eps=0.0)[0]["rho"]["mean"]
                                           for s in range(5)])
    # stationarity of the identity initialisation: gradient norm vs batch size and vs init scale
    st = {}
    for n in cfg["grad_ns"]:
        vals = []
        for r in range(cfg["grad_reps"]):
            L = PairRotationLayer(3, [(0, 1)], [2], zero_init=True, seed=r)
            vals.append(grad_norm_at(L, n, gen(100 + r)))
        st[f"identity_N={n}"] = tci(vals)
    ns = np.array(cfg["grad_ns"], dtype=float)
    mm = np.array([st[f"identity_N={n}"]["mean"] for n in cfg["grad_ns"]])
    st["identity_slope_loglog"] = float(np.polyfit(np.log(ns), np.log(mm), 1)[0])
    for sc in cfg["init_scales"]:
        vals = []
        for r in range(cfg["grad_reps"]):
            L = PairRotationLayer(3, [(0, 1)], [2], zero_init=False, last_scale=sc, seed=r)
            vals.append(grad_norm_at(L, cfg["grad_ns"][-1], gen(200 + r)))
        st[f"last_scale={sc}_N={cfg['grad_ns'][-1]}"] = tci(vals)
    res["stationarity"] = st
    # training from identity vs perturbed starts
    runs = []
    for lr in cfg["lrs"]:
        for sc in cfg["train_init_scales"]:
            for bs in cfg["train_batches"]:
                curves = []
                for sd in seeds:
                    L = PairRotationLayer(3, [(0, 1)], [2], zero_init=(sc == 0), last_scale=max(sc, 1e-12), seed=sd)
                    sample = lambda g, bs=bs: (lambda x: (x, sep_reward(x)))(torch.randn(1, bs, 3, generator=g))
                    ef = lambda T: evaluate_energy(T, sep_reward, 3, None, n_chunk=2 ** 17, n_chunks=2, seed=31, eps=0.0)[0]["rho"]["mean"]
                    h = train_map(L, sample, None, cfg["train_steps"], lr, torch.ones(1, 1), eps=0.0, lam=0.0,
                                  eval_every=cfg["eval_every"], eval_fn=ef, seed=sd)
                    curves.append(h)
                finals = [c[-1][1] for c in curves]
                esc = []
                for c in curves:
                    e = next((t for t, r in c if r > 0.1), None)
                    esc.append(e)
                runs.append({"lr": lr, "init_last_scale": sc, "batch": bs, "final_rho": tci(finals),
                             "final_rho_per_seed": finals, "first_step_rho_gt_0.1": esc,
                             "curves": [[(t, r) for t, r in c] for c in curves]})
    res["training_single_layer"] = runs
    # generic default 4-layer parallel map on D=3 from identity (PDF default), reward on coordinates fixed
    gen_runs = []
    for lr in cfg["lrs"]:
        finals = []
        for sd in seeds:
            T = GaussianPairMap(3, n_layers=4, seed=sd)
            sample = lambda g: (lambda x: (x, sep_reward(x)))(torch.randn(1, cfg["train_batches"][-1], 3, generator=g))
            ef = lambda T_: evaluate_energy(T_, sep_reward, 3, None, n_chunk=2 ** 17, n_chunks=2, seed=31, eps=0.0)[0]["rho"]["mean"]
            h = train_map(T, sample, None, cfg["train_steps"], lr, torch.ones(1, 1), eps=0.0, lam=0.0,
                          eval_every=cfg["train_steps"], eval_fn=ef, seed=sd)
            finals.append(h[-1][1])
        gen_runs.append({"lr": lr, "final_rho": tci(finals), "per_seed": finals})
    res["training_default_4layer_D3"] = gen_runs
    return res


# ----------------------------------------------------------------------------- parity
def run_parity(cfg, seeds):
    res = {}
    # (a) oddness of D=2 maps (any number of layers, unbounded or bounded angle)
    z = torch.randn(4096, 2, dtype=F64)
    T2 = random_nonlinear_map(2, n_layers=4, seed=1, last_scale=3.0).double()
    res["D2_odd_max_violation"] = float((T2(-z) + T2(z)).abs().max())
    res["D2_twist_odd_max_violation"] = float((TwistMap(3.0)(-z) + TwistMap(3.0)(z)).abs().max())
    z4 = torch.randn(4096, 4, dtype=F64)
    T4 = random_nonlinear_map(4, seed=1, last_scale=3.0).double()
    res["D4_conditioned_odd_violation"] = float((T4(-z4) + T4(z4)).abs().max())
    Te = Compose([EvenAngleLayer(l) for l in random_nonlinear_map(4, seed=1, last_scale=3.0).double().maps])
    res["D4_even_angle_odd_violation"] = float((Te(-z4) + Te(z4)).abs().max())
    # (b) even rewards x_i x_j in D=4: a map with a conditioning block can break parity, an evenised one cannot.
    ev = dict(n_chunk=2 ** 17, n_chunks=4, eps=0.0)
    T4f = random_nonlinear_map(4, seed=1, last_scale=cfg.get("scale", 1.0))
    T4e = Compose([EvenAngleLayer(l) for l in T4f.maps])
    rows = []
    for i in range(4):
        for j in range(i + 1, 4):
            rw = lambda x, g=None, i=i, j=j: (x[..., i] * x[..., j]).unsqueeze(-1)
            rows.append({"pair": [i, j],
                         "rho_conditioned_map": evaluate_energy(T4f, rw, 4, None, seed=1, **ev)[0]["rho"]["mean"],
                         "rho_evenised_map": evaluate_energy(T4e, rw, 4, None, seed=1, **ev)[0]["rho"]["mean"],
                         "rho_identity": evaluate_energy(GaussianPairMap(4), rw, 4, None, seed=1, **ev)[0]["rho"]["mean"]})
    res["x_i*x_j_D4"] = rows
    res["schedule_D4"] = T4f.schedule
    return res


# ----------------------------------------------------------------------------- rotations
def run_rotations(cfg, seeds):
    res = {}
    for D in cfg["dims"]:
        rows = []
        for sd in seeds:
            g = gen(sd)
            Q = FixedOrthogonalMap(D, seed=sd).double()
            n = cfg["n"]
            x = torch.randn(1, n, D, generator=g, dtype=F64)
            a = torch.randn(D, generator=g, dtype=F64)
            b = (x @ a).unsqueeze(-1) + 0.3 * (x[..., :1] * x[..., 1:2]) + 0.2 * (x[..., :1] ** 2 - 1)
            gI = gradient_estimate(x, b)[0, 0]
            gQ = gradient_estimate(inverse_noise(Q, x), b)[0, 0]
            # (i) coupled: gradient norm identical to rounding; (ii) g_Q = Q^T g_I
            row = {"norm_rel_diff": float((gQ.norm() - gI.norm()).abs() / gI.norm()),
                   "vec_rel_diff": float((gQ - Q.Q.T @ gI).norm() / gI.norm())}
            # (iii) best KL-ball value of the exact family: maximise j over |mu|<=sqrt(2 delta)
            delta = cfg["delta"]
            eps_ = torch.randn(n, D, generator=g, dtype=F64)
            bf = lambda xx: (xx @ a) + 0.3 * xx[:, 0] * xx[:, 1] + 0.2 * (xx[:, 0] ** 2 - 1)

            def best(Tmap, e):
                def negj(mu):
                    return -bf(Tmap(e + torch.as_tensor(mu).unsqueeze(0))).mean().item()
                from scipy.optimize import minimize
                r = math.sqrt(2 * delta)
                cons = {"type": "ineq", "fun": lambda mu: r * r - float(np.dot(mu, mu))}
                best_v = -1e9
                for _ in range(3):
                    mu0 = np.random.default_rng(sd).normal(size=D) * 0.01
                    out = minimize(negj, mu0, constraints=[cons], method="SLSQP")
                    best_v = max(best_v, -out.fun)
                return best_v
            e_rot = eps_ @ Q.Q.T            # rotated noise: Q(mu+e) with e' = Q^T-coupled -> coupled exact family
            jI = best(lambda z: z, eps_)
            jQ_indep = best(lambda z: Q(z), torch.randn(n, D, generator=gen(sd + 777), dtype=F64))
            jQ_coupled = best(lambda z: Q(z), eps_ @ Q.Q)       # eps' = Q^T-rotated copy of the same sample
            row.update({"best_j_identity": jI, "best_j_rotated_indep_noise": jQ_indep, "best_j_rotated_coupled": jQ_coupled})
            rows.append(row)
        res[f"D={D}"] = {"rows": rows,
                         "max_norm_rel_diff": max(r["norm_rel_diff"] for r in rows),
                         "max_vec_rel_diff": max(r["vec_rel_diff"] for r in rows),
                         "indep_gap": tci([r["best_j_rotated_indep_noise"] - r["best_j_identity"] for r in rows]),
                         "coupled_gap_max": max(abs(r["best_j_rotated_coupled"] - r["best_j_identity"]) for r in rows)}
    # nonlinear map changes the reachable family: separation layer, first-order gain at KL delta
    return res


# ----------------------------------------------------------------------------- klsteps
def run_klsteps(cfg, seeds):
    res = {}
    n = cfg["n"]
    for case in cfg["cases"]:
        D, k = case["D"], case["k"]
        T = {"identity": lambda: GaussianPairMap(D), "twist": lambda: TwistMap(case.get("kappa", 1.0)),
             "step_layer": lambda: HandAngleLayer(lambda w: math.pi * (w < 0).to(w.dtype))}[case["map"]]().double() \
            if case["map"] != "identity" else GaussianPairMap(D).double()
        rew = {"quad": lambda x: x[..., 0] + 0.3 * (x[..., 0] ** 2 - 1) + 0.2 * x[..., 0] * x[..., 1],
               "w*v1": lambda x: x[..., 2] * x[..., 0]}[case["reward"]]
        U = torch.eye(D, dtype=F64)[:, :k]
        g0 = gen(1)
        x = torch.randn(1, 8 * n, D, generator=g0, dtype=F64)
        gT = gradient_estimate(inverse_noise(T, x), rew(x).unsqueeze(-1))[0, 0]
        ug = U.T @ gT
        # Fisher information of z ~ N(U mu, I) w.r.t. mu, MC estimate: E[score score^T] with score = U^T (z - U mu)
        fisher = (lambda e: (e @ U).T @ (e @ U) / e.shape[0])(torch.randn(8 * n, D, generator=g0, dtype=F64))
        rows = []
        for delta in cfg["deltas"]:
            mu = math.sqrt(2 * delta) * ug / ug.norm()                 # natural-gradient (F = I) KL-constrained step
            zs = []
            for sd in seeds:
                e = torch.randn(n, D, generator=gen(5000 + sd), dtype=F64)
                gain = (rew(T(e + (U @ mu))) - rew(T(e))).mean().item()   # CRN
                zs.append(gain)
            pred = math.sqrt(2 * delta) * ug.norm().item()
            gain = tci(zs)
            # KL by MC of log-ratio: z ~ N(U mu, I): log p_mu/p_0 = (U mu).z - |mu|^2/2
            e = torch.randn(8 * n, D, generator=gen(99), dtype=F64) + U @ mu
            kl_mc = ((e @ (U @ mu)) - 0.5 * mu.dot(mu)).mean().item()
            rows.append({"delta": delta, "predicted_first_order": pred, "realized": gain, "gap": gain["mean"] - pred,
                         "gap_over_delta": (gain["mean"] - pred) / delta, "kl_exact": 0.5 * float(mu.dot(mu)),
                         "kl_mc": kl_mc})
        gaps = np.array([abs(r["gap"]) for r in rows])
        slope = float(np.polyfit(np.log(cfg["deltas"]), np.log(np.maximum(gaps, 1e-12)), 1)[0])
        res[case["name"]] = {"case": case, "g_norm": float(ug.norm()), "fisher_max_dev_from_I": float((fisher - torch.eye(k, dtype=F64)).abs().max()),
                             "rows": rows, "loglog_slope_gap_vs_delta": slope}
    return res


# ----------------------------------------------------------------------------- highdim
class Problem:
    """Mixed linear + quadratic advantage family:  b_q(x) = sum_m w_qm phi_m(x) + sigma xi,
    phi = [v_m . x  (L linear features, orthonormal v_m)]  +  [x_i x_j (Q disjoint coordinate pairs)]."""

    def __init__(self, D, n_lin, n_quad, seed, sigma):
        rng = np.random.default_rng(seed)
        V = np.linalg.qr(rng.standard_normal((D, n_lin)))[0]
        coords = rng.permutation(D)[:2 * n_quad].reshape(n_quad, 2)
        self.V = torch.as_tensor(V, dtype=torch.float32)
        self.pairs = coords
        self.n_lin, self.n_quad, self.sigma, self.D = n_lin, n_quad, sigma, D

    def features(self, x):
        lin = x @ self.V
        quad = torch.stack([x[..., i] * x[..., j] for i, j in self.pairs], -1)
        return torch.cat([lin, quad], -1)                        # [..., L+Q]

    def rewards(self, W):
        W = torch.as_tensor(W, dtype=torch.float32)             # [M, Qr]

        def fn(x, g=None):
            b = self.features(x) @ W
            if self.sigma > 0:
                b = b + self.sigma * torch.randn(b.shape, generator=g, dtype=b.dtype)
            return b
        return fn

    def weights(self, rng, n_rewards, quad_idx):
        M = self.n_lin + self.n_quad
        W = np.zeros((M, n_rewards))
        W[:self.n_lin] = rng.standard_normal((self.n_lin, n_rewards))
        for m in quad_idx:
            W[self.n_lin + m] = rng.standard_normal(n_rewards)
        return W


def run_highdim(cfg, seeds):
    D, k = cfg["D"], cfg["k"]
    shared = cfg.get("shared_angle_networks", True)
    out = {"config_note": "diagnostic; state-independent advantages; G groups are i.i.d. noise batches", "runs": []}
    for mode in cfg["modes"]:
        for sd in seeds:
            prob = Problem(D, cfg["n_lin"], cfg["n_quad"], seed=sd, sigma=cfg["sigma"])
            rng = np.random.default_rng(10_000 + sd)
            if mode == "shared":
                q_tr = q_te = list(range(cfg["n_quad"]))
            else:                                                 # disjoint quadratic features
                h = cfg["n_quad"] // 2
                q_tr, q_te = list(range(h)), list(range(h, cfg["n_quad"]))
            W_tr = prob.weights(rng, cfg["n_train_rewards"], q_tr)
            W_te = prob.weights(rng, cfg["n_test_rewards"], q_te)
            r_tr, r_te = prob.rewards(W_tr), prob.rewards(W_te)
            # reward-linear basis from SOURCE data only (cross-fitted symmetrised matrix)
            gsrc = gen(sd)
            x = torch.randn(cfg["G_lin"], cfg["N_lin"], D, generator=gsrc)
            b = r_tr(x, gsrc)
            ia, ib = split_ab(cfg["N_lin"])
            ident = GaussianPairMap(D)
            with torch.no_grad():
                z = inverse_noise(ident, x)
            gA, gB = crossfit_gradients(z, b, ia, ib)
            v_src = second_moment(b)
            M = linear_matrix(gA, gB, v_src, cfg["eps"])
            eig = top_k_eigh(M, k)
            bs = eig_bootstrap(gA, gB, v_src, cfg["eps"], k, n_boot=50, generator=gen(sd))
            U = eig.U
            v_hat = v_src.mean(0, keepdim=True).expand(cfg["G"], -1)       # fixed source variance estimate [G,Q]
            # sanity: how much of the linear-feature span is captured by U
            Lspan_captured = float((U.T @ prob.V).pow(2).sum() / cfg["n_lin"])
            methods = {}
            ev = dict(n_chunk=2 ** 17, n_chunks=cfg["eval_chunks"], eps=cfg["eps"])

            def ev_all(T, Uu):
                te = evaluate_energy(T, r_te, D, Uu, seed=900 + sd, **ev)
                return [t["rho"]["mean"] for t in te]

            methods["identity+U_lin (reward-linear)"] = ev_all(ident, U)
            methods["identity, k=D (all linear energy)"] = ev_all(ident, None)
            methods["fixed orthogonal + U_lin"] = ev_all(FixedOrthogonalMap(D, seed=sd), U)
            methods["random nonlinear (untrained) + U_lin"] = ev_all(
                random_nonlinear_map(D, seed=sd, last_scale=cfg["rand_scale"], shared=shared), U)
            train_curves = {}
            for lr, init_sc in cfg["trainings"]:
                label = f"trained lr={lr} init={'identity' if init_sc == 0 else init_sc}"
                T = GaussianPairMap(D, n_layers=4, seed=sd, shared=shared, zero_init=(init_sc == 0),
                                    last_scale=max(init_sc, 1e-12))
                sample = lambda g: (lambda x: (x, r_tr(x, g)))(torch.randn(cfg["G"], cfg["N"], D, generator=g))
                # held-out check on the TRAIN rewards too (generalisation to fresh noise)
                ef = lambda T_: float(np.mean([t["rho"]["mean"] for t in evaluate_energy(T_, r_te, D, U, n_chunk=2 ** 16, n_chunks=2, seed=3, eps=cfg["eps"])]))
                t0 = time.time()
                h = train_map(T, sample, U, cfg["steps"], lr, v_hat, eps=cfg["eps"], lam=cfg["lam"], seed=sd,
                              eval_every=cfg["eval_every"], eval_fn=ef)
                methods[label + " + U_lin"] = ev_all(T, U)
                methods[label + ", eval k=D"] = ev_all(T, None)
                train_curves[label] = h
                train_curves[label + " seconds"] = time.time() - t0
            out["runs"].append({"mode": mode, "seed": sd, "U_captures_linear_span": Lspan_captured,
                                "eig_top": [float(e) for e in eig.eigvals[:k + 2]], "eig_min": eig.min_eig,
                                "n_negative_eigs": eig.n_negative, "indefinite": eig.indefinite,
                                "eig_bootstrap_std_top": [float(e) for e in bs["std"][:k]],
                                "methods_mean_rho_heldout": {m: float(np.mean(v)) for m, v in methods.items()},
                                "methods_rho_per_reward": methods, "train_curves": train_curves,
                                "quad_pairs": prob.pairs.tolist()})
            if PARTIAL_PATH:
                json.dump({"highdim_partial_runs": out["runs"]}, open(PARTIAL_PATH, "w"), default=float)
    # aggregate over seeds
    agg = {}
    for mode in cfg["modes"]:
        rs = [r for r in out["runs"] if r["mode"] == mode]
        agg[mode] = {m: tci([r["methods_mean_rho_heldout"][m] for r in rs]) for m in rs[0]["methods_mean_rho_heldout"]}
    out["aggregate"] = agg
    return out



# ----------------------------------------------------------------------------- summary tables
def _f(c, d=4):
    return f"{c['mean']:.{d}f} +- {c['half']:.{d}f}" if isinstance(c, dict) and c.get("half") == c.get("half") else (
        f"{c['mean']:.{d}f}" if isinstance(c, dict) else f"{c:.{d}f}")


def summarize(run_dirs):
    res = {}
    for rd in run_dirs:
        res.update(json.load(open(Path(rd) / "results.json")))
    L = []
    if "twist" in res:
        L += ["### Twist gradient, D=2, b=x1 (95% t-intervals over seeds; n samples each)", "",
              "| kappa | exact (g1, g2) | score estimate g1 | score g2 | inverse-form g1 | inverse-form g2 | FD (Richardson) g1 | FD g2 | score covers | FD covers |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for k, v in res["twist"].items():
            if not isinstance(v, dict):
                continue
            L.append(f"| {k} | ({v['exact'][0]:.5f}, {v['exact'][1]:.5f}) | {_f(v['score']['g1'], 5)} | {_f(v['score']['g2'], 5)} | "
                     f"{_f(v['inverse_form']['g1'], 5)} | {_f(v['inverse_form']['g2'], 5)} | {_f(v['fd_richardson']['g1'], 5)} | "
                     f"{_f(v['fd_richardson']['g2'], 5)} | {v['score']['covers_exact']} | {v['fd_richardson']['covers_exact']} |")
        L.append("")
    if "recovery" in res:
        L += ["### Trained map vs twisted decoder (rho of reward a1; 1 = fully recovered)", "",
              "| kappa | rho identity map (closed form) | rho identity map (MC) | rho trained (mean over seeds) |", "|---|---|---|---|"]
        for k, v in res["recovery"].items():
            if isinstance(v, dict):
                L.append(f"| {k} | {v['rho_closed_form_identity']:.4f} | {_f(v['rho_identity_map'])} | {_f(v['rho_trained'])} |")
        L.append("")
    if "d2" in res:
        L += [f"### D=2 rewards with zero Gaussian-linear projection (rho, held-out cross-fitted; cubic oracle sup = {res['d2']['cubic_oracle_rho']:.4f})", "",
              "| reward | identity | random nonlinear | trained (mean over seeds) | antithetic |g_hat| |", "|---|---|---|---|---|"]
        for k, v in res["d2"]["rewards"].items():
            L.append(f"| {k} | {_f(v['identity'], 5)} | {_f(v['random_nonlinear'], 5)} | {_f(v['trained'], 5)} | {v['antithetic_abs_gradient']:.1e} |")
        L.append("")
    if "separation" in res:
        s = res["separation"]
        L += ["### Strict separation, D=3, b = w*v1", "", f"* 2/pi = {s['two_over_pi']:.5f}; normal-score bound (all measure-preserving maps) = {s['normal_score_upper_bound_all_bijections']:.4f}",
              f"* MC identity rho = {_f(s['mc_identity_rho'], 5)}; random orthogonal = {_f(s['mc_random_orthogonal_rho'], 5)}; MC step layer rho = {_f(s['mc_step_layer_rho'], 5)}",
              "* quadrature rho for hand angles: " + ", ".join(f"{k}: {v:.5f}" for k, v in s["hand_rho"].items()),
              f"* best of 200 random tanh angles: {s['best_of_200_random_tanh_alphas']:.4f}", "",
              "Stationarity (gradient norm of -rho_hat wrt layer parameters):", "", "| setting | mean +- 95% |", "|---|---|"]
        for k, v in s["stationarity"].items():
            L.append(f"| {k} | " + (_f(v, 4) if isinstance(v, dict) else f"{v:.3f}") + " |")
        L += ["", "Training the single (v1,v2 | w) layer on b = w*v1, per (lr, init scale of last layer, batch): final held-out rho, first step with rho > 0.1 (None = never)", "",
              "| lr | init last-layer scale | batch | final rho | first step rho>0.1 (per seed) |", "|---|---|---|---|---|"]
        for t in s["training_single_layer"]:
            L.append(f"| {t['lr']} | {t['init_last_scale']} | {t['batch']} | {_f(t['final_rho'], 3)} | {t['first_step_rho_gt_0.1']} |")
        L += ["", "Default 4-layer parallel map, D=3, from identity: " + "; ".join(f"lr {r['lr']}: rho {_f(r['final_rho'], 3)}" for r in s["training_default_4layer_D3"]), ""]
    if "parity" in res:
        p = res["parity"]
        L += ["### Parity", "", f"* max |T(-z)+T(z)|: D=2 random map {p['D2_odd_max_violation']:.1e}; D=2 twist {p['D2_twist_odd_max_violation']:.1e}; "
              f"D=4 conditioned {p['D4_conditioned_odd_violation']:.2f}; D=4 even-angle {p['D4_even_angle_odd_violation']:.1e}", "",
              "| even reward x_i x_j (D=4) | rho identity | rho random map (conditioned) | rho evenised map |", "|---|---|---|---|"]
        for r in p["x_i*x_j_D4"]:
            L.append(f"| x{r['pair'][0]} x{r['pair'][1]} | {r['rho_identity']:.2e} | {r['rho_conditioned_map']:.4f} | {r['rho_evenised_map']:.2e} |")
        L.append("")
    if "rotations" in res:
        L += ["### Orthogonal rotations (k = D)", "", "| D | max rel diff of |g| (coupled) | max rel diff g_Q vs Q^T g_I | best-j gap, independent noise | best-j gap, coupled |", "|---|---|---|---|---|"]
        for k, v in res["rotations"].items():
            if isinstance(v, dict):
                L.append(f"| {k} | {v['max_norm_rel_diff']:.1e} | {v['max_vec_rel_diff']:.1e} | {_f(v['indep_gap'], 4)} | {v['coupled_gap_max']:.1e} |")
        L.append("")
    if "klsteps" in res:
        L += ["### Natural-gradient / exact local-KL steps", "", "| case | delta | predicted sqrt(2d)|U^T g| | realized gain (CRN) | gap | gap/delta | KL exact | KL MC |", "|---|---|---|---|---|---|---|---|"]
        for k, v in res["klsteps"].items():
            if isinstance(v, dict):
                for r in v["rows"]:
                    L.append(f"| {k} (|U^T g|={v['g_norm']:.3f}, Fisher dev {v['fisher_max_dev_from_I']:.1e}) | {r['delta']} | {r['predicted_first_order']:.4f} | {_f(r['realized'], 4)} | {r['gap']:+.4f} | {r['gap_over_delta']:+.3f} | {r['kl_exact']:.4f} | {r['kl_mc']:.4f} |")
        L.append("")
    if "highdim" in res:
        h = res["highdim"]
        L += ["### D=28, k=8, mixed linear+quadratic advantage (DIAGNOSTIC), held-out mean rho over test rewards, 95% t-interval over seeds", ""]
        for mode, agg in h["aggregate"].items():
            L += [f"**quadratic features: {mode} between source and held-out rewards**", "", "| method | held-out rho |", "|---|---|"]
            for m, c in agg.items():
                L.append(f"| {m} | {_f(c, 4)} |")
            rs = [r for r in h["runs"] if r["mode"] == mode]
            L += ["", f"U_lin captures {np.mean([r['U_captures_linear_span'] for r in rs]):.3f} of the linear-feature span; indefinite M_hat in {sum(r['indefinite'] for r in rs)}/{len(rs)} seeds "
                  f"(min eigenvalue {np.mean([r['eig_min'] for r in rs]):.2e}).", ""]
    return "\n".join(L)

# ----------------------------------------------------------------------------- driver
SECTIONS = {"twist": run_twist, "recovery": run_recovery, "d2": run_d2, "separation": run_separation,
            "parity": run_parity, "rotations": run_rotations, "klsteps": run_klsteps, "highdim": run_highdim}


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--summarize", nargs="+", default=None, help="run dirs: print markdown tables and exit")
    ap.add_argument("--parts", default=None)
    ap.add_argument("--out-root", default="/ICONAS/users/rishabh/reframe/runs/experiment_a")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--override", nargs="*", default=[], help="section.key=JSON, e.g. highdim.modes=[\"shared\"]")
    args = ap.parse_args()
    if args.summarize:
        print(summarize(args.summarize))
        return
    cfg = json.load(open(args.config))
    for ov in args.override:
        k, v = ov.split("=", 1)
        sec, key = k.split(".")
        cfg[sec][key] = json.loads(v)
    canon = json.dumps(cfg, sort_keys=True)
    chash = hashlib.sha256(canon.encode()).hexdigest()[:16]
    parts = args.parts.split(",") if args.parts else [p for p in SECTIONS if p in cfg]
    run_id = args.tag or (time.strftime("%Y%m%d-%H%M%S") + "-" + Path(args.config).stem + "-" + chash[:8])
    out = Path(args.out_root) / run_id
    out.mkdir(parents=True, exist_ok=False)
    own = ["reframe/transforms", "reframe/geometry", "tests/transforms", "tests/geometry",
           "scripts/run_experiment_a.py", "configs/experiment_a", "docs/theory"]
    manifest = {"git_commit": git("rev-parse", "HEAD"), "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "git_status_own_paths": git("status", "--porcelain", "--", *own),
                "config_path": str(args.config), "config_sha256_16": chash, "config": cfg, "parts": parts,
                "seeds": cfg["seeds"], "python": platform.python_version(), "torch": torch.__version__,
                "numpy": np.__version__, "scipy": scipy.__version__, "threads": torch.get_num_threads(),
                "host": platform.node(), "device": "cpu", "start": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(manifest, open(out / "manifest.json", "w"), indent=1)
    global PARTIAL_PATH
    PARTIAL_PATH = str(out / "highdim_partial.json")
    results = {}
    for p in parts:
        t0 = time.time()
        print(f"[{p}] start", flush=True)
        results[p] = SECTIONS[p](cfg[p], cfg[p].get("seeds", cfg["seeds"]))
        results[p]["_seconds"] = time.time() - t0
        json.dump(results, open(out / "results.json", "w"), indent=1, default=float)
        print(f"[{p}] done in {time.time() - t0:.1f}s", flush=True)
    manifest["end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    json.dump(manifest, open(out / "manifest.json", "w"), indent=1)
    print("results in", out)


if __name__ == "__main__":
    main()
