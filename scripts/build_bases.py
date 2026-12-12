#!/usr/bin/env python3
"""Build the frozen k-dimensional bases of the linear-baseline RL pilot (D-032) from the FIT states of a probe run only,
and compute their all-pairs energy on the VALIDATION states for one objective (predictions fixed before training).

  U_R   reward-linear: decide() of reframe/experiments/source_gonogo.py without maps: A/B cross-fit gradients on the fit
        states for the TRAINING objectives, eps = 0.1 median(v), reward_linear_basis(k)
  PSS   decoder-response Gram (reframe.geometry.bases.pss_response_basis) at the fit-state observations, decoder calls counted
  rand  seeded Haar-random orthonormal k-frames, one per RL seed
Test-split files are never opened: data are read only through ``load_source`` for splits "fit" and "validation".
Advantages: returns minus the per-state mean over the estimation draws (as docs/design/checks/extension_signal.py).
"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as np
import torch

from reframe.envs.rewards import Registry
from reframe.generators import load_generator
from reframe.geometry.bases import cluster_boot, pss_response_basis, random_k_basis, reward_linear_basis
from reframe.probes.advantage import load_source
from reframe.steering.policy import file_sha256, save_basis
from reframe.experiments.source_gonogo import _ab_halves, _grads, _rho

ROOT = Path("/ICONAS/users/rishabh/reframe")


def orth(U):
    q, r = np.linalg.qr(np.asarray(U, dtype=np.float64))
    return q * np.sign(np.diag(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="ext_can_e5000_v1"); ap.add_argument("--task", default="can")
    ap.add_argument("--ckpt", default="can_dppo_e5000"); ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--objective", default="can_train_a"); ap.add_argument("--out", default=str(ROOT / "runs/adapt/bases/can_e5000_v1"))
    ap.add_argument("--rand-seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--pss-reps", type=int, default=16)
    ap.add_argument("--n-boot", type=int, default=4000)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"refusing to overwrite {out}")
    out.mkdir(parents=True)
    root = ROOT / "data/probes" / a.run
    reg = Registry.load()
    tc = {"progress": reg.progress_cfg(a.task), "extras": dict(reg._cfg["tasks"][a.task].get("extras", {}))}
    train_ids = reg.ids(a.task, "train")
    df, Wf, _ = load_source(root, "fit", "train", reg.gamma, tc, reg, train_ids)
    dv, Wv, _ = load_source(root, "validation", "validation", reg.gamma, tc, reg, [a.objective])
    n_est = df.n_est
    def prep(d, W):
        G = d.returns(W)[:, :, 0, :]
        x, g = d.x[:, :n_est].astype(float), G[:, :n_est]
        return dict(x=x, b=g - g.mean(1, keepdims=True), v=G[:, n_est:].var(1, ddof=1), ep=d.ep, obs0=d.obs0)
    fit, val = prep(df, Wf), prep(dv, Wv)
    eps = float(0.1 * np.median(fit["v"]))
    S, n, D = fit["x"].shape
    ia, ib = _ab_halves(S, n, 1)                                   # decide(): seed + 1 with seed = 0
    gA, gB = _grads(fit["x"], fit["b"], ia, ib)
    er = reward_linear_basis(gA, gB, fit["v"], eps, a.k)
    bases = {"U_R": orth(er.U.numpy())}
    gen = load_generator(a.ckpt)
    obs = np.repeat(df.obs0, a.pss_reps, 0)
    pss = pss_response_basis(gen, obs, a.k, seed=0)
    bases["U_pss"] = orth(pss.U.numpy())
    for s in a.rand_seeds:
        bases[f"U_rand_s{s}"] = orth(random_k_basis(D, a.k, 1000 + s).numpy())
    files = {}
    for name, U in bases.items():
        p = out / f"{name}.npy"
        files[name] = dict(file=str(p), sha256=save_basis(p, U), orth_err=float(np.abs(U.T @ U - np.eye(a.k)).max()))
    # ---- validation energies: all-pairs, normalised e / (v + eps), mean over validation states, episode-clustered 95%
    def en(U):
        return _rho(None, val["x"], val["b"], val["v"], U, eps)[:, 0]
    per = {"all_28": en(None), **{f"dir_{i}": en(np.eye(D)[:, [i]]) for i in range(D)}, **{k: en(U) for k, U in bases.items()}}
    res = {}
    for k, e in per.items():
        m, lo, hi = cluster_boot(e, val["ep"], np.mean, a.n_boot, 0)
        res[k] = dict(mean=float(m), lo=float(lo), hi=float(hi))
    pairs = {}
    for p, q in [("U_R", "U_pss"), ("U_R", "random_mean"), ("U_pss", "random_mean")]:
        f = lambda n_: per[n_] if n_ != "random_mean" else np.mean([per[f"U_rand_s{s}"] for s in a.rand_seeds], 0)
        d = f(p) - f(q)
        m, lo, hi = cluster_boot(d, val["ep"], np.mean, a.n_boot, 0)
        pairs[f"{p}-{q}"] = dict(mean=float(m), lo=float(lo), hi=float(hi))
    cost = dict(fit_branch_low_level_steps=int(df.steps.sum()), fit_decoder_calls_branching=int(df.decoder_calls.sum()),
                validation_branch_low_level_steps=int(dv.steps.sum()), pss_extra_decoder_calls=int(pss.decoder_calls),
                pss_note=f"{a.pss_reps} replicas of each of {S} fit-state observations, forward differences delta=0.05, N (D+1) calls",
                random_cost=0, reward_linear_cost="the fit-split branching (steps and decoder calls above), shared with any reward-informed method")
    man = dict(created=time.time(), run=a.run, task=a.task, ckpt=a.ckpt, k=a.k, objective=a.objective, train_objectives=train_ids,
               registry_sha256=reg.digest(), fit_data_sha256=df.hash, validation_data_sha256=dv.hash, n_fit_states=S, n_val_states=len(dv.x),
               eps=eps, estimator="decide(): A/B halves seed 1, symmetrised cross-product, top-k eigh, normaliser v from the independent draws; b = returns - per-state mean",
               eig_top_k_vals=[float(v) for v in er.eigvals[:a.k]] if hasattr(er, "eigvals") else None,
               commit=subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
               bases=files, cost=cost, test_split_opened=False)
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    (out / "energies.json").write_text(json.dumps(dict(per_basis=res, pairwise_differences=pairs, objective=a.objective, split="validation"), indent=1))
    print(json.dumps(dict(res={k: v for k, v in res.items() if not k.startswith("dir_")}, dirs=[round(res[f"dir_{i}"]["mean"], 4) for i in range(D)], pairs=pairs, cost=cost), indent=1))


if __name__ == "__main__":
    main()
