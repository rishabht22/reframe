#!/usr/bin/env python3
"""Pilot analysis on FIT and VALIDATION probe states only (never the test split; the loader refuses it).

    python scripts/probe_pilot_analysis.py --run pilot_can_e5000_v1 --task can [--skip-fit] [--device cpu]

Sections: (1) objectives, spans and advantage correlations; (2) Var(G) decomposition into first-chunk noise and
continuation noise; (3) bases (U_R with indefiniteness and episode-cluster eigenvalue bootstrap, PSS-style, random-k,
AGOP) and effective energies; (4) implied sample size for a 15% relative gain; (5) normal-score bound rho_NS with a
synthetic bias study; (6) map-fitting pipeline check (labelled as such).  Output JSON next to the run.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
from scipy import stats as sps

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from reframe.envs.rewards import Registry
from reframe.generators import load_generator, max_episode_steps, task_of
from reframe.geometry.bases import (agop_basis, basis_energy, cluster_boot, eig_bootstrap_episodes, pss_response_basis,
                                    random_k_basis, reward_linear_basis)
from reframe.probes.advantage import (ab_indices, advantages, fit_baseline, grads_ab, load_source, normalizer, resolve)
from reframe.probes.common import PROBE_ROOT

ROLE = "validation"      # train + validation objectives only


def ci(vals, ep, fn=np.mean, n=2000):
    e, lo, hi = cluster_boot(np.asarray(vals), ep, fn, n)
    return dict(est=float(e), lo=float(lo), hi=float(hi))


def multi_split_energy(x, b, U, ep_seed, n_splits=20):
    """e_hat averaged over random A/B splits; returns [S, Q]."""
    S, n, _ = x.shape
    out = 0
    for r in range(n_splits):
        ia, ib = ab_indices(S, n, 1000 + r)
        e, _ = basis_energy(x, b, np.ones((S, b.shape[-1])), 0.0, U, ia, ib)
        out = out + e
    return out / n_splits


def ns_plugin(b):
    """(mean(b_c * Phi^-1(rank/(n+1))))^2 / mean(b_c^2) along the last axis of b [..., n] (b_c centred within state)."""
    n = b.shape[-1]
    bc = b - b.mean(-1, keepdims=True)
    ranks = sps.rankdata(b, axis=-1)
    z = sps.norm.ppf(ranks / (n + 1))
    return (bc * z).mean(-1) ** 2 / np.maximum((bc ** 2).mean(-1), 1e-30)


def ns_cross(g1, g2):
    n = g1.shape[-1]
    z = sps.norm.ppf(sps.rankdata(g1, axis=-1) / (n + 1))
    num = ((g2 - g2.mean(-1, keepdims=True)) * z).mean(-1)
    return num


def synthetic_ns_bias(n=16, noise_ratios=(0.0, 1.0, 3.0), reps=4000, seed=0):
    """Plug-in rho_NS bias at the pilot's sample size on laws with known rho_NS (large-sample truth)."""
    rng = np.random.default_rng(seed)
    laws = {"gaussian_linear x1": lambda x: x[..., 0], "He3(x1)": lambda x: x[..., 0] ** 3 - 3 * x[..., 0],
            "x1*x2": lambda x: x[..., 0] * x[..., 1], "skewed exp(x1)": lambda x: np.exp(x[..., 0])}
    res = {}
    for name, f in laws.items():
        big = f(rng.standard_normal((1_000_000, 3)))
        big = big - big.mean()
        zs = sps.norm.ppf((sps.rankdata(big) - 0.5) / len(big))
        truth = float((big * zs).mean() ** 2 / (big ** 2).mean())
        row = dict(true_rho_NS=truth)
        for nr in noise_ratios:      # continuation noise variance = nr * Var(b)
            sd = np.sqrt(nr * big.var())
            b = f(rng.standard_normal((reps, n, 3)))
            g1, g2 = b + sd * rng.standard_normal(b.shape), b + sd * rng.standard_normal(b.shape)
            bvar = big.var()
            raw = ns_plugin(g1)                          # on the scale of Var(G1)
            avg = ns_plugin(0.5 * (g1 + g2))
            vx = np.maximum(np.mean((g1 - g1.mean(1, keepdims=True)) * (g2 - g2.mean(1, keepdims=True)), 1), 1e-12)
            cr = ns_cross(g1, g2) ** 2 / vx
            row[f"noise_ratio={nr}"] = dict(raw_G1_mean=float(raw.mean()), cross_mean=float(np.mean(np.clip(cr, 0, 1.5))),
                                            avg_mean=float(avg.mean()), target_signal_scale=truth,
                                            target_on_G_scale=truth / (1 + nr))
        res[name] = row
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--task", required=True)
    ap.add_argument("--k", type=int, default=8); ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-fit", action="store_true"); ap.add_argument("--registry", default=str(REPO / "configs/rewards/registry.yaml"))
    a = ap.parse_args()
    t_start = time.time()
    root = PROBE_ROOT / a.run
    cfg = json.loads((root / "run_start.json").read_text())["config"]
    reg = Registry.load(a.registry)
    gamma, task = reg.gamma, a.task
    tcfg = {"progress": reg.progress_cfg(task), "extras": dict(reg._cfg["tasks"][task].get("extras", {}))}
    ids = reg.ids(task, ROLE)
    spans = {i: reg.get(i, ROLE).span for i in ids}
    Q = len(ids)
    out = dict(run=a.run, objectives=ids, span=spans, registry_sha256=reg.digest(), k=a.k)
    splits = json.loads((root / "splits.json").read_text())["splits"]
    _, crit = resolve(reg, ids, ROLE)
    bl = fit_baseline(root, splits["baseline"], gamma, max_episode_steps(cfg["ckpt"]), tcfg, crit)
    out["baseline"] = dict(holdout_r2=bl.holdout_r2, n_train=bl.n_train)
    LS = {s: load_source(root, s, ROLE, gamma, tcfg, reg, ids) for s in ("fit", "validation")}
    D = {s: LS[s][0] for s in LS}
    W = LS["fit"][1]
    n_est, n_norm = D["fit"].n_est, D["fit"].n_norm
    B = {s: advantages(D[s], W, bl) for s in D}                       # [S, n_tot, C, Q]
    Graw = {s: D[s].returns(W) for s in D}
    est = {s: B[s][:, :n_est, 0, :] for s in D}                         # cont 0, estimation draws
    x_est = {s: D[s].x[:, :n_est] for s in D}
    v_b2 = {s: normalizer(B[s][:, n_est:, 0, :]) for s in D}
    v_var = {s: Graw[s][:, n_est:, 0, :].var(1, ddof=1) for s in D}
    eps = float(0.1 * np.median(v_b2["fit"]))
    out["eps"] = eps; out["eps_rule"] = "0.1 * median over fit states and objectives of the independent-draw E b^2"
    out["steps"] = {s: dict(branch=int(D[s].steps.sum()), decoder_calls=int(D[s].decoder_calls.sum())) for s in D}

    # ---------------- (1) objectives: correlations of advantages across draws (within-state), per split
    corr = {}
    for s in D:
        bc = est[s] - est[s].mean(1, keepdims=True)
        num = np.einsum("snq,snr->qr", bc, bc)
        dn = np.sqrt(np.einsum("snq,snq->q", bc, bc))
        corr[s] = (num / np.outer(dn, dn)).tolist()
        # per-state average correlation (undefined states with zero variance are skipped)
        cs = []
        for i in range(len(bc)):
            sd = bc[i].std(0)
            if (sd > 1e-9).all():
                cs.append(np.corrcoef(bc[i].T))
        corr[s + "_mean_of_state_corr"] = np.mean(cs, 0).tolist() if cs else None
    out["advantage_correlation_within_state"] = corr
    # evidence that the success criterion is active: how often do labels of objectives with equal weights differ?
    diff = {}
    for q1, q2 in (("%s_val_a" % task, "%s_val_deadline" % task),):
        if q1 in ids and q2 in ids:
            i1, i2 = ids.index(q1), ids.index(q2)
            for s_ in D:
                g = Graw[s_][:, :, 0, :]
                d_ = np.abs(g[..., i1] - g[..., i2]) > 1e-9
                diff[f"{q1}_vs_{q2}_{s_}"] = dict(frac_draws_labels_differ=float(d_.mean()), frac_states_any_differ=float(d_.any(1).mean()))
    out["criterion_active"] = diff

    # ---------------- (2) variance decomposition of G within a state
    dec = {}
    for s in D:
        m = D[s].multi
        g1, g2 = Graw[s][m, :n_est, 0, :], Graw[s][m, :n_est, 1, :]       # [Sm, n, Q]
        ep = D[s].ep[m]
        n = g1.shape[1]
        c1, c2 = g1 - g1.mean(1, keepdims=True), g2 - g2.mean(1, keepdims=True)
        vx = (c1 * c2).sum(1) / (n - 1)                                    # Cov(G1, G2) = Var_x(E[G|x])
        vc = ((g1 - g2) ** 2).mean(1) / 2                                  # continuation variance
        vt = 0.5 * ((c1 ** 2).sum(1) + (c2 ** 2).sum(1)) / (n - 1)
        rows = {}
        for qi, q in enumerate(ids):
            ratio = lambda idx, qi=qi: vx[idx, qi].sum() / max(vt[idx, qi].sum(), 1e-12)
            r_ = cluster_boot(np.arange(len(ep)), ep, lambda idx, ratio=ratio: ratio(np.asarray(idx, dtype=int)), 1000)
            rows[q] = dict(n_states=int(m.sum()), var_G_mean=float(vt[:, qi].mean()), var_x_mean=float(vx[:, qi].mean()),
                           var_cont_mean=float(vc[:, qi].mean()), frac_first_chunk=dict(est=float(r_[0]), lo=float(r_[1]), hi=float(r_[2])))
        dec[s] = rows
    out["variance_decomposition"] = dec

    # ---------------- (3) bases
    S = len(D["fit"].ep)
    ia, ib = ab_indices(S, n_est, 7)
    gA, gB = grads_ab(x_est["fit"], est["fit"], ia, ib)
    bases = {}
    res_R = reward_linear_basis(gA, gB, v_b2["fit"], eps, a.k)
    boot = eig_bootstrap_episodes(gA, gB, v_b2["fit"], eps, D["fit"].ep, n_boot=300)
    out["U_R"] = dict(n_negative_eigs=res_R.n_negative, indefinite=res_R.indefinite, min_eig=res_R.min_eig,
                      top_k_sum=res_R.top_k_sum, eigs_top=res_R.eigvals[:10].tolist(), eigs_bottom=res_R.eigvals[-5:].tolist(),
                      boot_top5_lo=boot["lo"][:5].tolist(), boot_top5_hi=boot["hi"][:5].tolist(),
                      boot_frac_min_negative=boot["frac_min_negative"], boot_units=boot["n_units"],
                      boot_eig_k_lo=float(boot["lo"][a.k - 1]), boot_eig_k_hi=float(boot["hi"][a.k - 1]))
    gen = load_generator(cfg["ckpt"], ddim_steps=cfg.get("ddim_steps", 8), device=a.device)
    pss_h = pss_response_basis(gen, D["fit"].obs0, a.k, he=None, seed=0)
    pss_e = pss_response_basis(gen, D["fit"].obs0, a.k, he=cfg["he"], seed=0)
    out["pss"] = dict(decoder_calls=pss_h.decoder_calls, he=cfg["he"], H=gen.spec.horizon,
                      prefix_equals_full_horizon=bool(cfg["he"] == gen.spec.horizon),
                      max_abs_gram_diff_prefix_vs_full=float((pss_h.gram - pss_e.gram).abs().max()),
                      eig_top5=pss_h.eigvals[:5].tolist(), response_energy_k=float(pss_h.eigvals[:a.k].sum() / pss_h.eigvals.sum()))
    ag = agop_basis(D["fit"].obs0, x_est["fit"], est["fit"], v_b2["fit"], eps, a.k, seed=0, device="cpu", clusters=D["fit"].ep)
    out["agop"] = dict(holdout_mse=ag["holdout_mse"], holdout_mse_zero_model=ag["holdout_mse_zero_model"], epochs=ag["epochs_run"])
    Us = {"U_R": res_R.U.numpy(), "full_mean_k=D": None, "random_k": random_k_basis(28, a.k, 11).numpy(),
          "PSS_style": pss_h.U.numpy(), "AGOP": ag["eig"].U.numpy()}
    # canonical sign of overlap between bases
    Un = lambda k: Us[k]
    out["subspace_overlap_with_U_R"] = {k: float(np.linalg.norm(Us["U_R"].T @ Us[k]) ** 2 / a.k) for k in ("random_k", "PSS_style", "AGOP")}
    tab = {}
    for s in ("fit", "validation"):
        ep = D[s].ep
        for name, U in Us.items():
            e = multi_split_energy(x_est[s], est[s], U, 0)                     # [S, Q]
            rho_pdf = e / (v_b2[s] + eps)
            row = dict(in_sample=(s == "fit" and name in ("U_R", "PSS_style", "AGOP")),
                       rho_pdf_mean=ci(rho_pdf.mean(1), ep),
                       eff_energy_ratio_of_means=ci(np.stack([e.mean(1), v_var[s].mean(1)], 1), ep,
                                                    lambda z: z[:, 0].mean() / z[:, 1].mean()),
                       per_objective={q: dict(span=spans[q], eff_energy=ci(np.stack([e[:, i], v_var[s][:, i]], 1), ep,
                                              lambda z: z[:, 0].mean() / z[:, 1].mean())) for i, q in enumerate(ids)})
            row["by_span"] = {tag: ci(np.stack([e[:, [i for i, q in enumerate(ids) if spans[q] == tag]].mean(1),
                                               v_var[s][:, [i for i, q in enumerate(ids) if spans[q] == tag]].mean(1)], 1), ep,
                                      lambda z: z[:, 0].mean() / z[:, 1].mean()) for tag in ("in", "out")}
            tab.setdefault(s, {})[name] = row
    out["energies"] = tab
    # stronger of the two reward-aware linear bases on source validation (D-017 c)
    sc = {k: tab["validation"][k]["rho_pdf_mean"]["est"] for k in ("U_R", "AGOP")}
    out["main_linear_comparator"] = max(sc, key=sc.get); out["linear_comparator_scores"] = sc

    # ---------------- (4) sample size for a 15% relative gain (validation states, U_R and k = D)
    xv, bv, vv = x_est["validation"], est["validation"], v_b2["validation"]
    ep = D["validation"].ep
    rng = np.random.default_rng(5)
    sizes = [n for n in (4, 8, 12, 16) if n <= n_est]
    reps = 30
    arr = {}                                                              # name -> n -> [reps, S, Q] rho_hat (single split)
    for name in ("U_R", "full_mean_k=D"):
        U = Us[name]
        arr[name] = {}
        for n in sizes:
            r_ = []
            for _ in range(reps):
                sel = np.stack([rng.permutation(n_est)[:n] for _ in range(len(xv))])
                xs = np.take_along_axis(xv, sel[..., None], 1); bs = np.take_along_axis(bv, sel[..., None], 1)
                ia_, ib_ = ab_indices(len(xv), n, int(rng.integers(1 << 30)))
                e, rr = basis_energy(xs, bs, vv, eps, U, ia_, ib_)
                r_.append(rr)
            arr[name][n] = np.stack(r_)
    def fit_var(name, rows):
        ns = np.array(sizes, dtype=float)
        y = np.array([arr[name][n].var(1).mean() for n in sizes])                # mean over reps/objectives of across-state variance
        A = np.stack([np.ones_like(ns), 1 / ns, 1 / ns ** 2], 1)
        from scipy.optimize import nnls
        c, _ = nnls(A, y)
        return c, y
    ss = {}
    z = sps.norm.ppf(0.95) + sps.norm.ppf(0.8)
    for name in ("U_R", "full_mean_k=D"):
        c, y = fit_var(name, None)
        r_mean = float(arr[name][sizes[-1]].mean())
        row = dict(var_coeffs_between_1overN_1overN2=c.tolist(), var_by_N=dict(zip(map(str, sizes), y.tolist())), mean_rho=r_mean, S_needed={})
        for N in (16, 32, 64):
            sd = float(np.sqrt(c @ np.array([1, 1 / N, 1 / N ** 2])))
            for corr_ in (0.0, 0.5, 0.9):
                sdd = sd * np.sqrt(2 * (1 - corr_))
                row["S_needed"][f"N={N},corr={corr_}"] = float(np.ceil((z * sdd / (0.15 * max(abs(r_mean), 1e-9))) ** 2))
        ss[name] = row
    out["sample_size_15pct_gain"] = ss
    out["sample_size_note"] = ("one-sided 5%, power 80%, paired states; gain defined relative to the mean cross-fitted rho of the comparator; "
                               "variance extrapolated from a nonnegative fit var(N) = a + b/N + c/N^2 over subsamples N<=16; corr is the assumed "
                               "correlation of the map and linear estimates across states")

    # ---------------- (5) rho_NS (D-019): multi-continuation states of both splits
    ns = {}
    for s in D:
        m = D[s].multi
        g1, g2 = Graw[s][m, :n_est, 0, :].transpose(0, 2, 1), Graw[s][m, :n_est, 1, :].transpose(0, 2, 1)   # [Sm, Q, n]
        epm = D[s].ep[m]
        n = g1.shape[-1]
        c1, c2 = g1 - g1.mean(-1, keepdims=True), g2 - g2.mean(-1, keepdims=True)
        vx = (c1 * c2).sum(-1) / (n - 1); vt = 0.5 * ((c1 ** 2).sum(-1) + (c2 ** 2).sum(-1)) / (n - 1)
        raw = 0.5 * (ns_plugin(g1) + ns_plugin(g2))
        avg = ns_plugin(0.5 * (g1 + g2))
        cross = 0.5 * (ns_cross(g1, g2) ** 2 + ns_cross(g2, g1) ** 2)             # on Var(G)-numerator scale
        lin = multi_split_energy(x_est[s][m], est[s][m], None, 0)                  # [Sm, Q] cross-fitted linear energy (k = D)
        ok = vt > 1e-9
        rows = {}
        for qi, q in enumerate(ids):
            sel = ok[:, qi]
            if sel.sum() < 3:
                rows[q] = None; continue
            f = lambda z: z[:, 0].mean() / max(z[:, 1].mean(), 1e-12)
            rows[q] = dict(
                span=spans[q], n_states=int(sel.sum()),
                rho_NS_plugin_rawG_mean=ci(raw[sel, qi], epm[sel]),
                rho_NS_plugin_avg2cont_mean=ci(avg[sel, qi], epm[sel]),
                ceiling_cross_cont_on_varG_scale=ci(np.stack([cross[sel, qi], vt[sel, qi]], 1), epm[sel], f),
                measured_linear_k_D_energy_over_varG=ci(np.stack([lin[sel, qi], vt[sel, qi]], 1), epm[sel], f),
                signal_fraction_Vx_over_VarG=ci(np.stack([vx[sel, qi], vt[sel, qi]], 1), epm[sel], f))
        ns[s] = rows
    out["rho_NS"] = ns
    out["rho_NS_synthetic_bias_n16"] = synthetic_ns_bias(n=n_est)

    # ---------------- (6) map-fitting pipeline check (NOT a go/no-go result)
    if not a.skip_fit:
        from reframe.experiments.source_fit import FitConfig, GroupData, ResidualAffineMap, fit_map, make_map, random_matched_map, rms_angle
        tr_ids = reg.ids(task, "train")
        trD, Wt, _ = load_source(root, "fit", "train", gamma, tcfg, reg, tr_ids)
        blt = fit_baseline(root, splits["baseline"], gamma, max_episode_steps(cfg["ckpt"]), tcfg, ())
        adv_t = advantages(trD, Wt, blt)
        bt = adv_t[:, :n_est, 0, :]
        vt_ = normalizer(adv_t[:, n_est:, 0, :])
        tr = GroupData(torch.as_tensor(x_est["fit"], dtype=torch.float32), torch.as_tensor(bt, dtype=torch.float32),
                       torch.as_tensor(vt_, dtype=torch.float32), D["fit"].ep)
        va = GroupData(torch.as_tensor(x_est["validation"], dtype=torch.float32), torch.as_tensor(est["validation"], dtype=torch.float32),
                       torch.as_tensor(v_b2["validation"], dtype=torch.float32), D["validation"].ep)
        fc = FitConfig(eps=eps, seed=0)
        U = Us["U_R"]
        fits = {}
        for kind in ("identity", "small_random", "residual"):
            T, r = fit_map(tr, va, U, fc, kind=kind, device=a.device)
            fits[kind] = dict(best_update=r.best_update, best_val_rho=r.best_val, step0=r.step0, map_hash=r.map_hash, rms_angle=r.rms_angle,
                              wall_s=r.wall_s, history_val=[(h["update"], h["val_rho"]) for h in r.history])
            if kind == "identity":
                Tr = random_matched_map(28, max(r.rms_angle, 1e-3), seed=1)
                from reframe.experiments.source_fit import evaluate
                fits["random_matched_nonlinear"] = dict(val_rho=evaluate(Tr, va, torch.as_tensor(U, dtype=torch.float32), fc),
                                                       rms_angle=rms_angle(Tr, 28), target_rms=r.rms_angle)
        fits["val_rho_identity_map_T0"] = fits["identity"]["step0"]["val_rho"]
        fits["LABEL"] = "pipeline check on pilot data; not a go/no-go result"
        out["map_fit_pipeline_check"] = fits
    out["wall_s"] = time.time() - t_start
    (root / "analysis").mkdir(exist_ok=True)
    (root / "analysis" / "pilot_analysis.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
