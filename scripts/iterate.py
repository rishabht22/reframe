#!/usr/bin/env python3
"""Iterative noise steering with reuse of all rollouts.  Method "shift": a Gaussian controller (reframe/luck/iterate.py); method "select": a critic chooses among action candidates (reframe/luck/select.py).

    python scripts/iterate.py configs/phase3/<name>.json run [--workers 4] [--policies ...] [--settings ...]
    python scripts/iterate.py configs/phase3/<name>.json test [--workers 4]        # the final controllers on new initial states

Iteration k: collect ``rollouts`` rollouts with the current controller (or, with ``steps``, as many as give about that number of simulator steps; ``rollouts`` is then the number for the first iteration), estimate the efficiency of the next change by cross-validation over these rollouts (all older ones are always used for fitting),
write down the predicted score, fit the change on everything, and scale it to ``nats`` (at most).  With ``guard``, the controller stays as it is when the cross-validated efficiency is not positive; the rollouts are kept.  With ``per_r2`` = k the change has
c = k (R2 - 1 / N) v nats, at least 0 and at most ``nats``: R2 is that efficiency, measured with N rollouts, 1 / N its average without any signal, and v = Var(y) / Var(y of the frozen policy), at most 1.  This maximises
the gain of the law, sqrt(2 c R2 Var(y)), minus a fixed amount per nat, sd / sqrt(2 k) with the standard deviation sd of the frozen policy's outcome.  With ``precise``, the correlation of critic and outcome is estimated decision by decision: E sum_t A_t (what the rollout still earned after decision t, minus the value of its state) = Cov(y, sum_t A_t), because A_t has mean
zero given everything before it.  The advantage estimate with the factor 0.95 takes the place of the bracket.  This has a much smaller standard error e than the correlation over whole rollouts, and e^2 takes the place of 1 / N.
With ``pool`` = m, R2 is the square of the average correlation of the newest m iterations and N the number of their rollouts.  With ``pool`` = "controller", only iterations of the
same controller are averaged: as long as the evidence does not justify a step, the controller stays and its evidence adds up.  With ``certain``, a step on a task with a success rate is never larger than the budget at which the law predicts
success in every rollout.  With ``fade``, a nat of distance from the frozen policy must bring the same smallest gain b = sd / sqrt(2 k): the change is lambda (A - b Phi), where Phi is the log-ratio of the current controller and the frozen policy, so the
critics of earlier iterations fade by the factor 1 - lambda b.  With ``along``, the efficiency is measured for this direction, A - b Phi, and not for the critic A alone.  ``total``: the run ends when its rollouts for training have used this many simulator steps (``iterations`` is then only an upper limit).  ``first_steps``: at most this many steps for the first iteration, if every
episode took the full time limit.  The controller at the end is also saved as controller_final.pt.
With ``mix`` in ``learner``, nothing is chosen: every network of the critic learns from its own factor of the advantage estimate.
``undo``: the rollouts of an iteration also measure its controller.  If its score is lower than that of the best controller so far by more than two standard errors of the difference, the run goes back to that controller.  The rollouts are kept.
``deploy``: {"noise": [1.0, 0.7], "steps": m}: the rollouts for training need the full noise to explore, the finished controller does not.  Both noise scales are tried on the same initial states with about m simulator steps in total,
which count as part of ``total``, and the better one is saved in controller_final.pt.
Every iteration is saved, so a stopped run continues where it was.
Results: results/<name>/<policy>__<setting>__s<seed>.json, and results/<name>_test/ for the test.
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np  # noqa: E402
from path import spread, table  # noqa: E402


def certain(p, r2):
    """The budget at which the law predicts success in every rollout: p + sqrt(2 c r2 p (1 - p)) = 1.  A larger step cannot be justified by the law."""
    return (1 - p) / (2 * p * r2) if r2 > 0 and p > 0 else float("inf")


def rollouts(s, policy, hist, limit):
    """Number of rollouts of the next iteration."""
    if not hist:
        return min(s["rollouts"], int(s["first_steps"] // limit)) if "first_steps" in s else s["rollouts"]
    return int(np.ceil(s["steps"] * hist[-1]["rollouts"] / hist[-1]["steps"])) if "steps" in s else s["rollouts"]


def finished(s, hist):
    """Whether the next iteration is the last one, which only evaluates."""
    return len(hist) >= s["iterations"] or ("total" in s and sum(h["steps"] for h in hist) >= s["total"] - s.get("deploy", {}).get("steps", 0))


def earlier(s, hist, controller):
    """The earlier iterations whose efficiency is averaged with the newest one: the last ``pool`` - 1, or with ``pool`` = "controller" all that ran the same controller."""
    if s.get("pool") == "controller":
        return [g for g in hist if g["id"] == controller and "r2s" in g]
    return [g for g in hist[len(hist) + 1 - s.get("pool", 1):] if "r2s" in g]


def worse(hist, h):
    """With ``undo``: the controller to go back to, or None.  ``h["id"]`` is the iteration in which a controller was used first; all rollouts of the same controller count together."""
    n, y, v = ({} for _ in range(3))
    for q in [*hist, h]:
        k = q["id"]
        n[k], y[k], v[k] = n.get(k, 0) + q["rollouts"], y.get(k, 0.0) + q["rollouts"] * q["score"], v.get(k, 0.0) + (q["rollouts"] * q["se"]) ** 2
    best = max(n, key=lambda k: y[k] / n[k])
    drop = lambda k: y[best] / n[best] - y[k] / n[k]  # noqa: E731
    k = h["id"]
    return best if drop(k) > 2 * (v[k] / n[k] ** 2 + v[best] / n[best] ** 2) ** 0.5 else None


def deployment(s, policy, seed, state, h, workers):
    """Scores of the finished controller for every noise scale on the same new initial states; the scale with the highest score is the choice."""
    N, out = max(1, round(s["deploy"]["steps"] / len(s["deploy"]["noise"]) * h["rollouts"] / h["steps"])), []
    for v in s["deploy"]["noise"]:
        res = spread(block, [(policy, seed * 100 + 99, b, str(state), False, v) for b in np.array_split(np.arange(N), 4 * workers)], workers)
        rows = [r for part, _ in res for r in part]
        out.append(dict(noise=v, rollouts=N, score=float(np.mean([r["score"] for r in rows])), steps=int(sum(r["length"] for r in rows))))
    return out, max(out, key=lambda r: r["score"])["noise"]


def budget(s, r2, n, variance, noise=None, score=None):
    """Nats of the next change, from its cross-validated efficiency with ``n`` rollouts and the variance of their outcome relative to that of the frozen policy.  ``noise``: average of the estimate without any signal, 1 / n for the
    squared correlation over n rollouts.  ``score``: success rate, None for returns."""
    if "per_r2" in s:
        r2 = max(r2 - (1 / n if noise is None else noise), 0.0)
        limit = certain(score, r2) if s.get("certain") and score is not None else float("inf")
        return min(s["nats"], s["per_r2"] * r2 * min(variance, 1.0), limit)
    return 0.0 if s.get("guard") and r2 <= 0 else s["nats"]


def pooled_efficiency(hist, r2, n, factor, factors):
    """(R2, number of rollouts) from ``hist``, the iterations before this one, and this one: the correlations of critic and outcome are averaged, weighted with the numbers of rollouts, and the average is squared with its sign.
    An iteration that tried several advantage estimates counts with the correlation of the estimate ``factor``."""
    q = [(h["r2s"][factors.index(factor)] if len(h["r2s"]) == len(factors) else h["r2"], h["rollouts"]) for h in hist] + [(r2, n)]
    r2, n = np.array([a for a, _ in q]), np.array([b for _, b in q])
    r = np.average(np.sign(r2) * np.abs(r2) ** 0.5, weights=n)
    return float(np.sign(r) * r * r), int(n.sum())


def pooled_correlation(hist, r, e, n, factor, factors):
    """(signed R2, its noise) with ``precise``: weighted average of the correlations as above, and the square of its standard error."""
    pick = lambda v: v[factors.index(factor)] if len(v) == len(factors) else v[0]  # noqa: E731
    q = np.array([(pick(h["r"]), pick(h["r_se"]), h["rollouts"]) for h in hist] + [(r, e, n)], float)
    w = q[:, 2] / q[:, 2].sum()
    m = float((w * q[:, 0]).sum())
    return float(np.sign(m) * m * m), float((w ** 2 * q[:, 1] ** 2).sum())


def block(a):
    """Some rollouts with a saved controller."""
    import torch

    from reframe.fastsim import rollout as ro
    policy, seed, episodes, state, keep, *noise = a
    gen, sim = ro.make(policy, 8)
    rule = torch.load(state, weights_only=False)
    if noise:
        rule.spread = noise[0]
    rule.gen, rule.spent, rule.kept = gen, 0.0, {}
    rows = ro.run_episodes(gen, sim, seed, episodes, rule, record=True)
    if keep:
        for r in rows:
            q = [rule.kept[e.astype(np.float32).tobytes()] for e in r["fresh"]]
            r["candidates"], r["p"], r["choice"] = (np.stack([v[i] for v in q]) for i in range(3))
        return [{k: r[k] for k in ("episode", "score", "success", "length", "obs", "noise", "reward", "fresh", "candidates", "p", "choice")} for r in rows], rule.spent
    return [{k: r[k] for k in ("episode", "score", "success", "length", "obs", "noise", "reward", "fresh")} for r in rows], rule.spent


def fitted(a):
    """The next change, fitted without fold ``k`` of the newest rollouts (None: on everything)."""
    import torch

    from reframe.generators.registry import load_generator
    from reframe.luck import iterate as it
    torch.set_num_threads(1)
    policy, folder, q, settings, seed, k, K = a
    c, gen = it.Settings(**settings), load_generator(policy)
    he = gen.spec.execute
    first = 0 if c.reuse else q
    states = [torch.load(f"{folder}/controller_{j:02d}.pt", weights_only=False) for j in range(first, q + 1)]
    for s in states:
        s.gen = gen
    d = it.Rollouts([dict(np.load(f"{folder}/rollouts_{j:02d}.npz")) for j in range(first, q + 1)], states[-1].state, states[-1].horizon, he)
    d.behaviour(states)
    new = np.arange(d.episodes - d.sizes[-1], d.episodes)
    if k is None:
        net = it.fit(d, states[-1], c, seed)
        w = d.current(states[-1], c)[1]
        return net, it.scores(d, net, c, new)[1], float(w.sum() ** 2 / (w ** 2).sum() / (d.iteration == d.new).sum())
    out = new[np.arange(len(new)) % K == k]
    Z, var = it.scores(d, it.fit(d, states[-1], c, seed, out=out), c, out)
    return Z / np.sqrt(var)


def valued(a):
    """For ``precise``: writes the advantage estimate (factor 0.95) of the newest decisions.  Every rollout is valued by networks that were trained without it."""
    import torch

    from reframe.generators.registry import load_generator
    from reframe.luck import select as se
    from reframe.luck.value import gae
    torch.set_num_threads(1)
    policy, folder, q, settings, seed = a
    c, gen = se.Settings(**settings), load_generator(policy)
    now = torch.load(f"{folder}/controller_{q:02d}.pt", weights_only=False)
    now.gen = gen
    d = se.Rollouts([dict(np.load(f"{folder}/rollouts_{j:02d}.npz")) for j in range(q + 1)], now, gen.spec.execute)
    V = se.values(d, c, seed)
    np.save(f"{folder}/advantage.npy", gae(V, d.reward, d.end == np.arange(len(d.row)), 0.95)[d.iteration == q])


def selected(a):
    """The same for the method "select".  With fold ``k``: for every factor of the advantage estimate the standardised scores of the fold's rollouts, and with ``precise`` the sums of score times advantage (``pull``: of the direction critic - pull x log-ratio, not of the critic); without a fold: critic for the
    given factor, its weight in the controller, and the factor for the weights of all earlier critics (below one only with ``pull``: the smallest gain per nat of distance from the frozen policy)."""
    import torch

    from reframe.generators.registry import load_generator
    from reframe.luck import select as se
    torch.set_num_threads(1)
    policy, folder, q, settings, seed, k, K, nats, factors, precise, pull = a
    c, gen = se.Settings(**settings), load_generator(policy)
    he, now = gen.spec.execute, torch.load(f"{folder}/controller_{q:02d}.pt", weights_only=False)
    now.gen = gen
    d = se.Rollouts([dict(np.load(f"{folder}/rollouts_{j:02d}.npz")) for j in range(q + 1)], now, he)
    new = np.arange(d.episodes - d.sizes[-1], d.episodes)
    out = None if k is None else new[np.arange(len(new)) % K == k]
    nets = se.fit(d, now, c, seed, factors, out=out, init=now.newest(c.members) if c.keep_critic else None)          # that critic has not seen the new rollouts
    f, i = np.load(f"{folder}/candidates.npz"), np.flatnonzero(d.iteration == q)
    use = np.ones(len(i), bool) if k is None else np.isin(d.row[i], out)
    p, choice, x = f["p"][use], f["choice"][use], now.candidates(np.load(f"{folder}/rollouts_{q:02d}.npz")["fresh"][use], d.S[i[use]])[0]
    assert np.abs(x[np.arange(len(x)), choice] - d.x[i[use]]).max() < 1e-4, "the candidates do not belong to these rollouts"
    Zs, Cs, adv = [], [], np.load(f"{folder}/advantage.npy")[use] if precise else None
    for net in nets:
        A = se.direction(net, now, d.S[i[use]], f["a"][use], x, p, pull) if k is not None and pull else se.judged(net, now, d.S[i[use]], f["a"][use], x, p)
        if k is None:
            if pull:
                B, shift = se.pulled(net, now, d.S[i], f["a"], x, p, pull)
                lam = min(se.step_size(B, p, len(new), nats, shift), 1 / pull)
                return net, lam * net.scale, 1 - lam * pull
            if now.shift:
                B, shift = se.parts(net, now, d.S[i], f["a"], x, p)
                return net, se.step_size(B, p, len(new), nats, shift), 1.0
            return net, se.step_size(A, p, len(new), nats), 1.0
        r, s, A = np.searchsorted(out, d.row[i[use]]), np.sqrt((p * A ** 2).sum() / len(out)), A[np.arange(len(A)), choice]
        Zs.append(np.bincount(r, A, minlength=len(out)) / s)
        Cs.append(np.bincount(r, A * adv, minlength=len(out)) / s if precise else np.zeros(len(out)))
    return np.stack([Zs, Cs])


def run(cfg, policy, setting, seed, workers):
    import torch

    from reframe.generators.registry import load_generator, max_episode_steps
    from reframe.luck.iterate import Steering
    from reframe.luck.select import Selector
    from reframe.luck.select import Settings as Selection
    from reframe.luck.law import efficiency, predicted, predicted_score
    s = {**cfg["common"], **cfg["settings"][setting]}
    name = f"{policy}__{setting}__s{seed}"
    out, folder = ROOT / "results" / cfg["name"] / f"{name}.json", ROOT / "artifacts/phase3" / cfg["name"] / name
    if out.exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    K, Q, nats, t0, select = s["folds"], s["iterations"], s["nats"], time.time(), s.get("method") == "select"
    log = folder / "history.json"
    hist = json.loads(log.read_text()) if log.exists() else []
    if not hist:
        T = max_episode_steps(policy)
        c = Selection(**s["learner"]) if select else None
        torch.save(Selector(T, c.candidates, shift=c.shift) if select else Steering(T), folder / "controller_00.pt")
    for q in range(len(hist), Q + 1):
        state, last = folder / f"controller_{q:02d}.pt", finished(s, hist)
        N = rollouts(s, policy, hist, max_episode_steps(policy))
        res = spread(block, [(policy, seed * 100 + q, b, str(state), select and not last) for b in np.array_split(np.arange(N), 4 * workers)], workers)
        rows = [r for part, _ in res for r in part]
        y = np.array([r["score"] for r in rows], float)
        binary = bool(np.isin(y, (0, 1)).all())
        h = dict(iteration=q, rollouts=N, score=float(y.mean()), sd=float(y.std()), se=float(y.std(ddof=1) / np.sqrt(N)), nats=sum(z for _, z in res) / N, steps=int(sum(r["length"] for r in rows)), binary=binary)
        h["id"] = 0 if not hist else hist[-1].get("next", q)
        back = worse(hist, h) if s.get("undo") else None
        if back is not None:
            h["undone"] = True
        if not last:
            d = table(rows) | dict(noise=np.concatenate([r["noise"] for r in rows]).astype(np.float32), fresh=np.concatenate([r["fresh"] for r in rows]).astype(np.float32))
            if select:
                c = {k: np.concatenate([r[j] for r in rows]) for k, j in (("a", "candidates"), ("p", "p"), ("choice", "choice"))}
                d["action"] = c["a"][np.arange(len(c["a"])), c["choice"]]
                np.savez(folder / "candidates.npz", **c)
                if q == 0:
                    st = torch.load(state, weights_only=False)
                    st.gen = load_generator(policy)
                    st.standardise(d["obs"], d["step"] * st.gen.spec.execute, d["action"].astype(np.float32))
                    torch.save(st, state)
            np.savez(folder / f"rollouts_{q:02d}.npz", **d)
            if back is not None:
                h |= dict(next=back, predicted=float(np.average([g["score"] for g in hist if g["id"] == back], weights=[g["rollouts"] for g in hist if g["id"] == back])), budget=0.0)
        if not last and back is None:
            job = lambda k, *more: (policy, str(folder), q, s["learner"], seed * 1000 + q, k, K, *more)  # noqa: E731
            if select:
                c = Selection(**s["learner"])
                factors = ["mix"] if c.mix else [hist[-1]["factor"]] if q >= c.choose else list(c.gae)
                precise, start = bool(s.get("precise")), (hist or [h])[0]
                if precise:
                    spread(valued, [(policy, str(folder), q, s["learner"], seed * 1000 + q)], 1)
                pull = (start["sd"] if binary else 1.0) / (2 * s["per_r2"]) ** 0.5 if s.get("fade") else 0.0       # in the unit of the critic
                res = spread(selected, [job(k, nats, factors, precise, pull if s.get("along") else 0.0) for k in range(K)], workers)
                Zs, Cs = np.empty((2, len(factors), N))
                for k in range(K):
                    Zs[:, np.arange(N) % K == k], Cs[:, np.arange(N) % K == k] = res[k]
                r2s, past = [efficiency(y, Z)[0] for Z in Zs], earlier(s, hist, h["id"])
                if precise:
                    sd = max(h["sd"], 1e-9) / (1.0 if binary else start["sd"])          # the advantages are in units of the first standard deviation
                    h["r"], h["r_se"] = [(v / sd).tolist() for v in (Cs.mean(1), Cs.std(1) / N ** 0.5)]
                pooled = np.mean([g["r" if precise else "r2s"] for g in hist[: c.choose]] + [h["r"] if precise else r2s], 0) if q < c.choose and not c.mix else r2s
                best = int(np.argmax(pooled))
                Z, h["factor"], h["r2s"], variance = Zs[best], factors[best], r2s, (h["sd"] / start["sd"]) ** 2
                if precise:
                    h["used"], h["noise"] = pooled_correlation(past, h["r"][best], h["r_se"][best], N, factors[best], list(c.gae))
                    nats = h["budget"] = budget(s, h["used"], N, variance, h["noise"], h["score"] if binary else None)
                else:
                    h["used"], n_used = pooled_efficiency(past, r2s[best], N, factors[best], list(c.gae))
                    nats = h["budget"] = budget(s, h["used"], n_used, variance, score=h["score"] if binary else None)
                net, var, keep = spread(selected, [job(None, nats, [factors[best]], False, pull)], 1)[0] if nats > 0 else (None, 0.0, 1.0)
                h["step"], h["keep"] = float(var), float(keep)
            else:
                res = spread(fitted, [job(k) for k in [None, *range(K)]], workers)
                net, var, h["usable"] = res[0]
                Z = np.empty(N)
                for k in range(K):
                    Z[np.arange(N) % K == k] = res[1 + k]
            r2, ci = efficiency(y, Z)
            told = h.get("used", r2)
            h |= dict(r2=r2, ci=ci, predicted=predicted(y.mean(), told, nats) if binary else predicted_score(y.mean(), y.var(), told, nats))
            st = torch.load(state, weights_only=False)
            h["next"] = h["id"] if select and net is None else q + 1
            if select:
                if net is not None:
                    st.add(net, var, keep)                          # here "var" is the step size
            else:
                st.parts.append((net, float(np.sqrt(2 * nats / var))))
            st.spent = 0.0
            tmp = folder / f"next.{os.getpid()}.tmp"
            torch.save(st, tmp)
            os.replace(tmp, folder / f"controller_{q + 1:02d}.pt")
        elif not last:
            shutil.copy(folder / f"controller_{back:02d}.pt", folder / f"controller_{q + 1:02d}.pt")
        hist.append(h)
        tmp = folder / f"history.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(hist))
        os.replace(tmp, log)                                        # last, because it marks the iteration as finished
        print(f"{name} iteration {q}: score {h['score']:.3f} ± {h['se']:.3f}, {h['nats']:.1f} nats" + (f", efficiency {h['r2']:.4f}, predicts {h['predicted']:.3f}" if "r2" in h else "") + (f", factor {h['factor']}" if "factor" in h else "") + (f", next change {h['budget']:.1f} nats" if "budget" in h else "") + (f", back to controller {back}" if back is not None else "")
              + f"  [{(time.time() - t0) / 60:.0f} min]", flush=True)
        if last:
            state = state if back is None else folder / f"controller_{back:02d}.pt"
            shutil.copy(state, folder / "controller_final.pt")
            break
    choice = {}
    if "deploy" in s:
        trials, best = deployment(s, policy, seed, state, hist[-1], workers)
        st = torch.load(state, weights_only=False)
        st.spread, choice = best, dict(deployment=trials, noise=best)
        torch.save(st, folder / "controller_final.pt")
        print(f"{name}: noise scale {best}:", ", ".join(f"{t['noise']}: {t['score']:.3f}" for t in trials), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(policy=policy, setting=setting, seed=seed, **s, **choice, history=hist), indent=1))


def test(cfg, policy, setting, seed, workers):
    """The final controller on the initial states (and the fresh noise) of ``reference``: {"seed", "rollouts"}."""
    name, ref = f"{policy}__{setting}__s{seed}", cfg["reference"]
    out = ROOT / "results" / f"{cfg['name']}_test" / f"{name}.json"
    if out.exists() or not (ROOT / "results" / cfg["name"] / f"{name}.json").exists():
        return
    folder = ROOT / "artifacts/phase3" / cfg["name"] / name
    state = max(folder.glob("controller_[0-9][0-9].pt"))
    res = spread(block, [(policy, ref["seed"], b, str(state), False) for b in np.array_split(np.arange(ref["rollouts"]), 4 * workers)], workers)
    y = np.array([r["score"] for part, _ in res for r in part], float)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(policy=policy, setting=setting, seed=seed, rollouts=len(y), score=float(y.mean()), se=float(y.std(ddof=1) / len(y) ** 0.5), nats=sum(z for _, z in res) / len(y)), indent=1))
    print(f"{name}: test {y.mean():.3f} ± {y.std() / len(y) ** 0.5:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("stage", choices=("run", "test")); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--policies", nargs="*"); ap.add_argument("--settings", nargs="*"); ap.add_argument("--seeds", nargs="*", type=int)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    for seed in a.seeds or cfg["seeds"]:
        for p in a.policies or cfg["policies"]:
            for s in a.settings or cfg["settings"]:
                (run if a.stage == "run" else test)(cfg, p, s, seed, a.workers)


if __name__ == "__main__":
    main()
