"""The registered analyses. Every number in the paper comes from ``summary``.

The replicate is the unit of analysis. Inputs are the packed runs (results/*.jsonl.gz) and the packed scores (results/scores.json).
"""
from __future__ import annotations

import itertools

import numpy as np

from .grasps import well_placed
from .objectives import OBJECTIVES
from .phases import PHASES
from .results import curve, eval_rate, sign_flip_p, t_interval

CAN, CAN8, SQUARE = "can_dppo_e5000", "can_dppo_e8000", "square_dsrl_td100_e3000"
CONDITIONS = [(CAN, "success"), (CAN, "fast"), (CAN, "precise"), (SQUARE, "success"), (SQUARE, "fast")]
MAIN = [(CAN, "success"), (SQUARE, "success")]
PAIRS = [("phase_k8", "shuffled_k8"), ("phase_k8", "pss_style"), ("randphase_k8", "phase_k8"), ("pss_style", "random_k8"), ("pss_style_x4", "random_k8_x4"),
         ("everywhere_phase", "everywhere"), ("everywhere_phase_x4", "everywhere_x4"), ("selected_n100", "everywhere_n100"), ("selected_n300", "everywhere_n300"),
         ("selected_n100_x4", "everywhere_n100_x4"), ("selected_n300_x4", "everywhere_n300_x4"),
         ("best_n100", "everywhere_n100"), ("best_n300", "everywhere_n300"), ("best_n100_x4", "everywhere_n100_x4"), ("best_n300_x4", "everywhere_n300_x4")]                 # compared in the text
LABEL = {(CAN, "success"): "can_success", (CAN, "fast"): "can_fast", (CAN, "precise"): "can_precise", (SQUARE, "success"): "square_success",
         (SQUARE, "fast"): "square_fast", (CAN8, "precise"): "can8_precise", (CAN8, "success"): "can8_success"}
RULES = ("score", "share", "divergence", "failure", "time", "response")      # ways to choose a phase before adaptation


def index(records) -> dict:
    return {(r["ckpt"], r["objective"], r["method"], r["seed"]): r for r in records}


def relabel(frozen: dict, objective: str) -> np.ndarray:
    """Outcomes of the frozen policy's evaluation episodes under any objective: the same episodes, only judged differently."""
    task = frozen["ckpt"].split("_")[0]
    o, e = OBJECTIVES[task][objective], frozen["eval"]
    ok = np.array(e["success"], bool) & (np.array(e["length"]) <= o.max_steps)
    if o.kind == "centered":
        ok &= np.array(e["goal_dist"]) < o.tol
    return ok.astype(float)


def last(r, key) -> np.ndarray:
    s = np.array(r["eval"]["steps"])
    return np.array(r["eval"][key], float)[s == s.max()]


def describe(x) -> dict:
    """Mean and 95% t interval over replicates, and the replicate values."""
    m, lo, hi = t_interval(x)
    return dict(mean=float(m), lo=float(lo), hi=float(hi), values=[round(float(v), 5) for v in x])


def compare(a, b) -> dict:
    """Paired difference a - b over replicates."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return dict(**describe(d), p=sign_flip_p(d), wins=int((d > 0).sum()), n=len(d))


def spearman(x, y) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(x, y).statistic)


def predictor(scores: dict, rule: str) -> np.ndarray:
    return np.array(dict(score=scores["steering"]["score"], share=scores["main"]["share"], time=scores["time"], response=scores["response"],
                         failure=scores["failure"], divergence=scores["divergence"])[rule])


def gains(ix, cond, methods, reps) -> np.ndarray:
    """Success minus the frozen policy's success on the same episodes: [replicate, method]."""
    c, o = cond
    return np.array([[eval_rate(ix[c, o, m, r]) - relabel(ix[c, "success", "frozen", r], o).mean() for m in methods] for r in reps])


def prediction(ix, scores, conds, reps) -> dict:
    """P1 and its alternatives: gain of the phase that a rule picks, minus the mean gain of the other three phases."""
    G = {k: gains(ix, k, PHASES, reps) for k in conds}
    out = dict(phase_gain={LABEL[k]: {p: describe(g[:, i]) for i, p in enumerate(PHASES)} for k, g in G.items()}, rules={}, picks={})

    def measure(pick):                                     # pick[k]: chosen phase per replicate
        adv = {k: np.array([g[r, pick[k][r]] - np.delete(g[r], pick[k][r]).mean() for r in range(len(reps))]) for k, g in G.items()}
        gain = {k: g[np.arange(len(reps)), pick[k]] for k, g in G.items()}
        return dict(advantage=describe(np.mean(list(adv.values()), 0)), gain=describe(np.mean(list(gain.values()), 0)),
                    p=sign_flip_p(np.mean(list(adv.values()), 0)),
                    by_condition={LABEL[k]: dict(advantage=describe(adv[k]), gain=describe(gain[k])) for k in conds},
                    best=float(np.mean([pick[k][r] == G[k].mean(0).argmax() for k in conds for r in range(len(reps))])))
    for rule in RULES:
        S = {k: np.array([predictor(scores[LABEL[k]][str(r)], rule) for r in reps]) for k in conds}
        pick = {k: s.argmax(1) for k, s in S.items()}
        out["rules"][rule] = dict(measure(pick), spearman=spearman(np.ravel([S[k].mean(0) for k in conds]), np.ravel([G[k].mean(0) for k in conds])),
                                  spearman_runs=spearman(np.ravel([S[k] for k in conds]), np.ravel([G[k] for k in conds])))
        out["picks"][rule] = {LABEL[k]: [PHASES[i] for i in pick[k]] for k in conds}
        if rule == "score":
            out["score"] = {LABEL[k]: {p: describe(S[k][:, i]) for i, p in enumerate(PHASES)} for k in conds}
    # the best phase, chosen on the other replicates (an unbiased ceiling), and a fixed phase for everything
    loo = {k: np.array([np.delete(g, r, 0).mean(0).argmax() for r in range(len(reps))]) for k, g in G.items()}
    out["rules"]["hindsight"] = measure(loo)
    out["picks"]["hindsight"] = {LABEL[k]: [PHASES[i] for i in v] for k, v in loo.items()}
    for i, p in enumerate(PHASES):
        out["rules"][f"always_{p}"] = measure({k: np.full(len(reps), i) for k in conds})
    for d in out["rules"].values():                        # paired by replicate: gain of the score's phase minus gain of this rule's phase
        d["score_minus"] = compare(out["rules"]["score"]["gain"]["values"], d["gain"]["values"])
    out["any_phase_gain"] = describe(np.mean([g.mean(1) for g in G.values()], 0))
    return out


def trials(ix, picks, conds, reps, sizes=(5, 10, 20, 50, 100)) -> dict:
    """The alternative to a score: train all four actors, try each on the robot for n episodes and keep the best. The choice uses the
    first n evaluation episodes. Gains are measured on the last 100, which the choice has not seen, also for the score's pick."""
    Y = {k: np.array([[last(ix[(*k, p, r)], "objective") for p in PHASES] for r in reps]) for k in conds}            # [replicate, phase, episode]
    base = {k: np.array([relabel(ix[k[0], "success", "frozen", r], k[1])[-100:].mean() for r in reps]) for k in conds}
    test = {k: y[:, :, -100:].mean(2) - base[k][:, None] for k, y in Y.items()}
    rows = np.arange(len(reps))
    out = dict(score=describe(np.mean([test[k][rows, [PHASES.index(p) for p in picks[LABEL[k]]]] for k in conds], 0)))
    for n in sizes:                                        # ties are split evenly: average over all phases with the best success
        w = {k: (m := y[:, :, :n].mean(2)) == m.max(1, keepdims=True) for k, y in Y.items()}
        out[str(n)] = describe(np.mean([(w[k] * test[k]).sum(1) / w[k].sum(1) for k in conds], 0))
    return out


def outcomes(ix, cond, method, reps) -> dict:
    """What an adapted policy does: objective, benchmark success, time and path of successes, and where failed episodes end."""
    c, o = cond
    R = [ix[c, "success" if method == "frozen" else o, method, r] for r in reps]
    ob = [relabel(r, o) if method == "frozen" else last(r, "objective") for r in R]
    ok = [last(r, "success") > 0 for r in R]
    end = [last(r, "final_phase").astype(int) for r in R]
    mean = lambda x, m: float(np.mean(x[m])) if m.any() else np.nan
    phase = [last(dict(eval=dict(steps=r["eval"]["steps"], phase=r["eval_phase"])), "phase") for r in R]                      # [episode, phase] decisions
    lift = [(n[:, 2:].sum(1) > 0) | s for n, s in zip(phase, ok)]                                  # the object left the table
    zone = [(n[:, 3] > 0) | s for n, s in zip(phase, ok)]                                          # and came near the goal
    return dict(objective=describe([y.mean() for y in ob]), success=describe([s.mean() for s in ok]), lifted=describe([x.mean() for x in lift]),
                zone=describe([x.mean() for x in zone]), carried=describe([mean(z, x) for z, x in zip(zone, lift)]), placed=describe([mean(s, z) for s, z in zip(ok, zone)]),
                steps_success=describe([mean(last(r, "length"), s) for r, s in zip(R, ok)]), path_success=describe([mean(last(r, "path"), s) for r, s in zip(R, ok)]),
                dist_success=describe([mean(last(r, "goal_dist"), s) for r, s in zip(R, ok)]),
                decisions_success={p: describe([mean(n[:, i], s) for n, s in zip(phase, ok)]) for i, p in enumerate(PHASES)},
                failures={p: describe([np.mean((e == i) & ~s) for e, s in zip(end, ok)]) for i, p in enumerate(PHASES)})


def sensitivity(scores: dict, conds, reps) -> dict:
    """How often the choice of phase stays the same when the score uses fewer episodes or other phase thresholds."""
    out = {}
    for k in conds:
        d = [scores[LABEL[k]][str(r)] for r in reps]
        pick = [int(np.argmax(x["steering"]["score"])) for x in d]
        out[LABEL[k]] = {g: {v: float(np.mean([int(np.argmax(x[g][v]["steering"])) == p for x, p in zip(d, pick)])) for v in d[0][g]}
                         for g in ("first_episodes", "rule") if all(g in x for x in d)}
    names = {g: list(next(iter(out.values())).get(g, {})) for g in ("first_episodes", "rule")}
    out["mean"] = {g: {v: float(np.mean([out[LABEL[k]][g][v] for k in conds])) for v in vs} for g, vs in names.items()}
    return out


def second_policy(ix, scores, reps, extra=None) -> dict:
    """The same prediction for the stronger Can policy, which was not used in any pilot."""
    k = (CAN8, "precise")
    P = prediction(ix, scores, [k], reps)
    pick = P["picks"]["score"][LABEL[k]]
    cells = {m: outcomes(ix, k, m, reps) for m in ("frozen", "everywhere", *PHASES, *(m for m in ("everywhere_x4", "place_x4") if all((*k, m, r) in ix for r in reps)))}
    sel = [eval_rate(ix[(*k, p, r)]) for p, r in zip(pick, reps)]
    ok = [eval_rate(ix[(*k, p, r)], key="success") for p, r in zip(pick, reps)]
    M = {m: [float(np.mean(v[str(r)])) for r in reps] for m, v in (extra or {}).get("mixed", {}).get(LABEL[k], {}).items() if all(str(r) in v for r in reps)}
    return dict(prediction=P, cells=cells, mixed={m: dict(describe(v), selected_minus=compare(sel, v)) for m, v in M.items()}, selected=dict(objective=describe(sel), success=describe(ok)),
                against={m: compare(sel, c["objective"]["values"]) for m, c in cells.items()})


def offsets(ix, extra, picks, reps) -> dict:
    """Success when the observed object position is wrong by a constant, on the first episodes of the evaluation."""
    out = {}
    for k in MAIN:
        E = extra.get("offset", {}).get(LABEL[k], {})
        if "frozen" not in E:
            continue
        sds = sorted(E["frozen"])
        n = len(E["frozen"][sds[0]][str(reps[0])])
        name = dict(frozen=["frozen"] * len(reps), everywhere=["everywhere"] * len(reps), selected=picks[LABEL[k]])
        clean = {m: [float(last(ix[(*k, q, r)], "success")[:n].mean()) for q, r in zip(v, reps)] for m, v in name.items()}
        rate = {m: {"0": clean[m], **{sd: [float(np.mean(E[q][sd][str(r)])) for q, r in zip(v, reps)] for sd in sds}} for m, v in name.items()}
        out[LABEL[k]] = dict(episodes=n, rate={m: {sd: describe(x) for sd, x in d.items()} for m, d in rate.items()},
                             gain={m: {sd: compare(x, rate["frozen"][sd]) for sd, x in rate[m].items()} for m in ("everywhere", "selected")},
                             selected_minus_everywhere={sd: compare(x, rate["everywhere"][sd]) for sd, x in rate["selected"].items()})
    return out


def mixed(extra, cells, picks, reps) -> dict:
    """Trained actors taken apart and put together, and smaller noise without an actor (exploratory)."""
    out = {}
    for k in CONDITIONS:
        X = extra.get("mixed", {}).get(LABEL[k], {})
        for p in PHASES:                                                                # half the noise in the selected phase was run once, under one name
            same = {str(r): X["half_noise_selected"][str(r)] for r, q in zip(reps, picks[LABEL[k]]) if q == p and str(r) in X.get("half_noise_selected", {})}
            if same or f"half_noise_{p}" in X:
                X = {**X, f"half_noise_{p}": {**X.get(f"half_noise_{p}", {}), **same}}
        E = {m: [float(np.mean(v[str(r)])) for r in reps] for m, v in X.items() if all(str(r) in v for r in reps)}
        ref = {m: cells[LABEL[k]][m]["objective"]["values"] for m in ("frozen", "everywhere", "everywhere_phase", "selected") if m in cells[LABEL[k]]}
        out[LABEL[k]] = {m: dict(describe(v), minus={q: compare(v, w) for q, w in ref.items()}) for m, v in E.items()}
    return out


def repairs(ix, cond, picks, reps) -> dict:
    """Share of the evaluation episodes that steering turns from failure to success (repaired) and from success to failure (broken)."""
    out = {}
    for m, names in dict(selected=picks, everywhere=["everywhere"] * len(reps)).items():
        a = [last(ix[(*cond, n, r)], "success") > 0 for n, r in zip(names, reps)]
        b = [last(ix[(*cond, "frozen", r)], "success") > 0 for r in reps]
        out[m] = dict(repaired=describe([(x & ~y).mean() for x, y in zip(a, b)]), broken=describe([(y & ~x).mean() for x, y in zip(a, b)]))
    return out


def budgets(ix, extra, picks, reps) -> dict:
    """Success against the total number of gradient updates (exploratory). Composed actors count the updates of all four actors."""
    out = {}
    for k in CONDITIONS:
        l, E = LABEL[k], extra.get("mixed", {}).get(LABEL[k], {})
        run = lambda name: [eval_rate(ix[(*k, n, r)]) if (*k, n, r) in ix else np.nan for n, r in zip(name, reps)]
        put = lambda m: [float(np.mean(E[m][str(r)])) if str(r) in E.get(m, {}) else np.nan for r in reps]
        same = lambda m: run([m] * len(reps))
        rate = dict(selected={2500: put("selected_quarter"), 10_000: run(picks[l]), 40_000: run([f"{p}_x4" for p in picks[l]]),
                              160_000: run([f"{p}_x16" for p in picks[l]])},
                    everywhere={2500: same("everywhere_quarter"), 10_000: same("everywhere"), 40_000: same("everywhere_x4"), 160_000: same("everywhere_x16")},
                    **{m: {10_000: same(m), 40_000: same(f"{m}_x4")} for m in ("dsrl_style", "pss_style", "random_k8")},
                    composed={10_000: put("composed_quarter"), 40_000: put("composed")})
        rate = {m: {str(n): v for n, v in d.items() if not np.isnan(v).any()} for m, d in rate.items()}
        out[l] = dict(rate={m: {n: describe(v) for n, v in d.items()} for m, d in rate.items()},
                      minus_everywhere={m: {n: compare(v, rate["everywhere"][n]) for n, v in d.items() if n in rate["everywhere"]} for m, d in rate.items() if m != "everywhere"},
                      more={m: compare(d["40000"], d["10000"]) for m, d in rate.items() if {"10000", "40000"} <= set(d)})
        phases = {p: same(f"{p}_x4") for p in PHASES}                      # does the best phase depend on the budget?
        if not np.isnan(list(phases.values())).any():
            pick = [PHASES.index(p) for p in picks[l]]
            Y = np.array([phases[p] for p in PHASES])
            out[l]["phases"] = {p: describe(v) for p, v in phases.items()}
            out[l]["advantage"] = describe([Y[i, r] - np.delete(Y[:, r], i).mean() for r, i in enumerate(pick)])
    return out


def grasps(G: dict, picks, reps) -> dict:
    """Where the gripper closes for the first time, in the object's frame [m]: height above the centre of the can, position along the handle of
    the nut. These are the coordinates that separate success and failure of the frozen policy best."""
    out = {}
    for k, (coordinate, axis) in zip(MAIN, (("height", 2), ("along", 0))):
        g = G[k[0].split("_")[0]]
        ok = [str(r) for r in reps if str(r) in g and "frozen" in g[str(r)]["methods"]]
        name = dict(frozen={r: "frozen" for r in ok}, everywhere={r: "everywhere" for r in ok}, selected={r: picks[LABEL[k]][reps.index(int(r))] for r in ok})
        name.update({p: {r: p for r in ok} for p in (*PHASES, "everywhere_x4", "half_noise_selected") if all(p in g[r]["methods"] for r in ok)})
        o = out[LABEL[k]] = dict(replicates=len(ok), coordinate=coordinate, methods={})
        rate = lambda s, w: float(np.mean(s[w])) if w.any() else np.nan
        for m, v in name.items():
            E = [g[r]["methods"][v[r]] for r in ok if v[r] in g[r]["methods"]]
            W = [np.array([well_placed(p, k[0].split("_")[0]) for p in e["point"]]) for e in E]
            Y = [np.array(e["success"], bool) for e in E]
            x = [np.array([p[axis] for p in e["point"] if p is not None]) for e in E]
            o["methods"][m] = dict(values=[v.round(4).tolist() for v in x], mean=describe([v.mean() for v in x]), sd=describe([v.std() for v in x]),
                                   placed=describe([w.mean() for w in W]), success_placed=describe([rate(y, w) for y, w in zip(Y, W)]),
                                   success_not_placed=describe([rate(y, ~w) for y, w in zip(Y, W)]),
                                   closed=describe([np.mean([p is not None for p in e["point"]]) for e in E]), lifted=describe([np.mean(e["lifted"]) for e in E]))
        src = [g[r]["source"][coordinate] for r in ok]
        o["source"] = dict(centre=np.mean([s["centre"] for s in src], 0).tolist(), success=[describe(v) for v in np.transpose([s["success"] for s in src])],
                           lifted=[describe(v) for v in np.transpose([s["lifted"] for s in src])])
    return out


def summary(main: list, scores: dict, online: list = (), reps=(1, 2, 3, 4, 5), extra: dict | None = None, closing: dict | None = None) -> dict:
    ix = index(main)
    for k in MAIN:                                         # best_n<n>: trained on n episodes, in the phase that all episodes select
        for r, n, x in itertools.product(reps, (100, 300), ("", "_x4")):
            d = scores[LABEL[k]][str(r)]
            same = "first_episodes" in d and np.argmax(d["steering"]["score"]) == np.argmax(d["first_episodes"][str(n)]["steering"])
            if same and (*k, f"selected_n{n}{x}", r) in ix:
                ix[(*k, f"best_n{n}{x}", r)] = ix[(*k, f"selected_n{n}{x}", r)]
    methods = lambda k: [m for m in dict.fromkeys(m for _, _, m, _ in ix) if all((*k, m, r) in ix for r in reps)]
    S = dict(replicates=len(reps), runs=sum(bool(r["source_episodes"]) and r["updates"] > 0 for r in [*main, *online]), eval_episodes=int(len(last(main[0], "objective"))), prediction=prediction(ix, scores, CONDITIONS, reps), cells={}, against={})
    for k in CONDITIONS:
        S["cells"][LABEL[k]] = {m: outcomes(ix, k, m, reps) for m in dict.fromkeys(["frozen", *methods(k)])}
    for k in CONDITIONS:                                   # the phase with the highest score against every other method, paired by replicate
        l = LABEL[k]
        pick = S["prediction"]["picks"]["score"][l]
        sel = np.array([eval_rate(ix[(*k, p, r)]) for p, r in zip(pick, reps)])
        parts = [outcomes(ix, k, p, [r]) for p, r in zip(pick, reps)]
        nested = ("failures", "decisions_success")
        S["cells"][l]["selected"] = {q: {p: describe([x[q][p]["values"][0] for x in parts]) for p in PHASES} if q in nested else
                                     describe([x[q]["values"][0] for x in parts]) for q in parts[0]}
        S["against"][l] = {m: compare(sel, c["objective"]["values"]) for m, c in S["cells"][l].items() if m != "selected"}
    S["source_steps"] = {LABEL[k]: float(np.mean([ix[(*k, "everywhere", r)]["source_steps"] for r in reps])) for k in CONDITIONS}
    S["kl"] = {LABEL[k]: {m: np.mean([ix[(*k, m, r)]["kl"] for r in reps], 0).round(3).tolist() for m in methods(k)} for k in CONDITIONS}
    S["trials"] = trials(ix, S["prediction"]["picks"]["score"], CONDITIONS, reps)
    rate = lambda k, m: S["cells"][LABEL[k]][m]["objective"]["values"]
    S["pairs"] = {LABEL[k]: {f"{a}-{b}": compare(rate(k, a), rate(k, b)) for a, b in PAIRS if {a, b} <= set(S["cells"][LABEL[k]])} for k in MAIN}
    S["repair"] = {LABEL[k]: repairs(ix, k, S["prediction"]["picks"]["score"][LABEL[k]], reps) for k in MAIN}
    ev = [compare(S["cells"][LABEL[k]]["selected"]["objective"]["values"], S["cells"][LABEL[k]]["everywhere"]["objective"]["values"])["values"] for k in CONDITIONS]
    S["additivity"] = {LABEL[k]: dict(sum=describe(gains(ix, k, PHASES, reps).sum(1)), everywhere=describe(gains(ix, k, ["everywhere"], reps)[:, 0]),
                                      everywhere_phase=describe(gains(ix, k, ["everywhere_phase"], reps)[:, 0]) if "everywhere_phase" in methods(k) else None)
                       for k in CONDITIONS}                # do the gains of the four phases add up when all are steered at once?
    S["selected_minus_everywhere_all"] = describe(np.mean(ev, 0))
    if all("first_episodes" in scores[LABEL[k]][str(r)] for k in CONDITIONS for r in reps):
        S["sensitivity"] = sensitivity(scores, CONDITIONS, reps)
    if LABEL[CAN8, "precise"] in scores:
        S["second_policy"] = second_policy(ix, scores, reps, extra)
    if extra:
        S["runs"] += sum(4 * len(ms.get("composed_quarter", {})) for ms in extra.get("mixed", {}).values())     # four actors each, kept only as one evaluation
        S["offsets"] = offsets(ix, extra, S["prediction"]["picks"]["score"], reps)
        S["mixed"] = mixed(extra, S["cells"], S["prediction"]["picks"]["score"], reps)
        S["budget"] = budgets(ix, extra, S["prediction"]["picks"]["score"], reps)
    if closing:
        S["grasps"] = grasps(closing, S["prediction"]["picks"]["score"], reps)
    if online:
        jx = index(online)
        S["online"] = {}
        for k in MAIN:
            ms = [m for m in dict.fromkeys(r["method"] for r in online) if all((*k, m, r) in jx for r in reps)]
            f = lambda q: {m: [q(jx[(*k, m, r)]) for r in reps] for m in ms}
            budget = jx[(*k, ms[0], reps[0])]["budget"]
            w = budget // 6                                # every point of a curve averages the episodes of one sixth of the budget
            g = [w * i for i in range(1, budget // w + 1)]
            C = f(lambda r: curve(r, g, w))
            start, end = {m: S["cells"][LABEL[k]].get(m, S["cells"][LABEL[k]]["frozen"])["objective"]["values"] for m in ms}, f(eval_rate)
            auc = {m: [float(np.nanmean(y)) for y in v] for m, v in C.items()}             # area under the learning curve
            S["online"][LABEL[k]] = dict(
                final={m: describe(v) for m, v in end.items()}, auc={m: describe(v) for m, v in auc.items()},
                improvement={m: compare(end[m], start[m]) for m in ms}, against={m: compare(end["selected"], end[m]) for m in ms if m != "selected"},
                against_auc={m: compare(auc["selected"], auc[m]) for m in ms if m != "selected"},
                curves=dict(steps=g, **{m: [np.round(y, 4).tolist() for y in v] for m, v in C.items()}),
                episodes={m: float(np.mean([len(jx[(*k, m, r)]["train"]["steps"]) for r in reps])) for m in ms})
    return S
