"""Every number and table of the paper, from committed result files.

    python scripts/paper_numbers.py            writes paper/numbers.tex, paper/tables/*.tex and claim_manifest.json

Needs results/stage_y.json (python scripts/stage_y.py) for the registered tests.  Numbers of a stage that is not finished are left out, so the paper does not compile with them.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from law_table import rows, summary  # noqa: E402

from reframe.generators.registry import load_generator  # noqa: E402
from reframe.luck.limits import coin_kl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FAMILY = {"action": "action", "shift": "shift, all", "shift_raw4": "strongest 4", "shift_balanced4": "balanced 4", "shift_gripper4": "gripper 4", "shift_random4": "random 4", "constant": "constant"}
CLAIMS = []
WORDS = "zero one two three four five six seven eight nine ten".split()


def read(p):
    p = ROOT / p
    return json.loads(p.read_text()) if p.exists() else None


def claim(name, value, text, source):
    assert name.isalpha(), name
    CLAIMS.append(dict(id=name, text=text, value=str(value), source=source, command="python scripts/paper_numbers.py", status="verified"))


def pct(v, signed=False):
    return f"{100 * v:+.0f}" if signed else f"{100 * v:.0f}"


def measurements(spec):
    """[(policy, opened, measurement, config)] in the order of the figure."""
    out = []
    for s in spec["measurements"]:
        cfg = read(s["config"])
        out += [(p, s["opened"], m, cfg) for p in cfg["policies"] if (m := read(f"results/{cfg['name']}/{p}.json"))]
    order = list(spec["names"])
    return sorted(out, key=lambda q: order.index(q[0]))


def ceiling(R, draws=20000):
    """Average correlation of predicted and measured gains if every true gain were exactly the predicted one and only the test episodes added noise."""
    x, e = (np.array([r[k] for r in R]) for k in ("predicted_gain", "se"))
    y = x + e * np.random.default_rng(0).standard_normal((draws, len(x)))
    xc, yc = x - x.mean(), y - y.mean(1, keepdims=True)
    return float((yc @ xc / np.sqrt((xc ** 2).sum() * (yc ** 2).sum(1))).mean())


def three(v):
    """Three digits, a real minus sign in LaTeX, and no negative zero."""
    return f"{v:.3f}".replace("-0.000", "0.000").replace("-", "$-$")


def table_policies(M, spec):
    L = []
    for p, opened, m, cfg in M:
        b = max((f for f in m["families"] if f in cfg["deployment"]["families"]), key=lambda f: m["families"][f]["r2"])       # as in the registered H4
        e = m["families"][b]
        half = read(f"results/{cfg['deployment']['name']}/{p}__half_noise.json")
        froz = read(f"results/{cfg['deployment']['name']}/{p}__frozen.json")
        best = read(f"results/{cfg['deployment']['name']}/{p}__{b}__c3.json")
        f = (lambda v: f"{100 * v:.1f}") if m["binary"] else (lambda v: f"{v:,.0f}")
        w = m.get("price") or (read(f"results/x12_check/{p}.json") or {}).get("price")                                     # the opened policies got it later
        price, never = (f"{w['mean']:.2f}", pct(w["starts_never"])) if w and w["mean"] is not None else ("--", "--")
        L.append(" & ".join([spec["names"][p] + ("$^*$" if opened else ""), f(m["score"]), f"{max(m['start_share'], 0):.2f}", price, never, f"{three(e['r2'])} [{three(e['ci'][0])}, {three(e['ci'][1])}]", FAMILY[b]]
                            + [f(q["score"]) if q else "--" for q in (froz, best, half)]) + r" \\")
    return "\n".join([r"\begin{tabular}{lrrrrllrrr}", r"\toprule", r"Policy & Rollouts & Init.\ state & Min.\ KL & Unsolved & Best $R^2$ [95\% CI] & Critic & Frozen & Steered & Half noise \\", r"\midrule", *L, r"\bottomrule", r"\end{tabular}"])


def table_rounds(spec):
    """Score after every round, for the policies used for development (star) and the held-back ones; the control with one large step and PPO with as many simulator steps."""
    P = [(p, name, seed) for name, seed in (("x18_path", 330), ("y7_rounds", 420)) for p in read(f"configs/phase3/{name}.json")["policies"]]
    L, ppo = [], read("results/y9_long_ppo.json")
    for p, name, seed in sorted(P, key=lambda q: list(spec["names"]).index(q[0])):
        q, big = read(f"results/{name}/{p}__s{seed}.json"), read(f"results/{name}_big/{p}__s{seed}.json")
        if not q:
            continue
        R = q["rounds"]
        f = (lambda v: f"{100 * v:.1f}") if R[0]["binary"] else (lambda v: f"{v:,.0f}")
        b = ppo["by_policy"].get(p) if ppo else None
        L.append(" & ".join([spec["names"][p] + ("$^*$" if name[0] == "x" else ""), *(f(h["score"]) for h in R), f"{R[-1]['nats']:.0f}", f(big["score"]) if big else "--", *((f(b[k][0]) for k in ("usual", "large")) if b else ("--", "--"))]) + r" \\")
    n = len(R)
    return "\n".join([rf"\begin{{tabular}}{{l{'r' * n}rrrr}}", r"\toprule", rf" & \multicolumn{{{n}}}{{c}}{{Score after iteration}} & KL, & One step, & \multicolumn{{2}}{{c}}{{PPO, equal steps}} \\",
                      rf"\cmidrule(lr){{2-{n + 1}}}\cmidrule(lr){{{n + 4}-{n + 5}}}", "Policy & " + " & ".join(map(str, range(n))) + r" & final & 18 nats & standard & large batch \\", r"\midrule", *L, r"\bottomrule", r"\end{tabular}"])


def table_main(spec):
    """The main comparison on the nine held-back policies steered in rounds.  Averages over the seeds that exist; the best result of a row is bold."""
    cfg, L = read("configs/phase3/y7_rounds.json"), []
    ppo = read("results/y11_both_seeds.json") or read("results/y9_long_ppo.json")
    for group in ("steer", "leave"):
        for p in sorted(cfg[group], key=list(spec["names"]).index):
            R = [r["rounds"] for r in (read(f"results/y7_rounds/{p}__s420.json"), read(f"results/y10_repeat/{p}__s421.json") if read("results/y10_repeat.json") else None) if r]
            mean = lambda k: float(np.mean([r[k]["score"] for r in R]))  # noqa: E731
            short = [read(f"results/y3_training/{f.name}")["final"] for f in sorted((ROOT / "results/y3_training").glob(f"{p}__*.json"))]
            b = ppo["by_policy"].get(p) if ppo else None
            v = [read(f"results/y2_deploy/{p}__half_noise.json")["score"], mean(1), read(f"results/y7_rounds_big/{p}__s420.json")["score"], float(np.mean(short)) if short else None, b[b["best"]][0] if b else None, mean(-1)]
            f = (lambda x: f"{100 * x:.1f}") if R[0][0]["binary"] else (lambda x: f"{x:,.0f}")
            top = max(x for x in v if x is not None)
            L.append(" & ".join([spec["names"][p], f(mean(0)), *("--" if x is None else rf"\textbf{{{f(x)}}}" if x == top else f(x) for x in v)]) + r" \\")
        L.append(r"\midrule" if group == "steer" else r"\bottomrule")
    return "\n".join([r"\begin{tabular}{lrrrrrrr}", r"\toprule", r" & & & \multicolumn{2}{c}{Single step} & \multicolumn{2}{c}{PPO} & Iterative \\", r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
                      r"Policy & Frozen & Half noise & 3 nats & 18 nats & 0.2M steps & equal steps & (ours) \\", r"\midrule", *L, r"\end{tabular}"])


def fewer(spec):
    """Iterative steering with fewer rollouts per iteration on two development policies: one row per policy and number of rollouts."""
    L, share = [], {}
    for p in ("can_dppo_e5000", "hopper"):
        full = read(f"results/x18_path/{p}__s330.json")["rounds"]
        g = (full[-1]["score"] - full[0]["score"]) / full[0]["sd"]
        f = (lambda v: f"{100 * v:.1f}") if full[0]["binary"] else (lambda v: f"{v:,.0f}")
        L.append(" & ".join([spec["names"][p], "2{,}048", f"{6 * 2048:,}", f(full[0]["score"]), f(full[-1]["score"]), "--", f"{g:.2f}"]) + r" \\")
        for n in (512, 128):
            R = [json.loads(q.read_text()) for q in sorted((ROOT / f"results/x21_rounds_e{n}_test").glob(f"{p}__*.json"))]
            assert len(R) == 2
            m = float(np.mean([r["gain"] for r in R]))
            share[p, n] = m / g
            L.append(" & ".join(["", str(n), f"{6 * n:,}", f(R[0]["frozen"]), *(f(r["score"]) for r in R), f"{m:.2f}".replace("-0.00", "0.00")]) + r" \\")
    T = [r"\begin{tabular}{lrrrrrr}", r"\toprule", r"Policy & Rollouts per iteration & Total & Frozen & Seed 1 & Seed 2 & Mean gain (s.d.) \\", r"\midrule", *L, r"\bottomrule", r"\end{tabular}"]
    return "\n".join(T), share


def table_seeds(spec):
    """Final scores of both seeds: rounds on the first group, and PPO with as many simulator steps on three policies."""
    P = read("configs/phase3/y10_repeat.json")["policies"]
    R = [[read(f"results/{n}/{p}__s{s}.json") for p in P] for n, s in (("y7_rounds", 420), ("y10_repeat", 421))]
    ppo = [read(f"results/{n}.json") for n in ("y9_long_ppo", "y11_long_ppo_repeat")]
    if not all(all(r) for r in R) or not all(ppo):
        return None
    L = []
    for p, a, b in sorted(zip(P, *R), key=lambda q: list(spec["names"]).index(q[0])):
        a, b = a["rounds"], b["rounds"]
        f = (lambda v: f"{100 * v:.1f}") if a[0]["binary"] else (lambda v: f"{v:,.0f}")
        w = [q["by_policy"].get(p) for q in ppo]
        L.append(" & ".join([spec["names"][p], f(a[0]["score"]), f(b[0]["score"]), f(a[-1]["score"]), f(b[-1]["score"]), *(f(q[k][0]) if q else "--" for k in ("usual", "large") for q in w)]) + r" \\")
    return "\n".join([r"\begin{tabular}{lrrrrrrrr}", r"\toprule", r" & \multicolumn{2}{c}{Frozen} & \multicolumn{2}{c}{Iterative steering} & \multicolumn{2}{c}{PPO, standard} & \multicolumn{2}{c}{PPO, large batch} \\",
                      r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}", "Policy" + " & seed 1 & seed 2" * 4 + r" \\", r"\midrule", *L, r"\bottomrule", r"\end{tabular}"])


def table_families(M, spec):
    F = [f for f in FAMILY if any(f in m["families"] for _, _, m, _ in M)]
    L = [" & ".join([spec["names"][p] + ("$^*$" if o else "")] + [three(m['families'][f]['r2']) if f in m["families"] else "--" for f in F]) + r" \\" for p, o, m, _ in M]
    return "\n".join([r"\begin{tabular}{l" + "r" * len(F) + "}", r"\toprule", "Policy & " + " & ".join(FAMILY[f] for f in F) + r" \\", r"\midrule", *L, r"\bottomrule", r"\end{tabular}"])


def table_training(spec):
    """Every policy trained with PPO: decisions per episode, predicted and measured cost, success before and after, and the same with a KL limit per episode."""
    T = [read(f"results/y3_training/{f.name}") | {"file": f.name} for f in sorted((ROOT / "results/y3_training").glob("*.json"))]
    seen = {r["policy"]: r["decisions"] for r in walk_costs(T)}
    kdt = {r["policy"]: r["nats"] for r in walk_costs(T)}
    L = []
    for p in sorted(seen, key=lambda p: -kdt[p]):
        R = [t for t in T if t["config"]["policy"] == p]
        N = [read(f"results/y6_budget/{t['file']}") for t in R]
        N = N if all(N) else []
        nats = lambda Q: f"{np.mean([t['evals'][-1]['cost'] for t in Q]):,.0f}" if Q else "--"  # noqa: E731
        end = lambda Q: f"{100 * np.mean([t['final'] for t in Q]):.0f}" if Q else "--"  # noqa: E731
        L.append(" & ".join([spec["names"][p], f"{seen[p]:.0f}", f"{kdt[p]:,.0f}", nats(R), f"{100 * np.mean([t['start'] for t in R]):.0f}", end(R), nats(N), end(N)]) + r" \\")
    return "\n".join([r"\begin{tabular}{lrrrrrrr}", r"\toprule", r" & & \multicolumn{2}{c}{KL cost} & \multicolumn{2}{c}{Success} & \multicolumn{2}{c}{Scaled limit} \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
                      r"Policy & $T$ & $K\delta T$ & actual & frozen & PPO & actual & PPO \\", r"\midrule", *L, r"\bottomrule", r"\end{tabular}"])


def walk_costs(T):
    """Equation "updates x limit x decisions" for every run, with the decisions per episode counted on the recordings of the frozen policy (as in scripts/walk.py)."""
    n = {p: read(f"results/y2_law/{p}.json")["decisions_per_episode"] for p in {t["config"]["policy"] for t in T}}
    return [dict(policy=t["config"]["policy"], decisions=n[t["config"]["policy"]], nats=len(t["log"]) * t["config"]["target_kl"] * n[t["config"]["policy"]]) for t in T]


def main(spec_path="configs/phase3/figures.json", out="paper", manifest="claim_manifest.json"):
    spec = read(spec_path)
    M = measurements(spec)
    held, opened = [q for q in M if not q[1]], [q for q in M if q[1]]
    law = {o: sum((rows(read(s["config"])) for s in spec["measurements"] if s["opened"] is o), []) for o in (True, False)}
    # setting
    pol = list(spec["names"])
    dims = [load_generator(p).spec.noise_dim for p in pol]
    claim("NPolicies", len(pol), "Number of released policies", "reframe/generators/registry.py")
    claim("DimLow", min(dims), "Smallest noise dimension", "reframe/generators/registry.py"); claim("DimHigh", max(dims), "Largest noise dimension", "reframe/generators/registry.py")
    y1 = read("configs/phase3/y1_recordings.json")
    for n, v in (("NStarts", y1["starts"]), ("NRepeats", y1["repeats"]["default"]), ("NRepeatsTransport", y1["repeats"]["transport"]), ("NRepeatsLoco", y1["repeats"]["walker2d"])):
        claim(n, v, "Recordings: starts or repeats", "configs/phase3/y1_recordings.json")
    fit = read("results/x9_data/can_dppo_e5000.json")["fit"]
    for n, k in (("All", "all"), ("Four", "balanced4")):
        claim(f"Data{n}Eta", f"{fit[k]['eta']:.2f}", f"Fitted efficiency with unlimited data, Can e5000, {k}", "results/x9_data/can_dppo_e5000.json")
        claim(f"Data{n}Size", f"{fit[k]['d']:,.0f}", f"Fitted number of parameters, Can e5000, {k}", "results/x9_data/can_dppo_e5000.json")
    # law on the opened policies
    word = {1: "One", 3: "Three"}
    for tag, R, src in (("Dev", law[True], "results/x10_deploy, results/x12_deploy"), ("Held", law[False], "results/y2_deploy")):
        for d in (1, 3):
            q = [r for r in R if r["dose"] == d]
            if len(q) > 2:
                s = summary(q)
                for k, fmt in (("correlation", ".2f"), ("slope", ".2f"), ("rms_error", ".3f"), ("chance", ".3f"), ("n", "d")):
                    claim(f"Law{tag}{word[d]}{k.replace('_', ' ').title().replace(' ', '')}", format(s[k], fmt), f"Law, {tag}, {d} nat: {k}", src)
    # checks added after the results were known: is one policy behind the correlation, and what could an exact law reach with this many test episodes?
    for d in (1, 3):
        q = [r for r in law[False] if r["dose"] == d]
        if len({r["policy"] for r in q}) > 2:
            s, top = summary([r for r in q if r["policy"] != "lift_dppo_e5000"]), summary(q)["correlation"]
            claim(f"Law{word[d]}NoLiftCorrelation", f"{s['correlation']:.2f}", f"Law, held back without Lift e5000, {d} nat: correlation (post hoc)", "results/y2_deploy")
            claim(f"Law{word[d]}NoLiftSlope", f"{s['slope']:.2f}", f"Law, held back without Lift e5000, {d} nat: slope (post hoc)", "results/y2_deploy")
            for tag, Q in (("Ceiling", q), ("CeilingNoLift", [r for r in q if r["policy"] != "lift_dppo_e5000"])):
                claim(f"Law{word[d]}{tag}", f"{ceiling(Q):.2f}", f"Average correlation at {d} nat if the law were exact and only the test episodes were noisy ({len(Q)} controllers, post hoc)", "results/y2_deploy")
    ok = [m for _, _, m, _ in M if m["binary"]]
    if len(M) == len(pol):
        claim("FrozenLow", pct(min(m["score"] for m in ok)) + r"\%", "Lowest frozen success", "results/y2_law, results/x10_rehearsal")
        claim("FrozenHigh", pct(max(m["score"] for m in ok)) + r"\%", "Highest frozen success", "results/y2_law, results/x10_rehearsal")
    y = read("results/stage_y.json") or {}
    src = "results/stage_y.json"
    if "H1" in y:
        s = list(y["H1"]["shares"].values())
        claim("StartBelowHalf", y["H1"]["below_half"], "Held-back policies whose start share is below one half", src); claim("StartOf", y["H1"]["of"], "Held-back policies with a success rate", src)
        for n, v in (("StartMedian", np.median(s)), ("StartLow", min(s)), ("StartHigh", max(s))):
            claim(n, pct(max(v, 0)), "Start share, percent", src)
        pr = [m["price"]["mean"] for _, o, m, _ in M if m["binary"] and not o and m["price"]["mean"] is not None]
        claim("PriceMedian", f"{np.median(pr):.1f}", "Median over held-back policies of the average price", "results/y2_law"); claim("PriceHigh", f"{max(pr):.1f}", "Highest average price", "results/y2_law")
        nv = [m["price"]["starts_never"] for _, o, m, _ in M if m["binary"] and not o]
        claim("NeverMedian", pct(np.median(nv)), "Median share of starts without a success, percent", "results/y2_law"); claim("NeverHigh", pct(max(nv)), "Largest share of starts without a success, percent", "results/y2_law")
        e = [max(v["r2"] for v in m["families"].values()) for _, o, m, _ in M if not o]
        claim("EffLow", f"{100 * max(min(e), 0):.1f}", "Lowest best efficiency, percent", "results/y2_law"); claim("EffHigh", f"{100 * max(e):.1f}", "Highest best efficiency, percent", "results/y2_law")
    if "H3" in y:
        claim("TrainRho", f"{y['H3']['spearman']:.2f}", "Rank correlation of efficiency and gain of PPO", src)
        for n, k in (("TrainRhoFrozen", "frozen success"), ("TrainRhoRoom", "room for improvement"), ("TrainRhoStart", "start share")):
            claim(n, f"{y['H3']['rivals'][k]:.2f}", f"Rank correlation of {k} and gain of PPO", src)
        # what PPO pays: nats of the trained controllers against the least that their success needs (Proposition 1)
        T = [read(f"results/y3_training/{q.name}") for q in sorted((ROOT / "results/y3_training").glob("*.json"))]
        T = [t for t in T if "evals" in t]
        paid = np.array([t["evals"][-1]["cost"] for t in T])
        need = np.array([coin_kl(t["final"], t["start"]) if t["final"] > t["start"] else 0.0 for t in T])
        claim("TrainRuns", len(T), "Training runs", "results/y3_training"); claim("TrainNats", f"{np.median(paid):.0f}", "Median cost of a trained controller, nats per episode", "results/y3_training")
        claim("TrainUsed", f"{100 * np.median(need / paid):.1f}", "Median share of these nats that its success needs, percent", "results/y3_training")
        claim("TrainUsedHigh", f"{100 * np.max(need / paid):.1f}", "Highest such share, percent", "results/y3_training")
        name = lambda t: t["config"]["policy"]  # noqa: E731
        lift = [t for t in T if name(t) == "lift_dppo_e5000"]
        for n, k in (("Start", "start"), ("Final", "final")):
            claim(f"TrainLift{n}", pct(np.mean([t[k] for t in lift])), f"PPO on Lift e5000, {k}, percent", "results/y3_training")
            claim(f"TrainCan{n}", pct(np.mean([t[k] for t in T if name(t) == "can_mh_h1"])), f"PPO on Can mh, {k}, percent", "results/y3_training")
        change = {p: np.mean([t["final"] - t["start"] for t in T if name(t) == p]) for p in {name(t) for t in T}}
        order = sorted(change, key=change.get)
        assert order[-1] == "lift_dppo_e5000" and order[0] == "can_mh_h1", "the text names the best and the worst"
        claim("TrainOthersBest", f"{100 * change[order[-2]]:.0f}", "Largest change of success on the seven other policies, percentage points", "results/y3_training")
        claim("TrainLost", sum(v < -0.03 for v in change.values()), "Policies that lose more than three percentage points on average", "results/y3_training")
    if "H4" in y:
        h = y["H4"]
        for n, v in (("PickGain", h["mean"]["value"]), ("PickGainLow", h["mean"]["ci"][0]), ("PickGainHigh", h["mean"]["ci"][1]), ("PickWorst", h["worst"])):
            claim(n, f"{v:.2f}", "Gain of the judge with the highest efficiency at 3 nats, standard deviations", src)
        for n, k in (("PickAlwaysShift", "shift"), ("PickAlwaysAction", "action"), ("PickAlwaysFour", "shift_balanced4"), ("PickAlwaysConstant", "constant")):
            claim(n, f"{h['always_the_same_family'][k]:.2f}", f"Mean gain at 3 nats if the judge were always: {k}", src)
        # added later: is the gain where the efficiency is?
        E = {p: max(v["r2"] for f, v in m["families"].items() if f in cfg["deployment"]["families"]) for p, o, m, cfg in M if not o}
        first = sorted(E, key=E.get, reverse=True)[:6]
        assert set(first) == set(sorted(h["gains"], key=h["gains"].get, reverse=True)[:6]), "the text says that these are the same six policies"
        claim("PickFirstSix", f"{np.mean([h['gains'][p] for p in first]):.2f}", "Mean gain of the six policies with the highest efficiency (post hoc)", src)
        claim("PickOthers", f"{np.mean([v for p, v in h['gains'].items() if p not in first]):.2f}", "Mean gain of the other eight (post hoc)", src)
        claim("PickRho", f"{spearmanr([E[p] for p in E], [h['gains'][p] for p in E])[0]:.2f}", "Rank correlation over policies of highest efficiency and gain at 3 nats (post hoc)", src)
        G = {}
        for p, o, m, cfg in M:
            if not o:
                z, q = (read(f"results/{cfg['deployment']['name']}/{p}__{k}.json") for k in ("frozen", "half_noise"))
                G[p] = ((q["score"] - z["score"]) / m["variance"] ** 0.5, z["score"], q["score"])
        top, low = max(G, key=lambda p: G[p][0]), min(G, key=lambda p: G[p][0])
        assert (top, low) == ("halfcheetah", "lift_dppo_e5000"), "the text names these two"
        claim("HalfBest", f"{G[top][0]:.1f}", "Largest gain of half noise, standard deviations (HalfCheetah)", "results/y2_deploy"); claim("HalfWorst", f"{-G[low][0]:.1f}", "Largest loss of half noise, standard deviations (Lift e5000)", "results/y2_deploy")
        claim("HalfWorstFrozen", pct(G[low][1]), "Lift e5000, frozen, percent", "results/y2_deploy"); claim("HalfWorstScore", pct(G[low][2]), "Lift e5000, half noise, percent", "results/y2_deploy")
        claim("HalfMean", f"{np.mean([g[0] for g in G.values()]):.2f}", "Mean gain of half noise, standard deviations", "results/y2_deploy")
    if "H5" in y:
        claim("HalfClear", y["H5"]["clear"], "Policies on which half noise has a clear effect", src); claim("HalfAgree", y["H5"]["agree"], "of these, sign given by the noise energy", src)
    if x := read("results/x17_importance.json"):
        x, src = x["summary"], "results/x17_importance.json"
        claim("ImpN", x["1"]["law"]["n"], "Controllers that shift the noise, held back", src)
        for d in ("1", "3"):
            for n, k in (("Law", "law"), ("Weights", "replayed")):
                claim(f"Imp{word[int(d)]}{n}Correlation", f"{x[d][k]['correlation']:.2f}", f"{d} nat, {k}: correlation with the measured gain (post hoc)", src)
                claim(f"Imp{word[int(d)]}{n}RmsError", f"{x[d][k]['rms_error']:.3f}", f"{d} nat, {k}: rms error (post hoc)", src)
            claim(f"Imp{word[int(d)]}Share", f"{100 * x[d]['median_effective_share']:.{0 if d == '1' else 1}f}", f"{d} nat: median effective share of the recorded episodes, percent", src)
    V = [read(f"results/x14_simulators/{f.name}") for f in sorted((ROOT / "results/x14_simulators").glob("*.json"))]
    if len(V) == 3:
        src, fast = "results/x14_simulators", [v["seconds_per_step"]["robosuite"] / v["seconds_per_step"]["fast"] for v in V]
        claim("SimEpisodes", sum(v["episodes"] for v in V), "Episodes run in both simulators", src); claim("SimSame", f"{100 * np.mean([v['same_outcome'] for v in V]):.0f}", "Episodes with the same outcome in both, percent", src)
        claim("SimDiff", f"{100 * np.mean([v['difference'] for v in V]):.1f}", "Pooled difference of success, percentage points", src); claim("SimSe", f"{100 * np.sum([v['standard_error'] ** 2 for v in V]) ** 0.5 / 3:.1f}", "its standard error", src)
        claim("SimFastLow", f"{min(fast):.0f}", "Speed-up per robot step, lowest", src); claim("SimFastHigh", f"{max(fast):.0f}", "Speed-up per robot step, highest", src)
    if q := read("results/y5_walk/outcome.json"):
        src = "results/y5_walk/outcome.json"
        claim("WalkN", q["runs"], "PPO runs whose cost was predicted before they ran", src); claim("WalkCorrelation", f"{q['log_correlation']:.2f}", "Correlation of the logarithms of predicted and measured cost", src)
        claim("WalkRatio", f"{q['median_ratio_others']:.1f}", "Median ratio of measured and predicted cost, without Lift e5000", src)
        claim("WalkGrowth", f"{q['growth_others']:.2f}", "Growth exponent of the distance from the frozen noise, without Lift e5000", src); claim("WalkGrowthLift", f"{q['growth_predictable']:.2f}", "Growth exponent, Lift e5000", src)
        v = [t["evals"][-1]["cost"] for t in (read(f"results/y3_training/{f.name}") for f in sorted((ROOT / "results/y3_training").glob("*.json")))]
        claim("WalkLow", f"{min(v):.0f}", "Lowest cost of a trained controller, nats", "results/y3_training"); claim("WalkHigh", f"{max(v):,.0f}", "Highest cost of a trained controller, nats", "results/y3_training")
    if q := read("results/y6_budget.json"):
        src = "results/y6_budget.json"
        claim("BudgetN", q["pairs"], "Pairs of PPO runs with the usual limit and with a limit per episode", src)
        for n, k in (("Usual", "limited_minus_usual"), ("Frozen", "limited_minus_frozen"), ("Harm", "usual_minus_frozen")):
            claim(f"Budget{n}", f"{100 * q[k]['value']:.1f}", f"Mean difference of success, percentage points: {k}", src)
            claim(f"Budget{n}Low", f"{100 * q[k]['ci'][0]:.1f}", f"{k}: lower end of the 95% interval", src); claim(f"Budget{n}High", f"{100 * q[k]['ci'][1]:.1f}", f"{k}: upper end", src)
        claim("BudgetNats", f"{q['median_nats_limited']:.0f}", "Median cost with the limit per episode, nats", src); claim("BudgetNatsUsual", f"{q['median_nats_usual']:.0f}", "Median cost with the usual limit, nats", src)
        claim("BudgetNatsLow", f"{min(r['nats_limited'] for r in q['points']):.0f}", "Lowest cost with the limit per episode, nats", src)
        claim("BudgetWorse", sum(r["limited"] < r["usual"] for r in q["points"]), "Pairs in which the limit per episode ends lower", src)
        for n, p in (("CanMh", "can_mh_h1"), ("CanPh", "can_ph_h1")):
            for m, k in (("Frozen", "frozen"), ("Usual", "usual"), ("Limited", "limited")):
                claim(f"Budget{n}{m}", pct(q["by_policy"][p][k]), f"{p}, success, percent: {k}", src)
    t, src = read("results/b2_can_learner/table.json")["methods"], "results/b2_can_learner/table.json"
    q = [(m["start_success"][k], v) for m in t.values() for k, v in m["final_success"]["per_seed"].items()]
    claim("SacRuns", len(q), "Earlier runs with soft actor-critic on Can e5000", src); claim("SacBelow", sum(b < a for a, b in q), "of these, runs that ended below the frozen policy", src); claim("SacSettings", len(t), "settings", src)
    claim("SacFrom", pct(np.mean([a for a, _ in q])), "Success before training, percent", src); claim("SacTo", pct(np.mean([b for _, b in q])), "Success after training, percent", src)
    if q := read("results/x18_path.json"):
        src = "results/x18_path.json"
        claim("PathDevN", q["law"]["n"], "Rounds on the policies used for development: steps", src)
        for k in ("correlation", "slope"):
            claim(f"PathDev{k.title()}", f"{q['law'][k]:.2f}", f"Law for these steps: {k}", src)
        for n, p in (("Can", "can_dppo_e5000"), ("Hopper", "hopper"), ("Square", "square_dsrl_td100_e3000")):
            R, f = read(f"results/x18_path/{p}__s330.json")["rounds"], (lambda v: f"{v:,.0f}") if p == "hopper" else pct
            claim(f"PathDev{n}From", f(R[0]["score"]), f"{p}: frozen", src); claim(f"PathDev{n}To", f(R[-1]["score"]), f"{p}: after six rounds", src)
    if q := read("results/y7_rounds.json"):
        src, cfg7 = "results/y7_rounds.json", read("configs/phase3/y7_rounds.json")
        claim("PathPolicies", WORDS[len(q["by_policy"])], "Policies steered in rounds", src); claim("PathSteerN", WORDS[len(cfg7["steer"])], "of these with an efficiency above zero", src); claim("PathLeaveN", WORDS[len(cfg7["leave"])], "of these without", src)
        claim("PathN", q["law"]["n"], "Steps", src)
        for k, f in (("correlation", ".2f"), ("slope", ".2f"), ("rms_error", ".3f"), ("chance", ".3f")):
            claim(f"Path{k.replace('_', ' ').title().replace(' ', '')}", format(q["law"][k], f), f"Law for single steps: {k}", src); claim(f"PathLater{k.replace('_', ' ').title().replace(' ', '')}", format(q["later_steps"][k], f), f"Law for steps after the first: {k}", src)
        for n, k in (("Gain", "steer"), ("Beyond", "beyond_first"), ("Stop", "at_stop"), ("Leave", "leave")):
            claim(f"Path{n}", f"{q[k]['value']:.2f}", f"Rounds, mean gain in standard deviations: {k}", src); claim(f"Path{n}Low", f"{q[k]['ci'][0]:.2f}", f"{k}: lower end", src); claim(f"Path{n}High", f"{q[k]['ci'][1]:.2f}", f"{k}: upper end", src)
        first = [q["by_policy"][p]["first"] for p in cfg7["steer"]]
        claim("PathFirst", f"{np.mean(first):.2f}", "Mean gain after the first round", src); claim("PathWorst", f"{min(g['all'] for g in q['by_policy'].values()):.2f}", "Smallest gain after six rounds", src)
        for n, p in (("Lift", "lift_dppo_e5000"), ("CanMh", "can_mh_h1"), ("CanPh", "can_ph_h1"), ("Walker", "walker2d"), ("Cheetah", "halfcheetah")):
            g, f = q["by_policy"][p], (lambda v: f"{v:,.0f}") if p in ("walker2d", "halfcheetah") else pct
            claim(f"Path{n}From", f(g["frozen"]), f"{p}: frozen", src); claim(f"Path{n}To", f(g["end"]), f"{p}: after six rounds", src)
        # after the results were known: the predictions are uncertain as well, because a correlation from E episodes has a standard error of about 1 / sqrt(E)
        both = np.sqrt(np.mean([r["se"] ** 2 for r in q["points"]]) + 2 * cfg7["dose"] / cfg7["episodes"])
        claim("PathBoth", f"{both:.3f}", "rms error expected from the finite episodes behind the measurements and behind the predictions (post hoc)", src)
        claim("PathBothPrediction", f"{np.sqrt(2 * cfg7['dose'] / cfg7['episodes']):.3f}", "Standard error of a predicted gain at three nats from 2,048 episodes, standard deviations", "configs/phase3/y7_rounds.json")
        half, less = {}, "results/y2_deploy"
        for p in cfg7["steer"]:
            h, z, m = (read(f"{less}/{p}__half_noise.json"), read(f"{less}/{p}__frozen.json"), read(f"results/y2_law/{p}.json"))
            half[p] = (h["score"] - z["score"]) / m["variance"] ** 0.5
        claim("PathHalf", f"{np.mean(list(half.values())):.2f}", "Half noise on the first group, mean gain in standard deviations (post hoc)", less)
        claim("PathHalfWins", sum(q["by_policy"][p]["all"] > half[p] for p in half), "Policies of the first group on which six rounds gain more than half noise (post hoc)", less)
        claim("PathStopEarly", sum(g["stop"] < 6 for p, g in q["by_policy"].items() if p in cfg7["steer"]), "Policies of the first group on which an efficiency interval includes zero before the last round", src)
        late = [r["gain"] for r in q["points"] if r["policy"] in cfg7["steer"] and r["step"] > q["by_policy"][r["policy"]]["stop"]]
        claim("PathLate", len(late), "Steps of the first group taken after an efficiency interval had included zero", src); claim("PathLateUp", sum(g > 0 for g in late), "of these, steps that raised the score", src)
        claim("PathLateGain", f"{np.mean(late):.2f}", "their mean gain in standard deviations", src)
        big = {p: read(f"results/y7_rounds_big/{p}__s420.json") for p in cfg7["steer"]}
        if all(big.values()):
            sd = {p: read(f"results/y7_rounds/{p}__s420.json")["rounds"][0]["sd"] for p in big}
            b = {p: (big[p]["score"] - q["by_policy"][p]["frozen"]) / sd[p] for p in big}
            claim("PathBig", f"{np.mean([b[p] for p in cfg7['steer']]):.2f}", "First judge alone at 18 nats: mean gain", "results/y7_rounds_big"); claim("PathBigWins", WORDS[sum(q["by_policy"][p]["all"] > b[p] for p in cfg7["steer"])], "Policies on which rounds are better than one large step", "results/y7_rounds_big")
            rest = {p: read(f"results/y7_rounds_big/{p}__s420.json") for p in cfg7["leave"]}
            if all(rest.values()):
                claim("PathBigWinsAll", WORDS[sum(v["all"] * read(f"results/y7_rounds/{p}__s420.json")["rounds"][0]["sd"] + v["frozen"] > (big | rest)[p]["score"] for p, v in q["by_policy"].items())], "Policies of both groups on which rounds are better than one large step", "results/y7_rounds_big")
            claim("PathBigRatio", f"{np.mean([b[p] for p in cfg7['steer']]) / np.mean(first):.1f}", "One step of 18 nats: gain relative to the step of three nats", "results/y7_rounds_big")
            claim("PathGainRatio", f"{q['steer']['value'] / np.mean(first):.1f}", "Six rounds: gain relative to the first round", src)
    if q := read("results/y9_long_ppo.json"):
        src = "results/y9_long_ppo.json"
        claim("LongGain", f"{100 * q['value']:.1f}", "Rounds minus the better PPO setting with as many simulator steps, percentage points", src); claim("LongSe", f"{100 * q['se']:.1f}", "its standard error", src)
        for n, p in (("Lift", "lift_dppo_e5000"), ("CanPh", "can_ph_h1"), ("CanMh", "can_mh_h1")):
            b = q["by_policy"][p]
            for m, k in (("Rounds", "rounds"), ("Usual", "usual"), ("Large", "large")):
                claim(f"Long{n}{m}", pct(b[k][0]), f"{p}, success, percent: {k}", src)
            for m, k in (("Usual", "usual"), ("Large", "large")):
                claim(f"Long{n}{m}Nats", f"{b[k + '_nats']:,.0f}", f"{p}, cost in nats: {k}", src)
            claim(f"Long{n}Peak", pct(max(e[1] for k in ("usual", "large") for e in b[k + "_curve"])), f"{p}, success, percent: best evaluation of either PPO run at any time (post hoc)", src)
            T = read(f"results/y2_law/{p}.json")["decisions_per_episode"]
            claim(f"Long{n}UsualExpected", f"{b['usual_updates'] * 0.01 * T:,.0f}", f"{p}, cost of the usual setting expected from updates x limit x decisions", src + ", results/y2_law")
            if n == "CanMh":
                claim("LongWorstRatio", f"{b['usual_nats'] / (b['usual_updates'] * 0.01 * T):.1f}", "Long PPO run on Can mh, usual limit: measured cost over expected cost", src + ", results/y2_law")
            claim(f"Long{n}Best", pct(b[b["best"]][0]), f"{p}, success, percent: the better PPO setting", src)
            claim(f"Long{n}Steps", f"{b['usual_steps'] / 1e6:.1f}", f"{p}, simulator steps of PPO in millions", src)
    c9 = [v["train"].get("decisions_per_update", 1024) / 1024 for k, v in read("configs/phase3/y9_long_ppo.json")["settings"].items() if k.endswith("large")]
    claim("LongBatchLow", f"{min(c9):.1f}", "Long PPO runs, large setting: batch relative to the usual one, smallest", "configs/phase3/y9_long_ppo.json"); claim("LongBatchHigh", f"{max(c9):.1f}", "the same, largest", "configs/phase3/y9_long_ppo.json")
    if (q := read("results/y10_repeat.json")) and (first := read("results/y7_rounds.json")):
        src = "results/y10_repeat.json"
        claim("SeedN", q["law"]["n"], "Rounds with a second seed: steps", src)
        for k in ("correlation", "slope"):
            claim(f"Seed{k.title()}", f"{q['law'][k]:.2f}", f"Law for these steps: {k}", src)
        for n, k in (("Gain", "steer"), ("Beyond", "beyond_first")):
            claim(f"Seed{n}", f"{q[k]['value']:.2f}", f"Rounds with a second seed, {k}: mean gain", src); claim(f"Seed{n}Low", f"{q[k]['ci'][0]:.2f}", "95% interval, low", src); claim(f"Seed{n}High", f"{q[k]['ci'][1]:.2f}", "95% interval, high", src)
        d = [abs(v["all"] - first["by_policy"][p]["all"]) for p, v in q["by_policy"].items()]
        claim("SeedDiffMost", f"{max(d):.2f}", "Largest difference of the total gain between both seeds", src + ", results/y7_rounds.json")
    if (q := read("results/y11_long_ppo_repeat.json")) and (b2 := read("results/y11_both_seeds.json")):
        claim("LongSecondGain", f"{100 * q['value']:.1f}", "Rounds minus the better PPO setting, second seed, percentage points", "results/y11_long_ppo_repeat.json"); claim("LongSecondSe", f"{100 * q['se']:.1f}", "its standard error", "results/y11_long_ppo_repeat.json")
        src = "results/y11_both_seeds.json"
        claim("LongBothGain", f"{100 * b2['value']:.1f}", "The same on the averages of both seeds", src); claim("LongBothSe", f"{100 * b2['se']:.1f}", "its standard error", src)
        for n, p in (("Lift", "lift_dppo_e5000"), ("CanPh", "can_ph_h1"), ("CanMh", "can_mh_h1")):
            v = b2["by_policy"][p]
            claim(f"LongBoth{n}Rounds", pct(v["rounds"][0]), f"{p}, both seeds: rounds, percent", src); claim(f"LongBoth{n}Best", pct(v[v["best"]][0]), f"{p}, both seeds: the better PPO setting, percent", src)
            top = [max(e[1] for k in ("usual", "large") for e in read(f"results/{r}.json")["by_policy"][p][k + "_curve"]) for r in ("y9_long_ppo", "y11_long_ppo_repeat")]
            claim(f"LongBoth{n}Peak", pct(max(top)), f"{p}, both seeds: best evaluation of any PPO run at any time, percent (post hoc)", "results/y9_long_ppo.json, results/y11_long_ppo_repeat.json")
    for n, E, S in (("Quarter", 512, (331, 332)), ("Sixteenth", 128, (333, 334))):
        for m, p in (("Can", "can_dppo_e5000"), ("Hopper", "hopper")):
            T = [read(f"results/x21_rounds_e{E}_test/{p}__s{s}.json") for s in S]
            if all(T):
                R, src = read(f"results/x18_path/{p}__s330.json")["rounds"], f"results/x21_rounds_e{E}_test"
                g, full = np.mean([t["gain"] for t in T]), (R[-1]["score"] - R[0]["score"]) / R[0]["sd"]
                claim(f"Small{n}{m}Gain", f"{g:.2f}", f"Six rounds of {E} episodes, {p}: mean gain of two seeds", src); claim(f"Small{n}{m}Share", f"{100 * g / full:.0f}", "as a percentage of the gain with 2,048 episodes per round", src + ", results/x18_path")
                claim(f"Small{n}{m}From", (lambda v: f"{v:,.0f}" if p == "hopper" else pct(v))(T[0]["frozen"]), "frozen policy on the same starts", src)
                claim(f"Small{n}{m}To", (lambda v: f"{v:,.0f}" if p == "hopper" else pct(v))(np.mean([t["score"] for t in T])), "mean final score", src)
    if q := read("results/recheck/y2_law.json"):
        src = "results/recheck/y2_law.json"
        claim("AgainMost", f"{max(abs(v['again'] - v['committed']) for t in q['efficiency'].values() for f, v in t.items() if f == 'action'):.3f}", "Second computation: largest difference of an efficiency, action judges", src)
    X = [read(f"results/x20_persistence/{f.name}") for f in sorted((ROOT / "results/x20_persistence").glob("*.json"))]
    if len(X) == 8:
        src = "results/x20_persistence"
        claim("LinkN", len(X), "Runs in which the direction of every update was measured", src)
        for n, d in (("Usual", 0.01), ("Small", 0.001)):
            for w, b in (("Momentum", 0.9), ("Without", 0.0)):
                q = [x for x in X if (x["delta"], x["beta1"]) == (d, b)]
                claim(f"Link{n}{w}", f"{100 * np.mean([x['memory'][0] for x in q]):.0f}", f"Direction shared by successive updates, percent, limit {d}, momentum {b}", src)
                claim(f"Link{n}{w}Steps", f"{np.mean([x['gradient_steps'] for x in q]):.0f}", f"Gradient steps per update, limit {d}, momentum {b}", src)
                claim(f"Link{n}{w}Ratio", f"{np.mean([x['cost'] / x['expected'] for x in q]):.1f}", f"Cost over K delta T, limit {d}, momentum {b}", src)
        full = [x["expected"] * (1 + 2 * sum((1 - (j + 1) / len(x["log"])) * c for j, c in enumerate(x["memory"]))) for x in X]
        claim("LinkWorst", f"{100 * max(abs(x['cost'] / f - 1) for x, f in zip(X, full)):.0f}", "Largest relative error of the formula with the measured memory, percent", src)
    if q := read("results/recheck/y2_law.json"):
        for d in (1, 3):
            for k in ("correlation", "slope"):
                claim(f"Again{word[d]}{k.title()}", f"{q['law'][f'{d} nat'][k]:.2f}", f"Law computed a second time with separate code, {d} nat: {k}", "results/recheck/y2_law.json")
    if q := read("results/y4_trained.json"):
        claim("PpoN", q["summary"]["n"], "Controllers trained by PPO, scaled to one nat", "results/y4_trained.json")
        for k, f in (("correlation", ".2f"), ("slope", ".2f"), ("rms_error", ".3f"), ("chance", ".3f")):
            claim(f"Ppo{k.replace('_', ' ').title().replace(' ', '')}", format(q["summary"][k], f), f"Law for controllers trained by PPO, 1 nat: {k}", "results/y4_trained.json")
        rest = [r for r in q["points"] if r["policy"] != "lift_dppo_e5000"]
        s = summary(rest)
        claim("PpoOthersN", len(rest), "The same without Lift e5000: controllers", "results/y4_trained.json"); claim("PpoOthersRms", f"{s['rms_error']:.3f}", "rms error (post hoc)", "results/y4_trained.json")
        claim("PpoOthersChance", f"{s['chance']:.3f}", "rms error expected from the test episodes alone", "results/y4_trained.json"); claim("PpoOthersCorrelation", f"{s['correlation']:.2f}", "correlation (post hoc)", "results/y4_trained.json")
        claim("PpoOthersMost", f"{max(r['predicted_gain'] for r in rest):.2f}", "largest predicted gain", "results/y4_trained.json")
        w = {f: read(f"results/{d}/can_mh_h1__balanced4__s410.json") for f, d in (("full", "y3_training"), ("one", "y4_deploy"))}
        claim("PpoWorstFull", f"{100 * w['full']['final']:.1f}", "Can mh, four directions, seed 410: success as trained, percent", "results/y3_training/can_mh_h1__balanced4__s410.json")
        claim("PpoWorstNats", f"{w['full']['evals'][-1]['cost']:.0f}", "its cost, nats", "results/y3_training/can_mh_h1__balanced4__s410.json")
        claim("PpoWorstOne", f"{100 * w['one']['score']:.1f}", "the same controller at one nat, percent", "results/y4_deploy/can_mh_h1__balanced4__s410.json")
        claim("PpoWorstFrozen", f"{100 * read('results/y4_deploy/can_mh_h1__frozen.json')['score']:.1f}", "the frozen policy on the same episodes, percent", "results/y4_deploy/can_mh_h1__frozen.json")
    o = ROOT / out
    (o / "tables").mkdir(parents=True, exist_ok=True)
    assert len({c["id"] for c in CLAIMS}) == len(CLAIMS)
    (o / "numbers.tex").write_text("% written by scripts/paper_numbers.py\n" + "".join(f"\\newcommand{{\\{c['id']}}}{{{c['value']}}}\n" for c in CLAIMS))
    (o / "tables" / "policies.tex").write_text(table_policies(M, spec) + "\n")
    (o / "tables" / "families.tex").write_text(table_families(M, spec) + "\n")
    (o / "tables" / "rounds.tex").write_text(table_rounds(spec) + "\n")
    (o / "tables" / "main.tex").write_text(table_main(spec) + "\n")
    (o / "tables" / "fewer.tex").write_text(fewer(spec)[0] + "\n")
    if t := table_seeds(spec):
        (o / "tables" / "seeds.tex").write_text(t + "\n")
    if len(list((ROOT / "results/y3_training").glob("*.json"))) == 32:
        (o / "tables" / "training.tex").write_text(table_training(spec) + "\n")
    (ROOT / manifest).write_text(json.dumps(dict(schema="Each claim: id (LaTeX macro), text, value, source (committed file), command (recomputes it), status.", phase_two_manifest="paper/phase_two/claim_manifest.json", claims=CLAIMS), indent=1) + "\n")
    print(len(CLAIMS), "numbers;", len(held), "held-back and", len(opened), "opened policies")


if __name__ == "__main__":
    main(*sys.argv[1:])
