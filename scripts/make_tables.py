"""Write the paper's tables and every number used in the text from results/summary.json.

    python scripts/make_tables.py [--summary results/summary.json] [--out paper]

Output: <out>/tables/*.tex and <out>/numbers.tex, which defines one LaTeX macro per number.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("can_success", "can_fast", "can_precise", "square_success", "square_fast")
PHASES = ("reach", "grasp", "transport", "place")
NAME = dict(frozen="not steered", selected="\\textbf{selected phase}", everywhere="all phases", everywhere_phase="all phases, limit per phase", dsrl_style="DSRL-style",
            pss_style="PSS-style, 8 directions", random_k8="8 random directions", residual="action residual", top2="two best phases", top3="three best phases",
            phase_k8="8 directions per phase", shuffled_k8="directions of wrong phases", randphase_k8="random directions per phase", **{p: f"{p} only" for p in PHASES})


def pct(d, digits=0):
    return f"{100 * d['mean']:.{digits}f}"


def ci(d, digits=0):
    """Mean with the 95% interval in small type."""
    return f"{pct(d, digits)}\\,{{\\scriptsize[{100 * d['lo']:.{digits}f}, {100 * d['hi']:.{digits}f}]}}"


def points(d, digits=0):
    return f"{100 * d['mean']:+.{digits}f}".replace("-", "$-$").replace("+", "+")


def table(head, rows, spec):
    body = "\n".join("\\midrule" if r is None else " & ".join(r) + " \\\\" for r in rows)
    return f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{' & '.join(head)} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"


def main_table(S):
    rows = []
    for m in ("frozen", None, *PHASES, None, "selected", "everywhere", "everywhere_phase"):
        rows.append(None if m is None else [NAME[m], *(ci(S["cells"][c][m]["objective"]) for c in CONDITIONS)])
    B = {c: S.get("budget", {}).get(c, {}).get("rate", {}) for c in CONDITIONS}
    if all("40000" in B[c].get(m, {}) for c in CONDITIONS for m in ("selected", "everywhere")):
        rows += [None, *([f"{NAME[m]}, 40k updates", *(ci(B[c][m]["40000"]) for c in CONDITIONS)] for m in ("selected", "everywhere"))]
    return table(["", "Can, success", "Can, fast", "Can, precise", "Square, success", "Square, fast"], rows, "lccccc")


def behaviour_table(S):
    """What the adapted policies do, on the two benchmark objectives."""
    lines = [("object lifted (\\%)", lambda c: pct(c["lifted"])), ("\\ldots{} near the goal (\\%)", lambda c: pct(c["carried"])),
             ("\\ldots{} successful (\\%)", lambda c: pct(c["placed"])), ("success (\\%)", lambda c: pct(c["success"])),
             ("steps", lambda c: f"{c['steps_success']['mean']:.0f}"), ("gripper path (m)", lambda c: f"{c['path_success']['mean']:.2f}")]
    ms = ("frozen", "selected", "everywhere")
    rows = [[lab, *(f(S["cells"][k][m]) for k in ("can_success", "square_success") for m in ms)] for lab, f in lines]
    head = "& \\multicolumn{3}{c}{Can} & \\multicolumn{3}{c}{Square} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
    return table([head + " ", *("frozen", "select.", "all") * 2], rows, "lcccccc")


def online_table(S):
    rows = []
    for m in ("selected", "everywhere", "dsrl_style", "residual"):
        row = [NAME[m]]
        for k in ("can_success", "square_success"):
            o, c = S["online"][k], S["cells"][k]
            row += [pct(c.get(m, c["frozen"])["objective"]), pct(o["auc"][m]), ci(o["final"][m])]
        rows.append(row)
    head = "& \\multicolumn{3}{c}{Can} & \\multicolumn{3}{c}{Square} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
    return table([head + " ", *("before", "during", "after") * 2], rows, "lcccccc")


def kl_table(S):
    """How far each decision moves from the pretrained policy during the evaluation [nats], by phase."""
    rows = []
    for m in (*PHASES, "everywhere", "everywhere_phase", "pss_style", "random_k8"):
        v = [x for k in ("can_success", "square_success") for x in S["kl"][k][m]]
        rows.append([NAME[m].replace("8 directions", "8 dir.").replace("directions", "dir."), *("--" if m in PHASES and i % 4 != PHASES.index(m) else f"{x:.1f}" for i, x in enumerate(v))])
    rows.insert(4, None)
    head = "& \\multicolumn{4}{c}{Can} & \\multicolumn{4}{c}{Square} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
    return table([head + " ", *("re.", "gr.", "tr.", "pl.") * 2], rows, "lcccccccc")


def macros(S) -> dict:
    """Numbers used in the text. Macro names are letters only."""
    P, M = S["prediction"], {}
    word = dict(can_success="CanSuccess", can_fast="CanFast", can_precise="CanPrecise", square_success="SquareSuccess", square_fast="SquareFast")
    short = {**{p: p.capitalize() for p in PHASES}, "frozen": "Frozen", "selected": "Selected", "everywhere": "All", "everywhere_phase": "AllPhase", "dsrl_style": "Dsrl",
             "pss_style": "Pss", "random_k8": "Random", "top2": "TopTwo", "top3": "TopThree", "phase_k8": "PhaseDir", "shuffled_k8": "WrongDir", "randphase_k8": "RandPhaseDir",
             "everywhere_x4": "AllLong", "everywhere_quarter": "AllShort", "everywhere_phase_x4": "AllPhaseLong", "dsrl_style_x4": "DsrlLong", "pss_style_x4": "PssLong", "random_k8_x4": "RandomLong", "grasp_x4": "GraspLong", "reach_x4": "ReachLong", "transport_x4": "TransportLong", "place_x4": "PlaceLong", "top2_x4": "TopTwoLong", "top3_x4": "TopThreeLong",
             "everywhere_x16": "AllMax", "grasp_x16": "GraspMax", "reach_x16": "ReachMax", "selected_n100": "SelectedNA", "selected_n300": "SelectedNB", "everywhere_n100": "AllNA", "everywhere_n300": "AllNB", "selected_n100_x4": "SelectedNALong",
             "selected_n300_x4": "SelectedNBLong", "everywhere_n100_x4": "AllNALong", "everywhere_n300_x4": "AllNBLong",
             "best_n100": "BestNA", "best_n300": "BestNB", "best_n100_x4": "BestNALong", "best_n300_x4": "BestNBLong", "residual": "Residual", "half_noise_selected": "HalfNoise"}
    whole = lambda x: f"{100 * x:.0f}".replace("-0", "0").replace("-", "$-$")
    unit = lambda d: f"{whole(d['mean'])} {'point' if abs(round(100 * d['mean'])) == 1 else 'points'}"
    interval = lambda d: f"{unit(d)} [{whole(d['lo'])}, {whole(d['hi'])}]"
    for k in CONDITIONS:
        for m, c in S["cells"][k].items():
            M[word[k] + short[m]] = pct(c["objective"])
            M[word[k] + short[m] + "Bench"] = pct(c["success"])
        for m, d in S["against"][k].items():
            M[f"Diff{word[k]}{short[m]}"] = interval(d)
            M[f"Wins{word[k]}{short[m]}"] = str(d["wins"])
    for r, n in dict(score="Score", share="Share", divergence="Divergence", failure="Failure", time="Time", response="Response", hindsight="Hindsight", always_grasp="AlwaysGrasp", always_reach="AlwaysReach").items():
        M[f"ScoreMinus{n}"] = interval(P["rules"][r]["score_minus"])
        M[f"Best{n}"] = f"{100 * P['rules'][r]['best']:.0f}"
        M[f"Gain{n}"] = pct(P["rules"][r]["gain"], 1)
        M[f"Advantage{n}"] = interval(P["rules"][r]["advantage"])
        if "spearman" in P["rules"][r]:
            M[f"Rank{n}"] = f"{P['rules'][r]['spearman']:.2f}"
    d = P["rules"]["score"]["advantage"]
    M["AdvantageScoreLong"] = f"{unit(d)} (95\\% interval {whole(d['lo'])} to {whole(d['hi'])})"
    M["PrimaryP"] = f"{P['rules']['score']['p']:.3f}"
    M["GainRandomPhase"] = pct(P["any_phase_gain"], 1)
    for k, o in S.get("online", {}).items():
        for m, d in o["final"].items():
            M[f"Online{word[k]}{short[m]}"] = pct(d)
            M[f"Auc{word[k]}{short[m]}"] = pct(o["auc"][m])
        for m in o["against"]:
            M[f"OnlineDiff{word[k]}{short[m]}"], M[f"AucDiff{word[k]}{short[m]}"] = interval(o["against"][m]), interval(o["against_auc"][m])
    for n, d in S["trials"].items():
        M["TrialGain" + {"score": "Score", "5": "Five", "10": "Ten", "20": "Twenty", "50": "Fifty", "100": "Hundred"}[n]] = pct(d, 1)
    plain = lambda d, f=100, n=0: f"{f * d['mean']:.{n}f}"
    for k, a in S["additivity"].items():
        M[f"SumGain{word[k]}"], M[f"AllGain{word[k]}"] = points(a["sum"]).replace("+", ""), points(a["everywhere"]).replace("+", "")
    for k in ("can_success", "square_success"):
        for m in ("frozen", "selected", "everywhere"):
            c = S["cells"][k][m]
            M[f"Lifted{word[k]}{short[m]}"] = pct(c["lifted"])
            M[f"Carried{word[k]}{short[m]}"], M[f"Placed{word[k]}{short[m]}"] = pct(c["carried"]), pct(c["placed"])
            M[f"Steps{word[k]}{short[m]}"] = plain(c["steps_success"], 1)
        for m, g in S["grasps"][k]["methods"].items() if "grasps" in S else ():
            M[f"Close{word[k]}{short[m]}"], M[f"CloseSd{word[k]}{short[m]}"] = plain(g["mean"], 1000), plain(g["sd"], 1000)
            for q, n in (("closed", "Closed"), ("placed", "Held"), ("success_placed", "HeldOk"), ("success_not_placed", "NotHeldOk")):
                M[f"{n}{word[k]}{short[m]}"] = pct(g[q])
    for k, d in S.get("offsets", {}).items():
        for m, v in d["rate"].items():
            for sd, n in (("0", "Zero"), ("0.01", "One"), ("0.02", "Two")):
                M[f"Offset{n}{word[k]}{short[m]}"] = pct(v[sd])
    for k, d in S.get("mixed", {}).items():
        for m, v in d.items():
            n = dict(composed="Composed", composed_top2="ComposedTwo", everywhere_gated="Gated", composed_quarter="ComposedQuarter", selected_quarter="SelectedQuarter",
                     zero_noise="Zero", half_noise="Half", box_noise="Box", zero_noise_selected="ZeroSelected", half_noise_selected="HalfSelected", box_noise_selected="BoxSelected",
                     quarter_noise="Quarter", most_noise="Most", half_noise_reach="HalfReach", half_noise_grasp="HalfGrasp", half_noise_transport="HalfTransport",
                     half_noise_place="HalfPlace", selected_mean="SelectedMean", selected_scale="SelectedScale", everywhere_mean="AllMean", everywhere_scale="AllScale")[m]
            M[word[k] + n] = pct(v)
            for q, x in v["minus"].items():
                M[f"Diff{word[k]}{n}{short[q]}"] = interval(x)
                M[f"Minus{word[k]}{short[q]}{n}"] = interval(dict(mean=-x["mean"], lo=-x["hi"], hi=-x["lo"]))
    size = {"2500": "Low", "10000": "Mid", "40000": "High", "160000": "Max"}
    method = dict(selected="Selected", everywhere="All", composed="Composed", dsrl_style="Dsrl", pss_style="Pss", random_k8="Random")
    for k, d in S.get("budget", {}).items():
        for m, v in d["rate"].items():
            for n, x in v.items():
                M[f"Budget{word[k]}{method[m]}{size[n]}"] = pct(x)
        for m, v in d["minus_everywhere"].items():
            for n, x in v.items():
                M[f"BudgetDiff{word[k]}{method[m]}{size[n]}"] = interval(x)
        for m, x in d["more"].items():
            M[f"BudgetMore{word[k]}{method[m]}"] = interval(x)
        if "advantage" in d:
            M[f"BudgetAdvantage{word[k]}"] = interval(d["advantage"])
    for k, d in S.get("pairs", {}).items():
        for ab, x in d.items():
            a, b = ab.split("-")
            M[f"Pair{word[k]}{short[a]}{short[b]}"] = interval(x)
    for k, d in S.get("repair", {}).items():
        for m, v in d.items():
            M[f"Repair{word[k]}{short[m]}"], M[f"Break{word[k]}{short[m]}"] = pct(v["repaired"]), pct(v["broken"])
        for m in ("frozen", "selected", "everywhere"):
            for p, x in S["cells"][k][m]["failures"].items():
                M[f"Fail{word[k]}{short[m]}{p.capitalize()}"] = pct(x)
    if "sensitivity" in S:
        for g, vs in S["sensitivity"]["mean"].items():
            for v, x in vs.items():
                M["Same" + {"100": "NA", "300": "NB", "600": "NC", "near_08": "NearSmall", "near_12": "NearLarge", "lift_10": "LiftSmall", "lift_25": "LiftLarge",
                            "goal_small": "GoalSmall", "goal_large": "GoalLarge"}[v]] = f"{100 * x:.0f}"
        for k in ("can_success", "square_success"):        # number of replicates in which fewer episodes name the same phase
            for v, n in (("100", "NA"), ("300", "NB"), ("600", "NC")):
                M[f"Same{word[k]}{n}"] = str(round(S["replicates"] * S["sensitivity"][k]["first_episodes"][v]))
        M["SameRuleMin"] = f"{100 * min(S['sensitivity']['mean']['rule'].values()):.0f}"
        M["SameRuleMax"] = f"{100 * max(S['sensitivity']['mean']['rule'].values()):.0f}"
    if "second_policy" in S:
        d = S["second_policy"]
        for m, c in dict(d["cells"], selected=d["selected"]).items():
            M[f"Second{short[m]}"], M[f"Second{short[m]}Bench"] = pct(c["objective"]), pct(c["success"])
        for m, x in d.get("mixed", {}).items():
            M["Second" + dict(half_noise="Half", half_noise_selected="HalfSelected")[m]] = pct(x)
        M["SecondAdvantage"] = interval(d["prediction"]["rules"]["score"]["advantage"])
        for m in ("everywhere_x4", "place_x4"):
            if m in d["cells"]:
                M[f"Second{short[m]}"] = pct(d["cells"][m]["objective"])
        M["SecondDiffAll"], M["SecondDiffFrozen"] = interval(d["against"]["everywhere"]), interval(d["against"]["frozen"])
    for k, n in S["source_steps"].items():
        M[f"SourceSteps{word[k]}"] = f"{round(n / 1e4) * 10}\\,000"
    M["runs"] = str(S["runs"])
    M["residualscale"] = "3\\%"
    return M


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", type=Path, default=ROOT / "results" / "summary.json")
    ap.add_argument("--out", type=Path, default=ROOT / "paper")
    a = ap.parse_args()
    S = json.loads(a.summary.read_text())
    cost = a.summary.with_name("cost.json")
    (a.out / "tables").mkdir(parents=True, exist_ok=True)
    for n, f in dict(main=main_table, behaviour=behaviour_table, kl=kl_table, online=online_table).items():
        if n != "online" or "online" in S:
            (a.out / "tables" / f"{n}.tex").write_text("% written by scripts/make_tables.py\n" + f(S))
    M = macros(S)
    for t, c in json.loads(cost.read_text()).items() if cost.exists() else ():
        for q, n in dict(decode_ms="Decode", actor_ms="Actor", train_10k_min="Train", score_min="Score").items():
            M[f"Cost{n}{t.capitalize()}"] = f"{c[q]:.2f}" if q == "actor_ms" else f"{c[q]:.1f}" if q == "decode_ms" else f"{c[q]:.0f}"
        M[f"CostParameters{t.capitalize()}"] = f"{c['actor_parameters'] // 1000}\\,000"
    (a.out / "numbers.tex").write_text("% written by scripts/make_tables.py from results/summary.json\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(M.items())))
    print(len(M), "numbers")
