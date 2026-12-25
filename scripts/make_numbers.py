#!/usr/bin/env python3
"""Write every number used in the paper from committed result files.

  python scripts/make_numbers.py            # writes paper/phase_two/numbers.tex and claim_manifest.json
  python scripts/make_numbers.py --check    # fails if either file is out of date

A number appears in the text only as a macro defined here, so the text cannot drift away from the results.  Only the macros that paper/phase_two/main.tex
uses are written; run the script again after using a new one.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from confirmatory import t_interval  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
POLICIES = (("CanA", "c1_can", "can_dppo_e5000", "Can (5000)"), ("CanB", "c1_can_e8000", "can_dppo_e8000", "Can (8000)"),
            ("Square", "c1_square", "square_dsrl_td100_e3000", "Square"))


SETTINGS = (("D1", "Success", "Can (5000), benchmark success"), ("D2", "Precise", "Can (8000), precise placement"), ("D3", "Fast", "Can (8000), deadline"))


def half_up(x) -> str:
    """Round to an integer; .5 goes up, as readers expect (Python would round 50.5 to 50)."""
    return str(int(np.floor(x + 0.5 + 1e-9)))


def claims():
    out = []

    def add(macro, value, text, source):
        out.append(dict(id=macro, text=text, value=value, source=source, command="python scripts/make_numbers.py", status="verified"))

    base = json.loads((REPO / "results/base_success/result.json").read_text())
    for tag, run, ckpt, name in POLICIES:
        b = base[ckpt]
        add(f"Base{tag}", f"{100 * b['successes'] / b['episodes']:.1f}", f"{name}: success of the frozen policy in percent, {b['episodes']} episodes",
            "results/base_success/result.json")
        src = f"results/{run}/result.json"
        r = json.loads((REPO / src).read_text())
        add(f"GripShare{tag}", f"{100 * r['gripper_share_of_raw_response']:.0f}", f"{name}: gripper share of the raw response in percent", src)
        add(f"TopTenth{tag}", f"{100 * r['share_held_by_top_tenth_of_states']:.0f}", f"{name}: share of the raw response held by the top tenth of states, percent", src)
        for kn, k in (("Four", "4"), ("Eight", "8")):
            for kind, kd in (("Raw", "raw"), ("Bal", "balanced")):
                c = r["table"][kd][k]
                add(f"Arm{kind}{kn}{tag}", f"{c['arm']['mean']:.2f}", f"{name}: arm response kept by the {kd} basis, k = {k}, mean over 20 probe sets", src)
                add(f"Rep{kind}{kn}{tag}", f"{c['repeat']['mean']:.2f}", f"{name}: overlap of {kd} bases from different probe sets, k = {k}", src)
    src = "results/c1_can/episode.json"
    e = json.loads((REPO / src).read_text())
    arm, grip = np.array(e["arm"]), np.array(e["gripper"])
    add("EpArmLow", f"{arm.min():.1f}", "Can (5000), example episode: smallest arm response", src)
    add("EpArmHigh", f"{arm.max():.1f}", "Can (5000), example episode: largest arm response", src)
    add("EpGripMedian", f"{np.median(grip):.2f}", "Can (5000), example episode: median gripper response", src)
    add("EpGripHigh", f"{grip.max():.0f}", "Can (5000), example episode: largest gripper response", src)
    add("EpSpikes", str(int((grip > arm).sum())), "Can (5000), example episode: decisions where the gripper response exceeds the arm response", src)
    add("EpDecisions", str(len(grip)), "Can (5000), example episode: number of decisions", src)
    for tag, run, name in (("CanA", "can_v1", "Can (5000)"), ("CanB", "can_e8000_v1", "Can (8000)")):
        src = f"results/{run}/interfaces.json"
        m = json.loads((REPO / src).read_text())
        add(f"PrepSteps{tag}", f"{m['source_environment_steps']:,}".replace(",", "{,}"), f"{name}: robot steps of the rollouts used to rank the training directions", src)
        add(f"PrepEpisodes{tag}", str(len(m["config"]["source_episodes"])), f"{name}: rollouts used to rank the training directions", src)
        add(f"PrepStates{tag}", str(m["config"]["n_states"]), f"{name}: states used to rank the training directions", src)
    src = "results/b2_can_learner/table.json"
    t = json.loads((REPO / src).read_text())["methods"]
    mean = lambda d: sum(d.values()) / len(d)
    drop = [100 * (mean(m["start_success"]) - m["final_success"]["mean"]) for m in t.values()]
    add("SacDropLow", f"{min(drop):.0f}", "Can (5000), soft actor-critic, all 28 directions: smallest loss of success among four settings, points, two seeds", src)
    add("SacDropHigh", f"{max(drop):.0f}", "Can (5000), soft actor-critic, all 28 directions: largest loss of success among four settings, points, two seeds", src)
    for tag, run, key, metric, name in (("CanA", "b2b_can_ppo", "full_kl01_n1024", "success", "Can (5000), benchmark success"), ("CanB", "b5_can_precise_full", "full", "objective", "Can (8000), precise placement"),
                                         ("Fast", "b7_can_fast_full", "full", "objective", "Can (8000), deadline")):
        src = f"results/{run}/table.json"
        m = json.loads((REPO / src).read_text())["methods"][key]
        add(f"DevStart{tag}", half_up(100 * mean(m['start_' + metric])), f"{name}: score of the frozen policy, percent, two development seeds", src)
        add(f"DevEnd{tag}", half_up(100 * m['final_' + metric]['mean']), f"{name}: score after 100,000 steps of full steering, percent, two development seeds", src)
    src, sq = "results/b4_square_full/", []
    for s in (100, 101):
        ev = json.loads((REPO / f"results/b4_square_full/full_s{s}.json").read_text())["summary"]["evals"]
        sq.append([100 * next(e["success"] for e in ev if e["steps"] >= x) for x in (0, 100_000, 200_000)])
    for word, v in zip(("Start", "Mid", "End"), np.mean(sq, 0)):
        add(f"SquareFull{word}", f"{v:.1f}", f"Square: success of full steering, percent, two development seeds ({dict(Start='before training', Mid='after 100,000 steps', End='after 200,000 steps')[word]})", src)
    src = "results/c2_shift_effect/result.json"
    d = json.loads((REPO / src).read_text())["policies"]
    ratio, full = [], []
    for tag, run, _, name in POLICIES:
        r = d[run]["interfaces"]
        for kind, kd in (("Raw", "raw"), ("Bal", "balanced")):
            add(f"Flip{kind}{tag}", f"{100 * r[kd + '_k4']['flip']['mean']:.0f}", f"{name}: decisions with a gripper flip after a one-unit shift in the {kd} directions, percent, k = 4", src)
            add(f"Hand{kind}{tag}", f"{r[kd + '_k4']['arm_mm']['mean']:.0f}", f"{name}: change of commanded hand motion after a one-unit shift in the {kd} directions, mm, k = 4", src)
        ratio.append(r["balanced_k4"]["arm_mm"]["mean"] / r["raw_k4"]["arm_mm"]["mean"])
        full.append(max(abs(r["balanced_k8"][x]["mean"] / r["raw_k8"][x]["mean"] - 1) for x in ("arm_mm", "flip")))
    add("HandRatioLow", f"{min(ratio):.1f}", "Smallest ratio over policies, hand motion balanced / raw, k = 4", src)
    add("HandRatioHigh", f"{max(ratio):.1f}", "Largest ratio over policies, hand motion balanced / raw, k = 4", src)
    add("ShiftEightDiff", f"{100 * max(full):.0f}", "Largest relative difference between balanced and raw at k = 8 in either number, any policy, percent", src)
    src = "results/c3_noise_parts/table.json"
    t = json.loads((REPO / src).read_text())
    add("NoiseEpisodes", str(t["config"]["episodes"]), "Frozen policies with a part of their noise: episodes per condition", src)
    kept = (("All", "all", "all noise"), ("None", "none", "no noise"), ("Random", "only_random", "only the noise inside 4 random directions"))
    for tag, key, name in (("CanA", "can_e5000", "Can (5000)"), ("CanB", "can_e8000", "Can (8000)"), ("Square", "square", "Square")):
        for word, cond, what in kept:
            add(f"Noise{word}{tag}", half_up(100 * t["table"][key][cond]["success"]), f"{name}, frozen policy with {what}: success in percent, 200 episodes", src)
            if key != "square":                                                  # C3 counted the falling nut as lifted; C3b repeats two cases
                add(f"Lift{word}{tag}", half_up(100 * t["table"][key][cond]["lifted"]), f"{name}, frozen policy with {what}: episodes in which the can was lifted, percent", src)
    src = "results/c4_noise_removed/changes.json"
    t = json.loads((REPO / src).read_text())["changes"]
    for tag, key, name in (("CanA", "can_e5000", "Can (5000)"), ("CanB", "can_e8000", "Can (8000)"), ("Square", "square", "Square")):
        add(f"DropAll{tag}", half_up(100 * json.loads((REPO / "results/c4_noise_removed/table.json").read_text())["table"][key]["all"]["success"]), f"{name}, frozen policy with all noise, episodes of C4: success in percent", "results/c4_noise_removed/table.json")
        for word, cond in (("Bal", "without_balanced"), ("Raw", "without_raw"), ("Grip", "without_gripper"), ("Random", "random")):
            add(f"Drop{word}{tag}", half_up(100 * t[key][cond]["success"]), f"{name}, frozen policy without the noise in 4 directions ({cond}; random: mean of 3 draws): success in percent, 200 episodes", src)
        gain, loss = 100 * t[key]["without_balanced"]["minus_random"]["mean"], -100 * t[key]["without_raw"]["minus_random"]["mean"]
        add(f"DropBalGain{tag}", f"{gain:.0f}", f"{name}: success without the noise in the balanced directions minus without random ones, points, paired by episode", src)
        add(f"DropRawLoss{tag}", f"{loss:.0f}", f"{name}: success without the noise in random directions minus without the raw ones, points, paired by episode", src)
    src = "results/c5_noise_scale/changes.json"
    full, t = json.loads((REPO / "results/c5_noise_scale/table.json").read_text())["table"], json.loads((REPO / src).read_text())["changes"]
    for tag, key, name in (("CanA", "can_e5000", "Can (5000)"), ("CanB", "can_e8000", "Can (8000)"), ("Square", "square", "Square")):
        add(f"ScaleFull{tag}", half_up(100 * full[key]["scale_100"]["success"]), f"{name}, frozen policy with full noise, episodes of C5: success in percent", "results/c5_noise_scale/table.json")
        for word, cond, c in (("Nine", "scale_090", 0.9), ("ThreeQ", "scale_075", 0.75), ("Half", "scale_050", 0.5), ("Quarter", "scale_025", 0.25)):
            add(f"Scale{word}{tag}", half_up(100 * t[key][cond]["success"]), f"{name}, frozen policy with all noise multiplied by {c}: success in percent, 200 episodes", src)
        best = max(t[key].values(), key=lambda v: v["success"])["minus_reference"]                    # best of four scales, chosen on the same episodes
        add(f"ScaleGain{tag}", f"{100 * best['mean']:.1f}", f"{name}: gain of the best noise scale below 1 over full noise, points, paired by episode", src)
        add(f"ScaleGainLow{tag}", f"{100 * best['ci95'][0]:.1f}", f"{name}: lower end of the 95% interval of that gain, points", src)
        add(f"ScaleGainHigh{tag}", f"{100 * best['ci95'][1]:.1f}", f"{name}: upper end of the 95% interval of that gain, points", src)
    src = "results/c3b_square_lift/table.json"
    t = json.loads((REPO / src).read_text())["table"]["square"]
    for word, cond, what in kept[:2]:
        add(f"Lift{word}Square", half_up(100 * t[cond]["lifted"]), f"Square, frozen policy with {what}: episodes in which the nut was lifted, percent", src)
    out += confirmatory() + replays() + endings() + shift_sizes() + costs() + noise_modes() + scaled_noise()
    return out


def confirmatory():
    """Results of D1 to D3: areas under the curve (AUC) and final scores in percent, differences in points."""
    out, src, src2 = [], "results/confirmatory/analysis.json", "results/confirmatory/secondary.json"
    a, b = json.loads((REPO / src).read_text()), json.loads((REPO / src2).read_text())

    def add(macro, value, text, source=src):
        out.append(dict(id=macro, text=text, value=value, source=source, command="python scripts/make_numbers.py", status="verified"))

    def interval(macro, d, text, source=src):
        for word, x, what in (("", d["mean"], "mean"), ("Low", d["ci95"][0], "lower end of the 95% interval"), ("High", d["ci95"][1], "upper end of the 95% interval")):
            v = f"{100 * x:.1f}"
            add(macro + word, "0.0" if v == "-0.0" else v.replace("-", r"\ensuremath{-}"), f"{text}: {what}, points", source)

    interval("Primary", a["primary"], "Primary comparison, AUC of balanced minus raw, averaged over D1 to D3, ten seeds")
    each = a["primary"]["per_seed"].values()
    add("PrimaryMin", f"{100 * min(each):.1f}", "Smallest of the ten seed differences of the primary comparison, points")
    add("PrimaryMax", f"{100 * max(each):.1f}", "Largest of the ten seed differences of the primary comparison, points")
    names = dict(balanced_k4="Bal", raw_k4="Raw", gripper_k4="Grip", random_k4="Random", full="Full", residual="Residual", constant_noise="Constant")
    for s, tag, what in SETTINGS:
        r = a["settings"][s]
        interval(f"Auc{tag}", r["difference"], f"{what}: AUC of balanced minus raw, ten seeds")
        add(f"EndFrozen{tag}", half_up(100 * r["start"]["mean"]), f"{what}: score of the frozen policy on the evaluation episodes of ten seeds, percent")
        for m, word in names.items():
            d = r["methods"][m]
            add(f"End{word}{tag}", half_up(100 * d["final"]["mean"]), f"{what}: final score of {m}, percent")
            interval(f"Gain{word}{tag}", d["gain"], f"{what}: final score of {m} minus frozen policy, paired by seed")
            if "ours_minus_this_auc" in d:
                interval(f"Over{word}{tag}", d["ours_minus_this_auc"], f"{what}: AUC of balanced minus {m}, paired, five seeds")
        interval(f"BenchBal{tag}", b[s]["methods"]["balanced_k4"]["benchmark"]["minus_frozen"], f"{what}: benchmark success of balanced after training minus frozen policy", src2)
        add(f"TimeBal{tag}", f"{b[s]['methods']['balanced_k4']['seconds']['mean']:.1f}", f"{what}: median time of a successful episode with balanced directions, seconds, mean over seeds", src2)
        add(f"TimeFrozen{tag}", f"{b[s]['frozen']['seconds']['mean']:.1f}", f"{what}: median time of a successful episode with the frozen policy, seconds, mean over seeds", src2)
    src3 = "results/e1_number_of_directions/table.json"
    e = json.loads((REPO / src3).read_text())
    final = lambda m, k: [json.loads((REPO / "results" / ("d1_can_success" if k == 4 else "e1_number_of_directions") / f"{m}_k{k}_s{s}.json").read_text())["summary"]["final_success"] for s in e["seeds"]]
    for k, word in ((2, "Two"), (4, "Four"), (8, "Eight")):
        interval(f"Size{word}", e["by_k"][str(k)]["difference"], f"Can (5000), benchmark success, k = {k}: AUC of balanced minus raw, five seeds", src3)
        d = t_interval([x - y for x, y in zip(final("balanced", k), final("raw", k))])
        interval(f"SizeEnd{word}", d, f"Can (5000), benchmark success, k = {k}: final success of balanced minus raw, five seeds", "results/e1_number_of_directions/" if k != 4 else "results/d1_can_success/")
    for word, run, seeds in (("Dev", "b6_can_residual", range(100, 102)), ("Final", "d1_can_success", range(200, 205))):
        v = [json.loads((REPO / f"results/{run}/constant_noise_s{s}.json").read_text())["summary"]["final_success"] for s in seeds]
        for end, x in (("Low", min(v)), ("High", max(v))):
            add(f"Constant{word}{end}", half_up(100 * x), f"Can (5000), constant noise found by search, {end.lower()}est success of {len(v)} searches ({run}), percent", f"results/{run}/")
    return out


def replays():
    """Finished controllers evaluated again under other conditions (E2): scores in percent, differences in points."""
    out, src = [], "results/e2_object_error/table.json"
    t = json.loads((REPO / src).read_text())["table"]
    signed = lambda x: f"{100 * x:.1f}".replace("-0.0", "0.0").replace("-", r"\ensuremath{-}")
    for c, tag, what in (("error_10mm", "Ten", "object position wrong by 10 mm"), ("error_20mm", "Twenty", "object position wrong by 20 mm")):
        for m, word in (("frozen", "Frozen"), ("balanced_k4", "Bal"), ("raw_k4", "Raw"), ("full", "Full")):
            d = t[c][m]
            out.append((f"Shift{tag}{word}", half_up(100 * d["mean"]), f"Can (5000), {what}: success of {m}, percent, five seeds"))
            for key, k in (("minus_trained", "Loss"), ("minus_frozen", "Over")):
                if key in d:
                    for end, x in (("", d[key]["mean"]), ("Low", d[key]["ci95"][0]), ("High", d[key]["ci95"][1])):
                        out.append((f"Shift{tag}{k}{word}{end}", signed(x), f"Can (5000), {what}: {m}, {key.replace('_', ' ')}{' (95% interval)' if end else ''}, points, five seeds"))
    return [dict(id=i, text=x, value=v, source=src, command="python scripts/make_numbers.py", status="verified") for i, v, x in out]


def endings():
    """How the replayed episodes end (E3): shares in percent, and the change of one share in points."""
    out, src = [], "results/e3_failures/table.json"
    t = json.loads((REPO / src).read_text())["table"]
    for s, tag, what in SETTINGS:
        for m, word in (("frozen", "Frozen"), ("balanced_k4", "Bal"), ("raw_k4", "Raw"), ("gripper_k4", "Grip"), ("full", "Full")):
            for key, k in (("missed", "Missed"), ("held", "Held"), ("dropped", "Dropped"), ("not lifted", "NoLift")):
                d = t[s][m][key]
                out.append((f"{k}{word}{tag}", half_up(100 * d["mean"]), f"{what}: share of episodes that end '{key}', {m}, percent, five seeds"))
                if m == "balanced_k4":
                    for end, x in (("", d["minus_frozen"]["mean"]), ("Low", d["minus_frozen"]["ci95"][0]), ("High", d["minus_frozen"]["ci95"][1])):
                        out.append((f"{k}ChangeBal{tag}{end}", f"{100 * x:.1f}".replace("-", r"\ensuremath{-}"), f"{what}: change of the share '{key}' from the frozen policy, balanced{' (95% interval)' if end else ''}, points, five seeds"))
    return [dict(id=i, text=x, value=v, source=src, command="python scripts/make_numbers.py", status="verified") for i, v, x in out]


def signed_scores(out):
    """Returns the function that adds one score in percent, or one difference in points with its interval, to ``out``."""
    def add(macro, d, text, src, level=False):
        for end, x in (("", d["mean"]),) if level else (("", d["mean"]), ("Low", d["ci95"][0]), ("High", d["ci95"][1])):
            v = half_up(100 * x) if level else f"{100 * x:.1f}".replace("-0.0", "0.0").replace("-", r"\ensuremath{-}")
            out.append(dict(id=macro + end, text=text + (", percent" if level else f"{' (95% interval)' if end else ''}, points"), value=v, source=src, command="python scripts/make_numbers.py", status="verified"))
    return add


def noise_modes():
    """Finished controllers acting without any random noise (E4) and without the noise in their own directions (E5): scores in percent, differences in points."""
    add = signed_scores(out := [])
    read = lambda src: json.loads((REPO / src).read_text())["table"]
    names = dict(balanced_k4="Bal", raw_k4="Raw", gripper_k4="Grip", random_k4="Random", full="Full", residual="Residual")
    own = read(own_src := "results/e5_acting_without_own_noise/table.json")
    for s, tag, what in SETTINGS:
        t = read(src := f"results/e4_{s.lower()}_noise_free/table.json")["none"]
        for m, word in (names | {"frozen": "Frozen"}).items():
            add(f"Silent{word}{tag}", t[m], f"{what}: score of {m} without any random noise", src, level=True)
        for m, d in own[s]["methods"].items():
            w, n = names[m], f"{what}: {m}"
            add(f"Own{w}{tag}", d["without_own"], f"{n} without the random noise in its own directions", own_src, level=True)
            add(f"OwnWith{w}{tag}", d["sampled"], f"{n} with all noise, the same five seeds", own_src, level=True)
            add(f"OwnFrozen{w}{tag}", d["frozen_without_this_noise"], f"{n}: frozen policy without the noise in these directions", own_src, level=True)
            add(f"OwnChange{w}{tag}", d["change"], f"{n}: change from removing the noise in its own directions", own_src)
            add(f"OwnTrained{w}{tag}", d["controller_minus_frozen_both_without"], f"{n}: controller minus frozen policy, both without this noise", own_src)
        add(f"OwnStart{tag}", own[s]["frozen"], f"{what}: frozen policy with all noise, the same five seeds", own_src, level=True)
        ends = read(src := "results/e5_failures/table.json")[s]
        for m, w in (("balanced_k4", "Bal"), ("raw_k4", "Raw"), ("frozen_without_balanced", "FrozenBal"), ("frozen_without_raw", "FrozenRaw")):
            add(f"OwnNoLift{w}{tag}", ends[m]["not lifted"], f"{what}: share of episodes in which the can is never lifted, {m}, controllers without the noise in their own directions", src, level=True)
        add(f"OwnBetter{tag}", own[s]["ours_minus_reference"]["better_mode"], f"{what}: balanced minus raw, each in its better way of acting", own_src)
    return out


def scaled_noise():
    """The frozen policy and finished controllers acting with all random noise scaled down (E6): scores in percent, differences in points."""
    add = signed_scores(out := [])
    for s, tag, what in SETTINGS:
        src = f"results/e6_{s.lower()}_noise_scaled/table.json"
        t = json.loads((REPO / src).read_text())["table"]["scaled"]
        for m, w in (("frozen", "Frozen"), ("balanced_k4", "Bal"), ("raw_k4", "Raw")):
            add(f"Scaled{w}{tag}", t[m], f"{what}: score of {m} with all random noise scaled down", src, level=True)
            add(f"ScaledChange{w}{tag}", t[m]["minus_trained"], f"{what}: {m}, scaled noise minus normal noise", src)
        add(f"ScaledTrained{tag}", t["balanced_k4"]["minus_frozen"], f"{what}: balanced minus frozen policy, both with scaled noise", src)
        add(f"ScaledOver{tag}", t["balanced_k4"]["minus_raw_k4"], f"{what}: balanced minus raw, both with scaled noise", src)
    return out


def shift_sizes():
    """Root-mean-square length of the learned shift at the last update of D1 to D3, from the divergence to the unshifted noise (half its square)."""
    means = [np.mean([np.sqrt(2 * json.loads(f.read_text())["summary"]["updates"][-1]["prior_kl_new"]) for f in sorted((REPO / "results" / d).glob(f"{m}_s*.json"))])
             for d in ("d1_can_success", "d2_can_precise", "d3_can_fast") for m in ("balanced_k4", "raw_k4", "gripper_k4", "random_k4", "full")]
    return [dict(id=f"ShiftSize{w}", text=f"{t} mean over seeds of the root-mean-square learned shift at the end of training, over the steered methods and three settings", value=f"{v:.1f}",
                 source="results/d1_can_success/ results/d2_can_precise/ results/d3_can_fast/", command="python scripts/make_numbers.py", status="verified") for w, t, v in (("Low", "lowest", min(means)), ("High", "highest", max(means)))]


def costs():
    """Parameters, time per decision and training time (scripts/cost.py)."""
    src = "results/cost/cost.json"
    c = json.loads((REPO / src).read_text())
    p, t = c["parameters"], c["seconds_per_decision"]
    wall = [x / 60 for d in c["training_wall_seconds"].values() for m, x in d.items() if m in ("balanced_k4", "raw_k4", "gripper_k4", "random_k4", "full")]
    n = lambda x: f"{x:,}".replace(",", "{,}")
    rows = [("CostPolicyParams", n(p["frozen_policy"]), "parameters of the frozen policy"), ("CostFourParams", n(p["controller_k4"]), "parameters of the controller for four directions"),
            ("CostFullParams", n(p["controller_k28"]), "parameters of the controller for all 28 directions"), ("CostRankSeconds", f"{c['preparation']['ranking_seconds']:.0f}", "seconds to compute the responses for one ranking, one core"),
            ("CostPolicyMs", f"{1000 * t['policy']:.1f}", "time of one decision of the frozen policy, milliseconds, one core"), ("CostExtraMs", f"{1000 * (t['policy_and_controller'] - t['policy']):.1f}", "extra time of the controller per decision, milliseconds, one core"),
            ("CostWallLow", f"{min(wall):.0f}", "shortest mean wall-clock time of a training run over the steered methods and settings, minutes"), ("CostWallHigh", f"{max(wall):.0f}", "longest mean wall-clock time of a training run over the steered methods and settings, minutes")]
    return [dict(id=i, text=x, value=v, source=src, command="python scripts/make_numbers.py", status="verified") for i, v, x in rows]


def render():
    used = set(re.findall(r"\\([A-Za-z]+)", (REPO / "paper/phase_two/main.tex").read_text()))
    c = [x for x in claims() if x["id"] in used]
    tex = "% Generated by scripts/make_numbers.py. Do not edit.\n" + "".join(f"\\newcommand{{\\{x['id']}}}{{{x['value']}}}\n" for x in c)
    man = dict(schema="Each claim: id (LaTeX macro), text, value, source (committed file), command (recomputes it), status (verified | historical-unverified).",
               legacy_manifest="docs/legacy/claim_manifest.json", claims=c)
    return {REPO / "paper/phase_two/numbers.tex": tex, REPO / "paper/phase_two/claim_manifest.json": json.dumps(man, indent=1) + "\n"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    check = ap.parse_args().check
    for path, text in render().items():
        if check and (not path.exists() or path.read_text() != text):
            sys.exit(f"{path.relative_to(REPO)} is out of date; run scripts/make_numbers.py")
        if not check:
            path.write_text(text)
    print("up to date" if check else "written")
