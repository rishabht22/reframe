"""Run the registered analysis and write results/summary.json, from which figures, tables and all numbers in the text are made.

    python scripts/analyze.py

Inputs: results/main.jsonl.gz, results/online.jsonl.gz, results/confirm.jsonl.gz, results/extra.json, results/grasps.json (if present) and results/scores.json.
"""
import json
from pathlib import Path

from reframe.steer.analysis import summary
from reframe.steer.results import load

R = Path(__file__).resolve().parents[1] / "results"

if __name__ == "__main__":
    packed = lambda n: load(R / f"{n}.jsonl.gz") if (R / f"{n}.jsonl.gz").exists() else []
    read = lambda n: json.loads((R / n).read_text()) if (R / n).exists() else None
    S = summary(load(R / "main.jsonl.gz"), read("scores.json"), packed("online"), extra=read("extra.json"),
                closing=read("grasps.json"), confirm=packed("confirm"))

    def tidy(x):
        if isinstance(x, dict):
            return {k: tidy(v) for k, v in x.items()}
        if isinstance(x, list):
            return [tidy(v) for v in x]
        return round(x, 5) if isinstance(x, float) else x
    (R / "summary.json").write_text(json.dumps(tidy(S), indent=1) + "\n")
    P = S["prediction"]
    show = lambda d: f"{100 * d['mean']:+6.1f} [{100 * d['lo']:+6.1f}, {100 * d['hi']:+6.1f}]"
    print("P1, gain of the selected phase minus the mean of the others:", show(P["rules"]["score"]["advantage"]), "p", P["rules"]["score"]["p"])
    for k, c in S["cells"].items():
        print(f"\n{k}   selected: {' '.join(P['picks']['score'][k])}")
        for m, d in c.items():
            print(f"  {m:20s} {show(d['objective'])}   benchmark {100 * d['success']['mean']:5.1f}" + (f"   selected minus this {show(S['against'][k][m])}" if m in S["against"][k] else ""))
    print("\nrules for choosing a phase: gain")
    for k, d in P["rules"].items():
        print(f"  {k:18s} {show(d['gain'])}  minus others {show(d['advantage'])}" + (f"  rank correlation {d['spearman']:.2f}" if "spearman" in d else ""))
    for k, o in S.get("online", {}).items():
        print(f"\nonline, {k}")
        for m, d in o["final"].items():
            print(f"  {m:20s} final {show(d)}  mean during training {show(o['auc'][m])}  change {show(o['improvement'][m])}")
    if "second_policy" in S:
        d = S["second_policy"]
        print("\nsecond policy   selected:", *d["prediction"]["picks"]["score"]["can8_precise"], "  advantage", show(d["prediction"]["rules"]["score"]["advantage"]))
        for m, c in dict(d["cells"], selected=d["selected"]).items():
            print(f"  {m:20s} {show(c['objective'])}   benchmark {100 * c['success']['mean']:5.1f}")
    for k, d in S.get("offsets", {}).items():
        print(f"\nposition error, {k}")
        for m, c in d["rate"].items():
            print(f"  {m:20s} " + "   ".join(f"{sd}: {show(x)}" for sd, x in c.items()))
    for k, d in S.get("mixed", {}).items():
        print(f"\nmixed actors, {k}")
        for m, c in d.items():
            print(f"  {m:20s} {show(c)}   minus frozen {show(c['minus']['frozen'])}   minus selected {show(c['minus']['selected'])}")
    for k, d in S.get("budget", {}).items():
        print(f"\ngradient updates, {k}")
        for m, c in d["rate"].items():
            print(f"  {m:12s} " + "   ".join(f"{n}: {show(v)}" for n, v in c.items()))
        for m, c in d["minus_everywhere"].items():
            print(f"  {m:12s} minus everywhere " + "   ".join(f"{n}: {show(v)}" for n, v in c.items()))
        if "phases" in d:
            print("  40000 updates: " + "   ".join(f"{p} {show(v)}" for p, v in d["phases"].items()) + f"   selected minus the others {show(d['advantage'])}")
    if "confirm" in S:
        d = S["confirm"]
        print(f"\nfollow-up on {len(d['replicates'])} new replicates")
        for k, c in {**d["cells"], "mean": d["mean"]}.items():
            print(f"  {k:16s} " + "   ".join(f"{m} {show(v)}" for m, v in c.items()))
        for n, c in d["overall"].items():
            print(f"  {n:20s} {show(c)}  p {c['p']:.4f}   " + "   ".join(f"{k} {show(v[n])}" for k, v in d["against"].items()))
    if "sensitivity" in S:
        print("\nsame choice of phase with fewer episodes or other thresholds:", S["sensitivity"]["mean"])
    for k, d in S.get("grasps", {}).items():
        print(f"\nfirst closing, {k}, {d['coordinate']} [mm]")
        for m, v in d["methods"].items():
            print(f"  {m:12s} mean {1000 * v['mean']['mean']:6.1f}  sd {1000 * v['sd']['mean']:5.1f}  closed {v['closed']['mean']:.3f}  lifted {v['lifted']['mean']:.3f}"
                  f"  well placed {v['placed']['mean']:.3f}  success if so {v['success_placed']['mean']:.3f}, if not {v['success_not_placed']['mean']:.3f}")
    print("\nsum of the four single-phase gains against steering all phases")
    for k, d in S["additivity"].items():
        print(f"  {k:16s} sum {show(d['sum'])}   all {show(d['everywhere'])}" + (f"   limit per phase {show(d['everywhere_phase'])}" if d["everywhere_phase"] else ""))
