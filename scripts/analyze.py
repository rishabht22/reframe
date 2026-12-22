"""Run the registered analysis and write results/summary.json, from which figures, tables and all numbers in the text are made.

    python scripts/analyze.py

Inputs: results/main.jsonl.gz, results/online.jsonl.gz, results/extra.json (if present) and results/scores.json.
"""
import json
from pathlib import Path

from reframe.steer.analysis import summary
from reframe.steer.results import load

R = Path(__file__).resolve().parents[1] / "results"

if __name__ == "__main__":
    online, extra = R / "online.jsonl.gz", R / "extra.json"
    S = summary(load(R / "main.jsonl.gz"), json.loads((R / "scores.json").read_text()), load(online) if online.exists() else [],
                extra=json.loads(extra.read_text()) if extra.exists() else None)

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
    if "sensitivity" in S:
        print("\nsame choice of phase with fewer episodes or other thresholds:", S["sensitivity"]["mean"])
