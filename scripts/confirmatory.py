#!/usr/bin/env python3
"""The registered analysis of the confirmatory experiment (RESEARCH_PLAN.md, section 9).

  python scripts/confirmatory.py --spec configs/redesign/confirmatory.json     # -> results/confirmatory/analysis.json

Spec: {"settings": [{"name", "config", "metric" ("success_auc" or "objective_auc")}], "ours", "reference", "others": [...]}.

Primary: for each training seed, the difference ours - reference is averaged over the settings; the estimate is the mean over seeds
with a 95% t interval.  It is "supported" if the interval lies above zero, "contradicted" if below, else "unresolved".  Everything
else (each setting alone, ours against the other methods, final scores) is secondary and only described.  A missing run is an error.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from reframe.paths import REPO  # noqa: E402

FINAL = {"success_auc": "final_success", "objective_auc": "final_objective"}


def t_interval(values) -> dict:
    from scipy.stats import t
    v = np.asarray(values, float)
    h = float(t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return dict(n=len(v), mean=float(v.mean()), std=float(v.std(ddof=1)), ci95=[float(v.mean() - h), float(v.mean() + h)])


def analyse(spec, load) -> dict:
    """``load(config name, method, seed) -> summary``."""
    out, per_setting = dict(spec=spec, settings={}), []
    for s in spec["settings"]:
        cfg, x = s["cfg"], s["metric"]
        seeds = lambda m: cfg["methods"][m].get("seeds", cfg["seeds"])
        value = lambda m, metric: {k: load(cfg["name"], m, k).get(metric) for k in seeds(m)}
        diff = lambda a, b, metric: {k: value(a, metric)[k] - value(b, metric)[k] for k in seeds(a) if k in seeds(b)}
        ours, ref = spec["ours"], spec["reference"]
        d = diff(ours, ref, x)
        start = {k: load(cfg["name"], ours, k)["start" + FINAL[x][5:]] for k in seeds(ours)}      # the frozen policy, on the same episodes
        row = dict(metric=x, start=t_interval(list(start.values())), difference=dict(per_seed=d, **t_interval(list(d.values()))), final_difference=t_interval(list(diff(ours, ref, FINAL[x]).values())), methods={})
        for m in cfg["methods"]:
            auc, fin = value(m, x), value(m, FINAL[x])
            gain = {k: fin[k] - start[k] for k in fin}
            r = dict(final=dict(per_seed=fin, **t_interval(list(fin.values()))), gain=dict(per_seed=gain, **t_interval(list(gain.values()))))
            if None not in auc.values():                            # a constant-noise search has no learning curve
                r["auc"] = dict(per_seed=auc, **t_interval(list(auc.values())))
            if m != ours and m in spec["others"]:
                r["ours_minus_this_final"] = t_interval(list(diff(ours, m, FINAL[x]).values()))
                if "auc" in r:
                    r["ours_minus_this_auc"] = t_interval(list(diff(ours, m, x).values()))
            row["methods"][m] = r
        out["settings"][s["name"]] = row
        per_setting.append(d)
    if any(list(d) != list(per_setting[0]) for d in per_setting):
        raise ValueError("the primary comparison needs the same seeds in every setting")
    avg = {k: float(np.mean([d[k] for d in per_setting])) for k in per_setting[0]}
    p = t_interval(list(avg.values()))
    lo, hi = p["ci95"]
    out["primary"] = dict(per_seed=avg, **p, verdict="supported" if lo > 0 else "contradicted" if hi < 0 else "unresolved")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    spec = json.loads(Path(ap.parse_args().spec).read_text())
    for s in spec["settings"]:
        s["cfg"] = json.loads((REPO / s["config"]).read_text())
    r = analyse(spec, lambda name, m, k: json.loads((REPO / "results" / name / f"{m}_s{k}.json").read_text())["summary"])
    for s in r["spec"]["settings"]:
        del s["cfg"]
    dst = REPO / "results/confirmatory/analysis.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(r, indent=1))
    f = lambda d: f"{d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] n={d['n']}"
    print("PRIMARY", f(r["primary"]), r["primary"]["verdict"])
    for n, row in r["settings"].items():
        print(f"{n}: {row['metric']} {f(row['difference'])}; final {f(row['final_difference'])}")
        for m, q in row["methods"].items():
            print(f"   {m:16s} auc {q['auc']['mean']:.3f}" if "auc" in q else f"   {m:16s} auc   -  ", f"final {q['final']['mean']:.3f} gain {f(q['gain'])}",
                  f"ours minus this: auc {f(q['ours_minus_this_auc'])}" if "ours_minus_this_auc" in q else "")


if __name__ == "__main__":
    main()
