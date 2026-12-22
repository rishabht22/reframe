#!/usr/bin/env python3
"""Tables for one experiment matrix, from the committed per-run files in results/<name>/.

  python scripts/summarise_matrix.py --config configs/redesign/<name>.json [--reference phase_k2]

Unit of replication: the training seed.  Reports every seed, the mean, and for each method the seed-by-seed difference to
the reference, with a t-based 95% interval once there are 5 seeds.  Missing runs are listed, never filled in.  Writes
results/<name>/table.json.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from reframe.experiments.stats import paired_differences  # noqa: E402
from reframe.paths import REPO  # noqa: E402

METRICS = ("success_auc", "final_success", "objective_auc", "final_objective")     # the last two only for new objectives


def summarise(cfg, folder, reference=None):
    runs, missing = {}, []
    for m in cfg["methods"]:
        for s in cfg["methods"][m].get("seeds", cfg["seeds"]):
            f = folder / f"{m}_s{s}.json"
            if f.exists():
                runs.setdefault(m, {})[s] = json.loads(f.read_text())["summary"]
            else:
                missing.append(f"{m}_s{s}")
    out = dict(name=cfg["name"], missing=missing, methods={})
    for m, by_seed in runs.items():
        first = next(iter(by_seed.values()))
        row = dict(n_seeds=len(by_seed), k=first.get("k"), start_success={s: r.get("start_success") for s, r in by_seed.items()})
        if "start_objective" in first:
            row["start_objective"] = {s: r["start_objective"] for s, r in by_seed.items()}
        for x in METRICS:
            if x not in first:                                 # e.g. a constant-noise search has no learning curve
                continue
            v = {s: r[x] for s, r in by_seed.items()}
            row[x] = dict(per_seed=v, mean=float(np.mean(list(v.values()))), std=float(np.std(list(v.values()), ddof=1)) if len(v) > 1 else None)
            if reference and m != reference and reference in runs and x in next(iter(runs[reference].values())):
                row[x]["minus_reference"] = paired_differences(v, {s: r[x] for s, r in runs[reference].items()})
        out["methods"][m] = row
    out["reference"] = reference
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True); ap.add_argument("--reference")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    folder = REPO / "results" / cfg["name"]
    t = summarise(cfg, folder, a.reference)
    (folder / "table.json").write_text(json.dumps(t, indent=1))
    for m, r in t["methods"].items():
        print(f"{m:24s} k={r['k'] or '-':<3} n={r['n_seeds']}", end="")
        for x in METRICS:
            if x in r:
                d = r[x].get("minus_reference")
                print(f"  {x} {r[x]['mean']:.3f}", f"({d['mean']:+.3f}{' ' + str(np.round(d['ci95'], 3)) if d['ci95'] else ''})" if d else "", end="")
        print()
    if t["missing"]:
        print("missing:", " ".join(t["missing"]))
