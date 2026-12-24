#!/usr/bin/env python3
"""How do episodes end?  Sorts replayed Can episodes into five outcomes and compares each controller with the frozen policy.

  python scripts/failure_analysis.py --config configs/redesign/e3_failures.json     # -> results/<name>/table.json

Config: {"name", "rule" (config with the phase rule: height of the resting can, 2 cm lift), "settings": {setting: {"replay" (name of a
finished replay with paths), "condition", "also" (optional: {row name: [replay, condition, method]}, for rows from other replays of the same
episodes)}}}.  Every episode has exactly one outcome:
  met        the objective was met
  missed     the benchmark task succeeded, but not the objective (too far from the middle of the bin, or too late)
  held       lifted, and still off the table when time ran out
  dropped    lifted, and at the end lying somewhere else than in its bin compartment
  not lifted the can never rose by 2 cm
Shares are computed per training seed; differences to the frozen policy are paired by seed, with 95% t intervals over seeds.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np  # noqa: E402
from confirmatory import t_interval  # noqa: E402

from reframe.paths import REPO, RUNS_ROOT  # noqa: E402

OUTCOMES = ("met", "missed", "held", "dropped", "not lifted")
HEIGHT = 11                                                                      # height of the object in the observation


def outcome(row, heights, rest, lift) -> str:
    """``row``: record of one episode; ``heights``: object height at every decision and at the end."""
    if row["objective"]:
        return "met"
    if row["success"]:
        return "missed"
    up = np.asarray(heights) > rest + lift
    return "not lifted" if not up.any() else "held" if up[-1] else "dropped"


def table(files, rule) -> dict:
    """``files``: {method: {seed: (records, paths)}} -> shares per method, and differences to "frozen"."""
    share = {m: {s: {k: float(np.mean([outcome(r, z[f"ep{e:03d}"][:, HEIGHT], rule["rest_z"], rule["lift"]) == k for e, r in enumerate(rows)])) for k in OUTCOMES}
                 for s, (rows, z) in d.items()} for m, d in files.items()}
    out = {}
    for m, d in share.items():
        out[m] = {k: dict(per_seed={s: d[s][k] for s in d}, mean=float(np.mean([d[s][k] for s in d]))) for k in OUTCOMES}
        if m != "frozen":
            for k in OUTCOMES:
                out[m][k]["minus_frozen"] = t_interval([d[s][k] - share["frozen"][s][k] for s in d])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    cfg = json.loads(Path(ap.parse_args().config).read_text())
    rule, res = json.loads((REPO / cfg["rule"]).read_text())["phase_rule"], {}
    for name, s in cfg["settings"].items():
        spec = json.loads((REPO / "configs/redesign" / f"{s['replay']}.json").read_text())
        rows = {m: (s["replay"], s["condition"], m) for m in spec["methods"]} | s.get("also", {})
        files = {name_: {str(k): (json.loads((REPO / "results" / r / f"{c}_{m}_s{k}.json").read_text())["episodes"],
                                  np.load(RUNS_ROOT / "replay" / r / f"{c}_{m}_s{k}.npz")) for k in spec["seeds"]} for name_, (r, c, m) in rows.items()}
        res[name] = table(files, rule)
        print(name)
        for m, d in res[name].items():
            print(f"   {m:24s}", "  ".join(f"{k} {100 * d[k]['mean']:4.1f}" + (f" ({100 * d[k]['minus_frozen']['mean']:+5.1f})" if m != "frozen" else "        ") for k in OUTCOMES))
    dst = REPO / "results" / cfg["name"] / "table.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(dict(config=cfg, table=res), indent=1))


if __name__ == "__main__":
    main()
