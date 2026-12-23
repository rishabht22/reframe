#!/usr/bin/env python3
"""How much does each noise condition change the success of a frozen policy?  Paired over episodes, from finished scripts/noise_parts.py runs (C4, C5).

  python scripts/noise_changes.py --results c4_noise_removed --reference all --mean random=without_random_1,without_random_2,without_random_3
  python scripts/noise_changes.py --results c5_noise_scale --reference scale_100          # -> results/<name>/changes.json

All conditions meet the same episodes, so the success of an episode is compared with its own success under the reference; intervals are 95% t intervals over episodes.
--mean averages several conditions (the random draws) episode by episode; every other condition is then also compared with this mean.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np  # noqa: E402
from confirmatory import t_interval  # noqa: E402

from reframe.paths import REPO  # noqa: E402


def changes(success, reference, group=None) -> dict:
    """``success``: {condition: [0/1 per episode]}; ``group``: (name, [conditions]) or None."""
    x = {c: np.array(v, float) for c, v in success.items()}
    if group:
        x[group[0]] = np.mean([x[c] for c in group[1]], 0)
    diff = lambda a, b: {k: v for k, v in t_interval(list(a - b)).items() if k != "per_seed"}
    out = {c: dict(success=float(v.mean()), minus_reference=diff(v, x[reference])) for c, v in x.items() if c != reference}
    if group:
        for c in out:
            if c != group[0] and c not in group[1]:
                out[c][f"minus_{group[0]}"] = diff(x[c], x[group[0]])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True); ap.add_argument("--reference", required=True); ap.add_argument("--mean")
    a = ap.parse_args()
    d = REPO / "results" / a.results
    cfg = json.loads((d / "table.json").read_text())["config"]
    group = (a.mean.split("=")[0], a.mean.split("=")[1].split(",")) if a.mean else None
    out = {p: changes({c: [r["success"] for r in json.loads((d / f"{p}_{c}.json").read_text())["episodes"]] for c in cfg["conditions"]}, a.reference, group) for p in cfg["policies"]}
    (d / "changes.json").write_text(json.dumps(dict(reference=a.reference, group=group, changes=out), indent=1))
    show = lambda i: f"{100 * i['mean']:+6.1f} [{100 * i['ci95'][0]:+6.1f}, {100 * i['ci95'][1]:+6.1f}]"
    for p, r in out.items():
        for c, v in r.items():
            print(f"{p:10s} {c:18s} {100 * v['success']:5.1f}  " + "  ".join(f"{k} {show(i)}" for k, i in v.items() if k != "success"))


if __name__ == "__main__":
    main()
