#!/usr/bin/env python3
"""Registered secondary measures of the final runs: benchmark success and completion time, next to the objective (RESEARCH_PLAN.md, section 9).

  python scripts/secondary.py --spec configs/redesign/confirmatory.json     # -> results/confirmatory/secondary.json

For every method: benchmark success after training and the median length of successful episodes in seconds, each also minus the frozen policy on the
same episodes, paired by training seed, 95% t intervals.  Descriptive only.  The registered analysis is scripts/confirmatory.py.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np  # noqa: E402
from confirmatory import t_interval  # noqa: E402

from reframe.paths import REPO  # noqa: E402

STEP = 0.05                                                                       # seconds per robot step


def measures(outcomes, lengths) -> dict:
    ok = np.array(list(outcomes)) == "1"
    return dict(benchmark=float(ok.mean()), seconds=float(STEP * np.median(np.array(lengths)[ok])))


def compare(after, before) -> dict:
    """``after`` and ``before``: {seed: measures}."""
    return {k: dict(per_seed={s: after[s][k] for s in after}, **t_interval([after[s][k] for s in after]), minus_frozen=t_interval([after[s][k] - before[s][k] for s in after]))
            for k in ("benchmark", "seconds")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    spec, out = json.loads(Path(ap.parse_args().spec).read_text()), {}
    for s in spec["settings"]:
        cfg = json.loads((REPO / s["config"]).read_text())
        read = lambda m, k: json.loads((REPO / "results" / cfg["name"] / f"{m}_s{k}.json").read_text())["summary"]
        frozen = {k: measures(*(read(spec["ours"], k)["evals"][0][x] for x in ("outcomes", "lengths"))) for k in cfg["seeds"]}
        out[s["name"]] = dict(frozen={k: t_interval([frozen[i][k] for i in frozen]) for k in ("benchmark", "seconds")}, methods={})
        for m, c in cfg["methods"].items():
            last = {k: (lambda r: r["evals"][-1] if "evals" in r else r)(read(m, k)) for k in c.get("seeds", cfg["seeds"])}
            out[s["name"]]["methods"][m] = compare({k: measures(r["outcomes"], r["lengths"]) for k, r in last.items()}, {k: frozen[k] for k in last})
        for m, r in out[s["name"]]["methods"].items():
            print(s["name"], f"{m:16s}", "  ".join(f"{k} {v['mean']:.3f} ({v['minus_frozen']['mean']:+.3f} [{v['minus_frozen']['ci95'][0]:+.3f}, {v['minus_frozen']['ci95'][1]:+.3f}])" for k, v in r.items()))
    dst = REPO / "results/confirmatory/secondary.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
