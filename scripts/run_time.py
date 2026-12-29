#!/usr/bin/env python3
"""Computing time of the complete runs on one CPU core: median time between two saved controllers, times the number of iterations.

    python scripts/run_time.py y16_ours          # -> results/cost/y16_ours.json, paper/cost_numbers.tex

The median is used because a run that is stopped and continued has a gap.  Needs the controller files in artifacts/phase3/<stage>/.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from claims import register  # noqa: E402


def hours(folder, iterations):
    t = np.sort([f.stat().st_mtime for f in folder.glob("controller_[0-9]*.pt")])
    return float(np.median(np.diff(t)) * iterations / 3600)


def main(stage):
    out = {}
    for f in sorted((ROOT / "results" / stage).glob("*.json")):
        r = json.loads(f.read_text())
        out[f.stem] = dict(hours=hours(ROOT / "artifacts/phase3" / stage / f.stem, len(r["history"])), iterations=len(r["history"]), steps=int(sum(h["steps"] for h in r["history"])))
        print(f"{f.stem:44s} {out[f.stem]['hours']:.1f} h")
    (ROOT / "results/cost").mkdir(exist_ok=True)
    (ROOT / f"results/cost/{stage}.json").write_text(json.dumps(out, indent=1))
    h = [v["hours"] for v in out.values()]
    N = dict(SteerHoursLow=f"{min(h):.1f}", SteerHoursHigh=f"{max(h):.1f}")
    (ROOT / "paper/cost_numbers.tex").write_text("% written by scripts/run_time.py\n" + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in N.items()) + "\n")
    register("python scripts/run_time.py " + stage, [(k, v, "hours of one complete run on one CPU core: " + ("shortest" if "Low" in k else "longest"), f"results/cost/{stage}.json") for k, v in N.items()])


if __name__ == "__main__":
    main(Path(sys.argv[1]).name)
