"""Predicted against measured success of the deployed controllers (results/<law> against results/<deployment>).

    python scripts/law_table.py x8_deploy [x7_law]
"""
import json
import sys
from pathlib import Path

import numpy as np

from reframe.luck.law import predicted, predicted_score

ROOT = Path(__file__).resolve().parents[1]


def rows(name, law_name="x7_law"):
    out = []
    for f in sorted((ROOT / "results" / name).glob("*__c*.json")):
        d = json.loads(f.read_text())
        base = json.loads((f.parent / f"{d['policy']}__frozen.json").read_text())
        law = json.loads((ROOT / "results" / law_name / f"{d['policy']}.json").read_text())
        j = law["judges"][d["judge"]]
        a, b = (np.array(q["scores"] if "scores" in q else [int(c) for c in q["outcomes"]], float) for q in (d, base))
        diff = a - b                                     # same starts in both
        # the prediction starts from the frozen success on these very episodes, so that luck with the test starts is not counted as an error
        out.append(dict(policy=d["policy"], judge=d["judge"], dose=d["dose"], cost=d["cost"], r2=j["r2"], frozen=float(b.mean()), success=float(a.mean()),
                        law=predicted(b.mean(), j["r2"], d["dose"]) if law.get("binary", True) else predicted_score(b.mean(), law["variance"], j["r2"], d["dose"]), gain=float(diff.mean()), se=float(diff.std(ddof=1) / np.sqrt(len(diff)))))
    return out


def main(name, law_name="x7_law"):
    R = rows(name, law_name)
    print(f"{'policy':24s} {'judge':16s} {'dose':>5s} {'cost':>6s} {'R2':>7s} {'frozen':>7s} {'law':>6s} {'real':>6s}  gain")
    for r in sorted(R, key=lambda r: (r["policy"], r["dose"], -r["r2"])):
        print(f"{r['policy']:24s} {r['judge']:16s} {r['dose']:5.1f} {r['cost']:6.2f} {r['r2']:+.4f} {r['frozen']:7.3f} {r['law']:6.3f} {r['success']:6.3f}  {r['gain']:+.3f} ± {r['se']:.3f}  (law {r['law'] - r['frozen']:+.3f})")
    for c in sorted({r["dose"] for r in R}):
        q = [r for r in R if r["dose"] == c]
        p, g, s = (np.array(v) for v in zip(*[(r["law"] - r["frozen"], r["gain"], r["se"]) for r in q]))
        if len(q) > 2:
            print(f"dose {c}: {len(q)} controllers, correlation of predicted and measured gain {np.corrcoef(p, g)[0, 1]:.2f}, slope {float(p @ g / (p @ p)):.2f}, rms error {np.sqrt(np.mean((p - g) ** 2)):.3f} (chance alone {np.sqrt(np.mean(s ** 2)):.3f})")


if __name__ == "__main__":
    main(*sys.argv[1:])
