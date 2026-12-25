"""Predicted against measured results: results/<measurement>/<policy>.json against results/<deployment>/.

    python scripts/law_table.py configs/phase3/<name>.json
"""
import json
import sys
from pathlib import Path

import numpy as np

from reframe.luck.law import predicted, predicted_score

ROOT = Path(__file__).resolve().parents[1]


def rows(cfg):
    out = []
    for f in sorted((ROOT / "results" / cfg["deployment"]["name"]).glob("*__c*.json")):
        d = json.loads(f.read_text())
        base = json.loads((f.parent / f"{d['policy']}__frozen.json").read_text())
        m = json.loads((ROOT / "results" / cfg["name"] / f"{d['policy']}.json").read_text())
        r2 = m["families"][d["family"]]["r2"]
        a, b = np.array(d["scores"], float), np.array(base["scores"], float)
        diff = a - b                                                   # same starts in both
        # the prediction starts from the frozen score on these very episodes, so that luck with the test starts is not counted as an error
        law = predicted(b.mean(), r2, d["dose"]) if m["binary"] else predicted_score(b.mean(), m["variance"], r2, d["dose"])
        unit = np.sqrt(m["variance"])                                  # gains are compared in standard deviations of the frozen score
        out.append(dict(policy=d["policy"], family=d["family"], dose=d["dose"], cost=d["cost"], r2=r2, frozen=float(b.mean()), law=float(law), score=float(a.mean()),
                        predicted_gain=float((law - b.mean()) / unit), gain=float(diff.mean() / unit), se=float(diff.std(ddof=1) / np.sqrt(len(diff)) / unit), unit=float(unit)))
    return out


def summary(R):
    p, g, s = (np.array([r[k] for r in R]) for k in ("predicted_gain", "gain", "se"))
    return dict(n=len(R), correlation=float(np.corrcoef(p, g)[0, 1]), slope=float(p @ g / (p @ p)), rms_error=float(np.sqrt(np.mean((p - g) ** 2))), chance=float(np.sqrt(np.mean(s ** 2))))


def main(path):
    R = rows(json.loads(Path(path).read_text()))
    print(f"{'policy':24s} {'family':16s} {'dose':>5s} {'cost':>6s} {'R2':>7s} {'frozen':>8s} {'law':>8s} {'real':>8s}   gain in sd: predicted, measured")
    for r in sorted(R, key=lambda r: (r["policy"], r["dose"], -r["r2"])):
        print(f"{r['policy']:24s} {r['family']:16s} {r['dose']:5.1f} {r['cost']:6.2f} {r['r2']:+.4f} {r['frozen']:8.3f} {r['law']:8.3f} {r['score']:8.3f}   {r['predicted_gain']:+.3f}  {r['gain']:+.3f} ± {r['se']:.3f}")
    for c in sorted({r["dose"] for r in R}):
        q = [r for r in R if r["dose"] == c]
        if len(q) > 2:
            print(f"dose {c}: " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in summary(q).items()))


if __name__ == "__main__":
    main(sys.argv[1])
