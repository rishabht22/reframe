"""Pack the phase scores and the interface reports of the main replicates into results/scores.json and results/interfaces.json.

    python scripts/pack_scores.py
"""
import json
from pathlib import Path

from reframe.steer.analysis import LABEL
from reframe.steer.seeds import runs_root

OUT = Path(__file__).resolve().parents[1] / "results"


def main():
    scores, itf = {}, {}
    for r in range(1, 6):
        for (ckpt, objective), label in LABEL.items():
            f = runs_root() / "scores" / f"{ckpt}_{objective}_source_r{10 + r}_1200.json"
            if f.exists():
                scores.setdefault(label, {})[str(r)] = json.loads(f.read_text())
            f = runs_root() / "itf" / ckpt / f"source_r{10 + r}_1200" / "report_k8.json"
            if f.exists():
                itf.setdefault(ckpt, {})[str(r)] = json.loads(f.read_text())
    OUT.mkdir(exist_ok=True)
    for name, d in (("scores", scores), ("interfaces", itf)):
        (OUT / f"{name}.json").write_text(json.dumps(d, separators=(",", ":")) + "\n")
        print(name, {k: len(v) for k, v in d.items()})


if __name__ == "__main__":
    main()
