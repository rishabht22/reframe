"""Pack the evaluations made after training into results/extra.json: position errors (scripts/eval_robust.py) and mixed actors
(scripts/eval_mixed.py).

    python scripts/pack_extra.py

For every condition, method and replicate it keeps the outcome of each episode, in the order of the evaluation seeds. The controls without an
actor (*_noise) do not depend on the objective, so their episodes are judged under every objective of the task.
"""
import json
from pathlib import Path

from reframe.steer.analysis import CAN8, CONDITIONS, LABEL
from reframe.steer.objectives import OBJECTIVES
from reframe.steer.seeds import runs_root


def outcomes(path):
    with open(path) as f:
        return [int(json.loads(l)["objective"]) for l in f]


def judged(path, o):
    """Outcomes of the recorded episodes under the objective ``o``."""
    with open(path) as f:
        E = [json.loads(l) for l in f]
    return [int(e["success"] and e["length"] <= o.max_steps and (o.kind != "centered" or e["goal_dist"] < o.tol)) for e in E]


def main():
    out = dict(offset={}, mixed={})
    for ckpt, objective in [*CONDITIONS, (CAN8, "precise")]:
        for f in sorted((runs_root() / "mixed" / ckpt / "success").glob("*_noise/r?/eval.jsonl")) if objective != "success" and ckpt != CAN8 else ():
            out["mixed"].setdefault(LABEL[ckpt, objective], {}).setdefault(f.parts[-3], {})[f.parts[-2][1:]] = judged(f, OBJECTIVES[ckpt.split("_")[0]][objective])
        for kind, root, pattern in (("offset", "main", "offset_*.jsonl"), ("mixed", "mixed", "eval.jsonl")):
            for f in sorted((runs_root() / root / ckpt / objective).glob(f"*/r?/{pattern}")):
                method, r = f.parts[-3], f.parts[-2][1:]
                d = out[kind].setdefault(LABEL[ckpt, objective], {}).setdefault(method, {})
                if kind == "offset":
                    d = d.setdefault(f.stem.split("_")[1], {})
                d[r] = outcomes(f)
    p = Path(__file__).resolve().parents[1] / "results" / "extra.json"
    p.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    for kind, d in out.items():
        for c, ms in d.items():
            print(kind, c, {m: (len(v) if kind != "offset" else {sd: len(x) for sd, x in v.items()}) for m, v in ms.items()})


if __name__ == "__main__":
    main()
