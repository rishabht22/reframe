"""Pack the evaluations made after training into results/extra.json: position errors (scripts/eval_robust.py), mixed actors
(scripts/eval_mixed.py) and the composed actors of the follow-up.

    python scripts/pack_extra.py

For every condition, method and replicate it keeps the outcome of each episode, in the order of the evaluation seeds.
"""
import json
from pathlib import Path

from reframe.steer.analysis import CONDITIONS, LABEL
from reframe.steer.seeds import runs_root


def outcomes(path):
    with open(path) as f:
        return [int(json.loads(l)["objective"]) for l in f]


def main():
    out = dict(offset={}, mixed={}, confirm={})
    for ckpt, objective in CONDITIONS:
        for kind, root, pattern in (("offset", "main", "offset_*.jsonl"), ("mixed", "mixed", "eval.jsonl"), ("confirm", "confirm", "eval.jsonl")):
            for f in sorted((runs_root() / root / ckpt / objective).glob(f"{'composed' if kind == 'confirm' else '*'}/r*/{pattern}")):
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
