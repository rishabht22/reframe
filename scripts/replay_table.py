#!/usr/bin/env python3
"""Summary of a finished replay experiment (scripts/replay_controllers.py): mean score per method and condition, and paired differences.

  python scripts/replay_table.py --config configs/redesign/e2_object_error.json     # -> results/<name>/table.json

The score is the objective the controllers were trained for.  "minus_frozen" compares with the frozen policy under the same condition, "minus_trained" with the
last evaluation of the training run ("frozen": its first one), i.e. the same episodes under normal conditions.  An optional "pairs" entry in the config, [[a, b], ...],
adds method a minus method b under the same condition.  Pairs share a training seed; 95% t intervals over seeds.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from confirmatory import t_interval  # noqa: E402

from reframe.paths import REPO  # noqa: E402


def build(cfg, replay, trained) -> dict:
    """``replay(condition, method, seed)`` and ``trained(method, seed)`` return scores."""
    seeds, out = {m: sorted(cfg["seeds"] + cfg.get("more_seeds", {}).get(m, [])) for m in cfg["methods"]}, {}
    for c in cfg["conditions"]:
        score = {m: {s: replay(c, m, s) for s in seeds[m]} for m in cfg["methods"]}
        out[c] = {m: dict(per_seed=d, **t_interval(list(d.values())), minus_trained=t_interval([v - trained(m, s) for s, v in d.items()])) for m, d in score.items()}
        for m in cfg["methods"]:
            if m != "frozen" and "frozen" in score:
                out[c][m]["minus_frozen"] = t_interval([v - score["frozen"][s] for s, v in score[m].items()])
        for a, b in cfg.get("pairs", []):
            out[c][a][f"minus_{b}"] = t_interval([v - score[b][s] for s, v in score[a].items()])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    cfg = json.loads(Path(ap.parse_args().config).read_text())
    src = json.loads((REPO / cfg["source"]).read_text())
    first = next(iter(src["methods"]))
    read = lambda name, f: json.loads((REPO / "results" / name / f).read_text())

    def trained(m, s):
        r = read(src["name"], f"{first if m == 'frozen' else m}_s{s}.json")["summary"]
        when = "start" if m == "frozen" else "final"
        return r.get(f"{when}_objective", r[f"{when}_success"])
    t = build(cfg, lambda c, m, s: read(cfg["name"], f"{c}_{m}_s{s}.json")["objective"], trained)
    (REPO / "results" / cfg["name"] / "table.json").write_text(json.dumps(dict(config=cfg, table=t), indent=1))
    f = lambda d: f"{100 * d['mean']:+5.1f} [{100 * d['ci95'][0]:+5.1f}, {100 * d['ci95'][1]:+5.1f}]"
    for c, rows in t.items():
        print(c)
        for m, d in rows.items():
            print(f"   {m:12s} n={d['n']:2d} score {100 * d['mean']:5.1f}" + "".join(f"  {k} {f(v)}" for k, v in d.items() if k.startswith("minus_")))


if __name__ == "__main__":
    main()
