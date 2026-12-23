#!/usr/bin/env python3
"""Final controllers with and without the random noise inside the directions they steer, and the frozen policy without the same noise (C4b, E5).

  python scripts/own_noise.py --config configs/redesign/e5_acting_without_own_noise.json     # -> results/<name>/table.json

Config: {"name", "ours", "reference", "settings": {setting: {"controllers" and, optionally, "frozen": names of finished replays (scripts/replay_controllers.py)}}}.
Scores are the objective of the setting.  "sampled" is the last evaluation of the training run, "without_own" the replay on the same episodes.  "better_mode" is the
way of acting with the higher mean over seeds, chosen for each method and setting on these same scores, so it flatters every method in the same way.  Differences are
paired by training seed, with 95% t intervals.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from confirmatory import t_interval  # noqa: E402

from reframe.paths import REPO  # noqa: E402


def compare(sampled, own, frozen, start, ours, reference) -> dict:
    """``sampled``, ``own``: {method: {seed: score}}; ``frozen``: {method whose directions lose their noise: {seed: score}}; ``start``: {seed: score of the frozen policy}."""
    full = lambda d: dict(per_seed=d, **t_interval(list(d.values())))
    diff = lambda a, b: full({s: a[s] - b[s] for s in a})
    out, best = dict(methods={}, frozen=full(start)), {}
    for m in own:
        s = {k: sampled[m][k] for k in own[m]}
        r = dict(sampled=full(s), without_own=full(own[m]), change=diff(own[m], s))
        r["better_mode"] = "without_own" if r["change"]["mean"] > 0 else "sampled"
        best[m] = own[m] if r["change"]["mean"] > 0 else s
        if m in frozen:
            r["frozen_without_this_noise"] = full(frozen[m])
            r["frozen_change"] = diff(frozen[m], start)
            r["controller_minus_frozen_both_without"] = diff(own[m], frozen[m])
        out["methods"][m] = r
    out["ours_minus_reference"] = dict(sampled=diff({k: sampled[ours][k] for k in own[ours]}, sampled[reference]), without_own=diff(own[ours], own[reference]), better_mode=diff(best[ours], best[reference]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    cfg, res = json.loads(Path(ap.parse_args().config).read_text()), {}
    spec = lambda name: json.loads((REPO / "configs/redesign" / f"{name}.json").read_text())
    score = lambda name, f: json.loads((REPO / "results" / name / f).read_text())["objective"]
    for setting, x in cfg["settings"].items():
        c = spec(x["controllers"])
        src = json.loads((REPO / c["source"]).read_text())["name"]
        run = lambda m, s: json.loads((REPO / "results" / src / f"{m}_s{s}.json").read_text())["summary"]
        final = lambda r, when: r.get(f"{when}_objective", r[f"{when}_success"])
        frozen = {}
        if "frozen" in x:
            f = spec(x["frozen"])
            frozen = {v["drop_noise"]: {s: score(x["frozen"], f"{k}_frozen_s{s}.json") for s in f["seeds"]} for k, v in f["conditions"].items()}
        res[setting] = compare({m: {s: final(run(m, s), "final") for s in c["seeds"]} for m in c["methods"]}, {m: {s: score(x["controllers"], f"without_own_{m}_s{s}.json") for s in c["seeds"]} for m in c["methods"]},
                               frozen, {s: final(run(c["methods"][0], s), "start") for s in c["seeds"]}, cfg["ours"], cfg["reference"])
    (REPO / "results" / cfg["name"]).mkdir(parents=True, exist_ok=True)
    (REPO / "results" / cfg["name"] / "table.json").write_text(json.dumps(dict(config=cfg, table=res), indent=1))
    p = lambda d: f"{100 * d['mean']:+5.1f} [{100 * d['ci95'][0]:+5.1f}, {100 * d['ci95'][1]:+5.1f}]"
    for setting, r in res.items():
        print(f"{setting}: frozen policy {100 * r['frozen']['mean']:.1f}")
        for m, d in r["methods"].items():
            print(f"   {m:12s} sampled {100 * d['sampled']['mean']:5.1f}  without own noise {100 * d['without_own']['mean']:5.1f}  change {p(d['change'])}" +
                  (f"  frozen without this noise {100 * d['frozen_without_this_noise']['mean']:5.1f}  controller minus frozen {p(d['controller_minus_frozen_both_without'])}" if "frozen_change" in d else ""))
        for k, d in r["ours_minus_reference"].items():
            print(f"   {cfg['ours']} minus {cfg['reference']}, {k:12s} {p(d)}")


if __name__ == "__main__":
    main()
