#!/usr/bin/env python3
"""Does PPO walk at random?  Its cost predicted from three numbers that are known before training.

    python scripts/walk.py configs/phase3/<name>.json predict     writes results/<name>/prediction.json
    python scripts/walk.py configs/phase3/<name>.json judge       writes results/<name>/outcome.json

PPO with a KL limit delta per update moves the controller by about delta nats per decision in each of its K updates.  If the updates point in unrelated directions, their squared lengths add:
after K updates a decision costs K delta nats and an episode of T decisions costs K delta T.  If they all point the same way, the cost grows with K^2.  T is taken from the recordings of the
frozen policy, K from the step budget.  "growth" is the slope of log KL per decision against log update after the first tenth of training: 1 for a random walk, 2 for a straight line.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def growth(kl):
    n = np.arange(1, len(kl) + 1)
    s = slice(max(4, len(kl) // 10), None)
    return float(np.polyfit(np.log(n[s]), np.log(np.asarray(kl, float)[s]), 1)[0])


def forecast(cfg):
    from reframe.generators.registry import load_generator
    train, out = json.loads((ROOT / cfg["training"]).read_text()), []
    for s, m, seed in cfg["runs"]:
        t = {**train.get("train", {}), **train["settings"][s].get("train", {}), **train["methods"][m]}
        p, dl, per = train["settings"][s]["policy"], t.get("target_kl", 0.01), t.get("decisions_per_update", 1024)
        T = json.loads((ROOT / f"results/{cfg['measurement']}/{p}.json").read_text())["decisions_per_episode"]
        K = int(np.ceil(t["budget"] / (per * load_generator(p).spec.execute)))
        out.append(dict(setting=s, method=m, seed=seed, policy=p, updates=K, limit=dl, decisions=T, nats=K * dl * T))
    return out


def judge(cfg):
    train = json.loads((ROOT / cfg["training"]).read_text())
    P, straight = json.loads((ROOT / f"results/{cfg['name']}/prediction.json").read_text()), set(cfg["predictable"])
    R = []
    for q in P["runs"]:
        d = json.loads((ROOT / f"results/{train['name']}/{q['setting']}__{q['method']}__s{q['seed']}.json").read_text())
        R.append(q | dict(measured=d["evals"][-1]["cost"], growth=growth([u["prior_kl"] for u in d["log"]]), start=d["start"], final=d["final"]))
    x, y = (np.log([r[k] for r in R]) for k in ("nats", "measured"))
    ratio = [r["measured"] / r["nats"] for r in R]
    g = {k: [r["growth"] for r in R if (r["policy"] in straight) is k] for k in (True, False)}
    out = dict(runs=len(R), log_correlation=float(np.corrcoef(x, y)[0, 1]), median_ratio=float(np.median(ratio)), median_ratio_others=float(np.median([a for a, r in zip(ratio, R) if r["policy"] not in straight])),
               growth_others=float(np.mean(g[False])), growth_predictable=float(np.mean(g[True])) if g[True] else None, points=R)
    out["passed"] = dict(cost=bool(out["log_correlation"] >= 0.85 and 1 / 2 <= out["median_ratio_others"] <= 2), walk=bool(out["growth_others"] < 1.3 and (not g[True] or out["growth_predictable"] > 1.3)))
    (ROOT / f"results/{cfg['name']}/outcome.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "points"}, indent=1))
    for r in R:
        print(f"{r['setting']:26s} {r['method']:10s} s{r['seed']}  predicted {r['nats']:5.0f}  measured {r['measured']:5.0f}  growth {r['growth']:.2f}  success {r['start']:.2f} -> {r['final']:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("stage", choices=("predict", "judge"))
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    if a.stage == "judge":
        return judge(cfg)
    train, F = json.loads((ROOT / cfg["training"]).read_text()), forecast(cfg)
    there = [q for q in F if (ROOT / f"results/{train['name']}/{q['setting']}__{q['method']}__s{q['seed']}.json").exists()]
    assert not there, f"already run: {there}"
    f = ROOT / f"results/{cfg['name']}/prediction.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(dict(config=a.config, runs=F), indent=1))
    for q in F:
        print(f"{q['setting']:26s} {q['method']:10s} s{q['seed']}  K {q['updates']}  T {q['decisions']:.0f}  -> {q['nats']:.0f} nats")


if __name__ == "__main__":
    main()
