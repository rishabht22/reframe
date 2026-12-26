#!/usr/bin/env python3
"""The efficiency law against importance sampling, on the same recordings and the same controllers.

    python scripts/importance.py configs/phase3/y2_law.json [--policies ...]

A controller that shifts the noise by lam * mu(s) has the known density ratio exp(sum_t lam mu.x - lam^2 |mu|^2 / 2) to the frozen policy, so its score can also be estimated by
reweighting the recorded episodes.  This is exact with unlimited data and needs no assumption of small steps, but the weights spread out quickly: their variance is about exp(2 cost).
For every shift that was run, each start is weighted with the judge that was not fitted on it, and the self-normalised estimate is compared with the measured gain, next to the
prediction of the law.  Judges that choose among candidates have no closed density ratio and are left out of both.  Writes results/x17_importance.json.  "replayed_cut" sets negative estimates to zero, because the
law never predicts a loss.  Added after the results of Y2 were known.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np  # noqa: E402
import torch  # noqa: E402
from law_table import rows, summary  # noqa: E402

from reframe.generators.registry import load_generator  # noqa: E402
from reframe.luck.judge import Logs  # noqa: E402
from reframe.luck.law import replayed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def episode_terms(mu, x, row, n):
    """Per episode: sum of mu.x and sum of |mu|^2 / 2 over its decisions."""
    return np.bincount(row, (mu * x).sum(1), minlength=n), np.bincount(row, 0.5 * (mu ** 2).sum(1), minlength=n)


def read(folder):
    parts = [dict(np.load(f)) for f in sorted(folder.glob("[0-9]*.npz")) if ".tmp" not in f.name]
    out, e = [], 0
    for d in parts:
        eps = np.unique(d["episode"])
        out.append(dict(row=np.searchsorted(eps, d["episode"]) + e, obs=d["obs"], x=d["noise"].reshape(len(d["noise"]), -1), start=d["start"], score=d["score"]))
        e += len(eps)
    return {k: np.concatenate([q[k] for q in out]) for k in out[0]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("--policies", nargs="*"); ap.add_argument("--out", default="results/x17_importance.json")
    a = ap.parse_args()
    torch.set_num_threads(1)
    cfg, points = json.loads(Path(a.config).read_text()), []
    R = [r for r in rows(cfg) if r["family"] != "action"]
    for p in a.policies or cfg["policies"]:
        d, gen, he = read(ROOT / "artifacts/phase3" / cfg["logs"] / p), load_generator(p), None
        he, n = gen.spec.execute, len(d["score"])
        first = np.r_[0, np.flatnonzero(np.diff(d["row"])) + 1]
        t = (np.arange(len(d["row"])) - np.repeat(first, np.diff(np.r_[first, len(d["row"])]))) * he
        half = np.unique(d["start"], return_inverse=True)[1] % 2                      # judge 0 was fitted on the even starts, judge 1 on the odd ones
        for fam in sorted({r["family"] for r in R if r["policy"] == p}):
            zq = []
            for f in (0, 1):
                k = torch.load(ROOT / f"artifacts/phase3/{cfg['name']}/{p}__{fam}__f{f}.pt", weights_only=False)
                m = k["judge"]; m.logs.gen = gen
                S = Logs.state(m.logs, d["obs"], t)
                zq.append([q / s for q, s in zip(episode_terms(np.concatenate([m(S[i:i + 65536]) for i in range(0, len(S), 65536)]), d["x"], d["row"], n), (k["variance"] ** 0.5, k["variance"]))])
            z, q = (np.where(half == 0, zq[1][j], zq[0][j]) for j in (0, 1))
            for r in (r for r in R if r["policy"] == p and r["family"] == fam):
                lam = (2 * r["dose"]) ** 0.5
                logw = lam * z - lam ** 2 * q
                J, se, ess, cost = replayed(d["score"], logw)
                base = d["score"].mean()
                points.append(dict(policy=p, family=fam, dose=r["dose"], measured=r["gain"], se=r["se"], law=r["predicted_gain"], replayed=float((J - base) / r["unit"]), replayed_cut=max(float((J - base) / r["unit"]), 0.0), replayed_se=float(se / r["unit"]),
                                   effective_episodes=ess, episodes=n, mean_weight=float(np.exp(logw).mean())))
        print(p, [(q["family"], q["dose"], round(q["measured"], 3), round(q["law"], 3), round(q["replayed"], 3), round(q["effective_episodes"])) for q in points if q["policy"] == p], flush=True)
    out = {}
    for dose in cfg["deployment"]["doses"]:
        P = [q for q in points if q["dose"] == dose]
        out[f"{dose:g}"] = {k: summary([dict(predicted_gain=q[k], gain=q["measured"], se=q["se"]) for q in P]) for k in ("law", "replayed", "replayed_cut")} | dict(median_effective_share=float(np.median([q["effective_episodes"] / q["episodes"] for q in P])))
        print(dose, json.dumps(out[f"{dose:g}"]))
    (ROOT / a.out).write_text(json.dumps(dict(config=a.config, summary=out, points=points), indent=1))


if __name__ == "__main__":
    main()
