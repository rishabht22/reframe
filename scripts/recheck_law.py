#!/usr/bin/env python3
"""The test of the efficiency law, computed a second time with separate code from the raw files.

    python scripts/recheck_law.py configs/phase3/y2_law.json [--draws 4] [--policies ...]

From the recordings (artifacts/phase3/<logs>) and the saved controllers (artifacts/phase3/<name>) it computes the efficiency of every judge again, episode by episode, without
reframe/luck/law.py, scripts/measure.py or scripts/law_table.py.  For the judges that score actions, new noise is drawn for the average over the frozen noise, so these agree only up to that
randomness.  Predictions are solved with another root finder, gains are taken from the single test episodes, and the registered correlation and slope follow.
Every policy is saved when it is done (results/recheck/<name>/<policy>.json) and every 100 episodes on the way, so a stopped run goes on where it was.  Writes results/recheck/<name>.json at the end.
"""
import argparse
import json
import math
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.stats import linregress, pearsonr  # noqa: E402

from reframe.generators.registry import load_generator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def recordings(folder):
    """One dictionary per recorded episode."""
    for f in sorted(folder.glob("[0-9]*.npz")):
        if ".tmp" in f.name:
            continue
        d = {k: v for k, v in np.load(f).items()}
        for i, e in enumerate(sorted(set(d["episode"].tolist()))):
            k = d["episode"] == e
            yield dict(obs=d["obs"][k], noise=d["noise"][k].reshape(k.sum(), -1), start=int(d["start"][i]), score=float(d["score"][i]))


def solve(p, need):
    """Success J > p whose divergence from p is ``need`` nats."""
    if need <= 0:
        return p
    kl = lambda j: j * math.log(j / p) + ((1 - j) * math.log((1 - j) / (1 - p)) if j < 1 else 0.0) - need  # noqa: E731
    return 1.0 if kl(1.0) <= 0 else brentq(kl, p, 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("--draws", type=int, default=4); ap.add_argument("--policies", nargs="*")
    a = ap.parse_args()
    torch.set_num_threads(1); torch.manual_seed(0)
    c = json.loads(Path(a.config).read_text())
    dep, points, table = c["deployment"], [], {}
    folder = ROOT / "results/recheck" / c["name"]
    folder.mkdir(parents=True, exist_ok=True)
    for p in a.policies or c["policies"]:
        saved, mine, noise = folder / f"{p}.json", [], np.random.default_rng([99, c["policies"].index(p)])
        if saved.exists():
            q = json.loads(saved.read_text())
            assert q["draws"] == a.draws
            table[p] = q["efficiency"]; points += q["points"]
            continue
        torch.manual_seed(0)
        E = list(recordings(ROOT / "artifacts/phase3" / c["logs"] / p))
        order = {s: i for i, s in enumerate(sorted({e["start"] for e in E}))}
        gen, y = load_generator(p), np.array([e["score"] for e in E])
        he, longest = gen.spec.execute, max(len(e["obs"]) for e in E) * gen.spec.execute
        lo, hi = gen.obs_min.numpy(), gen.obs_max.numpy()
        committed = json.loads((ROOT / f"results/{c['name']}/{p}.json").read_text())["families"]
        frozen = np.array(json.loads((ROOT / f"results/{dep['name']}/{p}__frozen.json").read_text())["scores"])
        table[p] = {}
        for fam in committed:
            judge = [torch.load(ROOT / f"artifacts/phase3/{c['name']}/{p}__{fam}__f{f}.pt", weights_only=False) for f in (0, 1)]
            z, part, first = np.zeros(len(E)), ROOT / f"artifacts/phase3/recheck/{c['name']}/{p}__{fam}__d{a.draws}.pkl", 0
            if part.exists():
                z, first, noise.bit_generator.state = pickle.loads(part.read_bytes())
            for i, e in enumerate(E):
                if i < first:
                    continue
                q = judge[1 - order[e["start"]] % 2]                                 # the one that was not fitted on this start
                n = len(e["obs"])
                o = 2 * (e["obs"] - lo) / (hi - lo + 1e-6) - 1 if not hasattr(gen, "normalize_obs") else gen.normalize_obs(torch.as_tensor(e["obs"])).numpy()
                S = np.column_stack([o, np.minimum(np.arange(n) * he / longest, 1) * 2 - 1]).astype(np.float32)
                if fam == "action":
                    x = np.concatenate([e["noise"][:, None], noise.standard_normal((n, a.draws, e["noise"].shape[1]))], 1).astype(np.float32)
                    act = gen.decode(np.repeat(e["obs"], a.draws + 1, 0), x.reshape(n * (a.draws + 1), -1)).numpy()[:, :he].reshape(n, a.draws + 1, -1)
                    v = q["judge"](S, act)
                    z[i] = (v[:, 0] - v[:, 1:].mean(1)).sum()
                else:
                    z[i] = sum(float(np.dot(m, x)) for m, x in zip(q["judge"](S), e["noise"]))
                z[i] /= math.sqrt(q["variance"])
                if i + 1 == len(E) or (i + 1) % 100 == 0:                             # goes on from here with the same random numbers
                    part.parent.mkdir(parents=True, exist_ok=True)
                    part.with_suffix(".tmp").write_bytes(pickle.dumps((z, i + 1, noise.bit_generator.state)))
                    os.replace(part.with_suffix(".tmp"), part)
            r = pearsonr(y, z)[0]
            r2 = math.copysign(r * r, r) * (1 + 1 / a.draws if fam == "action" else 1)
            table[p][fam] = dict(again=r2, committed=committed[fam]["r2"])
            for dose in dep["doses"]:
                f = ROOT / f"results/{dep['name']}/{p}__{fam}__c{dose:g}.json"
                if f.exists():
                    s, J0, sd = np.array(json.loads(f.read_text())["scores"]), frozen.mean(), y.std()
                    J = solve(J0, r2 * dose) if set(y.tolist()) <= {0.0, 1.0} else J0 + sd * math.sqrt(max(2 * r2 * dose, 0))
                    mine.append(dict(policy=p, family=fam, dose=dose, predicted=(J - J0) / sd, measured=(s.mean() - J0) / sd))
        points += mine
        saved.write_text(json.dumps(dict(policy=p, draws=a.draws, efficiency=table[p], points=mine), indent=1))
        print(p, {k: (round(v["again"], 4), round(v["committed"], 4)) for k, v in table[p].items()}, flush=True)
    out = defaultdict(dict)
    for dose in dep["doses"]:
        q = [r for r in points if r["dose"] == dose]
        x, g = (np.array([r[k] for r in q]) for k in ("predicted", "measured"))
        out[f"{dose:g} nat"] = dict(controllers=len(q), correlation=float(linregress(x, g).rvalue), slope=float(sum(x * g) / sum(x * x)))
    print(dict(out))
    if set(table) != set(c["policies"]):
        return print("not all policies: no summary written")
    f = ROOT / f"results/recheck/{c['name']}.json"
    f.write_text(json.dumps(dict(config=a.config, draws=a.draws, law=out, efficiency=table, points=points), indent=1))


if __name__ == "__main__":
    main()
