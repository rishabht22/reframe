#!/usr/bin/env python3
"""Does the efficiency law hold for controllers that were trained by reinforcement learning?

    python scripts/trained_law.py configs/phase3/y4_trained.json measure     # efficiency of every trained controller on recordings of the frozen policy
    python scripts/trained_law.py configs/phase3/y4_trained.json run         # after the measurements are committed: the same controllers, scaled to the dose
    python scripts/trained_law.py configs/phase3/y4_trained.json judge       # the registered comparison

PPO with a fixed noise size learns a shift mu(s) of the noise in the directions B, so its judge is A(s, x) = mu(s)^T B^T x.  ``run`` multiplies mu by one number so that the cost
on the recorded states is the wanted dose; nothing is fitted.
"""
import argparse
import json
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np  # noqa: E402
import torch  # noqa: E402

from reframe.luck.law import efficiency, predicted  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def shift(saved, gen):
    """obs [n, ds] -> shift of the noise [n, D] of a saved PPO controller."""
    from reframe.steering.networks import build_networks
    B, c = torch.as_tensor(np.asarray(saved["B"]), dtype=torch.float32), saved["config"]
    assert not c["learn_std"] and c["sigma"] == 1 and c["rest"] == 1, "the law is about pure shifts"
    actor, _ = build_networks(gen.spec.obs_dim, B.shape[1], 0)
    actor.load_state_dict(saved["actor"])

    @torch.no_grad()
    def mu(obs):
        return (actor(gen.normalize_obs(torch.as_tensor(np.asarray(obs), dtype=torch.float32))) @ B.T).numpy()
    return mu


def score(mu, d):
    """Summed judge of every recorded episode and the average squared length of the shift per episode."""
    m = np.concatenate([mu(d["obs"][i:i + 65536]) for i in range(0, len(d["obs"]), 65536)])
    n = len(d["score"])
    return np.bincount(d["row"], (m * d["noise"].reshape(len(m), -1)).sum(1), minlength=n), float(np.bincount(d["row"], (m ** 2).sum(1), minlength=n).mean())


def runs(cfg):
    return [json.loads(f.read_text()) | {"file": f.stem} for f in sorted((ROOT / "results" / cfg["training"]).glob("*__s*.json"))]


def measure(cfg):
    from energy_profile import episodes

    from reframe.generators.registry import load_generator
    out = ROOT / "results" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    for t in runs(cfg):
        if (out / f"{t['file']}.json").exists():
            continue
        p = t["config"]["policy"]
        gen, d = load_generator(p), episodes(cfg["logs"], p)
        saved = torch.load(ROOT / "artifacts/phase3" / cfg["training"] / f"{t['file']}.pt", weights_only=False)
        Z, var = score(shift(saved, gen), d)
        y = d["score"].astype(float)
        r2, ci = efficiency(y, Z, d["start"])
        r = dict(run=t["file"], policy=p, method=t["method"], seed=t["seed"], r2=r2, ci=ci, squared_length=var, cost_at_full_strength=var / 2, frozen=float(y.mean()), variance=float(y.var()),
                 law=predicted(y.mean(), r2, cfg["dose"]), trained=dict(start=t["start"], final=t["final"], cost=t["evals"][-1]["cost"]))
        (out / f"{t['file']}.json").write_text(json.dumps(r, indent=1))
        print(f"{t['file']:44s} R2 {r2:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]  success at {cfg['dose']} nat {r['frozen']:.3f} -> {r['law']:.3f}", flush=True)


def one(job):
    from reframe.fastsim import rollout as ro
    cfg, policy, run = job
    out, t = ROOT / "results" / cfg["deployment"] / f"{run or policy + '__frozen'}.json", time.time()
    if out.exists():
        return None
    gen, sim = ro.make(policy, 8)
    rule, spent = ro.scale(1.0), [0.0]
    if run:
        m = json.loads((ROOT / "results" / cfg["name"] / f"{run}.json").read_text())
        mu = shift(torch.load(ROOT / "artifacts/phase3" / cfg["training"] / f"{run}.pt", weights_only=False), gen)
        size = float(np.sqrt(2 * cfg["dose"] / m["squared_length"]))

        def rule(obs, eps, first):
            v = size * mu(obs)
            spent[0] += float(0.5 * (v ** 2).sum())
            return eps + v
    rows = ro.run_episodes(gen, sim, cfg["seed"], range(cfg["episodes"]), rule)
    y = [float(r["score"]) for r in rows]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(run=run, policy=policy, dose=cfg["dose"] if run else 0, seed=cfg["seed"], episodes=len(y), score=float(np.mean(y)), cost=spent[0] / len(y), scores=y)))
    return f"{run or policy + ' frozen':44s} score {np.mean(y):.3f}  cost {spent[0] / len(y):.2f}  {time.time() - t:.0f} s"


def run(cfg, workers):
    T = runs(cfg)
    f = [ROOT / "results" / cfg["name"] / f"{t['file']}.json" for t in T]
    dirty = subprocess.run(["git", "status", "--porcelain", "--", *map(str, f)], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    if dirty or not all(q.exists() for q in f):
        sys.exit("measure and commit every prediction first")
    jobs = [(cfg, p, None) for p in sorted({t["config"]["policy"] for t in T})] + [(cfg, t["config"]["policy"], t["file"]) for t in T]
    with get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(one, jobs, chunksize=1):
            if r:
                print(r, flush=True)


def signed(p, r2, cost):
    """As the law, but a judge that is negatively correlated with the outcome loses what its opposite would gain (secondary analysis, D-058)."""
    return predicted(p, r2, cost) if r2 >= 0 else 1 - predicted(1 - p, -r2, cost)


def judge(cfg):
    from law_table import summary
    R = []
    for f in sorted((ROOT / "results" / cfg["name"]).glob("*__s*.json")):
        m = json.loads(f.read_text())
        a, b = (np.array(json.loads((ROOT / "results" / cfg["deployment"] / f"{q}.json").read_text())["scores"]) for q in (m["run"], m["policy"] + "__frozen"))
        u, d = m["variance"] ** 0.5, a - b
        R.append(dict(run=m["run"], policy=m["policy"], r2=m["r2"], predicted_gain=(predicted(b.mean(), m["r2"], cfg["dose"]) - b.mean()) / u, signed_gain=(signed(b.mean(), m["r2"], cfg["dose"]) - b.mean()) / u, gain=d.mean() / u, se=d.std(ddof=1) / len(d) ** 0.5 / u))
        print(f"{m['run']:44s} predicted {R[-1]['predicted_gain']:+.3f}  measured {R[-1]['gain']:+.3f} ± {R[-1]['se']:.3f}")
    s = summary(R)
    s["passed"] = bool(s["correlation"] >= 0.7 and 0.6 <= s["slope"] <= 1.4)
    s["signed"] = summary([r | dict(predicted_gain=r["signed_gain"]) for r in R])
    print(s)
    (ROOT / "results" / f"{cfg['name']}.json").write_text(json.dumps(dict(summary=s, points=R), indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("stage", choices=("measure", "run", "judge")); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(1)
    c = json.loads(Path(a.config).read_text())
    {"measure": lambda: measure(c), "run": lambda: run(c, a.workers), "judge": lambda: judge(c)}[a.stage]()
