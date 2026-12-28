"""Train noise controllers for every (setting, method, seed) of a configuration, four at a time.

    python scripts/train_matrix.py configs/phase3/<name>.json --workers 4

A method is a set of directions plus noise sizes: {"basis": "full" | "raw" | "balanced" | "arm" | "gripper" | "random" | "file", "k": 4, "sigma": 1, "rest": 1, ...}.
Results: results/<name>/<setting>__<method>__s<seed>.json.  Finished runs are skipped.  With "resume": true in the configuration, a stopped run goes on from its last evaluation.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAIN_KEYS = ("budget", "eval_every", "eval_episodes", "n_envs", "decisions_per_update", "minibatch", "target_kl", "learn_std", "sigma", "rest", "price")


def basis(gen, policy, m, cfg, seed):
    """Orthonormal [D, k].  Response rankings use states of the frozen policy's own episodes (saved by the noise treatments)."""
    from reframe.fastsim.rollout import rng
    from reframe.phase.response import ranking_matrix, responses, top_basis
    D, kind, k = gen.spec.noise_dim, m["basis"], m.get("k")
    if kind == "full":
        return np.eye(D)
    if kind == "random":
        return np.linalg.qr(rng(seed, "select", 10 ** 6).standard_normal((D, k)))[0]
    if kind == "file":
        return np.load(ROOT / m["file"].format(policy=policy, k=k, seed=seed))
    d = np.load(ROOT / "artifacts" / "phase3" / cfg["frozen"] / f"{policy}.npz")
    i = np.random.default_rng(0).choice(len(d["obs"]), min(len(d["obs"]), 1024), replace=False)
    return top_basis(ranking_matrix(responses(gen, d["obs"][i], d["noise"][i]), kind, gen.spec.action_dim), k)


def one(job):
    from reframe.fastsim.rollout import make
    from reframe.luck.train import TrainConfig, train, write
    setting, method, seed, cfg = job
    s, m = cfg["settings"][setting], cfg["methods"][method]
    name = f"{setting}__{method}__s{seed}"
    out = ROOT / "results" / cfg["name"] / f"{name}.json"
    if out.exists():
        return None
    gen, sim = make(s["policy"], 8)
    kw = {k: v for k, v in {**cfg.get("train", {}), **s.get("train", {}), **m}.items() if k in TRAIN_KEYS}
    c = TrainConfig(policy=s["policy"], seed=seed, objective=s.get("objective", "success"), **kw)
    folder = ROOT / "artifacts" / "phase3" / cfg["name"]
    r = train(gen, sim, basis(gen, s["policy"], m, cfg, seed), c, save=folder / f"{name}.pt", resume=folder / f"{name}.resume.pt" if cfg.get("resume") else None)
    write(out, dict(setting=setting, method=method, seed=seed, **r))
    return f"{name:50s} {r['start']:.2f} -> {r['final']:.2f}  auc {r['auc']:.3f}  {r['seconds']:.0f} s"


def alone(job):
    """One run in its own process.  If the process is lost, for example for lack of memory, this raises an error; a multiprocessing.Pool would wait for its result forever."""
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as p:
        return p.submit(one, job).result()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--settings", nargs="*"); ap.add_argument("--methods", nargs="*"); ap.add_argument("--seeds", nargs="*", type=int)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    jobs = [(s, m, seed, cfg) for seed in a.seeds or range(*cfg["seeds"]) for s in a.settings or cfg["settings"] for m in a.methods or cfg["methods"] if m not in cfg["settings"][s].get("skip", [])]
    t = time.time()
    with ThreadPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(alone, j) for j in jobs]):
            if r := f.result():
                print(f"[{(time.time() - t) / 60:.0f} min] {r}", flush=True)


if __name__ == "__main__":
    main()
