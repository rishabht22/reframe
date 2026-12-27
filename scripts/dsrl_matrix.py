"""Train the DSRL-style baseline (reframe/luck/dsrl_sac.py) for every (setting, seed) of a configuration.

    python scripts/dsrl_matrix.py configs/phase3/<name>.json --workers 2

Results: results/<name>/<setting>__s<seed>.json.  Finished runs are skipped, stopped runs go on from their last evaluation.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def one(job):
    from reframe.fastsim.rollout import make
    from reframe.luck.dsrl_sac import Config, train
    from reframe.luck.train import write
    setting, seed, cfg = job
    name = f"{setting}__s{seed}"
    out = ROOT / "results" / cfg["name"] / f"{name}.json"
    if out.exists():
        return None
    c = Config(seed=seed, **{**cfg["train"], **cfg["settings"][setting]})
    gen, sim = make(c.policy, c.n_envs)
    folder = ROOT / "artifacts/phase3" / cfg["name"]
    r = train(gen, sim, c, save=folder / f"{name}.pt", resume=folder / f"{name}.resume.pt", log=lambda m: print(f"  {name} {m}", flush=True))
    write(out, dict(setting=setting, seed=seed, **r))
    return f"{name:50s} {r['start']:.3f} -> {r['final']:.3f}  {r['seconds']:.0f} s"


def alone(job):
    """One run in its own process; an error is raised if the process is lost."""
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as p:
        return p.submit(one, job).result()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=1); ap.add_argument("--settings", nargs="*")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    t = time.time()
    with ThreadPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(alone, (s, seed, cfg)) for seed in cfg["seeds"] for s in a.settings or cfg["settings"]]):
            if r := f.result():
                print(f"[{(time.time() - t) / 60:.0f} min] {r}", flush=True)


if __name__ == "__main__":
    main()
