#!/usr/bin/env python3
"""Evaluate the final controllers of all methods on the same new initial states with the same fresh noise.

    python scripts/final.py configs/phase3/<name>.json [--workers 4] [--policies ...] [--methods ...] [--seeds ...]

The configuration: {"name", "reference": {"seed", "rollouts"}, "policies": [...], "methods": {name: {"kind", "file": path pattern with {policy} and {seed}, "seeds": [...]}}}.
kind: "frozen" (no file), "scaled" (the frozen policy with noise of size "scale"), "steering" (a controller file of scripts/iterate.py, optionally with noise of size "scale"), "ppo" (scripts/train_matrix.py), "dsrl" (scripts/dsrl_matrix.py).
"stages": {policy: stage} fills {stage} in the pattern ("" for all others), "policies": the only policies of a method.
"within": m makes a "steering" method use the controller that the run had after at most m simulator steps ("file" is then the folder of the run).  Only finished runs are evaluated.
"same": another method; if both have the same controller file for a seed, its result is copied instead of running the same rollouts again.
Results: results/<name>/<policy>__<method>[__s<seed>].json with the outcome of every rollout.  Finished ones are skipped, missing controllers are reported.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np  # noqa: E402
from path import spread  # noqa: E402


def load(gen, kind, file, scale=None):
    """The noise rule of a trained controller, as in its own training script.  ``scale``: size of the noise of a "scaled" or "steering" rule; by default a controller keeps its own."""
    import torch
    if kind == "frozen":
        return lambda obs, eps, first: eps
    if kind == "scaled":
        return lambda obs, eps, first: scale * eps
    z = torch.load(file, weights_only=False)
    if kind == "steering":
        z.gen, z.spent, z.kept = gen, 0.0, {}
        z.spread = scale or z.spread
        return z
    if kind == "ppo":
        from reframe.luck.controller import Controller
        from reframe.steering.networks import build_networks
        actor, _ = build_networks(gen.spec.obs_dim, z["B"].shape[1], 0, learn_std=z["config"]["learn_std"], init_log_std=float(np.log(z["config"]["sigma"])))
        actor.load_state_dict(z["actor"])
        return Controller(z["B"], actor, gen.normalize_obs, z["config"]["rest"]).rule()
    from reframe.luck.dsrl_sac import SAC, Config, Rule
    c = Config(**z["config"])
    actor = SAC(gen.spec.obs_dim, gen.spec.noise_dim, c, c.discount, 0).actor
    actor.load_state_dict(z["actor"])
    return Rule(actor, gen.normalize_obs, c.magnitude)


def within(folder, steps):
    """The controller that a run of scripts/iterate.py had chosen when it had used at most ``steps`` simulator steps: the choice after the last iteration that was complete by then."""
    hist = json.loads((folder / "history.json").read_text())
    n = int((np.cumsum([h["steps"] for h in hist]) <= steps).sum())
    return folder / f"controller_{hist[n - 1]['next'] if n else 0:02d}.pt"


def block(a):
    from reframe.fastsim import rollout as ro
    policy, kind, file, scale, seed, episodes, part = a
    if part.exists():
        return [tuple(r) for r in json.loads(part.read_text())]
    gen, sim = ro.make(policy, 8)
    rows = ro.run_episodes(gen, sim, seed, episodes, load(gen, kind, file, scale))
    rows = [(int(r["episode"]), float(r["score"]), int(r["length"])) for r in rows]
    tmp = part.with_suffix(f".{os.getpid()}.tmp")                   # kept until the evaluation is complete, so that a stopped one goes on
    tmp.write_text(json.dumps(rows)); os.replace(tmp, part)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--policies", nargs="*"); ap.add_argument("--methods", nargs="*"); ap.add_argument("--seeds", nargs="*", type=int)
    a = ap.parse_args()
    cfg, t0 = json.loads(Path(a.config).read_text()), time.time()
    ref = cfg["reference"]
    for p in a.policies or cfg["policies"]:
        for m in a.methods or cfg["methods"]:
            s = cfg["methods"][m]
            if p not in s.get("policies", [p]):
                continue
            stage = s.get("stages", {}).get(p, s.get("stages", {}).get(""))
            for seed in [v for v in s.get("seeds", [None]) if v is None or not a.seeds or v in a.seeds]:
                name = f"{p}__{m}" + (f"__s{seed}" if seed is not None else "")
                out, file = ROOT / "results" / cfg["name"] / f"{name}.json", ROOT / s["file"].format(policy=p, seed=seed, stage=stage) if "file" in s else None
                if out.exists():
                    continue
                if file is not None and not file.exists():
                    print("missing:", file.relative_to(ROOT), flush=True)
                    continue
                if "within" in s:
                    if not (file / "controller_final.pt").exists():
                        print("not finished:", file.relative_to(ROOT), flush=True)
                        continue
                    file = within(file, s["within"])
                twin = out.with_name(out.name.replace(f"__{m}", f"__{s['same']}")) if "same" in s else None
                if twin is not None and twin.exists() and file.read_bytes() == within(file.parent, cfg["methods"][s["same"]]["within"]).read_bytes():
                    out.write_text(json.dumps(json.loads(twin.read_text()) | dict(method=m, copied_from=twin.name)))
                    print(f"{name}: the same controller as {twin.name}", flush=True)
                    continue
                work = ROOT / "artifacts/phase3" / cfg["name"]
                work.mkdir(parents=True, exist_ok=True)
                jobs = [(p, s["kind"], str(file), s.get("scale"), ref["seed"], b, work / f"{name}__{b[0]}_{b[-1]}.json") for b in np.array_split(np.arange(ref["rollouts"]), 8)]
                parts = spread(block, jobs, a.workers)
                rows = sorted(r for part in parts for r in part)
                assert [r[0] for r in rows] == list(range(ref["rollouts"]))
                y = np.array([r[1] for r in rows])
                binary = bool(np.isin(y, (0, 1)).all())
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(dict(policy=p, method=m, seed=seed, reference=ref, score=float(y.mean()), se=float(y.std(ddof=1) / len(y) ** 0.5), sd=float(y.std()), binary=binary,
                                               length=float(np.mean([r[2] for r in rows])), outcomes="".join(str(int(v)) for v in y) if binary else [round(float(v), 2) for v in y])))
                for j in jobs:
                    j[-1].unlink()
                print(f"{name}: {y.mean():.3f} ± {y.std(ddof=1) / len(y) ** 0.5:.3f}  [{(time.time() - t0) / 60:.0f} min]", flush=True)


if __name__ == "__main__":
    main()
