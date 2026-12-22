"""What steering costs at run time and in memory, on one CPU core. Run it on an idle machine.

    python scripts/measure_cost.py     # needs one finished main run per task

Writes results/cost.json.
"""
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")


def main():
    import numpy as np
    from reframe.steer.analysis import CAN, SQUARE
    from reframe.steer.seeds import runs_root
    from reframe.steer.train import load_run
    out = {}
    for name, c, m in (("can", CAN, "grasp"), ("square", SQUARE, "reach")):
        r = load_run(runs_root() / "main" / c / "success" / m / "r1")
        rng = np.random.default_rng(0)
        obs = r.env.reset(r.eval_seeds[0])
        eps, s, ph = rng.standard_normal((2000, r.pol.D)), r.features(obs, 0), int(r.rule(obs))

        def clock(f, n):
            t = [0.0] * n
            for i in range(n):
                a = time.perf_counter(); f(i); t[i] = time.perf_counter() - a
            return 1000 * float(np.median(t))
        out[name] = dict(decode_ms=clock(lambda i: r.pol.decode(obs, eps[i]), 1000), rule_ms=clock(lambda i: r.rule(obs), 2000),
                         actor_ms=clock(lambda i: r.itf.compose(r.agent.act(r.features(obs, 0), r.itf.project(eps[i], ph)), ph, eps[i]), 2000),
                         policy_parameters=int(sum(p.numel() for p in r.pol.gen.parameters())),
                         actor_parameters=int(np.load(r.out / "actor.npz")["pi"].size))
        print(name, out[name])
    p = Path(__file__).resolve().parents[1] / "results" / "cost.json"
    p.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
