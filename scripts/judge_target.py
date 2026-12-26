#!/usr/bin/env python3
"""Does the efficiency depend on what the judges are fitted to?

    python scripts/judge_target.py configs/phase3/x19_target.json

The target of a decision is the change of a fitted success predictor over the next simulator steps.  This repeats the measurement of scripts/measure.py for learned shifts with other look-aheads
and with the outcome of the episode itself (null in the configuration).  Same recordings, same split of the starts, no new episodes.  Results: results/<name>/<policy>.json, one per policy.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np  # noqa: E402
import torch  # noqa: E402
from measure import episodes  # noqa: E402

from reframe.generators.registry import load_generator  # noqa: E402
from reframe.luck import families  # noqa: E402
from reframe.luck.judge import Logs  # noqa: E402
from reframe.luck.law import efficiency  # noqa: E402


def main(path):
    torch.set_num_threads(1)
    cfg = json.loads(Path(path).read_text())
    for policy, logs in cfg["policies"].items():
        out = ROOT / "results" / cfg["name"] / f"{policy}.json"
        if out.exists():
            continue
        gen, d = load_generator(policy), episodes(logs, policy)
        L, y, start = Logs(gen, d), d["score"].astype(float), d["start"]
        fold = np.unique(start, return_inverse=True)[1] % 2
        rf, n, R = fold[L.row], len(y), {}
        for ahead in cfg["ahead"]:
            target = {f: L.residual(np.flatnonzero(rf == f), later=None if ahead is None else max(1, round(ahead / gen.spec.execute))) for f in (0, 1)}
            for fam in families.available(policy, cfg["families"]):
                Z = np.zeros(n)
                for f in (0, 1):
                    m, te = families.fit(fam, gen, L, target[f], np.flatnonzero(rf == f)), np.flatnonzero(rf != f)
                    mu, eps = m(L.S[te]), fold != f
                    z, v = (np.bincount(L.row[te], q, minlength=n)[eps] for q in ((mu * L.x[te]).sum(1), (mu ** 2).sum(1)))
                    Z[eps] = z / np.sqrt(v.mean())
                r2, ci = efficiency(y, Z, start)
                R[f"{fam}__{'outcome' if ahead is None else ahead}"] = dict(r2=r2, ci=ci)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(policy=policy, logs=logs, results=R), indent=1))
        print(policy, {k: round(v["r2"], 4) for k, v in R.items()}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
