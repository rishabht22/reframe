"""Summarise a tune/power json from probe_gonogo_power.py: per key and per candidate, the mean validation-energy change over the
untrained start (cand_val / step0 - 1), how often the candidate was selected, the selected best update, test-side gain and verdicts."""
import json, sys, collections
import numpy as np
r = json.load(open(sys.argv[1]))
for key, rows in r.items():
    vs = collections.Counter(x["verdict"] for x in rows)
    cands = collections.defaultdict(list)
    for x in rows:
        for c, v in x["cand_val"].items():
            cands[c].append(v / x["step0_val"] - 1 if x["step0_val"] else np.nan)
    sel = collections.Counter(x["selected"] for x in rows)
    g = [x["gain"]["est"] for x in rows if np.isfinite(x["gain"]["est"])]
    print(f"{key}  n={len(rows)}  verdicts {dict(vs)}  selected {dict(sel)}  mean test gain {np.mean(g) if g else float('nan'):.3f} (n={len(g)})  wall/dataset {np.mean([x['wall'] for x in rows]):.0f}s")
    for c, v in cands.items():
        print(f"    {c:32s} val energy vs start {np.mean(v):+.3f} (min {np.min(v):+.3f}, max {np.max(v):+.3f})")
