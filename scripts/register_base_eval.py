"""Print EXPERIMENTS.md rows for base evaluations, computed from the saved per-episode records."""
import glob, json, math, os, sys

ROOT = "/ICONAS/users/rishabh/reframe/runs/base_eval"
WHY = {"v1_SUPERSEDED": "superseded: random cube size per worker, replaced by v2",
       "lift_dppo_e8000_ddim8_v2": "excluded from adaptation: ceiling (D-018)",
       "ddim10": "sampler sensitivity only", "_model": "non-EMA sensitivity only", "mj237": "MuJoCo version control only"}


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / 2 / n) / d, z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return c - h, c + h


for d in sorted(glob.glob(ROOT + "/*")):
    name = os.path.basename(d)
    if not os.path.exists(d + "/manifest.json"):
        print(f"skipped {name}: no manifest", file=sys.stderr)
        continue
    recs = {}
    for f in sorted(glob.glob(d + "/shard_*.jsonl")) or [d + "/records.jsonl"]:
        for line in open(f):
            r = json.loads(line)
            recs[r["ep"]] = r
    man = json.load(open(d + "/manifest.json"))
    n, k = len(recs), sum(bool(r["success_dppo"]) for r in recs.values())
    lo, hi = wilson(k, n)
    sha = next((v for s in [json.dumps(man)] for v in s.split('"') if len(v) == 64 and set(v) <= set("0123456789abcdef")), "?")
    note = next((v for key, v in WHY.items() if key in name), "")
    seeds = [r["seed"] for r in recs.values()]
    print(f"| base-{name} | base evaluation | {name} | {str(man.get('commit', '?'))[:7]} | {min(seeds)}-{max(seeds)} | {sha[:12]} | "
          f"completed | runs/base_eval/{name} | success {k}/{n} = {100*k/n:.1f}% [{100*lo:.1f}, {100*hi:.1f}]{'; ' + note if note else ''} |")
