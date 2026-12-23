"""Pack finished runs into results/<name>.jsonl.gz.

    python scripts/collect_results.py GROUP [GROUP ...] --name main

GROUP is a directory under $REFRAME_RUNS. Unfinished runs are listed and left out, and so are runs that were not evaluated.
"""
import argparse
from pathlib import Path

from reframe.steer.results import collect, eval_rate, save, train_mean
from reframe.steer.seeds import runs_root

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("groups", nargs="+")
ap.add_argument("--name", required=True)
a = ap.parse_args()
dirs = sorted(p.parent for g in a.groups for p in (runs_root() / g).rglob("config.json"))
done = [d for d in dirs if (d / "done.json").exists()]
for d in sorted(set(dirs) - set(done)):
    print("unfinished:", d.relative_to(runs_root()))
rec = [r for r in map(collect, done) if r["eval_seeds"]]
out = Path(__file__).resolve().parents[1] / "results" / f"{a.name}.jsonl.gz"
save(rec, out)
print(len(rec), "runs ->", out, f"{out.stat().st_size / 1e6:.2f} MB")
for r in rec:
    print(f"{r['ckpt']:26s} {r['objective']:8s} {r['method']:26s} r{r['seed']} objective {eval_rate(r):.3f} success {eval_rate(r, key='success'):.3f} "
          + (f"train mean {train_mean(r):.2f} " if r["budget"] else "") + f"{r['wall_s']}s")
