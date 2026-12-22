"""Run a list of adaptation jobs on all cores. Finished runs are skipped and interrupted runs continue.

    python scripts/run_jobs.py JOBS.json [--workers 4]

JOBS.json is a list of {"out": "<directory under $REFRAME_RUNS>", "config": {RunConfig fields}}.
"""
import argparse
import json
import multiprocessing as mp
import os
import signal
import sys
import traceback
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"


def work(job):
    from reframe.steer.agent import AgentConfig
    from reframe.steer.seeds import runs_root
    from reframe.steer.train import RunConfig, Runner
    out = runs_root() / job["out"]
    try:
        c = dict(job["config"])
        for k in ("interface", "source"):
            if c.get(k):
                c[k] = str(runs_root() / c[k])
        Runner(RunConfig(**{**c, "agent": AgentConfig(**c.get("agent", {}))}), out).run()
        return job["out"], "ok"
    except Exception:
        out.mkdir(parents=True, exist_ok=True)
        (out / "error.txt").write_text(traceback.format_exc())
        return job["out"], traceback.format_exc().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("jobs", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    jobs = json.loads(a.jobs.read_text())
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))       # leaves the pool context, which stops the workers
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
        for name, status in pool.imap_unordered(work, jobs):
            print(name, status, flush=True)


if __name__ == "__main__":
    main()
