#!/usr/bin/env python3
"""Continue a copy of a run of scripts/iterate.py with other settings that act only after the first iteration without a step.

    python scripts/fork.py artifacts/phase3/<name>/<run> artifacts/phase3/<other name>/<other run>

Copies everything up to and including that iteration.  A run that has not come to it yet is not copied.
"""
import json
import shutil
import sys
from pathlib import Path


def first_pause(hist):
    """The first iteration after which the controller stayed the same, or None."""
    return next((h["iteration"] for h in hist if h.get("next") == h["id"]), None)


def main(source, target):
    source, target = Path(source), Path(target)
    hist = json.loads((source / "history.json").read_text())
    q = first_pause(hist)
    if q is None:
        raise SystemExit(f"{source.name}: every iteration so far made a step")
    target.mkdir(parents=True)
    for k in range(q + 1):
        shutil.copy(source / f"rollouts_{k:02d}.npz", target)
    for k in range(q + 2):
        shutil.copy(source / f"controller_{k:02d}.pt", target)
    (target / "history.json").write_text(json.dumps(hist[: q + 1]))
    print(f"{target}: goes on with iteration {q + 1}")


if __name__ == "__main__":
    main(*sys.argv[1:])
