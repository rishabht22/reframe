"""Disjoint simulator seeds by purpose, and where run outputs live."""
from __future__ import annotations

import os
from pathlib import Path

# Each purpose owns one block of robosuite reset seeds, far from the 32-bit hashed seeds of the first project's runs.
BLOCKS = {"source": 10_000_000, "dev_train": 20_000_000, "dev_eval": 30_000_000, "train": 40_000_000, "eval": 50_000_000}
BLOCK_SIZE = 10_000_000


def episode_seeds(purpose: str, n: int, run_seed: int = 0) -> list:
    """The first ``n`` reset seeds of a run. Runs with different ``run_seed`` never share an episode."""
    per_run = 100_000
    if not (0 <= run_seed < BLOCK_SIZE // per_run and n <= per_run):
        raise ValueError("seed request outside its block")
    start = BLOCKS[purpose] + run_seed * per_run
    return list(range(start, start + n))


def runs_root() -> Path:
    return Path(os.environ.get("REFRAME_RUNS", Path(__file__).resolve().parents[2] / "runs"))
