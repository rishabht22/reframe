"""Recorded rollouts: execute chunks one low-level step at a time, recording features, with exact step counts."""
from __future__ import annotations

import numpy as np

from ..envs.rewards import FeatureRecorder


def step_chunk_recorded(cenv, rec: FeatureRecorder, chunk, he: int):
    """Execute the first ``he`` actions of ``chunk`` on ``cenv`` (a ChunkEnv), stopping at termination.

    Records one feature row per executed low-level step and keeps ``cenv``'s counters exact.
    Returns (n_steps, done, reason) with reason in {None, 'success', 'timeout'}."""
    renv, m, reason = cenv.env, 0, None
    for i in range(he):
        a = np.asarray(chunk[i], dtype=np.float64)
        res = renv.step(a)
        rec.record(a)
        m += 1
        if res.terminated or res.truncated:
            reason = "success" if res.terminated else "timeout"
            break
    cenv.total_low_level_steps += m
    cenv.decisions += 1
    return m, reason is not None, reason
