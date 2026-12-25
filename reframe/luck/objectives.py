"""What counts as success.  Every episode ends when the simulator first reports task success or at the time limit; reward 1 is paid at that
moment if the extra condition also holds."""
from __future__ import annotations

import numpy as np


def benchmark(sim, trace, t):
    return True


def precise(sim, trace, t):
    """Can: released within the middle half of its bin compartment (the objective D2 of phase two)."""
    lo, hi = np.array(sim.cfg.par[0:3:2]), np.array(sim.cfg.par[1:4:2])
    return bool(np.all(np.abs(trace[-1, :2] - (lo + hi) / 2) <= 0.5 * (hi - lo) / 2))


def deadline(steps: int):
    return lambda sim, trace, t: t <= steps


OBJECTIVES = {"success": benchmark, "precise": precise, "fast173": deadline(173)}


def met(name: str, sim, slot: int, result) -> bool:
    return bool(result.success and OBJECTIVES[name](sim, result.trace, sim.t(slot)))
