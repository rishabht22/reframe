"""Adaptation objectives: sparse outcomes measured at the end of an episode.

Every episode ends at the first benchmark success or at the time limit. The reward is 1 at the last step if the objective holds and
0 otherwise. The benchmark success is always recorded next to it, so harm to the original task is visible.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .phases import RULES


@dataclass(frozen=True)
class Objective:
    name: str
    max_steps: int                    # time limit of the episode, in low-level steps
    kind: str = "benchmark"           # "benchmark" | "centered"
    tol: float = 0.0                  # "centered": largest distance of the object to the goal at release [m]

    def reward(self, task: str, final_obs, success: bool) -> float:
        if not success:
            return 0.0
        if self.kind == "benchmark":
            return 1.0
        if self.kind == "centered":
            return float(np.linalg.norm(np.asarray(final_obs)[9:11] - np.asarray(RULES[task].goal)) < self.tol)
        raise ValueError(self.kind)


OBJECTIVES = {
    "can": {"success": Objective("success", 300), "fast": Objective("fast", 200), "precise": Objective("precise", 300, "centered", 0.06)},
    "square": {"success": Objective("success", 400), "fast": Objective("fast", 250)},
}
