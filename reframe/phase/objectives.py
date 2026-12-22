"""New manipulation objectives for a policy that was trained on the original task.

Every objective is sparse: reward 1 at the moment the simulator first reports task success, if an extra condition also holds at that
moment, else 0.  The episode ends there either way, so a can released far from the centre of its bin, or too late, is a finished
episode without reward.  Success on the original task is always recorded too.
"""
from __future__ import annotations

import numpy as np

from reframe.envs.rewards import criterion_success, read_raw, task_constants


class SparseObjective:
    id = split = kind = None
    params: dict = {}

    def reset(self, env): self.env, self.t = env, 0

    def step(self, env, action, res):
        self.t += 1
        if not res.success:
            return 0.0
        raw = read_raw(env)
        trace = dict(success=np.ones(1), obj_pos=raw.obj_pos[None], target_pos=raw.target_pos[None])
        return float(criterion_success(self.kind, self.params, trace, task_constants(env), t0=self.t - 1)[0])

    def manifest(self): return dict(id=self.id, role=self.split, success_kind=self.kind, success_params=dict(self.params), reward="sparse")
    def state(self): return dict(t=self.t)
    def bind(self, env): self.env = env
    def load_state(self, s): self.t = s["t"]


class CanPrecise(SparseObjective):
    """Release the can within the middle half of its bin compartment, about 5 x 6 cm to either side of the centre."""
    id, split, kind, params = "can_precise", "test", "tight_region", dict(shrink=0.5)


class CanFast(SparseObjective):
    """Succeed within 173 steps (8.65 s), the median successful time of the frozen Can e8000 policy (results/base_success)."""
    id, split, kind, params = "can_fast", "test", "deadline", dict(steps=173)


OBJECTIVES = {c.id: (c.split, c) for c in (CanPrecise, CanFast)}
