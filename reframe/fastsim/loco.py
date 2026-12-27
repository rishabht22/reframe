"""Hopper, Walker2d and HalfCheetah with the rules of the "v2"/"v4" Gym tasks, on the models shipped with gymnasium.

Same interface as ``FastSim``.  The score of an episode is the sum of its rewards (at most 1000 steps); there is no success.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

SPEC = {  # model file, physics steps per action, size of the random start (position, velocity), velocity noise is Gaussian
    "hopper": ("hopper.xml", 4, 5e-3, 5e-3, False),
    "walker2d": ("walker2d.xml", 4, 5e-3, 5e-3, False),
    "halfcheetah": ("half_cheetah.xml", 5, 0.1, 0.1, True),
}


@dataclasses.dataclass
class LocoResult:
    obs: np.ndarray
    steps: int
    fallen: bool
    truncated: bool
    trace: np.ndarray            # [steps, 7]: horizontal position, height, angle of the torso, zeros
    reward: float                # sum over the executed steps
    success: bool = False

    @property
    def done(self) -> bool:
        return self.fallen or self.truncated


class LocoSim:
    def __init__(self, task: str, n: int = 1, max_steps: int | None = 1000):
        from importlib.util import find_spec

        import mujoco

        self.mj, self.task, self.n = mujoco, task, n
        xml, self.skip, self.pn, self.vn, self.gauss = SPEC[task]
        self.model = mujoco.MjModel.from_xml_path(str(Path(find_spec("gymnasium").origin).parent / "envs" / "mujoco" / "assets" / xml))
        self.max_steps, self.dt = 1000 if max_steps is None else max_steps, self.model.opt.timestep * self.skip
        self.data, self.steps = [mujoco.MjData(self.model) for _ in range(n)], [0] * n

    def reset(self, i: int, seed: int) -> np.ndarray:
        r, d, m = np.random.default_rng(seed), self.data[i], self.model
        self.mj.mj_resetData(m, d)
        d.qpos[:] += r.uniform(-self.pn, self.pn, m.nq)
        d.qvel[:] += self.vn * r.standard_normal(m.nv) if self.gauss else r.uniform(-self.vn, self.vn, m.nv)
        self.mj.mj_forward(m, d)
        self.steps[i] = 0
        return self.obs(i)

    def obs(self, i) -> np.ndarray:
        d = self.data[i]
        return np.concatenate([d.qpos[1:], d.qvel if self.task == "halfcheetah" else np.clip(d.qvel, -10, 10)])

    def t(self, i) -> int:
        return self.steps[i]

    def _alive(self, d) -> bool:
        if self.task == "halfcheetah":
            return True
        z, a = d.qpos[1], d.qpos[2]
        if self.task == "hopper":
            return bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all() and (np.abs(d.qpos[2:]) < 100).all() and (np.abs(d.qvel) < 100).all() and z > 0.7 and abs(a) < 0.2)
        return bool(0.8 < z < 2.0 and abs(a) < 1.0)

    def step_chunk(self, i: int, actions) -> LocoResult:
        d, total, tr = self.data[i], 0.0, []
        fallen = False
        for a in np.asarray(actions, dtype=float):
            x0 = d.qpos[0]
            d.ctrl[:] = a
            self.mj.mj_step(self.model, d, self.skip)
            v = (d.qpos[0] - x0) / self.dt
            total += v - (0.1 if self.task == "halfcheetah" else 1e-3) * float(a @ a) + (0.0 if self.task == "halfcheetah" else 1.0)
            self.steps[i] += 1
            tr.append([d.qpos[0], d.qpos[1], d.qpos[2], 0, 0, 0, 0])
            fallen = not self._alive(d)
            if fallen or self.steps[i] >= self.max_steps:
                break
        return LocoResult(self.obs(i), len(tr), fallen, not fallen and self.steps[i] >= self.max_steps, np.array(tr), total)

    def save(self, i):
        s = np.empty(self.mj.mj_stateSize(self.model, self.mj.mjtState.mjSTATE_INTEGRATION))
        self.mj.mj_getState(self.model, self.data[i], s, self.mj.mjtState.mjSTATE_INTEGRATION)
        return s, self.steps[i]

    def load(self, i, snap):
        self.mj.mj_setState(self.model, self.data[i], snap[0], self.mj.mjtState.mjSTATE_INTEGRATION)
        self.mj.mj_forward(self.model, self.data[i])
        self.mj.mj_setState(self.model, self.data[i], snap[0], self.mj.mjtState.mjSTATE_INTEGRATION)     # mj_forward has changed the first guess of the contact solver
        self.steps[i] = snap[1]
