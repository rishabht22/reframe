"""Robomimic/robosuite low-dimensional environment (no dependency on dppo or robomimic at runtime).

Reproduces the released DPPO/DSRL setup: robosuite 1.4.1 environment built from the released
``env_meta`` JSON (OSC_POSE, 20 Hz, ignore_done, sparse reward, ``hard_reset=False``), observation =
concat(robot0_eef_pos, robot0_eef_quat, robot0_gripper_qpos, object) in that order, returned RAW
(normalisation belongs to the generator).

Episode semantics: ``terminated`` = task success (only if ``terminate_on_success``), ``truncated`` =
time limit ``max_episode_steps``. ``success`` is always reported separately. Stepping a finished
episode raises; there is never a reset inside ``step``.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

OBS_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object-state")
_META_DIR = Path(__file__).parent / "env_meta"
TASKS = {"lift": ("lift.json", 300), "can": ("can.json", 300), "square": ("square.json", 400), "transport": ("transport.json", 800)}
TWO_ARM_KEYS = (*OBS_KEYS[:3], "robot1_eef_pos", "robot1_eef_quat", "robot1_gripper_qpos", "object-state")   # order of the released policies


@dataclass
class StepResult:
    obs: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    success: bool


class RobomimicLowdimEnv:
    def __init__(self, task: str, max_episode_steps: int | None = None, terminate_on_success: bool = True,
                 model_seed: int = 0):
        import robosuite

        meta_file, default_max = TASKS[task]
        self.task = task
        self.meta = json.loads((_META_DIR / meta_file).read_text())
        self.max_episode_steps = default_max if max_episode_steps is None else max_episode_steps
        self.terminate_on_success = terminate_on_success
        kw = dict(self.meta["env_kwargs"])
        kw.update(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
                  ignore_done=True, use_object_obs=True)
        # robosuite draws some model parameters at construction from the global numpy RNG (e.g. the Lift cube
        # size); fix them with ``model_seed`` so two instances are identical (released code leaves them random).
        np.random.seed(model_seed)
        self.env = robosuite.make(self.meta["env_name"], **kw)
        self.env.hard_reset = False  # as in released DSRL env_utils
        self.action_dim = int(self.env.action_spec[0].shape[0])
        self.t = 0            # low-level steps in the current episode
        self.done = True      # no episode running until reset()
        self.success_seen = False
        self.episode_seed = None
        self.last_obs = None  # flat observation returned by the latest reset/step (kept for snapshots)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _flat(ob) -> np.ndarray:
        keys = TWO_ARM_KEYS if "robot1_eef_pos" in ob else OBS_KEYS
        return np.concatenate([np.asarray(ob[k], dtype=np.float64).ravel() for k in keys])

    @property
    def obs_dim(self) -> int:
        return int(self._flat(self.env._get_observations(force_update=True)).size)

    def observe(self) -> np.ndarray:
        return self._flat(self.env._get_observations(force_update=True))

    def is_success(self) -> bool:
        s = self.env._check_success()
        return bool(s["task"] if isinstance(s, dict) else s)

    # ------------------------------------------------------------------ API
    def reset(self, seed: int | None = None) -> np.ndarray:
        """Seed the (global) numpy/python RNGs that robosuite's placement samplers draw from, then reset."""
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        self.episode_seed = seed
        ob = self.env.reset()
        self.t = 0
        self.done = False
        self.success_seen = False
        self.last_obs = self._flat(ob)
        return self.last_obs.copy()

    def step(self, action) -> StepResult:
        if self.done:
            raise RuntimeError("step() on a finished episode; call reset() (the env never resets inside step)")
        ob, r, _, _ = self.env.step(np.asarray(action, dtype=np.float64))
        self.t += 1
        success = self.is_success()
        self.success_seen |= success
        terminated = bool(success and self.terminate_on_success)
        truncated = bool((not terminated) and self.t >= self.max_episode_steps)
        self.done = terminated or truncated
        self.last_obs = self._flat(ob)
        return StepResult(self.last_obs.copy(), float(r), terminated, truncated, success)

    def close(self):
        self.env.close()
