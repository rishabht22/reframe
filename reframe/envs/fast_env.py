"""Drop-in faster ``RobomimicLowdimEnv``: the physics and controller substeps run in C++ (``fast_osc.cpp``).

robosuite samples its observations once per control step, at the first physics substep after its sampling timer wraps, not
at the end of the control step. The released policies were trained on those observations, so the same sampling times are
reproduced here by running robosuite's own timer arithmetic and calling its own sensors at the sampled substeps.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np

from .robomimic_lowdim import RobomimicLowdimEnv, StepResult

_SRC = Path(__file__).with_name("fast_osc.cpp")
_NJ = 7


class _OscState(ctypes.Structure):
    _fields_ = [("site", ctypes.c_int), ("grip_act", ctypes.c_int * 2), ("arm_act", ctypes.c_int * _NJ),
                ("arm_dof", ctypes.c_int * _NJ), ("arm_qpos", ctypes.c_int * _NJ),
                ("kp", ctypes.c_double), ("kd", ctypes.c_double), ("null_kp", ctypes.c_double),
                ("pos_scale", ctypes.c_double), ("ori_scale", ctypes.c_double), ("q_init", ctypes.c_double * _NJ),
                ("goal_pos", ctypes.c_double * 3), ("goal_ori", ctypes.c_double * 9), ("grip", ctypes.c_double * 2)]


def _library():
    import mujoco
    root = Path(mujoco.__file__).parent
    lib = next(root.glob("libmujoco.so.*"))
    tag = hashlib.sha256(_SRC.read_bytes() + mujoco.__version__.encode()).hexdigest()[:16]
    out = Path(os.environ.get("REFRAME_BUILD_DIR", Path.home() / ".cache" / "reframe")) / f"fast_osc_{tag}.so"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", "-std=c++17", f"-I{root / 'include'}", str(_SRC), str(lib),
                        f"-Wl,-rpath,{root}", "-o", str(tmp)], check=True)
        os.replace(tmp, out)
    so = ctypes.CDLL(str(out))
    so.osc_substeps.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_OscState),
                                ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int]
    if so.osc_state_size() != ctypes.sizeof(_OscState):
        raise RuntimeError("OscState layout differs between C++ and Python")
    return so


class FastLowdimEnv(RobomimicLowdimEnv):
    """Same interface and semantics as ``RobomimicLowdimEnv``."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self._so = _library()
        self._st = _OscState()

    def _bind(self):
        """Read everything the substeps need from the live robosuite objects (indices, gains, posture, gripper)."""
        e, st = self.env, self._st
        r, c = e.robots[0], e.robots[0].controller
        ok = (c.name == "OSC_POSE" and c.uncoupling and c.use_delta and c.impedance_mode == "fixed"
              and c.interpolator_pos is None and c.interpolator_ori is None and c.position_limits is None
              and c.orientation_limits is None and np.ptp(c.kp) == 0 and np.ptp(c.kd) == 0
              and np.ptp(c.output_max[:3]) == 0 and np.ptp(c.output_max[3:]) == 0
              and np.array_equal(c.output_min, -c.output_max))
        if not ok:
            raise NotImplementedError("the fast environment supports only the released OSC_POSE configuration")
        st.site = e.sim.model.site_name2id(c.eef_name)
        st.arm_act[:] = [int(i) for i in r._ref_joint_actuator_indexes]
        st.arm_dof[:] = [int(i) for i in c.qvel_index]
        st.arm_qpos[:] = [int(i) for i in c.qpos_index]
        st.grip_act[:] = [int(i) for i in r._ref_joint_gripper_actuator_indexes]
        st.kp, st.kd, st.null_kp = float(c.kp[0]), float(c.kd[0]), 10.0
        st.pos_scale, st.ori_scale = float(c.output_max[0]), float(c.output_max[3])

    def _sample_substeps(self, n: int) -> list:
        """Advance robosuite's sampling timer by ``n`` substeps and return the substeps at which it samples."""
        obs = [o for o in self.env._observables.values() if o._enabled]
        t, sampled = obs[0]._time_since_last_sample, obs[0]._sampled
        period, dt, hits = obs[0]._sampling_timestep, self.env.model_timestep, []
        for i in range(n):
            t += dt
            if not sampled and period >= t:
                hits.append(i)
                sampled = True
            if t >= period:
                if not sampled:
                    hits.append(i)
                t %= period
                sampled = False
        for o in obs:
            o._time_since_last_sample, o._sampled = t, sampled
        return hits

    def _sense(self):
        """Evaluate every enabled sensor in robosuite's order, without touching the timers."""
        cache = self.env._obs_cache
        for o in self.env._observables.values():
            if o._enabled:
                v = np.array(o._sensor(cache))
                o._current_observed_value = v[0] if v.ndim == 1 and v.shape[0] == 1 else v
                cache[o.name] = np.array(o._current_observed_value)

    def step(self, action) -> StepResult:
        if self.done:
            raise RuntimeError("step() on a finished episode; call reset() (the env never resets inside step)")
        e, st = self.env, self._st
        self._bind()
        r, c = e.robots[0], e.robots[0].controller
        st.q_init[:] = [float(v) for v in c.initial_joint]
        st.goal_ori[:] = [float(v) for v in np.asarray(c.goal_ori).ravel()]
        g = np.broadcast_to(np.asarray(r.gripper.current_action, dtype=float), (2,))
        st.grip[:] = [float(g[0]), float(g[1])]
        a = (ctypes.c_double * 7)(*[float(v) for v in np.asarray(action, dtype=np.float64)])
        m, d = e.sim.model._model._address, e.sim.data._data._address
        n = int(e.control_timestep / e.model_timestep)
        at = 0
        for hit in self._sample_substeps(n) + [None]:
            stop = n if hit is None else hit + 1
            if self._so.osc_substeps(m, d, ctypes.byref(st), a, at, stop):
                raise FloatingPointError("singular operational-space matrix")
            at = stop
            if hit is not None:
                self._sense()
        c.goal_pos, c.goal_ori = np.array(st.goal_pos), np.array(st.goal_ori).reshape(3, 3)
        c.new_update = True
        r.gripper.current_action = np.array(st.grip)
        e.timestep += 1
        e.cur_time += e.control_timestep
        self.t += 1
        success = self.is_success()
        self.success_seen |= success
        terminated = bool(success and self.terminate_on_success)
        truncated = bool((not terminated) and self.t >= self.max_episode_steps)
        self.done = terminated or truncated
        self.last_obs = self._flat(e._get_observations())
        return StepResult(self.last_obs.copy(), float(success), terminated, truncated, success)
