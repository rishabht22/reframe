"""Many simulation slots of one robosuite task, stepped in C.  See the package docstring."""
from __future__ import annotations

import ctypes as C
import dataclasses

import numpy as np

from reframe.envs.robomimic_lowdim import TASKS as _TASKS, RobomimicLowdimEnv

from .build import library

TASKS = {"lift": 0, "can": 1, "square": 2, "transport": 3}
NJ, MAXR = 7, 2
TRACE = 7                        # per executed step: object position, gripper position, success


class Robot(C.Structure):
    _fields_ = [("eef_site", C.c_int), ("eef_body", C.c_int), ("qpos", C.c_int * NJ), ("qvel", C.c_int * NJ), ("act", C.c_int * NJ),
                ("gqpos", C.c_int * 2), ("gact", C.c_int * 2), ("tlo", C.c_double * NJ), ("thi", C.c_double * NJ),
                ("gbias", C.c_double * 2), ("gweight", C.c_double * 2)]


class Cfg(C.Structure):
    _fields_ = [("task", C.c_int), ("nrobot", C.c_int), ("nsub", C.c_int), ("mode", C.c_int), ("obs_dim", C.c_int), ("act_dim", C.c_int),
                ("body", C.c_int * 4), ("geom", C.c_int * 4), ("n_a", C.c_int), ("n_b", C.c_int), ("n_c", C.c_int), ("n_d", C.c_int),
                ("la", C.c_int * 64), ("lb", C.c_int * 64), ("lc", C.c_int * 64), ("ld", C.c_int * 64), ("par", C.c_double * 8),
                ("sample_dt", C.c_double), ("model_dt", C.c_double), ("r", Robot * MAXR)]


class State(C.Structure):
    _fields_ = [("goal_pos", C.c_double * 3 * MAXR), ("goal_ori", C.c_double * 9 * MAXR), ("grip", C.c_double * 2 * MAXR),
                ("q0", C.c_double * NJ * MAXR), ("obs", C.c_double * 80), ("since", C.c_double), ("sampled", C.c_int), ("t", C.c_int)]


@dataclasses.dataclass
class ChunkResult:
    obs: np.ndarray              # observation after the last executed action
    steps: int                   # executed actions
    success: bool
    truncated: bool              # time limit reached without success
    trace: np.ndarray            # [steps, 7]

    @property
    def done(self) -> bool:
        return self.success or self.truncated


class FastSim:
    """``n`` independent slots.  ``reset(i, seed)`` starts an episode, ``step_chunk(i, actions)`` continues it, ``save``/``load``
    copy a slot's complete simulator state (for branching)."""

    def __init__(self, task: str, n: int = 1, mode: str = "fast", max_steps: int | None = None, model_seed: int = 0):
        import mujoco

        self.mj, self.lib = mujoco, library()
        self.lib.fs_chunk.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(Cfg), C.POINTER(State), C.c_void_p, C.c_int, C.c_int,
                                      C.POINTER(C.c_int), C.c_void_p]
        self.lib.fs_copy.argtypes, self.lib.fs_copy.restype = [C.c_void_p] * 3, None
        self.lib.fs_observe.argtypes = [C.POINTER(Cfg), C.c_void_p, C.c_void_p]
        self.lib.fs_success.argtypes = [C.POINTER(Cfg), C.c_void_p]
        assert self.lib.fs_sizeof_cfg() == C.sizeof(Cfg) and self.lib.fs_sizeof_state() == C.sizeof(State)
        self.task, self.n = task, n
        self.max_steps = _TASKS[task][1] if max_steps is None else max_steps
        self.env = RobomimicLowdimEnv(task, max_episode_steps=self.max_steps, model_seed=model_seed)
        self.env.reset(0)
        self.model = self.env.env.sim.model._model
        self.cfg = self._configure({"exact": 0, "fast": 1}[mode])
        self.data = [mujoco.MjData(self.model) for _ in range(n)]
        self.state = [State() for _ in range(n)]
        self._start = {}

    # ---------------------------------------------------------------- setup
    def _configure(self, mode) -> Cfg:
        e, m = self.env.env, self.env.env.sim.model
        c = Cfg(task=TASKS[self.task], nrobot=len(e.robots), nsub=int(e.control_timestep / e.model_timestep), mode=mode,
                obs_dim=len(self.env.last_obs), act_dim=self.env.action_dim, model_dt=e.model_timestep,
                sample_dt=next(iter(e._observables.values()))._sampling_timestep)
        for r, q in zip(e.robots, c.r):
            ctl = r.controller
            assert ctl.name == "OSC_POSE" and ctl.uncoupling and ctl.use_delta and ctl.impedance_mode == "fixed" and ctl.interpolator_pos is None
            assert np.all(ctl.kp == 150) and np.allclose(ctl.kd, 2 * np.sqrt(150)) and np.allclose(ctl.output_max, [.05] * 3 + [.5] * 3)
            q.eef_site, q.eef_body = r.eef_site_id, m.body_name2id(r.robot_model.eef_name)
            q.qpos[:], q.qvel[:], q.act[:] = list(ctl.qpos_index), list(ctl.qvel_index), list(r._ref_joint_actuator_indexes)
            q.gqpos[:] = r._ref_gripper_joint_pos_indexes
            ga = [m.actuator_name2id(a) for a in r.gripper.actuators]
            q.gact[:] = ga
            lo, hi = r.torque_limits
            q.tlo[:], q.thi[:] = list(lo), list(hi)
            rng = m.actuator_ctrlrange[ga]
            q.gbias[:], q.gweight[:] = list(0.5 * (rng[:, 1] + rng[:, 0])), list(0.5 * (rng[:, 1] - rng[:, 0]))
        if self.task == "lift":
            c.body[0], c.par[0] = e.cube_body_id, e.model.mujoco_arena.table_offset[2] + 0.04
        elif self.task == "can":
            i = e.object_id
            c.body[0] = e.obj_body_id[e.objects[i].name]
            lo = np.array(e.bin2_pos[:2], dtype=float)
            if i in (0, 2):
                lo[0] -= e.bin_size[0] / 2
            if i < 2:
                lo[1] -= e.bin_size[1] / 2
            hi = lo + np.array(e.bin_size[:2]) / 2
            c.par[:6] = [lo[0], hi[0], lo[1], hi[1], e.bin2_pos[2], e.bin2_pos[2] + 0.1]
        elif self.task == "square":
            c.body[0], c.body[1] = e.obj_body_id[e.nuts[e.nut_id].name], e.peg1_body_id
            assert e.nut_id == 0
            c.par[0], c.par[1] = e.table_offset[2] + 0.05, 0.03
        else:
            t = e.transport
            c.body[0], c.body[1] = t.payload_body_id, t.trash_body_id
            c.geom[0], c.geom[1], c.geom[2] = t.lid_handle_geom_ids[0], t.target_bin_base_geom_ids[0], t.trash_bin_base_geom_ids[0]
            for name, names in (("a", t.target_bin.base_geoms), ("b", t.payload.contact_geoms), ("c", t.trash_bin.base_geoms), ("d", t.trash.contact_geoms)):
                ids = [m.geom_name2id(g) for g in names]
                setattr(c, f"n_{name}", len(ids))
                getattr(c, f"l{name}")[: len(ids)] = ids
        return c

    # ---------------------------------------------------------------- episodes
    def reset(self, i: int, seed: int) -> np.ndarray:
        """Start an episode in slot i from robosuite's own reset with this seed (kept in memory for the next use)."""
        if seed not in self._start:
            self.env.reset(seed)
            e, s = self.env.env, State()
            for j, r in enumerate(e.robots):
                s.goal_pos[j][:], s.goal_ori[j][:] = list(r.controller.goal_pos), list(np.ravel(r.controller.goal_ori))
                s.q0[j][:] = list(r.controller.initial_joint)
                s.grip[j][:] = list(np.broadcast_to(np.asarray(r.gripper.current_action, dtype=float), (2,)))
            o = next(iter(e._observables.values()))
            s.since, s.sampled, s.t = o._time_since_last_sample, int(o._sampled), 0
            s.obs[: self.cfg.obs_dim] = list(self.env.last_obs)
            d = self.mj.MjData(self.model)
            self._copy(d, e.sim.data._data)
            self._start[seed] = (d, s)
        self.load(i, self._start[seed])
        return self.obs(i)

    def obs(self, i) -> np.ndarray:
        return np.array(self.state[i].obs[: self.cfg.obs_dim])

    def t(self, i) -> int:
        return self.state[i].t

    def step_chunk(self, i: int, actions) -> ChunkResult:
        a = np.ascontiguousarray(actions, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != self.cfg.act_dim:
            raise ValueError(f"actions must be [H, {self.cfg.act_dim}]")
        ok, tr = C.c_int(0), np.empty((len(a), TRACE))
        s = self.state[i]
        n = self.lib.fs_chunk(self.model._address, self.data[i]._address, self.cfg, s, a.ctypes.data, len(a), self.max_steps, C.byref(ok), tr.ctypes.data)
        return ChunkResult(self.obs(i), n, bool(ok.value), not ok.value and s.t >= self.max_steps, tr[:n])

    # ---------------------------------------------------------------- branching
    def _copy(self, dst, src):
        self.lib.fs_copy(self.model._address, dst._address, src._address)

    def save(self, i: int):
        snap = self.mj.MjData(self.model), State()
        self.save_into(i, snap)
        return snap

    def save_into(self, i: int, snap):
        """Overwrite an existing snapshot, without new memory."""
        self._copy(snap[0], self.data[i])
        C.pointer(snap[1])[0] = self.state[i]

    def load(self, i: int, snap):
        self._copy(self.data[i], snap[0])
        C.pointer(self.state[i])[0] = snap[1]
