"""Low-level reward features, recorded once per step, and the role-guarded reward registry.

PDF p.8-9, p.13 (Splits and isolation), p.17 (example reward registry), DECISIONS D-004..D-017.

Recorded per low-level step (``FeatureRecorder``): raw geometry (object pose, target pose, end-effector
position, gripper opening, clearance above the table), the benchmark success flag, the progress p_t, the
normalised effort e_t = ||a_t||^2 / da.  The per-step reward of any registered objective is

    r_t = w1 * (p_t - p_{t-1}) + w2 * 1[first success at t] - w3 * e_t - w4          (weights, p.17)

so every reward can be (re)computed from stored traces; no objective-specific collection is needed.
Rollouts terminate at the first benchmark success, so the time penalty is the only incentive for speed
and the success bonus is paid exactly once.  The held-out *criterion* variants (tight placement, tight
insertion, higher lift) are evaluated from the raw pose at the first benchmark-success step.

Access control: ``Registry.get(reward_id, role)`` raises ``RewardAccessError`` when the role may not see the
split of that ID (role ``train`` sees train; ``validation`` sees train+validation; ``test`` and the separate
``feasibility`` role see everything).  Nothing else enumerates IDs: ``Registry.ids(task, role)`` is filtered
by role as well.  Fitting code receives label arrays only, never the registry.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

ROLES = ("train", "validation", "test", "feasibility")
SPLITS = ("train", "validation", "test")
_VISIBLE = {"train": {"train"}, "validation": {"train", "validation"},
            "test": {"train", "validation", "test"}, "feasibility": {"train", "validation", "test"}}
CHANNELS = ("dprogress", "success", "effort", "time")   # weights w1..w4 act on these
DEFAULT_REGISTRY = Path(__file__).resolve().parents[2] / "configs" / "rewards" / "registry.yaml"


class RewardAccessError(PermissionError):
    pass


# ----------------------------------------------------------------------------------- geometry
def _tilt(quat_wxyz) -> float:
    w, x, y, z = quat_wxyz
    return float(np.arccos(np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)))


@dataclass
class RawStep:
    """Everything measured from the simulator at one instant (float64)."""
    obj_pos: np.ndarray
    obj_quat: np.ndarray       # wxyz
    target_pos: np.ndarray     # goal point (Can: centre of the target region; Square: peg; Lift: lift goal height)
    eef_pos: np.ndarray
    gripper: np.ndarray        # two finger joint positions
    clearance: float           # object centre height above the table / bin floor
    success: bool              # benchmark success definition of the environment


def read_raw(renv) -> RawStep:
    """Read raw geometry from a ``RobomimicLowdimEnv``.  Never changes simulator state."""
    e = renv.env
    sim, rb = e.sim, e.robots[0]
    eef = np.array(sim.data.site_xpos[rb.eef_site_id])
    grip = np.array(sim.data.qpos[rb._ref_gripper_joint_pos_indexes])
    task = renv.task
    if task == "can":
        bid = e.obj_body_id[e.obj_to_use]
        target = np.array(e.target_bin_placements[e.object_id])
        floor = float(e.bin2_pos[2])
    elif task == "square":
        bid = e.obj_body_id[e.obj_to_use]
        target = np.array(sim.data.body_xpos[e.peg1_body_id if e.nut_id == 0 else e.peg2_body_id])
        floor = float(e.table_offset[2])
    elif task == "lift":
        bid = e.cube_body_id
        floor = float(e.table_offset[2])
        target = np.array([0.0, 0.0, floor + 0.04])
    else:
        raise ValueError(task)
    pos, quat = np.array(sim.data.body_xpos[bid]), np.array(sim.data.body_xquat[bid])
    if task == "lift":
        target[:2] = pos[:2]
    return RawStep(pos, quat, target, eef, grip, float(pos[2] - floor), renv.is_success())


def task_constants(renv) -> dict:
    """Static per-episode geometry needed to evaluate criteria offline (stored with every trace)."""
    e, task = renv.env, renv.task
    c = {"task": task}
    if task == "can":
        c.update(region_half=[float(e.bin_size[0] / 4), float(e.bin_size[1] / 4)], floor=float(e.bin2_pos[2]))
    elif task == "square":
        c.update(floor=float(e.table_offset[2]), peg_xy_tol=0.03, z_tol=0.05)
    else:
        c.update(floor=float(e.table_offset[2]), lift_thresh=0.04)
    return c


def progress(task: str, raw: RawStep, cfg: dict) -> float:
    """p_t: normalised negative distance to the goal (Can), declared distance+alignment mix (Square)."""
    if task == "can":
        return -float(np.linalg.norm(raw.obj_pos[:2] - raw.target_pos[:2])) / cfg["dist_scale"]
    if task == "square":
        d = float(np.linalg.norm(raw.obj_pos[:2] - raw.target_pos[:2])) / cfg["dist_scale"]
        return -(d + cfg["tilt_weight"] * _tilt(raw.obj_quat) / (np.pi / 2))
    return -max(raw.target_pos[2] - raw.obj_pos[2], 0.0) / cfg["dist_scale"]


def stage_progress(task: str, raw_eef, raw_obj, raw_target, cfg: dict) -> float:
    """Task-progress coordinate for state stratification only (NOT a reward): half reach, half transport."""
    reach = 1.0 - np.tanh(10.0 * np.linalg.norm(np.asarray(raw_eef) - np.asarray(raw_obj)))
    dxy = np.linalg.norm(np.asarray(raw_obj)[:2] - np.asarray(raw_target)[:2])
    move = 1.0 - min(dxy / cfg["dist_scale"], 1.0) if task != "lift" else 1.0 - min(
        max(raw_target[2] - raw_obj[2], 0.0) / cfg["dist_scale"], 1.0)
    return float(0.5 * reach + 0.5 * move)


class FeatureRecorder:
    """Collects per-step features while a rollout is stepped.  One recorder per branch."""

    def __init__(self, renv, progress_cfg: dict):
        self.renv, self.cfg, self.task = renv, progress_cfg, renv.task
        self.da = renv.action_dim
        self.rows: list = []
        self.actions: list = []
        raw = read_raw(renv)
        self.start = self._row(raw, 0.0)
        self.start_stage = stage_progress(self.task, raw.eef_pos, raw.obj_pos, raw.target_pos, progress_cfg)

    def _row(self, raw: RawStep, effort: float) -> dict:
        return dict(prog=progress(self.task, raw, self.cfg), success=raw.success, effort=effort,
                    obj_pos=raw.obj_pos, obj_quat=raw.obj_quat, target_pos=raw.target_pos, eef_pos=raw.eef_pos,
                    gripper=raw.gripper, clearance=raw.clearance)

    def record(self, action, raw: RawStep | None = None):
        a = np.asarray(action, dtype=np.float64)
        self.actions.append(a.copy())
        self.rows.append(self._row(read_raw(self.renv) if raw is None else raw, float(a @ a) / self.da))

    def fork(self) -> "FeatureRecorder":
        import copy
        r = object.__new__(FeatureRecorder)
        r.renv, r.cfg, r.task, r.da = self.renv, self.cfg, self.task, self.da
        r.rows, r.actions = list(self.rows), list(self.actions)
        r.start, r.start_stage = self.start, self.start_stage
        return r

    def arrays(self) -> dict:
        """Stacked float32 trace (T steps).  ``prog0`` is the progress before the first step."""
        f = np.float32
        T = len(self.rows)
        out = {k: np.asarray([r[k] for r in self.rows], dtype=f).reshape(T, -1) if k in
               ("obj_pos", "obj_quat", "target_pos", "eef_pos", "gripper") else
               np.asarray([r[k] for r in self.rows], dtype=f) for k in
               ("prog", "success", "effort", "clearance", "obj_pos", "obj_quat", "target_pos", "eef_pos", "gripper")}
        out["actions"] = np.asarray(self.actions, dtype=f).reshape(T, self.da)
        out["prog0"] = np.float32(self.start["prog"])
        return out


# ----------------------------------------------------------------------------------- criteria
def first_success_index(success: np.ndarray) -> int:
    s = np.asarray(success) > 0.5
    return int(np.argmax(s)) if s.any() else -1


def criterion_success(kind: str, params: dict, trace: dict, consts: dict) -> np.ndarray:
    """[T] indicator, 1 at the first step where the criterion holds (benchmark success AND the extra
    condition evaluated from the raw pose at that step), else 0.  Rollouts end at the first benchmark success."""
    T = len(trace["success"])
    out = np.zeros(T, dtype=np.float64)
    i = first_success_index(trace["success"])
    if i < 0:
        return out
    if kind == "benchmark":
        ok = True
    else:
        p, tgt = trace["obj_pos"][i].astype(np.float64), trace["target_pos"][i].astype(np.float64)
        if kind == "tight_region":        # Can: placement within a shrunk copy of the target region
            h = np.asarray(consts["region_half"]) * params["shrink"]
            ok = bool(np.all(np.abs(p[:2] - tgt[:2]) < h))
        elif kind == "tight_insert":      # Square: nut xy closer to the peg and lower than the benchmark tolerance
            ok = bool(np.linalg.norm(p[:2] - tgt[:2]) < params["xy_tol"] and p[2] < consts["floor"] + params["z_tol"])
        elif kind == "high_lift":         # Lift: higher lift threshold
            ok = bool(p[2] > consts["floor"] + params["height"])
        else:
            raise ValueError(kind)
    out[i] = 1.0 if ok else 0.0
    return out


# ----------------------------------------------------------------------------------- registry
@dataclass(frozen=True)
class RewardSpec:
    id: str
    task: str
    split: str
    weights: tuple          # (w_progress, w_success, w_effort, w_time)
    success_kind: str = "benchmark"
    success_params: dict = field(default_factory=dict)

    def channels(self, trace: dict, consts: dict | None = None) -> np.ndarray:
        """[T, 4] per-step feature channels (dprogress, success bonus, effort, time) under this criterion."""
        T = len(trace["success"])
        prog = np.concatenate([[float(trace["prog0"])], np.asarray(trace["prog"], dtype=np.float64)])
        succ = criterion_success(self.success_kind, self.success_params, trace, consts or {})
        return np.stack([np.diff(prog), succ, np.asarray(trace["effort"], dtype=np.float64), np.ones(T)], axis=1)

    def step_rewards(self, trace: dict, consts: dict | None = None) -> np.ndarray:
        c = self.channels(trace, consts)
        w = np.asarray(self.weights, dtype=np.float64)
        return c @ (w * np.array([1.0, 1.0, -1.0, -1.0]))

    def discounted_return(self, trace: dict, gamma: float, consts: dict | None = None) -> float:
        r = self.step_rewards(trace, consts)
        return float(r @ gamma ** np.arange(len(r)))


class Registry:
    def __init__(self, cfg: dict, source_hash: str):
        self._cfg, self.digest_value = cfg, source_hash
        self._specs = {}
        for task, t in cfg["tasks"].items():
            for r in t["rewards"]:
                if r["split"] not in SPLITS:
                    raise ValueError(f"bad split in {r}")
                s = RewardSpec(r["id"], task, r["split"], tuple(float(x) for x in r["weights"]),
                               r.get("success", {}).get("kind", "benchmark"),
                               {k: v for k, v in r.get("success", {}).items() if k != "kind"})
                if s.id in self._specs:
                    raise ValueError(f"duplicate id {s.id}")
                self._specs[s.id] = s
        self.gamma = float(cfg["gamma"])

    @classmethod
    def load(cls, path=DEFAULT_REGISTRY) -> "Registry":
        b = Path(path).read_bytes()
        return cls(yaml.safe_load(b), hashlib.sha256(b).hexdigest())

    def digest(self) -> str:
        return self.digest_value

    def progress_cfg(self, task: str) -> dict:
        return dict(self._cfg["tasks"][task]["progress"])

    def get(self, reward_id: str, role: str) -> RewardSpec:
        if role not in ROLES:
            raise ValueError(f"unknown role {role!r}")
        s = self._specs[reward_id]
        if s.split not in _VISIBLE[role]:
            raise RewardAccessError(f"role {role!r} may not access {s.split} reward {reward_id!r}")
        return s

    def ids(self, task: str, role: str, splits=None) -> list:
        vis = _VISIBLE[role] if splits is None else (_VISIBLE[role] & set(splits))
        return [i for i, s in self._specs.items() if s.task == task and s.split in vis]

    def frozen_json(self, task: str, role: str) -> str:
        return json.dumps([self.get(i, role).__dict__ for i in self.ids(task, role)], sort_keys=True, default=str)
