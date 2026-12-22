"""Label the phase of a pick-and-place task from the policy's own observation.

Every quantity is in the observation the frozen policy already receives (end-effector position, object position); the
target position is a constant of the task.  Nothing is read from the simulator.  A label depends only on the current
observation, so a dropped object goes back to ``approach`` or ``grasp`` by itself.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PHASES = ("approach", "grasp", "transport", "place")
EEF, OBJ = slice(0, 3), slice(9, 12)   # positions inside the 23-dimensional Can / Square observation


@dataclass(frozen=True)
class PhaseRule:
    target_xy: tuple       # centre of the target region (Can) or the peg (Square), metres
    rest_z: float          # object height when it lies on the table
    lift: float            # the object counts as lifted above rest_z + lift
    near: float            # gripper-object distance below which the gripper is at the object
    hold: float            # a lifted object counts as carried within this distance of the gripper
    place: float           # horizontal object-target distance below which the phase is "place"


def phase_labels(obs, rule: PhaseRule) -> np.ndarray:
    """obs [N, 23] -> integer labels [N] indexing ``PHASES``."""
    o = np.atleast_2d(np.asarray(obs, dtype=np.float64))
    eef, obj = o[:, EEF], o[:, OBJ]
    dist = np.linalg.norm(eef - obj, axis=1)
    to_target = np.linalg.norm(obj[:, :2] - np.asarray(rule.target_xy), axis=1)
    carried = (obj[:, 2] > rule.rest_z + rule.lift) & (dist < rule.hold)
    lab = np.where(dist < rule.near, 1, 0)
    lab = np.where(carried, 2, lab)
    return np.where(to_target < rule.place, 3, lab)
