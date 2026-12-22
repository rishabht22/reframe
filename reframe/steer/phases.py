"""Manipulation phases read from the robot observation.

The observation is the one the released policies receive: end-effector position and quaternion, two finger positions, and the
object's position, quaternion and pose relative to the gripper. The rule also uses three known task constants: the height of the
resting object, the goal position, and a goal radius. It has no memory, so it needs no episode history and no extra sensing.

    reach      the gripper is far from the object
    grasp      the gripper is near the object, which rests on the table
    transport  the gripper is near the object, which is off the table and away from the goal
    place      the gripper is near the object, which is off the table and near the goal
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PHASES = ("reach", "grasp", "transport", "place")
N_PHASES = len(PHASES)
EEF, GRIP, OBJ = slice(0, 3), slice(7, 9), slice(9, 12)


@dataclass(frozen=True)
class PhaseRule:
    rest_z: float               # object centre height when it rests on the table [m]
    goal: tuple                 # goal position in the table plane [m]
    near: float = 0.10          # gripper-object distance that starts the grasp phase [m]
    lift: float = 0.015         # height gain that counts as lifted [m]
    goal_radius: float = 0.10   # distance to the goal that starts the place phase [m]

    def __call__(self, obs) -> np.ndarray:
        """Observation [..., 23] -> phase index [...]."""
        o = np.asarray(obs)
        lifted = o[..., 11] > self.rest_z + self.lift
        near = np.linalg.norm(o[..., EEF] - o[..., OBJ], axis=-1) < self.near
        at_goal = np.linalg.norm(o[..., 9:11] - np.asarray(self.goal), axis=-1) < self.goal_radius
        return np.where(near, np.where(lifted, np.where(at_goal, 3, 2), 1), 0)


RULES = {"can": PhaseRule(rest_z=0.860, goal=(0.1975, 0.4025), goal_radius=0.13), "square": PhaseRule(rest_z=0.830, goal=(0.23, 0.10))}
