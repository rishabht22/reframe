"""Where the gripper is, relative to the object, when it closes for the first time. A physical view of what steering changes."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .phases import EEF, GRIP, OBJ


def first_closing(obs, phase, drop=0.004):
    """``obs`` [T, 23] and ``phase`` [T] of one episode, one row per decision. Returns (row, gripper position in the object's frame [3]) of the
    first decision in the grasp phase after which the fingers have closed by more than ``drop`` metres, or None."""
    width = obs[:, GRIP][:, 0] - obs[:, GRIP][:, 1]
    k = np.flatnonzero((phase == 1) & (np.r_[0, np.diff(width)] < -drop))
    if not len(k):
        return None
    o = obs[k[0]]
    return int(k[0]), Rotation.from_quat(o[12:16]).as_matrix().T @ (o[EEF] - o[OBJ])


def approach(obs, phase, limit=40):
    """Gripper path in the object's frame [m] up to the first closing (or the first ``limit`` decisions), and whether it closed."""
    c = first_closing(obs, phase)
    o = obs[: c[0] + 1 if c else limit]
    return np.stack([Rotation.from_quat(x[12:16]).as_matrix().T @ (x[EEF] - x[OBJ]) for x in o]), c is not None


def closings(episodes):
    """For an iterable of (obs, phase, success): closing point [n, 3] (nan if the gripper never closed at the object), lifted [n], success [n]."""
    P, L, S = [], [], []
    for obs, phase, success in episodes:
        c = first_closing(obs, phase)
        P.append(np.full(3, np.nan) if c is None else c[1])
        L.append(bool((phase >= 2).any()))
        S.append(bool(success))
    return np.array(P), np.array(L), np.array(S)
