"""The controller families that are compared, defined once so that scoring and deployment use the same controllers."""
from __future__ import annotations

import numpy as np

from reframe.fastsim.loco import SPEC as LOCOMOTION
from reframe.generators.registry import task_of
from reframe.phase.response import ranking_matrix, responses, top_basis

from .judge import Judge, Shift

FAMILIES = ("action", "noise", "shift", "shift_raw4", "shift_balanced4", "shift_gripper4", "shift_random4", "constant")


def available(policy, families=FAMILIES):
    """Locomotion has no gripper to separate from the arm."""
    return [f for f in families if task_of(policy) not in LOCOMOTION or f not in ("shift_balanced4", "shift_gripper4")]


def directions(family, gen, logs, rows, k: int = 4):
    """[D, k] of a restricted shift, from responses on 1,024 of the fitted decisions; None for all directions."""
    if not family.startswith("shift_"):
        return None
    r, kind = np.random.default_rng(20261225), family.split("_")[1].rstrip("0123456789")
    if kind == "random":
        return np.linalg.qr(r.standard_normal((gen.spec.noise_dim, k)))[0]
    i = r.choice(rows, min(1024, len(rows)), replace=False)
    return top_basis(ranking_matrix(responses(gen, logs.obs[i], logs.x[i]), kind, gen.spec.action_dim), k)


def fit(family, gen, logs, target, rows, seed=0):
    if family in ("action", "noise"):
        return Judge(logs, family, target, rows=rows, seed=seed)
    if family == "constant":
        return Shift.constant(logs, target, rows)
    return Shift(logs, target, rows=rows, seed=seed, U=directions(family, gen, logs, rows))


def slim(logs):
    """Drop the recordings, keep what a judge needs to act."""
    for k in ("gen", "x", "a", "S", "y", "start", "t", "obs", "row", "end", "reward", "before"):
        logs.__dict__.pop(k, None)
