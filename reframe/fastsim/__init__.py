"""Fast robot simulation: robosuite 1.4.1 tasks with the control loop in C (``fastsim.c``).

robosuite still builds the scene and samples every starting state, so an episode seed gives the same start as before.  From there the
episode runs in C on its own ``MjData``.  ``mode="exact"`` repeats robosuite's sequence of MuJoCo calls; ``mode="fast"`` leaves out the
repeated ones.  Tests and ``results/fastsim`` compare both with robosuite.
"""
from .sim import FastSim, TASKS  # noqa: F401
