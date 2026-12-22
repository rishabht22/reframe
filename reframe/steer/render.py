"""Images of the simulator state, for figures only."""
from __future__ import annotations

import mujoco
import numpy as np

VIEWS = {   # look-at point, distance, azimuth, elevation of a free camera
    "can": dict(lookat=(0.05, 0.05, 0.95), distance=1.35, azimuth=155, elevation=-32),
    "square": dict(lookat=(0.02, 0.0, 0.92), distance=1.0, azimuth=145, elevation=-28),
}


class Camera:
    """Renders the live state of a ``FastLowdimEnv``. Collision shapes are hidden."""

    def __init__(self, env, width=480, height=400, **view):
        self.env = env
        self.w, self.h = width, height
        v = {**VIEWS[env.task], **view}
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:], self.cam.distance, self.cam.azimuth, self.cam.elevation = v["lookat"], v["distance"], v["azimuth"], v["elevation"]
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[0] = 0           # robosuite puts collision geometry in group 0 and visual geometry in group 1
        self.opt.sitegroup[:] = 0
        self.model = None

    def _bind(self):
        m = self.env.env.sim.model._model
        if m is not self.model:
            if self.model is not None:
                self.r.close()
            m.vis.global_.offwidth, m.vis.global_.offheight = max(self.w, 640), max(self.h, 480)
            self.model, self.r = m, mujoco.Renderer(m, self.h, self.w)

    def __call__(self) -> np.ndarray:
        self._bind()
        self.r.update_scene(self.env.env.sim.data._data, self.cam, self.opt)
        return self.r.render().copy()
