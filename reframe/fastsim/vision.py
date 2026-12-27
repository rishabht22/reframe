"""Robot policies that see through a camera (the released DPPO image policies).

The policy network is an image encoder followed by the same diffusion MLP as for the low-dimensional policies.  ``VisionSim`` renders the camera after every decision, runs the encoder of the policy once, and
returns [128 visual features, 9 normalised proprioceptive values] as the observation.  Everything downstream (critics, controllers, recordings) then sees exactly what the diffusion MLP sees, and no
simulator state: object poses are never part of the observation.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .sim import FastSim

PROPRIO = 9                    # end-effector position (3) and orientation (4), gripper (2): the first entries of the low-dimensional observation
SIZE = 96


class Encoder(nn.Module):
    """ViT of one layer with a spatial embedding, as in the released policies.  Parameter names follow the checkpoint after ``network.``"""

    def __init__(self, dim=128, heads=4, patches=121):
        super().__init__()
        self.heads = heads
        self.conv1, self.conv2 = nn.Conv2d(3, dim, 8, 4), nn.Conv2d(dim, dim, 3, 2)
        self.pos = nn.Parameter(torch.zeros(1, patches, dim))
        self.n1, self.n2, self.norm = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out, self.l1, self.l2 = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim), nn.Linear(dim, 4 * dim), nn.Linear(4 * dim, dim)
        self.weight, self.proj, self.pn = nn.Parameter(torch.zeros(1, dim, dim)), nn.Linear(patches + PROPRIO, dim), nn.LayerNorm(dim)

    NAMES = {"backbone.vit.pos_embed": "pos", "backbone.vit.patch_embed.embed.0": "conv1", "backbone.vit.patch_embed.embed.3": "conv2", "backbone.vit.net.0.layer_norm1": "n1",
             "backbone.vit.net.0.layer_norm2": "n2", "backbone.vit.net.0.mha.qkv_proj": "qkv", "backbone.vit.net.0.mha.out_proj": "out", "backbone.vit.net.0.linear1": "l1",
             "backbone.vit.net.0.linear2": "l2", "backbone.vit.norm": "norm", "compress.weight": "weight", "compress.input_proj.0": "proj", "compress.input_proj.1": "pn"}

    @classmethod
    def load(cls, sd):
        """``sd``: weights of the released network without the prefix ``network.``"""
        own = {}
        for k, v in sd.items():
            for a, b in cls.NAMES.items():
                if k == a or k.startswith(a + "."):
                    own[b + k[len(a):]] = v
        m = cls()
        m.load_state_dict(own, strict=True)
        return m.eval().requires_grad_(False)

    def forward(self, rgb, state):
        """rgb [B, 3, 96, 96] from 0 to 255, state [B, 9] normalised -> [B, 128]"""
        x = self.conv2(F.relu(self.conv1(rgb / 255.0 - 0.5)))
        x = x.flatten(2).transpose(1, 2) + self.pos
        B, T, C = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, C))
        x = x + self.l2(F.gelu(self.l1(self.n2(x))))
        f = self.norm(x).transpose(1, 2)
        f = torch.cat([f, state[:, None].expand(-1, C, -1)], -1)
        return (self.weight * F.relu(self.pn(self.proj(f)))).sum(1)


class Camera:
    """robosuite's own offscreen renderer, pointed at the data of any slot.

    ``mirror``: draw the reflection of the scene in the floor.  The floor of robosuite reflects one percent of the light, which changes pixel values by at most about ten of 255 and takes three quarters of the
    rendering time, so it is off by default.  Parts whose bounding sphere lies outside the field of view are not sent to the renderer; without the reflection this does not change the image.
    """

    HIDDEN = 4                                                  # a geometry group that is never drawn

    def __init__(self, env, name):
        from robosuite.utils.binding_utils import MjRenderContextOffscreen
        import mujoco
        self.mj, self.sim = mujoco, env.sim
        self.ctx = MjRenderContextOffscreen(env.sim, device_id=-1)
        self.ctx.vopt.geomgroup[0], self.ctx.vopt.geomgroup[1] = 0, 1          # visual meshes, not collision shapes, as in robosuite's camera observations
        self.id = env.sim.model.camera_name2id(name)
        m = env.sim.model._model
        self.model, self.ids = m, np.flatnonzero((np.array(m.geom_group) == 1) & (np.array(m.geom_type) != mujoco.mjtGeom.mjGEOM_PLANE))
        self.radius, a = np.array(m.geom_rbound)[self.ids], np.deg2rad(m.cam_fovy[self.id]) / 2
        self.planes = np.array([[np.cos(a), 0, np.sin(a)], [-np.cos(a), 0, np.sin(a)], [0, np.cos(a), np.sin(a)], [0, -np.cos(a), np.sin(a)], [0, 0, 1]])       # outward normals of the field of view; the camera looks along -z
        self.mirror = self.cull = False
        self.fast()

    def fast(self, on=True):
        self.mirror, self.cull = not on, on

    def visible(self, data):
        """For every visual part: does its bounding sphere touch the field of view?"""
        q = (data.geom_xpos[self.ids] - data.cam_xpos[self.id]) @ data.cam_xmat[self.id].reshape(3, 3)
        return (q @ self.planes.T).max(1) <= self.radius

    def __call__(self, data) -> np.ndarray:
        """[96, 96, 3], first row on top."""
        c, mj = self.ctx, self.mj
        c.gl_ctx.make_current()
        c.cam.type, c.cam.fixedcamid = mj.mjtCamera.mjCAMERA_FIXED, self.id
        if self.cull:
            self.model.geom_group[self.ids] = np.where(self.visible(data), 1, self.HIDDEN)
        mj.mjv_updateScene(self.model, data, c.vopt, c.pert, c.cam, mj.mjtCatBit.mjCAT_ALL, c.scn)
        c.scn.flags[mj.mjtRndFlag.mjRND_REFLECTION] = int(self.mirror)
        view, img = mj.MjrRect(0, 0, SIZE, SIZE), np.empty((SIZE, SIZE, 3), dtype=np.uint8)
        mj.mjr_render(viewport=view, scn=c.scn, con=c.con)
        mj.mjr_readPixels(rgb=img, depth=None, viewport=view, con=c.con)
        if self.cull:
            self.model.geom_group[self.ids] = 1
        return img[::-1]


class VisionSim:
    """``FastSim`` whose observations come from a camera and the arm's own sensors."""

    def __init__(self, task, encoder, normalization, camera, n=1, max_steps=None):
        self.base, self.encoder, self.n, self.task = FastSim(task, n, max_steps=max_steps), encoder, n, task
        self.camera = Camera(self.base.env.env, camera)
        z = np.load(normalization)
        self.lo, self.hi = z["obs_min"], z["obs_max"]

    def __getattr__(self, k):                                 # max_steps, cfg, state, data, env, _start, ...
        return getattr(self.__dict__["base"], k)

    @torch.no_grad()
    def see(self, i, low) -> np.ndarray:
        state = 2 * ((low[:PROPRIO] - self.lo) / (self.hi - self.lo + 1e-6) - 0.5)
        img = torch.from_numpy(self.camera(self.base.data[i]).copy()).permute(2, 0, 1)[None].float()
        s = torch.as_tensor(state, dtype=torch.float32)[None]
        return torch.cat([self.encoder(img, s), s], -1)[0].numpy()

    def reset(self, i, seed):
        return self.see(i, self.base.reset(i, seed))

    def obs(self, i):
        return self.see(i, self.base.obs(i))

    def step_chunk(self, i, actions):
        r = self.base.step_chunk(i, actions)
        return dataclasses.replace(r, obs=self.see(i, r.obs))

    def t(self, i):
        return self.base.t(i)

    def save(self, i):
        return self.base.save(i)

    def load(self, i, snap):
        self.base.load(i, snap)
