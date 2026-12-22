"""Roll out the frozen policy and record what the later stages need."""
from __future__ import annotations

import numpy as np

from reframe.envs.fast_env import FastLowdimEnv
from reframe.generators import load_generator, max_episode_steps, task_of

from .fast import FastDecoder


class Policy:
    """The frozen diffusion policy."""

    def __init__(self, ckpt: str):
        self.gen = load_generator(ckpt)
        self.ckpt, self.task, self.max_steps = ckpt, task_of(ckpt), max_episode_steps(ckpt)
        self.D, self.H, self.da = self.gen.spec.noise_dim, self.gen.spec.horizon, self.gen.spec.action_dim
        self._decode = FastDecoder(self.gen)
        self.lo, self.hi, self.alo, self.ahi = (getattr(self.gen, k).numpy() for k in ("obs_min", "obs_max", "action_min", "action_max"))

    def normalize(self, obs) -> np.ndarray:
        return 2 * ((np.asarray(obs, np.float32) - self.lo) / (self.hi - self.lo + np.float32(1e-6)) - np.float32(0.5))

    def decode(self, obs, w):
        """obs [ds] or [B, ds] and noise [B, D] -> (normalised chunk [B, D], environment chunk [B, H, da])."""
        w = np.atleast_2d(np.asarray(w, np.float32))
        a = self._decode(np.broadcast_to(self.normalize(obs), (len(w), self.lo.size)), w)
        return a, self.to_env(a)

    def to_env(self, a):
        """Normalised chunks [B, D] -> environment chunks [B, H, da]."""
        return ((a.reshape(len(a), self.H, self.da) + 1) / 2 * (self.ahi - self.alo) + self.alo).astype(np.float64)


def shift_object(obs, d):
    """The observation with the object seen at an offset ``d`` [3] in metres, in the world frame and relative to the gripper."""
    from scipy.spatial.transform import Rotation
    o = np.array(obs)
    o[9:12] += d
    o[16:19] += Rotation.from_quat(o[3:7]).as_matrix().T @ d
    return o


def base_episode(env: FastLowdimEnv, pol: Policy, seed: int, n_extra: int = 0) -> dict:
    """One episode of the frozen policy with its own Gaussian noise. ``n_extra`` further noise draws are decoded at every decision
    and stored (``wx``, ``ax``): they show what else the policy could have done there and cost no robot steps."""
    rng, rng_x = np.random.default_rng([seed, 7]), np.random.default_rng([seed, 8])
    obs = env.reset(seed)
    O, W, A, S = [obs], [], [], []
    done = False
    while not done:
        w = np.concatenate([rng.normal(size=(1, pol.D)), rng_x.normal(size=(n_extra, pol.D))])
        a, chunk = pol.decode(obs, w)
        W.append(w); A.append(a); S.append(len(O) - 1)
        for u in chunk[0]:
            r = env.step(u)
            obs = r.obs
            O.append(obs)
            done = r.terminated or r.truncated
            if done:
                break
    W, A = np.array(W, np.float32), np.array(A, np.float32)
    out = dict(obs=np.array(O, np.float32), w=W[:, 0], a=A[:, 0], start=np.array(S), success=bool(r.success), length=len(O) - 1, seed=seed)
    return {**out, "wx": W[:, 1:], "ax": A[:, 1:]} if n_extra else out


def make_env(pol: Policy, **kw) -> FastLowdimEnv:
    return FastLowdimEnv(pol.task, max_episode_steps=pol.max_steps, **kw)
