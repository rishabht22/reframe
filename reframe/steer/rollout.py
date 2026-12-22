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


def run_episode(env: FastLowdimEnv, pol: Policy, seed: int, noise) -> dict:
    """One episode. ``noise(t, obs)`` returns the D-dimensional noise of decision t."""
    obs = env.reset(seed)
    O, W, A, S = [obs], [], [], []
    done = False
    while not done:
        w = np.asarray(noise(len(W), obs))
        a, chunk = pol.decode(obs, w)
        W.append(w); A.append(a[0]); S.append(len(O) - 1)
        for u in chunk[0]:
            r = env.step(u)
            obs = r.obs
            O.append(obs)
            done = r.terminated or r.truncated
            if done:
                break
    return dict(obs=np.array(O, np.float32), w=np.array(W, np.float32), a=np.array(A, np.float32), start=np.array(S),
                success=bool(r.success), length=len(O) - 1, seed=seed)


def base_episode(env, pol, seed) -> dict:
    rng = np.random.default_rng([seed, 7])
    return run_episode(env, pol, seed, lambda t, o: rng.normal(size=pol.D))


def make_env(pol: Policy, **kw) -> FastLowdimEnv:
    return FastLowdimEnv(pol.task, max_episode_steps=pol.max_steps, **kw)
