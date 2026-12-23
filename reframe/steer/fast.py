"""C++ versions of the learner (agent.py) and of the frozen policy's decoder. Same interfaces, same numbers, less overhead."""
from __future__ import annotations

import ctypes as ct
from pathlib import Path

import numpy as np

from reframe.native import build

from .agent import Agent, AgentConfig, Replay, draw
from .phases import N_PHASES

_F, _D, _L = ct.POINTER(ct.c_float), ct.POINTER(ct.c_double), ct.POINTER(ct.c_long)
_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = build(Path(__file__).with_name("fastnet.cpp"), ("-march=native", "-ffast-math"))
        _lib.net_size.restype = ct.c_long
    return _lib


def _p(a):
    if a.dtype != np.float32 or not a.flags.c_contiguous:
        raise TypeError("kernels take contiguous float32 arrays")
    return a.ctypes.data_as(_F)


class _Hyper(ct.Structure):
    _fields_ = [(n, ct.c_int) for n in ("ds", "k", "da", "hidden", "layers", "batch", "squash", "aliased", "groups")] + \
               [(n, ct.c_float) for n in ("lr", "tau", "bound", "cost_target", "alpha_lr", "q_max")]


class _Params(ct.Structure):
    _fields_ = [("pi", _F), ("q", _F), ("qt", _F), ("qa", _F), ("log_alpha", _D), ("t", _L)]


def _flat(weights, biases) -> np.ndarray:
    return np.concatenate([v.detach().numpy().ravel() for wb in zip(weights, biases) for v in wb])


class FastAgent:
    """Drop-in replacement for ``Agent``. Initial weights come from ``Agent`` itself."""

    def __init__(self, d_obs: int, k: int, d_act: int, cfg: AgentConfig, seed: int):
        ref = Agent(d_obs, k, d_act, cfg, seed)
        self.cfg, self.k, self.ds = cfg, k, d_obs
        lin = [m for m in ref.actor.body if hasattr(m, "weight")] + [ref.actor.head]
        pi = _flat([m.weight.T for m in lin], [m.bias for m in lin])
        ens = lambda e: np.concatenate([_flat([W[m] for W in e.W], [b[m] for b in e.b]) for m in range(2)])
        pad = lambda v: np.concatenate([v, np.zeros(2 * v.size, np.float32)]).astype(np.float32)
        q = ens(ref.q)
        self.arr = dict(pi=pad(pi), q=pad(q), qt=q.astype(np.float32).copy())
        if cfg.critic == "aliased":
            self.arr["qa"] = pad(ens(ref.qa))
        G = N_PHASES if cfg.phase_alpha else 1
        self.log_alpha, self.t = np.concatenate([np.full(G, np.log(cfg.alpha_init)), np.zeros(2 * G)]), np.zeros(2, np.int64)
        squash = cfg.actor == "squash"
        self.hyper = _Hyper(d_obs, k, d_act, cfg.hidden, cfg.layers, cfg.batch, squash, cfg.critic == "aliased", G, cfg.lr, cfg.tau,
                            cfg.bound, -cfg.target_entropy if squash else cfg.kl_target, cfg.alpha_lr, cfg.q_max)

    @property
    def updates(self): return int(self.t[0])

    def _params(self):
        a = self.arr
        return _Params(_p(a["pi"]), _p(a["q"]), _p(a["qt"]), _p(a["qa"]) if "qa" in a else None,
                       self.log_alpha.ctypes.data_as(_D), self.t.ctypes.data_as(_L))

    def act(self, s, xi) -> np.ndarray:
        out = np.empty(2 * self.k, np.float32)
        c = self.cfg
        lib().net_forward(self.ds, c.hidden, c.layers, 2 * self.k, 0, _p(self.arr["pi"]), _p(np.ascontiguousarray(s, np.float32)), 1, _p(out))
        mu, ls = out[:self.k].astype(np.float64), np.clip(out[self.k:], -5, 2)
        self.last_kl = float(0.5 * (mu ** 2 + np.exp(2 * ls) - 1 - 2 * ls).sum())      # distance from the noise prior [nats]
        u = mu if xi is None else mu + np.exp(ls) * xi
        return u if c.actor == "prior" else c.bound * np.tanh(u)

    def value(self, s, z) -> np.ndarray:
        """min(Q1, Q2) for states [B, ds] and noise coordinates [B, k]."""
        x = np.concatenate([np.asarray(s, np.float32), np.asarray(z, np.float32)], 1)
        c, n = self.cfg, self.arr["qt"].size // 2
        out = np.empty((2, len(x)), np.float32)
        for m in range(2):
            lib().net_forward(x.shape[1], c.hidden, c.layers, 1, 1, _p(self.arr["q"][m * n:]), _p(x), len(x), _p(out[m]))
        return out.min(0)

    def update(self, replay: Replay, rng: np.random.Generator, critic_only=False) -> dict:
        return self.step(replay, *draw(replay, rng, self.cfg, self.k), critic_only)

    def step(self, replay, i, j, xi1, xi2, critic_only=False) -> dict:
        d, st = replay.data, np.empty(4, np.float32)
        al = self.cfg.critic == "aliased"
        rows = [d[q][i] for q in ("s", "z", "a", "r", "disc", "s2")] + [d[q][i, j] if al else xi1 for q in ("zc", "ac")]
        lib().learner_step(ct.byref(self.hyper), ct.byref(self._params()), *(_p(v) for v in rows), _p(xi1), _p(xi2), int(critic_only), _p(st))
        return dict(zip(("loss_q", "q", "cost", "alpha"), st.tolist()))

    def state(self):
        return dict(arr={k: v.copy() for k, v in self.arr.items()}, log_alpha=self.log_alpha.copy(), t=self.t.copy())

    def load(self, st):
        for k, v in st["arr"].items():
            self.arr[k][:] = v
        self.log_alpha[:], self.t[:] = st["log_alpha"], st["t"]


class FastDecoder:
    """DDIM decoder of the released MLP policies: normalised observation [B, ds] and noise [B, D] to normalised actions [B, D]."""

    def __init__(self, gen):
        sp = gen.spec
        if len(gen.net.mlp_mean.layers) != 3 or sp.final_action_clip is not None or sp.denoised_clip is None:
            raise NotImplementedError("only the released architectures are supported")
        mods = [m.linear_1 for m in gen.net.cond_mlp.moduleList] if hasattr(gen.net, "cond_mlp") else []
        E, c = (mods[0].out_features, mods[1].out_features) if mods else (0, 0)
        a, b, o = gen.net.mlp_mean.layers
        mods += [a, b.l1, b.l2, o]
        import torch
        with torch.no_grad():
            p = _flat([m.weight.T for m in mods], [m.bias for m in mods]).astype(np.float32)
            temb = np.stack([gen.net.time_embedding(t.float().view(1, 1)).numpy().ravel() for t in gen.ddim_t])
        sched = [np.ascontiguousarray(v.numpy(), np.float32) for v in (gen.ddim_alpha, gen.ddim_alpha_prev, gen.ddim_sqrt_1m_alpha)]
        L = lib()
        L.decoder_new.restype = ct.c_void_p
        L.ddim_decode.argtypes = [ct.c_void_p, ct.c_int, _F, _F, _F]
        L.decoder_free.argtypes = [ct.c_void_p]
        self.h = L.decoder_new(sp.noise_dim, sp.obs_dim * sp.cond_steps, sp.time_dim, a.out_features, E, c, len(temb), _p(p),
                               _p(np.ascontiguousarray(temb, np.float32)), *(_p(v) for v in sched), ct.c_float(sp.denoised_clip))

    def __del__(self):
        if getattr(self, "h", None):
            lib().decoder_free(self.h)

    def __call__(self, s, w):
        s, w = np.ascontiguousarray(s, np.float32), np.ascontiguousarray(w, np.float32)
        out = np.empty_like(w)
        lib().ddim_decode(self.h, len(w), _p(s), _p(w), _p(out))
        return out
