"""Frozen DiffusionMLP + deterministic DDIM adapter (independent re-implementation).

Mirrors the released DPPO / DSRL ``DiffusionMLP`` + ``DiffusionEval`` inference path with eta=0:

* cosine beta schedule over ``denoising_steps``; "leading" uniform DDIM sub-schedule
  ``t = arange(ddim_steps) * (denoising_steps // ddim_steps)`` run in reverse order,
* epsilon prediction, x0 reconstruction clamped to [-denoised_clip, denoised_clip] with the
  epsilon re-derived from the clamped x0,
* the initial noise ``x`` is used AS GIVEN (no clipping, no scaling) as x_T. With eta=0 the
  per-step noise term is multiplied by sigma=0, so the released ``randn_clip_value`` (3) never
  touches the trajectory: the N(0, I) prior is not truncated anywhere,
* no final action clamp in the released eval configs (``final_action_clip_value`` is None),
* observation normalisation ``2*((o-min)/(max-min+1e-6)-0.5)`` (no clamp) and action
  un-normalisation ``(a+1)/2*(max-min)+min`` from the released ``normalization.npz``.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class GeneratorSpec:
    obs_dim: int
    action_dim: int = 7
    horizon: int = 4
    cond_steps: int = 1
    time_dim: int = 16
    mlp_dims: tuple = (512, 512, 512)
    cond_mlp_dims: tuple | None = None
    residual_style: bool = True
    denoising_steps: int = 20
    ddim_steps: int = 8
    denoised_clip: float | None = 1.0
    final_action_clip: float | None = None
    randn_clip: float | None = 3.0  # recorded for documentation; irrelevant at eta=0
    weights: str = "ema"  # which state dict of the checkpoint ("ema" or "model")
    activation: str = "Mish"  # of the residual blocks; the released locomotion policies use ReLU
    unet_dim: int | None = None  # base width of the released U-Net; None = MLP
    act_steps: int | None = None  # executed steps of the chunk; None = all of them

    @property
    def execute(self) -> int:
        return self.horizon if self.act_steps is None else self.act_steps

    @property
    def noise_dim(self) -> int:
        return self.horizon * self.action_dim


# --------------------------------------------------------------------------- network
class _SinPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=x.device) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class _Block(nn.Module):
    def __init__(self, h, activation="Mish"):
        super().__init__()
        self.l1 = nn.Linear(h, h)
        self.l2 = nn.Linear(h, h)
        self.act = getattr(nn, activation)()

    def forward(self, x):
        y = self.l1(self.act(x))
        y = self.l2(self.act(y))
        return x + y


class _ResMLP(nn.Module):
    def __init__(self, dims, activation="Mish"):
        super().__init__()
        h = dims[1]
        n_hidden = len(dims) - 3
        assert n_hidden % 2 == 0
        self.layers = nn.ModuleList([nn.Linear(dims[0], h)])
        self.layers.extend(_Block(h, activation) for _ in range(1, n_hidden, 2))
        self.layers.append(nn.Linear(h, dims[-1]))

    def forward(self, x):
        for m in self.layers:
            x = m(x)
        return x


class _CondMLP(nn.Module):
    """Linear+Mish stack, final activation Identity; keys match ``moduleList.i.linear_1``."""

    def __init__(self, dims):
        super().__init__()
        self.moduleList = nn.ModuleList()
        n = len(dims) - 1
        for i in range(n):
            seq = nn.Sequential()
            seq.add_module("linear_1", nn.Linear(dims[i], dims[i + 1]))
            seq.add_module("act_1", nn.Mish() if i != n - 1 else nn.Identity())
            self.moduleList.append(seq)

    def forward(self, x):
        for m in self.moduleList:
            x = m(x)
        return x


class DiffusionMLPNet(nn.Module):
    def __init__(self, spec: GeneratorSpec):
        super().__init__()
        s = spec
        self.time_dim = s.time_dim
        self.time_embedding = nn.Sequential(
            _SinPosEmb(s.time_dim), nn.Linear(s.time_dim, s.time_dim * 2), nn.Mish(),
            nn.Linear(s.time_dim * 2, s.time_dim))
        cond_dim = s.obs_dim * s.cond_steps
        if s.cond_mlp_dims:
            self.cond_mlp = _CondMLP([cond_dim, *s.cond_mlp_dims])
            c = s.cond_mlp_dims[-1]
        else:
            c = cond_dim
        inp = s.time_dim + s.action_dim * s.horizon + c
        dims = [inp, *s.mlp_dims, s.action_dim * s.horizon]
        if not s.residual_style:
            raise NotImplementedError("released low-dim checkpoints are residual")
        self.mlp_mean = _ResMLP(dims, s.activation)

    def forward(self, x, t, state):
        B, Ta, Da = x.shape
        x = x.reshape(B, -1)
        state = state.reshape(B, -1)
        if hasattr(self, "cond_mlp"):
            state = self.cond_mlp(state)
        te = self.time_embedding(t.view(B, 1).to(x.dtype) if t.dtype != x.dtype else t.view(B, 1)).view(B, self.time_dim)
        return self.mlp_mean(torch.cat([x, te, state], dim=-1)).view(B, Ta, Da)


def _cosine_betas(n, s=0.008):
    steps = n + 1
    x = np.linspace(0, steps, steps)
    ac = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    ac = ac / ac[0]
    betas = 1 - (ac[1:] / ac[:-1])
    return torch.tensor(np.clip(betas, 0, 0.999), dtype=torch.float32)


# --------------------------------------------------------------------------- generator
class FrozenDiffusionGenerator(nn.Module):
    """``decode(s, x)``: raw observation [B, ds], native noise [B, D] -> env actions [B, H, da]."""

    def __init__(self, spec: GeneratorSpec, checkpoint_path, normalization_path, device="cpu"):
        super().__init__()
        self.spec = spec
        self.noise_scale = 1.0                    # a quieter policy: registry names like can_dppo_e5000@0.5
        self.checkpoint_path = str(checkpoint_path)
        self.normalization_path = str(normalization_path)
        self.checkpoint_sha256 = sha256_file(checkpoint_path)
        self.normalization_sha256 = sha256_file(normalization_path)
        ck = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.epoch = int(ck.get("epoch", -1))
        sd = {k[len("network."):]: v for k, v in ck[spec.weights].items() if k.startswith("network.")}
        if spec.unet_dim:
            from .unet import DiffusionUNetNet
            self.net = DiffusionUNetNet(spec, _SinPosEmb)
        else:
            self.net = DiffusionMLPNet(spec)
        self.net.load_state_dict(sd, strict=True)
        nz = np.load(normalization_path)
        for k in ("obs_min", "obs_max", "action_min", "action_max"):
            self.register_buffer(k, torch.as_tensor(nz[k], dtype=torch.float32))
        if self.obs_min.numel() != spec.obs_dim or self.action_min.numel() != spec.action_dim:
            raise ValueError("normalization stats do not match spec")

        betas = _cosine_betas(spec.denoising_steps)
        ac = torch.cumprod(1.0 - betas, dim=0)
        ratio = spec.denoising_steps // spec.ddim_steps
        t = torch.arange(0, spec.ddim_steps) * ratio
        alphas = ac[t].clone()
        alphas_prev = torch.cat([torch.ones(1), ac[t[:-1]]])
        self.register_buffer("ddim_t", torch.flip(t, [0]))
        self.register_buffer("ddim_alpha", torch.flip(alphas, [0]))
        self.register_buffer("ddim_alpha_prev", torch.flip(alphas_prev, [0]))
        self.register_buffer("ddim_sqrt_1m_alpha", torch.flip((1.0 - alphas) ** 0.5, [0]))
        self.to(device)
        self.freeze()

    def freeze(self):
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        return self

    def train(self, mode=True):  # always inference mode
        return super().train(False)

    # -- normalisation
    def normalize_obs(self, obs):
        return 2 * ((obs - self.obs_min) / (self.obs_max - self.obs_min + 1e-6) - 0.5)

    def unnormalize_action(self, a):
        return (a + 1) / 2 * (self.action_max - self.action_min) + self.action_min

    # -- sampling
    @torch.no_grad()
    def decode_normalized(self, s_norm, x):
        """DDIM(eta=0) from x_T = x. Returns actions in the normalised [-1, 1] space."""
        sp = self.spec
        B = x.shape[0]
        x = x.reshape(B, sp.horizon, sp.action_dim) * self.noise_scale
        for i in range(sp.ddim_steps):
            tb = torch.full((B,), int(self.ddim_t[i]), device=x.device, dtype=torch.long)
            eps = self.net(x, tb, s_norm)
            a, ap, sq = self.ddim_alpha[i], self.ddim_alpha_prev[i], self.ddim_sqrt_1m_alpha[i]
            x0 = (x - sq * eps) / (a ** 0.5)
            if sp.denoised_clip is not None:
                x0 = x0.clamp(-sp.denoised_clip, sp.denoised_clip)
                eps = (x - a ** 0.5 * x0) / sq
            x = (ap ** 0.5) * x0 + (1.0 - ap).clamp(min=0).sqrt() * eps  # sigma = 0
        if sp.final_action_clip is not None:
            x = x.clamp(-sp.final_action_clip, sp.final_action_clip)
        return x

    @torch.no_grad()
    def decode(self, s, x):
        """s: [B, ds] raw observation; x: [B, D] native N(0, I) noise -> [B, H, da] env actions."""
        s = torch.as_tensor(s, dtype=torch.float32, device=self.obs_min.device)
        x = torch.as_tensor(x, dtype=torch.float32, device=self.obs_min.device)
        return self.unnormalize_action(self.decode_normalized(self.normalize_obs(s), x))

    def manifest(self) -> dict:
        return {"spec": asdict(self.spec), "checkpoint": self.checkpoint_path, "checkpoint_sha256": self.checkpoint_sha256,
                "normalization": self.normalization_path, "normalization_sha256": self.normalization_sha256,
                "epoch": self.epoch}
