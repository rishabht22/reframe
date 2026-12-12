"""Released checkpoints (see docs/environment/CHECKPOINTS.md) and their sampler settings.

Settings are read from the released DSRL configs (``dsrl/cfg/robomimic/dsrl_*.yaml``) and DPPO eval
configs; they are per checkpoint and must not be shared between tasks.
"""
from __future__ import annotations

import os
from pathlib import Path

from .diffusion_mlp import FrozenDiffusionGenerator, GeneratorSpec

CKPT_ROOT = Path(os.environ.get("REFRAME_CKPT_ROOT", "/ICONAS/users/rishabh/reframe/checkpoints"))

_P = "dsrl_drive/robomimic-pretrain"
_SQ_TD100 = f"{_P}/square/square_pre_diffusion_mlp_ta4_td100_ddim-100steps/2025-04-11_19-13-26_44/checkpoint/state_3000.pt"


def _lowdim(obs_dim, **kw):
    return GeneratorSpec(obs_dim=obs_dim, **kw)


_SQ20 = dict(time_dim=32, mlp_dims=(1024, 1024, 1024), cond_mlp_dims=(512, 64))

# name -> (task, checkpoint path rel. to CKPT_ROOT, normalization rel., spec kwargs, max_episode_steps)
CHECKPOINTS = {
    "lift_dppo_e5000": ("lift", "dppo_drive/lift/lift_state_5000.pt", "dppo_drive/norm_lift/normalization.npz", dict(obs_dim=19), 300),
    "lift_dppo_e8000": ("lift", "dppo_drive/lift/lift_state_8000.pt", "dppo_drive/norm_lift/normalization.npz", dict(obs_dim=19), 300),
    "can_dppo_e5000": ("can", "dppo_drive/can/can_state_5000.pt", "dppo_drive/norm_can/normalization.npz", dict(obs_dim=23), 300),
    "can_dppo_e8000": ("can", "dppo_drive/can/can_state_8000.pt", "dppo_drive/norm_can/normalization.npz", dict(obs_dim=23), 300),
    "square_dppo_td20_e8000": ("square", "dppo_drive/square/square_state_8000.pt", "dppo_drive/norm_square/normalization.npz",
                               dict(obs_dim=23, denoising_steps=20, **_SQ20), 400),
    "square_dsrl_td100_e3000": ("square", _SQ_TD100, "dsrl_drive/robomimic/square/normalization.npz",
                                dict(obs_dim=23, denoising_steps=100, **_SQ20), 400),
}
# lift_dppo_e5000 / can_dppo_e5000 are byte-identical to the DSRL-folder files (same SHA-256).


def load_generator(name: str, ddim_steps: int = 8, device="cpu", weights="ema") -> FrozenDiffusionGenerator:
    task, ck, nz, kw, _ = CHECKPOINTS[name]
    spec = _lowdim(ddim_steps=ddim_steps, weights=weights, **kw)
    return FrozenDiffusionGenerator(spec, CKPT_ROOT / ck, CKPT_ROOT / nz, device=device)


def task_of(name):
    return CHECKPOINTS[name][0]


def max_episode_steps(name):
    return CHECKPOINTS[name][4]
