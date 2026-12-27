"""Released checkpoints (see docs/environment/CHECKPOINTS.md) and their sampler settings.

Settings are read from the released DSRL configs (``dsrl/cfg/robomimic/dsrl_*.yaml``) and DPPO eval
configs; they are per checkpoint and must not be shared between tasks.
"""
from __future__ import annotations

from reframe.paths import CKPT_ROOT

from .diffusion_mlp import FrozenDiffusionGenerator, GeneratorSpec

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
    # action chunks of one step; "mh" = demonstrations of mixed quality, "ph" = one skilled operator
    "can_mh_h1": ("can", "dppo_drive/can/can_ta1_mh.pt", "dppo_drive/norm_can/normalization.npz", dict(obs_dim=23, horizon=1), 300),
    "can_ph_h1": ("can", "dppo_drive/can/can_ta1_ph.pt", "dppo_drive/norm_can_ph/normalization.npz", dict(obs_dim=23, horizon=1), 300),
    "square_mh_h1": ("square", "dppo_drive/square/square_ta1_mh.pt", "dppo_drive/norm_square/normalization.npz", dict(obs_dim=23, horizon=1, **_SQ20), 400),
    "square_ph_h1": ("square", "dppo_drive/square/square_ta1_ph.pt", "dppo_drive/norm_square_ph/normalization.npz", dict(obs_dim=23, horizon=1, **_SQ20), 400),
    # two arms, chunks of eight steps, 112 noise coordinates
    "transport_mlp": ("transport", "dppo_drive/transport/transport_mlp.pt", "dppo_drive/norm_transport/normalization.npz",
                      dict(obs_dim=59, action_dim=14, horizon=8, time_dim=32, mlp_dims=(1024, 1024, 1024)), 800),
    # U-Net policies
    "lift_unet": ("lift", "dppo_drive/lift/lift_unet.pt", "dppo_drive/norm_lift/normalization.npz", dict(obs_dim=19, unet_dim=40), 300),
    "can_unet": ("can", "dppo_drive/can/can_unet.pt", "dppo_drive/norm_can/normalization.npz", dict(obs_dim=23, unet_dim=40), 300),
    "square_unet": ("square", "dppo_drive/square/square_unet.pt", "dppo_drive/norm_square/normalization.npz", dict(obs_dim=23, unet_dim=64), 400),
    "transport_unet": ("transport", "dppo_drive/transport/transport_unet.pt", "dppo_drive/norm_transport/normalization.npz",
                       dict(obs_dim=59, action_dim=14, horizon=16, act_steps=8, unet_dim=64), 800),
    # policies that see through a camera: the diffusion MLP behind the image encoder, whose 128 features and 9 proprioceptive values are the observation (image_policies.py, fastsim/vision.py)
    "lift_img": ("lift", "dppo_drive/img/lift_img_head.pt", "dppo_drive/img/lift_img_head.npz", dict(obs_dim=137, time_dim=32, denoising_steps=100), 300),
    "can_img": ("can", "dppo_drive/img/can_img_head.pt", "dppo_drive/img/can_img_head.npz", dict(obs_dim=137, time_dim=32, denoising_steps=100), 300),
    "square_img": ("square", "dppo_drive/img/square_img_head.pt", "dppo_drive/img/square_img_head.npz", dict(obs_dim=137, time_dim=32, denoising_steps=100, mlp_dims=(768, 768, 768)), 400),
    # locomotion: the score is a sum of rewards, not success
    "hopper": ("hopper", "dppo_drive/gym/hopper.pt", "dppo_drive/gym/hopper.npz", dict(obs_dim=11, action_dim=3, activation="ReLU"), 1000),
    "walker2d": ("walker2d", "dppo_drive/gym/walker2d.pt", "dppo_drive/gym/walker2d.npz", dict(obs_dim=17, action_dim=6, activation="ReLU"), 1000),
    "halfcheetah": ("halfcheetah", "dppo_drive/gym/halfcheetah.pt", "dppo_drive/gym/halfcheetah.npz", dict(obs_dim=17, action_dim=6, activation="ReLU"), 1000),
}
# lift_dppo_e5000 / can_dppo_e5000 are byte-identical to the DSRL-folder files (same SHA-256).


def _entry(name):
    """``can_dppo_e5000@0.5`` is the same policy with half of its noise.  It counts as a policy of its own: its noise is again N(0, I) and is scaled inside the policy."""
    base, _, scale = name.partition("@")
    return CHECKPOINTS[base], float(scale or 1)


def load_generator(name: str, ddim_steps: int = 8, device="cpu", weights="ema") -> FrozenDiffusionGenerator:
    (task, ck, nz, kw, _), scale = _entry(name)
    spec = _lowdim(ddim_steps=ddim_steps, weights=weights, **kw)
    gen = FrozenDiffusionGenerator(spec, CKPT_ROOT / ck, CKPT_ROOT / nz, device=device)
    gen.noise_scale = scale
    return gen


def task_of(name):
    return _entry(name)[0][0]


def max_episode_steps(name):
    return _entry(name)[0][4]
