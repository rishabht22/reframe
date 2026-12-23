"""Load the released DPPO / DSRL-fork inference classes in isolation (test-only; never imported by reframe)."""
import importlib
import os
import sys
from pathlib import Path

import pytest

EXT = Path(os.environ.get("REFRAME_EXTERNAL", "external"))       # clones of the DPPO repository (dppo) and of DSRL's fork (dppo-dsrl)
DSRL_FORK = EXT / "dppo-dsrl"
DPPO_ORIG = EXT / "dppo"


def _purge():
    for k in [k for k in sys.modules if k == "model" or k.startswith("model.")]:
        del sys.modules[k]


def load_reference(root: Path, spec, ckpt_path, device="cpu"):
    """Instantiate released DiffusionEval(+DiffusionMLP) exactly as the eval configs do."""
    if not (root / "model").is_dir():
        pytest.skip(f"reference code not found at {root} (set REFRAME_EXTERNAL)")
    _purge()
    sys.path.insert(0, str(root))
    try:
        mlp = importlib.import_module("model.diffusion.mlp_diffusion")
        ev = importlib.import_module("model.diffusion.diffusion_eval")
        kw = dict(time_dim=spec.time_dim, mlp_dims=list(spec.mlp_dims), residual_style=True,
                  cond_dim=spec.obs_dim * spec.cond_steps, horizon_steps=spec.horizon, action_dim=spec.action_dim)
        if spec.cond_mlp_dims:
            kw["cond_mlp_dims"] = list(spec.cond_mlp_dims)
        net = mlp.DiffusionMLP(**kw)
        model = ev.DiffusionEval(
            network_path=str(ckpt_path), ft_denoising_steps=0, predict_epsilon=True,
            denoised_clip_value=1.0, randn_clip_value=3, network=net, horizon_steps=spec.horizon,
            obs_dim=spec.obs_dim, action_dim=spec.action_dim, denoising_steps=spec.denoising_steps,
            device=device, use_ddim=True, ddim_steps=spec.ddim_steps,
            **({"controllable_noise": True} if root == DSRL_FORK else {}))
        return model.eval()
    finally:
        sys.path.remove(str(root))
        _purge()
