"""Camera policies: the same images as robosuite, the same features and actions as the released network, and exact snapshots."""
import importlib.util
import json
import random
import sys
import types

import numpy as np
import pytest
import torch

from reframe.generators.image_policies import CAMERA, FOLDER, encoder
from reframe.paths import EXTERNAL_ROOT

DPPO = next((p for p in (EXTERNAL_ROOT / "dppo", EXTERNAL_ROOT.parents[2] / "irom-princeton/dppo") if p.exists()), None)
pytestmark = pytest.mark.skipif(not (FOLDER / "can_img_head.pt").exists(), reason="the image policies are not here")


def make(name, slots=2):
    from reframe.fastsim.rollout import make as m
    return m(name, slots)


@pytest.mark.skipif(DPPO is None or importlib.util.find_spec("einops") is None, reason="the code of DPPO is not here")
@pytest.mark.parametrize("name", list(CAMERA))
def test_features_and_noise_prediction_of_the_released_network(name, monkeypatch):
    monkeypatch.syspath_prepend(str(DPPO))
    for m in [m for m in sys.modules if m.split(".")[0] == "model"]:
        monkeypatch.delitem(sys.modules, m)
    monkeypatch.setitem(sys.modules, "hydra", types.ModuleType("hydra"))
    from model.common.vit import VitEncoder, VitEncoderConfig
    from model.diffusion.mlp_diffusion import VisionDiffusionMLP
    from reframe.generators import load_generator
    gen, enc = load_generator(name), encoder(name)
    ref = VisionDiffusionMLP(VitEncoder([3, 96, 96], VitEncoderConfig()), 7, 4, 9, time_dim=32, mlp_dims=list(gen.spec.mlp_dims), residual_style=True, spatial_emb=128)
    sd = torch.load(FOLDER / f"{name.split('_')[0]}_mlp.pt", map_location="cpu", weights_only=True)["ema"]
    ref.load_state_dict({k[len("network."):]: v for k, v in sd.items() if k.startswith("network.")}, strict=True)
    ref.eval()
    g = torch.Generator().manual_seed(0)
    rgb, s, x, t = torch.randint(0, 256, (4, 3, 96, 96), generator=g).float(), 2 * torch.rand(4, 9, generator=g) - 1, torch.randn(4, 4, 7, generator=g), torch.tensor([0, 24, 60, 99])
    with torch.no_grad():
        a = ref(x, t, dict(state=s[:, None], rgb=rgb[:, None]))
        b = gen.net(x, t, torch.cat([enc(rgb, s), s], -1))
    assert (a - b).abs().max() < 1e-4


def test_images_are_those_of_robosuite():
    import robosuite

    from reframe.envs.robomimic_lowdim import _META_DIR
    _, sim = make("can_img", 1)
    sim.reset(0, 5)
    kw = json.loads((_META_DIR / "can.json").read_text())
    kw["env_kwargs"].update(use_camera_obs=True, has_offscreen_renderer=True, camera_heights=96, camera_widths=96, camera_names=["robot0_eye_in_hand"], render_gpu_device_id=-1)
    np.random.seed(0)
    env = robosuite.make(kw["env_name"], **kw["env_kwargs"])
    env.hard_reset = False
    np.random.seed(5); random.seed(5)
    ref = env.reset()["robot0_eye_in_hand_image"][::-1].astype(int)
    fast = sim.camera(sim.data[0]).astype(int)
    sim.camera.fast(False)
    full = sim.camera(sim.data[0]).astype(int)
    assert (full == ref).all()                                      # with the reflection in the floor: the very same image
    assert np.abs(fast - ref).max() <= 25 and (fast != ref).mean() < 0.1
    sim.camera.fast(True)
    sim.camera.cull = False
    assert (sim.camera(sim.data[0]) == fast).all()                  # leaving out what is outside the view changes nothing


def test_observation_and_snapshot():
    gen, sim = make("lift_img", 2)
    o = sim.reset(0, 11)
    assert o.shape == (gen.spec.obs_dim,) and np.abs(o[128:]).max() < 1.6 and (sim.reset(1, 11) == o).all()
    w = np.random.default_rng(0).standard_normal((1, 28)).astype(np.float32)
    snap = sim.save(0)
    a = sim.step_chunk(0, gen.decode(o[None], w).numpy()[0])
    sim.load(0, snap)
    assert (sim.obs(0) == o).all()
    b = sim.step_chunk(0, gen.decode(o[None], w).numpy()[0])
    assert (a.obs == b.obs).all() and not (a.obs == o).all()
