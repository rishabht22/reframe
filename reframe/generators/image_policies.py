"""The released image policies of DPPO, split into the image encoder and the diffusion MLP behind it.

    python -m reframe.generators.image_policies          # after scripts/fetch_checkpoints.py --images

The MLP sees [128 visual features, 9 normalised proprioceptive values] and is an ordinary policy of this repository with 137 inputs.  Its normalisation file is the identity, because the simulator
(reframe/fastsim/vision.py) returns these 137 numbers as they enter the network.
"""
from __future__ import annotations

import numpy as np
import torch

from reframe.paths import CKPT_ROOT

from .diffusion_mlp import sha256_file

FOLDER = CKPT_ROOT / "dppo_drive/img"
CAMERA = {"lift_img": "robot0_eye_in_hand", "can_img": "robot0_eye_in_hand", "square_img": "agentview"}       # from the released configurations


def split(name):
    task = name.split("_")[0]
    src, z = FOLDER / f"{task}_mlp.pt", np.load(FOLDER / f"{task}_norm.npz")
    ck = torch.load(src, map_location="cpu", weights_only=True)
    vision = lambda k: k.startswith(("network.backbone.", "network.compress."))  # noqa: E731
    head = {w: {k: v for k, v in ck[w].items() if k.startswith("network.") and not vision(k)} for w in ("ema", "model")}
    torch.save(dict(epoch=ck["epoch"], source=sha256_file(src), **head), FOLDER / f"{name}_head.pt")
    torch.save({k[len("network."):]: v for k, v in ck["ema"].items() if vision(k)}, FOLDER / f"{name}_encoder.pt")
    d = 128 + len(z["obs_min"])
    np.savez(FOLDER / f"{name}_head.npz", obs_min=-np.ones(d), obs_max=np.ones(d), action_min=z["action_min"], action_max=z["action_max"])


def encoder(name):
    from reframe.fastsim.vision import Encoder
    return Encoder.load(torch.load(FOLDER / f"{name}_encoder.pt", map_location="cpu", weights_only=True))


def simulator(name, slots, max_steps):
    from reframe.fastsim.vision import VisionSim
    return VisionSim(name.split("_")[0], encoder(name), FOLDER / f"{name.split('_')[0]}_norm.npz", CAMERA[name], n=slots, max_steps=max_steps)


if __name__ == "__main__":
    for n in CAMERA:
        split(n)
        print(n, "split")
