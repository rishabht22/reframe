"""D-023 extension run: sealed test split (freeze file), blocks with independent continuation seeds, disjoint seeds."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from reframe.envs.rewards import Registry
from reframe.probes.advantage import load_source
from reframe.probes.collect import env_seed

ROOT = Path(__file__).resolve().parents[2]
REG = Registry.load()


def freeze(root, **over):
    d = dict(registry_sha256=REG.digest(), bases_sha256="a" * 64, maps_sha256="b" * 64)
    d.update(over)
    (Path(root) / "freeze.json").write_text(json.dumps(d))


def call(root):
    return load_source(root, "test", "test", 0.99, REG.progress_cfg("can"), REG, ["can_test_w"])


def test_test_split_sealed_without_valid_freeze(tmp_path):
    with pytest.raises(PermissionError, match="sealed"):
        call(tmp_path)
    for bad in (dict(registry_sha256="0" * 64), dict(bases_sha256=""), dict(maps_sha256=None), dict(bases_sha256="short")):
        freeze(tmp_path, **bad)
        with pytest.raises(PermissionError):
            call(tmp_path)
    freeze(tmp_path)
    with pytest.raises(FileNotFoundError):      # the gate is passed; there are simply no state files in this directory
        call(tmp_path)


def test_fit_roles_never_pass_for_test_split_even_with_freeze(tmp_path):
    freeze(tmp_path)
    for role in ("train", "validation"):
        with pytest.raises(PermissionError):
            load_source(tmp_path, "test", role, 0.99, REG.progress_cfg("can"), REG, REG.ids("can", role))


def test_extension_seeds_disjoint_from_pilot_and_design_matches_d023():
    ext = yaml.safe_load(open(ROOT / "configs/probes/extension_can_e5000.yaml"))
    pil = yaml.safe_load(open(ROOT / "configs/probes/pilot_can_e5000.yaml"))
    a = {env_seed(ext["seed"], e) for e in range(sum(ext["episodes"].values()))}
    b = {env_seed(pil["seed"], e) for e in range(sum(pil["episodes"].values()))}
    assert not (a & b) and ext["seed"] != pil["seed"]
    assert ext["states"] == {"fit": 128, "validation": 64, "test": 128}
    br = ext["branch"]
    assert (br["n_draws"], br["n_norm"], br["n_cont"], br["n_blocks"]) == (256, 32, 1, 3) and br["interleave"]
    assert ext["episodes"]["baseline"] >= sum(pil["episodes"][k] for k in ("baseline",)) and ext["workers"] == 6
    assert all(ext["episodes"][s] >= ext["states"][s] for s in ext["states"])


def test_blocks_stored_with_independent_continuation_seeds():
    import torch
    from reframe.envs import ChunkEnv, RobomimicLowdimEnv
    from reframe.generators import load_generator
    from reframe.probes.branch import run_state
    from reframe.probes.collect import collect_episode
    torch.set_num_threads(1)
    pc = REG.progress_cfg("lift")
    gen = load_generator("lift_dppo_e5000")
    envs = []
    for _ in range(3):
        c = ChunkEnv(RobomimicLowdimEnv("lift", terminate_on_success=True)); c.reset(seed=0); envs.append(c)
    ep = collect_episode(gen, envs[0], 9, 1, pc, 4)
    sel = dict(split="fit", ep=1, chunk=0, idx=0, split_id=0, bin=0, stage=0.0)
    o = run_state(gen, envs, sel, ep, dict(he=4, n_draws=6, n_norm=0, n_cont=1, n_blocks=3), pc, 9, False)
    assert o["block"].tolist() == [0, 0, 1, 1, 2, 2]
    o1 = run_state(gen, envs, sel, ep, dict(he=4, n_draws=6, n_norm=0, n_cont=1, n_blocks=1), pc, 9, False)
    assert "block" in o1 and o1["block"].tolist() == [0] * 6
    # first-chunk noise is identical, the continuation stream differs once blocks enter the seed
    np.testing.assert_array_equal(o["x"], o1["x"])
    n0, n1 = o["noise_flat"], o1["noise_flat"]
    if len(n0) > 6 and len(n1) > 6:
        assert not np.array_equal(n0[o["n_noise"][0]:], n1[o1["n_noise"][0]:]) or o["T"].sum() == 6 * 4
