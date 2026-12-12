import json

import numpy as np
import pytest

from reframe.envs import OBS_KEYS, RobomimicLowdimEnv
from reframe.generators.registry import CKPT_ROOT


@pytest.mark.parametrize("task,dim,limit", [("lift", 19, 300), ("can", 23, 300), ("square", 23, 400)])
def test_obs_dim_limit_and_config(task, dim, limit):
    e = RobomimicLowdimEnv(task)
    o = e.reset(seed=0)
    assert o.shape == (dim,) and e.max_episode_steps == limit
    assert e.env.control_freq == 20 and e.action_dim == 7
    assert e.meta["env_kwargs"]["controller_configs"]["type"] == "OSC_POSE"
    assert OBS_KEYS == ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object-state")


def test_seeded_reset_and_trace_deterministic():
    acts = np.random.RandomState(1).uniform(-1, 1, (30, 7))
    tr = []
    for _ in range(2):
        e = RobomimicLowdimEnv("can")
        o = [e.reset(seed=11)]
        o += [e.step(a).obs for a in acts]
        tr.append(np.stack(o))
    assert np.array_equal(tr[0], tr[1])
    e = RobomimicLowdimEnv("can")
    assert not np.array_equal(e.reset(seed=12), tr[0][0])


def test_matches_robomimic_wrapper():
    """Same observation vector and reward as the robomimic EnvRobosuite wrapper used by DPPO/DSRL."""
    EU = pytest.importorskip("robomimic.utils.env_utils")
    OU = pytest.importorskip("robomimic.utils.obs_utils")
    keys = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"]
    OU.initialize_obs_modality_mapping_from_dict({"low_dim": keys})
    ours = RobomimicLowdimEnv("can")
    meta = ours.meta.copy()
    meta["env_kwargs"] = dict(meta["env_kwargs"], reward_shaping=False)
    rm = EU.create_env_from_metadata(env_meta=meta, render=False, render_offscreen=False, use_image_obs=False)
    rm.env.hard_reset = False
    np.random.seed(3)
    o_rm = rm.reset()
    o_ours = ours.reset(seed=3)
    flat = lambda d: np.concatenate([d[k] for k in keys])
    assert np.allclose(flat(o_rm), o_ours, atol=0)
    for a in np.random.RandomState(0).uniform(-1, 1, (20, 7)):
        o_rm, r_rm, _, _ = rm.step(a)
        r = ours.step(a)
        assert np.array_equal(flat(o_rm), r.obs) and r_rm == r.reward


def test_success_flag_and_termination_switch():
    e = RobomimicLowdimEnv("lift", terminate_on_success=False)
    e.reset(seed=0)
    r = e.step(np.zeros(7))
    assert not r.terminated and not r.truncated and not r.success
