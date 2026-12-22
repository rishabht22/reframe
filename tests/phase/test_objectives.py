"""New objectives: reward only when the extra condition holds at the first success, on real Can episodes."""
import numpy as np
import pytest
import torch

from reframe.envs import RobomimicLowdimEnv
from reframe.envs.rewards import read_raw
from reframe.experiments.adapt import get_reward
from reframe.generators import load_generator
from reframe.generators.registry import CHECKPOINTS, CKPT_ROOT, max_episode_steps


def test_role_guard():
    assert get_reward("can_precise", "test").manifest()["success_params"] == {"shrink": 0.5}
    with pytest.raises(PermissionError):
        get_reward("can_precise", "train")


@pytest.mark.slow
def test_can_precise_on_real_episodes():
    ckpt = "can_dppo_e8000"
    if not (CKPT_ROOT / CHECKPOINTS[ckpt][1]).exists():
        pytest.skip("checkpoints missing")
    gen = load_generator(ckpt, ddim_steps=8)
    env = RobomimicLowdimEnv("can", max_episode_steps(ckpt))
    seen = set()
    for seed in range(12):
        g = torch.Generator().manual_seed(seed)
        obs, fn, total = env.reset(seed), get_reward("can_precise", "test"), 0.0
        fn.reset(env)
        while not env.done:
            for a in gen.decode(torch.as_tensor(obs, dtype=torch.float32)[None], torch.randn(1, 28, generator=g))[0].numpy():
                res = env.step(a)
                r = fn.step(env, a, res)
                assert r == 0.0 or res.success
                total += r
                if env.t == 60:                               # interruption in the middle of an episode
                    s = fn.state()
                    fn = get_reward("can_precise", "test")
                    fn.bind(env); fn.load_state(s)
                obs = res.obs
                if env.done:
                    break
        raw = read_raw(env)
        half = np.array([env.env.bin_size[0], env.env.bin_size[1]]) / 4 * 0.5
        near = bool(np.all(np.abs(raw.obj_pos[:2] - raw.target_pos[:2]) < half))
        assert total == float(res.success and near) and fn.t == env.t
        seen.add((res.success, near))
    assert {(True, True), (True, False)} <= seen            # both outcomes occurred, so the test is not empty


def test_can_fast_deadline(monkeypatch):
    from types import SimpleNamespace as NS

    from reframe.phase import objectives
    monkeypatch.setattr(objectives, "read_raw", lambda env: NS(obj_pos=np.zeros(3), target_pos=np.zeros(3)))
    monkeypatch.setattr(objectives, "task_constants", lambda env: {})
    for steps, want in ((1, 1.0), (173, 1.0), (174, 0.0)):
        fn = get_reward("can_fast", "test")
        fn.reset(None)
        r = [fn.step(None, None, NS(success=t == steps)) for t in range(1, steps + 1)]
        assert r[-1] == want and sum(r[:-1]) == 0
