"""The C++ substep loop must follow robosuite's own loop: same sampling times, same success flags, near-equal states."""
import numpy as np
import pytest

pytest.importorskip("robosuite")
from reframe.envs.fast_env import FastLowdimEnv
from reframe.envs.robomimic_lowdim import RobomimicLowdimEnv


@pytest.mark.parametrize("task", ["lift", "can", "square"])
def test_matches_robosuite_loop(task):
    ref = RobomimicLowdimEnv(task, terminate_on_success=False)
    fast = FastLowdimEnv(task, terminate_on_success=False)
    for seed in (1, 2):
        np.testing.assert_array_equal(ref.reset(seed), fast.reset(seed))
        rng = np.random.default_rng(seed)
        for t in range(40):
            a = np.clip(rng.normal(size=7) * 0.4, -1.3, 1.3)
            if t % 9 == 0:
                a[3:6] = 0.0          # robosuite keeps the old orientation goal when the rotation command is zero
            x, y = ref.step(a), fast.step(a)
            assert x.success == y.success and x.truncated == y.truncated
            np.testing.assert_allclose(y.obs, x.obs, atol=5e-6)   # single-precision quaternions limit the agreement


def test_deterministic_and_time_limit():
    e = FastLowdimEnv("can", max_episode_steps=5)
    a = np.array([0.2, -0.1, 0.3, 0, 0.1, 0, -1.0])
    out = []
    for _ in range(2):
        e.reset(3)
        res = [e.step(a) for _ in range(5)]
        assert [r.truncated for r in res] == [False] * 4 + [True]
        out.append(res[-1].obs)
        with pytest.raises(RuntimeError):
            e.step(a)
    np.testing.assert_array_equal(out[0], out[1])
