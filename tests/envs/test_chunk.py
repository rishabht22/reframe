"""PDF p.13 row 'Chunk wrapper': termination mid-chunk, truncation, reset, reward accumulation."""
import numpy as np
import pytest

from reframe.envs import ChunkEnv, RobomimicLowdimEnv
from reframe.envs.robomimic_lowdim import StepResult


class ScriptedEnv:
    """Stub with the RobomimicLowdimEnv step/reset contract and scripted rewards / success time."""

    def __init__(self, rewards, success_at=None, max_steps=100, terminate_on_success=True):
        self.rewards, self.success_at, self.max_steps = rewards, success_at, max_steps
        self.terminate_on_success = terminate_on_success
        self.t, self.done, self.resets = 0, True, 0

    def reset(self, seed=None):
        self.t, self.done = 0, False
        self.resets += 1
        return np.zeros(3)

    def step(self, a):
        if self.done:
            raise RuntimeError("finished")
        self.t += 1
        success = self.success_at is not None and self.t >= self.success_at
        term = bool(success and self.terminate_on_success)
        trunc = bool(not term and self.t >= self.max_steps)
        self.done = term or trunc
        return StepResult(np.full(3, float(self.t)), self.rewards[self.t - 1], term, trunc, success)


def chunk(H=4, da=2):
    return np.arange(H * da, dtype=float).reshape(H, da)


def test_reward_accumulation_and_discount():
    g = 0.9
    c = ChunkEnv(ScriptedEnv([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]), gamma=g)
    c.reset()
    tr = c.step_chunk(chunk(), he=3)
    assert tr.steps == 3 and tr.rewards == [1.0, 2.0, 3.0]
    assert tr.reward == pytest.approx(1 + g * 2 + g ** 2 * 3)
    assert tr.discount == pytest.approx(g ** 3)
    assert not tr.done and tr.obs[0] == 3.0
    tr2 = c.step_chunk(chunk())  # default he = H
    assert tr2.steps == 4 and tr2.obs[0] == 7.0
    assert tr2.reward == pytest.approx(4 + g * 5 + g ** 2 * 6 + g ** 3 * 7)
    assert c.total_low_level_steps == 7 and c.decisions == 2


def test_only_prefix_actions_are_executed():
    seen = []

    class Rec(ScriptedEnv):
        def step(self, a):
            seen.append(np.array(a))
            return super().step(a)

    c = ChunkEnv(Rec([0.0] * 10))
    c.reset()
    ch = chunk()
    c.step_chunk(ch, he=2)
    assert len(seen) == 2 and np.array_equal(np.stack(seen), ch[:2])


def test_success_termination_mid_chunk_counts_true_steps():
    g = 0.99
    c = ChunkEnv(ScriptedEnv([0.0, 1.0, 0.0, 0.0], success_at=2), gamma=g)
    c.reset()
    tr = c.step_chunk(chunk())
    assert tr.terminated and not tr.truncated and tr.success
    assert tr.steps == 2 and tr.discount == pytest.approx(g ** 2)
    assert tr.reward == pytest.approx(0.0 + g * 1.0)
    assert c.total_low_level_steps == 2
    with pytest.raises(RuntimeError):  # no auto reset inside / after a step
        c.step_chunk(chunk())
    assert c.env.resets == 1


def test_time_limit_truncation_is_not_termination():
    c = ChunkEnv(ScriptedEnv([0.0] * 10, max_steps=6), gamma=0.99)
    c.reset()
    assert not c.step_chunk(chunk()).done
    tr = c.step_chunk(chunk())
    assert tr.truncated and not tr.terminated and not tr.success
    assert tr.steps == 2 and tr.discount == pytest.approx(0.99 ** 2)


def test_success_on_last_step_beats_truncation():
    c = ChunkEnv(ScriptedEnv([0.0] * 5 + [1.0], success_at=6, max_steps=6))
    c.reset()
    c.step_chunk(chunk())
    tr = c.step_chunk(chunk())
    assert tr.terminated and not tr.truncated and tr.steps == 2


def test_success_without_termination_keeps_running():
    c = ChunkEnv(ScriptedEnv([1.0] * 8, success_at=1, max_steps=8, terminate_on_success=False))
    c.reset()
    tr = c.step_chunk(chunk())
    assert tr.success and not tr.terminated and tr.steps == 4
    tr = c.step_chunk(chunk())
    assert tr.truncated and tr.steps == 4


def test_bad_he():
    c = ChunkEnv(ScriptedEnv([0.0] * 8))
    c.reset()
    for he in (0, 5):
        with pytest.raises(ValueError):
            c.step_chunk(chunk(), he=he)


def test_real_env_matches_manual_trace():
    """Chunk execution equals stepping an identical env by hand (obs, reward, step count)."""
    rng = np.random.RandomState(0)
    acts = rng.uniform(-1, 1, (4, 7))
    a = ChunkEnv(RobomimicLowdimEnv("lift"), gamma=0.99)
    b = RobomimicLowdimEnv("lift")
    a.reset(seed=5)
    b.reset(seed=5)
    tr = a.step_chunk(acts, he=3)
    rs = [b.step(acts[i]) for i in range(3)]
    assert tr.steps == 3 and np.array_equal(tr.obs, rs[-1].obs)
    assert tr.reward == pytest.approx(sum(0.99 ** i * r.reward for i, r in enumerate(rs)))


def test_real_env_time_limit_and_no_reset_in_step():
    env = RobomimicLowdimEnv("lift", max_episode_steps=5, terminate_on_success=True)
    c = ChunkEnv(env)
    c.reset(seed=1)
    c.step_chunk(np.zeros((4, 7)))
    tr = c.step_chunk(np.zeros((4, 7)))
    assert tr.truncated and tr.steps == 1 and env.t == 5 and env.done
    with pytest.raises(RuntimeError):
        env.step(np.zeros(7))
