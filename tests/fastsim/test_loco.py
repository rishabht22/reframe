"""The locomotion tasks against gymnasium's own v4 environments."""
import mujoco
import numpy as np
import pytest

from reframe.fastsim.loco import LocoSim

gym = pytest.importorskip("gymnasium")


@pytest.mark.parametrize("task,name", [("hopper", "Hopper-v4"), ("walker2d", "Walker2d-v4"), ("halfcheetah", "HalfCheetah-v4")])
def test_same_as_gymnasium(task, name):
    env = gym.make(name).unwrapped
    sim, r = LocoSim(task, 2), np.random.default_rng(0)
    for seed in range(3):
        sim.reset(1, seed)
        env.reset(seed=0)
        mujoco.mj_resetData(env.model, env.data)           # same solver memory as after LocoSim.reset
        env.set_state(sim.data[1].qpos.copy(), sim.data[1].qvel.copy())
        for _ in range(60):
            a = r.uniform(-1, 1, env.action_space.shape)
            o, rew, term, _, _ = env.step(a)
            q = sim.step_chunk(1, a[None])
            assert np.allclose(o, q.obs, atol=1e-9) and abs(rew - q.reward) < 1e-9 and term == q.fallen
            if term:
                break


def test_snapshot_and_limit():
    sim = LocoSim("halfcheetah", 2, max_steps=20)
    sim.reset(0, 3)
    a = np.random.default_rng(1).uniform(-1, 1, (20, 6))
    sim.step_chunk(0, a[:8]); snap = sim.save(0)
    x = sim.step_chunk(0, a[8:])
    sim.reset(1, 4); sim.load(1, snap)
    y = sim.step_chunk(1, a[8:])
    assert np.array_equal(x.obs, y.obs) and x.reward == y.reward and x.truncated and x.steps == 12
