"""The C control loop against robosuite, and the properties branching relies on."""
import numpy as np
import pytest

from reframe.paths import CKPT_ROOT

robosuite = pytest.importorskip("robosuite")
from reframe.envs.robomimic_lowdim import RobomimicLowdimEnv  # noqa: E402
from reframe.fastsim import FastSim  # noqa: E402


def _actions(n, da, seed):
    """Smooth random motion: gentle enough to stay free of hard contacts, with gripper switches."""
    r = np.random.default_rng(seed)
    a = np.cumsum(r.normal(0, 0.12, (n, da)), 0)
    a = np.clip(a - a.mean(0), -0.6, 0.6)
    a[:, 6::7] = np.sign(np.sin(np.arange(n) / 9.0 + 0.1))[:, None]
    return a


@pytest.mark.parametrize("task", ["lift", "can", "square", "transport"])
@pytest.mark.parametrize("mode", ["exact", "fast"])
def test_follows_robosuite(task, mode):
    n = 40
    env, sim = RobomimicLowdimEnv(task), FastSim(task, 1, mode)
    o, q = env.reset(5), sim.reset(0, 5)
    assert np.array_equal(o, q)
    for a in _actions(n, env.action_dim, 1):
        r, p = env.step(a), sim.step_chunk(0, a[None])
        assert np.abs(r.obs - p.obs).max() < 2e-4 and r.success == p.success


def test_snapshots_continue_exactly_and_slots_are_independent():
    sim = FastSim("can", 3)
    a = _actions(60, 7, 2)
    sim.reset(0, 11)
    sim.step_chunk(0, a[:20])
    snap = sim.save(0)
    ref = sim.step_chunk(0, a[20:])
    sim.reset(1, 12)
    sim.step_chunk(1, a[::-1][:15])
    sim.load(2, snap)
    again = sim.step_chunk(2, a[20:])
    assert np.array_equal(ref.obs, again.obs) and np.array_equal(ref.trace, again.trace) and sim.t(2) == 60


def test_time_limit():
    sim = FastSim("lift", 1, max_steps=6)
    sim.reset(0, 0)
    r = sim.step_chunk(0, np.zeros((4, 7)))
    assert r.steps == 4 and not r.done
    r = sim.step_chunk(0, np.zeros((4, 7)))
    assert r.steps == 2 and r.truncated and not r.success


@pytest.mark.skipif(not (CKPT_ROOT / "dppo_drive/can/can_state_5000.pt").exists(), reason="checkpoint not downloaded")
def test_a_branch_repeats_the_frozen_episode():
    """Replaying to a decision and then using the episode's own noise reproduces the rest of it."""
    from reframe.fastsim.branch import replay
    from reframe.fastsim.rollout import make, rng, run_episodes, scale
    gen, sim = make("can_dppo_e5000", 2)
    row = run_episodes(gen, sim, 300, [2], scale(1.0), record=True)[0]
    k = len(row["obs"]) // 2
    assert np.array_equal(replay(gen, sim, 300, 2, k), row["obs"][k])
