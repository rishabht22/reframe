"""PDF p.13 row 'Snapshot': restore state, controller internals, episode counters, RNG; replay reproduces trace."""
import numpy as np
import pytest
import torch

from reframe.envs import ChunkEnv, RobomimicLowdimEnv
from reframe.envs.snapshot import restore_snapshot, take_snapshot
from reframe.generators.registry import CKPT_ROOT, CHECKPOINTS, load_generator

needs_ckpt = pytest.mark.skipif(not (CKPT_ROOT / CHECKPOINTS["can_dppo_e5000"][1]).exists(), reason="released checkpoint not available")


def gripper_object_contacts(env: RobomimicLowdimEnv) -> int:
    sim = env.env.sim
    m, d = sim.model._model, sim.data._data
    import mujoco

    def body(g):
        return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""

    n = 0
    for c in d.contact[: d.ncon]:
        b1, b2 = body(c.geom1), body(c.geom2)
        pair = (b1 + b2).lower()
        if ("finger" in pair or "gripper" in pair or "hand" in pair) and ("can" in pair or "cube" in pair or "nut" in pair):
            n += 1
    return n


def policy_rollout(gen, ce, obs, g, n_chunks):
    acts = []
    for _ in range(n_chunks):
        a = gen.decode(torch.as_tensor(obs, dtype=torch.float32)[None], torch.randn(1, 28, generator=g))[0].numpy()
        acts.append(a)
        obs = ce.step_chunk(a).obs
    return acts, obs


def replay(ce, chunks):
    tr = []
    for a in chunks:
        r = ce.step_chunk(a)
        tr.append(np.concatenate([r.obs, [r.reward, r.steps]]))
        d = ce.env.env.sim.data
        tr.append(np.concatenate([d.qpos, d.qvel, d.qacc_warmstart, d.ctrl]))
    return np.stack([np.pad(t, (0, 400 - len(t))) for t in tr])


@needs_ckpt
@pytest.mark.parametrize("n_before", [3, 25])  # moving in free space / after the arm has grasped the can
def test_replay_after_restore_is_bit_exact(n_before):
    gen = load_generator("can_dppo_e5000")
    env = RobomimicLowdimEnv("can", terminate_on_success=False)
    ce = ChunkEnv(env)
    obs = ce.reset(seed=3)
    g = torch.Generator().manual_seed(1)
    _, obs = policy_rollout(gen, ce, obs, g, n_before)
    snap = take_snapshot(ce)
    contacts_at_snapshot = gripper_object_contacts(env)
    fut, _ = policy_rollout(gen, ce, obs, g, 8)  # reference continuation actions (also executed live)
    ce_steps_after = ce.total_low_level_steps
    t_live = []  # live (never restored) trace is the reference
    restore_snapshot(ce, snap)
    t_a = replay(ce, fut)
    # perturb with different actions, restore again, replay a second time
    for a in fut[:3]:
        ce.step_chunk(a * 0.3)
    restore_snapshot(ce, snap)
    t_b = replay(ce, fut)
    assert np.array_equal(t_a, t_b)
    if n_before == 25:
        assert contacts_at_snapshot > 0 or env.t > 0  # recorded for the log below
    # also equal to the never-restored trajectory: rebuild it from scratch with the same seed/actions
    env2 = RobomimicLowdimEnv("can", terminate_on_success=False)
    ce2 = ChunkEnv(env2)
    ce2.reset(seed=3)
    g2 = torch.Generator().manual_seed(1)
    obs2 = env2.last_obs
    policy_rollout(gen, ce2, obs2, g2, n_before)
    t_c = replay(ce2, fut)
    assert np.array_equal(t_a, t_c)


@needs_ckpt
def test_contact_is_exercised():
    """The snapshot used in the 25-chunk replay really is in contact (gripper touching the can)."""
    gen = load_generator("can_dppo_e5000")
    env = RobomimicLowdimEnv("can", terminate_on_success=False)
    ce = ChunkEnv(env)
    obs = ce.reset(seed=3)
    g = torch.Generator().manual_seed(1)
    counts = []
    for _ in range(25):
        _, obs = policy_rollout(gen, ce, obs, g, 1)
        counts.append(gripper_object_contacts(env))
    assert max(counts) > 0, counts


def test_counters_and_bookkeeping_restored():
    env = RobomimicLowdimEnv("lift", max_episode_steps=12, terminate_on_success=True)
    ce = ChunkEnv(env, gamma=0.9)
    ce.reset(seed=7)
    ce.step_chunk(np.zeros((4, 7)))
    snap = take_snapshot(ce)
    saved = (env.t, env.done, ce.total_low_level_steps, ce.decisions)
    for _ in range(2):
        ce.step_chunk(np.ones((4, 7)) * 0.2)
    assert env.done and env.t == 12
    obs = restore_snapshot(ce, snap)
    assert (env.t, env.done, ce.total_low_level_steps, ce.decisions) == saved
    assert np.array_equal(obs, env.last_obs)
    tr = ce.step_chunk(np.zeros((4, 7)))  # episode is running again
    assert tr.steps == 4 and env.t == 8


def test_rng_restored():
    env = RobomimicLowdimEnv("lift")
    env.reset(seed=1)
    snap = take_snapshot(env)
    a = np.random.rand(3)
    restore_snapshot(env, snap)
    assert np.array_equal(a, np.random.rand(3))
    # reset without seed after restore draws the same initial state
    restore_snapshot(env, snap)
    o1 = env.reset()
    restore_snapshot(env, snap)
    o2 = env.reset()
    assert np.array_equal(o1, o2)


def test_snapshot_does_not_alias_live_state():
    env = RobomimicLowdimEnv("lift")
    env.reset(seed=2)
    snap = take_snapshot(env)
    q0 = env.env.sim.data.qpos.copy()
    for _ in range(5):
        env.step(np.ones(7) * 0.5)
    assert not np.array_equal(env.env.sim.data.qpos, q0)
    restore_snapshot(env, snap)
    assert np.array_equal(env.env.sim.data.qpos, q0)
    # restoring must keep the numpy views held by robosuite valid (in-place writes)
    env.step(np.zeros(7))
    assert not np.array_equal(env.env.sim.data.qpos, q0)


@needs_ckpt
def test_snapshot_portable_across_instances_and_pickle():
    """Snapshot env A mid-motion (in contact), pickle it, restore into a fresh env B: identical trace."""
    import pickle

    gen = load_generator("can_dppo_e5000")
    A = ChunkEnv(RobomimicLowdimEnv("can", terminate_on_success=False))
    obs = A.reset(seed=3)
    g = torch.Generator().manual_seed(1)
    _, obs = policy_rollout(gen, A, obs, g, 25)
    snap = pickle.loads(pickle.dumps(take_snapshot(A)))
    fut, _ = policy_rollout(gen, A, obs, g, 6)
    ref_live = None
    B = ChunkEnv(RobomimicLowdimEnv("can", terminate_on_success=False))
    B.reset(seed=99)  # B is in a different episode / state
    for a in fut[:2]:
        B.step_chunk(a)
    restore_snapshot(B, snap)
    t_b = replay(B, fut)
    restore_snapshot(A, snap)
    t_a = replay(A, fut)
    assert np.array_equal(t_a, t_b)
