"""Snapshot accuracy sweep: restore at many points along policy rollouts (free motion, fast motion, contact)
and compare the replay with the live (never restored) continuation, field by field."""
import numpy as np
import pytest
import torch

from reframe.envs import ChunkEnv, RobomimicLowdimEnv
from reframe.envs.snapshot import restore_snapshot, take_snapshot
from reframe.generators.registry import CKPT_ROOT, CHECKPOINTS, load_generator, task_of

from .test_snapshot import gripper_object_contacts

CASES = [("lift_dppo_e5000", 2), ("can_dppo_e5000", 3), ("square_dppo_td20_e8000", 2)]


def state_vec(env):
    d = env.env.sim.data
    return np.concatenate([d.qpos, d.qvel, d.qacc_warmstart, d.ctrl, d.qfrc_actuator, [d.time]])


def run_chunks(ce, chunks):
    out = []
    for a in chunks:
        r = ce.step_chunk(a)
        out.append(np.concatenate([r.obs, [r.reward, r.steps], state_vec(ce.env)]))
    return np.stack(out)


@pytest.mark.slow
@pytest.mark.parametrize("name,n_ep", CASES)
def test_restore_replay_matches_live_continuation(name, n_ep):
    if not (CKPT_ROOT / CHECKPOINTS[name][1]).exists():
        pytest.skip("checkpoint missing")
    gen = load_generator(name)
    env = RobomimicLowdimEnv(task_of(name), terminate_on_success=False)
    ce = ChunkEnv(env)
    n_pts = n_contact = n_fast = 0
    worst = 0.0
    for ep in range(n_ep):
        obs = ce.reset(seed=100 + ep)
        g = torch.Generator().manual_seed(ep)
        for k in range(60):
            if k in (1, 4, 9, 14, 20, 27, 35, 45):
                snap = take_snapshot(ce)
                contact = gripper_object_contacts(env) > 0
                speed = float(np.abs(env.env.sim.data.qvel[:7]).max())
                # live continuation (reference), 5 chunks with policy actions, then restore and replay
                acts, o, live = [], obs, []
                for _ in range(5):
                    a = gen.decode(torch.as_tensor(o, dtype=torch.float32)[None], torch.randn(1, 28, generator=g))[0].numpy()
                    acts.append(a)
                    r = ce.step_chunk(a)
                    o = r.obs
                    live.append(np.concatenate([r.obs, [r.reward, r.steps], state_vec(env)]))
                    if env.done:
                        break
                live = np.stack(live)
                restore_snapshot(ce, snap)
                ref = run_chunks(ce, acts)
                restore_snapshot(ce, snap)
                for a in acts[:2]:
                    ce.step_chunk(a * -0.7)  # perturb
                restore_snapshot(ce, snap)
                rep = run_chunks(ce, acts)
                err = float(np.abs(ref - rep).max())
                worst = max(worst, err)
                err_live = float(np.abs(live - ref).max())
                assert err_live == 0.0, f"{name} ep{ep} chunk{k}: restored replay differs from live by {err_live}"
                assert err == 0.0, f"{name} ep{ep} chunk{k}: max abs err {err}"
                n_pts += 1; n_contact += contact; n_fast += speed > 0.3
                restore_snapshot(ce, snap)
                obs = env.last_obs
            a = gen.decode(torch.as_tensor(obs, dtype=torch.float32)[None], torch.randn(1, 28, generator=g))[0].numpy()
            obs = ce.step_chunk(a).obs
            if env.done:
                break
    print(f"SNAPSHOT_SWEEP {name}: points={n_pts} in_contact={n_contact} fast_arm={n_fast} worst_abs_err={worst}")
    assert n_pts >= 6
