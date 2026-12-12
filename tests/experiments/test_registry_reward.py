"""Online per-step rewards (RegistryReward) equal the offline RewardSpec.step_rewards on recorded traces, for every
registry objective, on real Can / Square / Lift rollouts with successes, with deadlines on both sides of the success
time, and across a mid-episode state() / load_state() round trip.  The 'test' role is used here only to reach every ID."""
import copy
import dataclasses

import numpy as np
import pytest
import torch

from reframe.envs import RobomimicLowdimEnv
from reframe.envs import rewards as R
from reframe.experiments.adapt import RegistryReward
from reframe.generators import load_generator
from reframe.generators.registry import CHECKPOINTS, CKPT_ROOT, max_episode_steps, task_of

pytestmark = pytest.mark.slow
CKPTS = {"lift": "lift_dppo_e5000", "can": "can_dppo_e5000", "square": "square_dppo_td20_e8000"}
REG = R.Registry.load()


def _skip():
    if not all((CKPT_ROOT / CHECKPOINTS[c][1]).exists() for c in CKPTS.values()):
        pytest.skip("checkpoints missing")


def run_episode(env, gen, seed, fns, rec, stop_at=None, resume_hook=None):
    """Step one episode with the frozen generator; returns per-fn reward lists and the first success step (1-based)."""
    g = torch.Generator().manual_seed(seed)
    obs = env.reset(seed)
    for f in fns:
        f.reset(env)
    out = [[] for _ in fns]
    t, first = 0, None
    while not env.done:
        chunk = gen.decode(torch.as_tensor(obs, dtype=torch.float32)[None], torch.randn(1, 28, generator=g))[0].numpy()
        for a in chunk:
            res = env.step(a)
            t += 1
            if rec is not None:
                rec.record(a)
            for i, f in enumerate(fns):
                out[i].append(f.step(env, a, res))
            if resume_hook is not None and t == resume_hook[0]:
                fns[:] = resume_hook[1](fns)
            if res.success and first is None:
                first = t
            obs = res.obs
            if env.done:
                break
    return out, first


def objectives(task, first):
    specs = [REG.get(i, "test") for i in REG.ids(task, "test")]
    if first is not None:       # extra deadlines straddling the success time (met exactly at / missed one step before)
        base = [s for s in specs if s.success_kind == "benchmark"][0]
        for k in (first - 1, first, first + 5):
            specs.append(dataclasses.replace(base, id=f"{base.id}@deadline{k}", success_kind="deadline",
                                             success_params={"steps": k}))
    return specs


@pytest.mark.parametrize("task", ["lift", "can", "square"])
def test_online_equals_offline_for_every_objective(task):
    _skip()
    gen = load_generator(CKPTS[task])
    env = RobomimicLowdimEnv(task, max_episode_steps=max_episode_steps(CKPTS[task]), terminate_on_success=True)
    n_success = n_episodes = 0
    seed = 100
    while n_success < 1 or n_episodes < 2:
        seed += 1
        n_episodes += 1
        assert n_episodes <= 12, "no success in 12 episodes"
        _, first = run_episode(env, gen, seed, [], None)          # pass 1: find the success time (deterministic)
        specs = objectives(task, first)
        fns = [RegistryReward(s, REG.digest()) for s in specs]
        env.reset(seed)
        rec = R.FeatureRecorder(env, REG.progress_cfg(task))
        consts = R.task_constants(env)
        out, first2 = run_episode(env, gen, seed, fns, rec)       # pass 2 with the objectives under test
        assert first2 == first
        tr = rec.arrays()
        for s, o in zip(specs, out):
            ref = s.step_rewards(tr, consts)
            assert len(o) == len(ref)
            assert np.allclose(o, ref, atol=1e-6, rtol=0), s.id
        if first is not None:
            n_success += 1
            dl = {s.id: s for s in specs if "@deadline" in s.id}
            met = lambda k: np.asarray(dl[f"{specs[0].id}@deadline{k}"].step_rewards(tr, consts))
            # success bonus paid iff the deadline is met: bonus channel = reward difference at the success step
            ch = {k: dl[f"{[x for x in specs if x.success_kind == 'benchmark'][0].id}@deadline{k}"].channels(tr, consts)[:, 1].sum()
                  for k in (first - 1, first, first + 5)}
            assert ch == {first - 1: 0.0, first: 1.0, first + 5: 1.0}


def test_resume_in_the_middle_of_an_episode_is_exact():
    _skip()
    task = "can"
    gen = load_generator(CKPTS[task])
    env = RobomimicLowdimEnv(task, max_episode_steps=300, terminate_on_success=True)
    ids = [i for i in REG.ids(task, "test")]
    specs = [REG.get(i, "test") for i in ids]

    def swap(fns):      # fresh objects that only receive the saved per-episode state
        states = [copy.deepcopy(f.state()) for f in fns]
        new = [RegistryReward(f.spec, REG.digest()) for f in fns]
        for n, st in zip(new, states):
            n.bind(env)
            n.load_state(st)
        return new

    seed = 7
    ref_fns = [RegistryReward(s) for s in specs]
    ref, _ = run_episode(env, gen, seed, ref_fns, None)
    fns = [RegistryReward(s) for s in specs]
    got, _ = run_episode(env, gen, seed, fns, None, resume_hook=(37, swap))
    for i, s in zip(range(len(specs)), specs):
        assert got[i] == ref[i], s.id


def test_bad_objectives_raise():
    _skip()
    base = REG.get("can_train_a", "train")
    with pytest.raises(ValueError):
        RegistryReward(dataclasses.replace(base, success_kind="nonsense"))
    with pytest.raises(KeyError):
        RegistryReward(dataclasses.replace(base, success_kind="deadline", success_params={}))
    with pytest.raises(ValueError, match="weights"):
        RegistryReward(dataclasses.replace(base, weights=tuple(base.weights) + (1.0,)))
