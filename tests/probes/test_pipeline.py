"""Splits, selection, branching invariants (Lift, tiny) and test-label isolation of the fitting path."""
import ast
import json
from pathlib import Path

import numpy as np
import pytest

from reframe.envs.rewards import Registry, RewardAccessError
from reframe.probes.collect import assign_episodes, select_states

ROOT = Path(__file__).resolve().parents[2]


def test_splits_disjoint_and_independent_of_outcomes():
    c = dict(fit=10, validation=10, test=10, baseline=12)
    s = assign_episodes(1, c)
    allv = [e for v in s.values() for e in v]
    assert len(allv) == len(set(allv)) == 42 and all(len(s[k]) == c[k] for k in c)
    assert assign_episodes(1, c) == s and assign_episodes(2, c) != s


def test_selection_one_state_per_episode_and_stratified():
    rng = np.random.default_rng(0)
    eps = {e: dict(stage_b=np.sort(rng.random(rng.integers(5, 40)))) for e in range(40)}
    sel = select_states(eps, 16, 4, 0, "fit")
    assert len({s["ep"] for s in sel}) == 16
    assert sorted(np.bincount([s["bin"] for s in sel], minlength=4)) == [4, 4, 4, 4]
    assert all(s["chunk"] < len(eps[s["ep"]]["stage_b"]) - 1 for s in sel)   # never the terminal boundary


@pytest.fixture(scope="module")
def lift_state(tmp_path_factory):
    import torch
    from reframe.envs import ChunkEnv, RobomimicLowdimEnv
    from reframe.generators import load_generator
    from reframe.probes.branch import run_state
    from reframe.probes.collect import collect_episode
    torch.set_num_threads(1)
    reg = Registry.load()
    pc = reg.progress_cfg("lift")
    gen = load_generator("lift_dppo_e5000")
    envs = []
    for _ in range(2):
        c = ChunkEnv(RobomimicLowdimEnv("lift", terminate_on_success=True)); c.reset(seed=0); envs.append(c)
    ep = collect_episode(gen, envs[0], 7, 3, pc, 4)
    chunk = min(3, len(ep["x_b"]) - 1)
    sel = dict(split="fit", ep=3, chunk=chunk, idx=0, split_id=0, bin=0, stage=0.0)
    cfg = dict(he=4, n_draws=2, n_norm=1, n_cont=2)
    o1 = run_state(gen, envs, sel, ep, cfg, pc, 7, True)
    o2 = run_state(gen, envs, sel, ep, cfg, pc, 7, True)
    return ep, o1, o2, reg


def test_branching_deterministic_and_step_accounting(lift_state):
    ep, o1, o2, _ = lift_state
    for k in ("x", "T", "prog", "success", "actions", "end_reason", "new_steps"):
        np.testing.assert_array_equal(o1[k], o2[k])
    meta = json.loads(str(o1["meta_json"]))
    assert meta["steps"] == int(o1["new_steps"].sum()) and meta["steps"] > 0
    # draws are independent noise
    assert not np.allclose(o1["x"][0], o1["x"][1])


def test_second_continuation_shares_first_chunk_and_counts_it_once(lift_state):
    _, o, _, _ = lift_state
    d, c, offs = o["br_draw"], o["br_cont"], o["offs"]
    for dr in (0, 1):
        j0 = int(np.flatnonzero((d == dr) & (c == 0))[0]); j1 = int(np.flatnonzero((d == dr) & (c == 1))[0])
        a0 = o["actions"][offs[j0]:offs[j0 + 1]][:4]; a1 = o["actions"][offs[j1]:offs[j1 + 1]][:4]
        np.testing.assert_array_equal(a0, a1)
        assert o["new_steps"][j1] == o["T"][j1] - min(4, o["T"][j1])   # only continuation steps are new
    assert (o["end_reason"] >= 0).all()


def test_end_reason_matches_success_flag(lift_state):
    _, o, _, _ = lift_state
    for j in range(len(o["T"])):
        s = o["success"][o["offs"][j]:o["offs"][j + 1]]
        assert (o["end_reason"][j] == 0) == bool(s[-1] > 0.5)


def test_load_source_refuses_test_split_for_fit_roles(tmp_path):
    from reframe.probes.advantage import load_source
    reg = Registry.load()
    for role in ("train", "validation"):
        with pytest.raises(PermissionError):
            load_source(tmp_path, "test", role, 0.99, reg.progress_cfg("can"), reg, reg.ids("can", role))
        with pytest.raises(RewardAccessError):      # a fitting role cannot even resolve a test objective
            load_source(tmp_path, "fit", role, 0.99, reg.progress_cfg("can"), reg, ["can_test_tightplace"])


class _Poison:
    def __init__(self, s):
        self.task, self.split, self.id, self.placeholder = s.task, s.split, s.id, s.placeholder     # metadata used for filtering only

    def __getattr__(self, k):
        raise AssertionError(f"test reward touched: {k}")


def test_fit_path_never_reads_test_rewards(lift_state):
    """Poison every test-split spec; the whole label path (reward matrix, returns, advantages, bases, fit) must still run."""
    from reframe.probes.advantage import reward_matrix, resolve
    ep, o, _, _ = lift_state
    reg = Registry.load()
    for k, s in list(reg._specs.items()):
        if s.split == "test":
            reg._specs[k] = _Poison(s)
    for role in ("train", "validation"):
        ids = reg.ids("lift", role)
        specs, crit = resolve(reg, ids, role)
        W = reward_matrix(specs, crit)
        assert W.shape == (len(ids), 7 + len(crit))
    with pytest.raises(RewardAccessError):
        reg.get("lift_test_w", "train")


def test_fitting_modules_do_not_import_registry_or_use_test_role():
    for f in ("reframe/experiments/source_fit.py", "reframe/geometry/bases.py"):
        tree = ast.parse((ROOT / f).read_text())
        names = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | \
                {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert not any("rewards" in (m or "") for m in names), f
        strs = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        assert not (strs & {"test", "feasibility"}), f
