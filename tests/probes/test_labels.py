"""The label (matrix) route must equal RewardSpec.discounted_return for every objective, including criteria and deadlines."""
import numpy as np
import pytest

from reframe.envs.rewards import Registry, RewardAccessError
from reframe.probes.advantage import discounted, reward_matrix, resolve
from reframe.envs.rewards import source_channels

REG = Registry.load()
CONSTS = {"can": dict(task="can", region_half=[0.0975, 0.1225], floor=0.8),
          "square": dict(task="square", floor=0.82, peg_xy_tol=0.03, z_tol=0.05),
          "lift": dict(task="lift", floor=0.8, lift_thresh=0.04)}


def synth_trace(task, rng, succ_at, inside, T=40):
    s = np.zeros(T, dtype=np.float32)
    if succ_at is not None:
        s[succ_at:] = 1
    tgt = np.tile({"can": [0.1975, 0.4025, 0.8], "square": [0.23, 0.1, 0.85], "lift": [0, 0, 0.84]}[task], (T, 1)).astype(np.float32)
    off = (0.01 if inside else 0.09) * np.array([1, 0, 0])
    pos = tgt + off + 0.002 * rng.standard_normal((T, 3))
    pos[:, 2] = CONSTS[task]["floor"] + (0.02 if inside else 0.09) + 0.01 * rng.random(T) if task != "can" else 0.82
    pos = pos.astype(np.float32)
    q = rng.standard_normal((T, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
    return dict(prog0=np.float32(-1.0), prog=(-np.linspace(1, 0.2, T) + 0.01 * rng.standard_normal(T)).astype(np.float32), success=s,
                effort=rng.random(T).astype(np.float32), clearance=(0.2 * rng.random(T)).astype(np.float32),
                obj_pos0=pos[0], obj_pos=pos, obj_quat=q.astype(np.float32), target_pos=tgt,
                eef_pos0=np.zeros(3, np.float32), eef_pos=np.cumsum(0.01 * rng.standard_normal((T, 3)), 0).astype(np.float32))


@pytest.mark.parametrize("task", ["lift", "can", "square"])
def test_matrix_route_equals_spec_return_for_every_objective(task):
    rng = np.random.default_rng(0)
    ids = REG.ids(task, "test")                      # the test role sees every non-placeholder objective
    specs, crit = resolve(REG, ids, "test")
    W = reward_matrix(specs, crit)
    tcfg = specs[0].task_cfg
    n_checked = 0
    for succ_at in (None, 3, 25, 39):
        for inside in (True, False):
            for t0 in (0, 120):
                tr = synth_trace(task, rng, succ_at, inside)
                ch = discounted(source_channels(tr, tcfg, task, crit, CONSTS[task], t0), REG.gamma)
                for q, sp in enumerate(specs):
                    ref = sp.discounted_return(tr, REG.gamma, CONSTS[task], t0)
                    assert ch @ W[q] == pytest.approx(ref, abs=1e-9), (sp.id, succ_at, inside, t0)
                    n_checked += 1
    assert n_checked == len(specs) * 16


def test_equal_weights_different_criteria_give_different_labels():
    rng = np.random.default_rng(1)
    specs, crit = resolve(REG, ["can_val_a", "can_val_deadline"], "validation")
    assert specs[0].weights == specs[1].weights and len(crit) == 1
    W = reward_matrix(specs, crit)
    tcfg = specs[0].task_cfg
    tr = synth_trace("can", rng, 30, True)                     # success at step 31
    late = discounted(source_channels(tr, tcfg, "can", crit, CONSTS["can"], 170), REG.gamma)    # episode step 201 > 186
    early = discounted(source_channels(tr, tcfg, "can", crit, CONSTS["can"], 0), REG.gamma)     # episode step 31
    assert late @ W[0] != pytest.approx(late @ W[1]) and early @ W[0] == pytest.approx(early @ W[1])


def test_deadline_counts_from_episode_start():
    sp = REG.get("can_val_deadline", "validation")
    tr = synth_trace("can", np.random.default_rng(2), 10, True)        # success at branch step 11
    ok0 = sp.channels(tr, CONSTS["can"], t0=0)[:, 1].sum()
    ok_late = sp.channels(tr, CONSTS["can"], t0=sp.success_params["steps"])[:, 1].sum()
    edge_in = sp.channels(tr, CONSTS["can"], t0=sp.success_params["steps"] - 11)[:, 1].sum()
    edge_out = sp.channels(tr, CONSTS["can"], t0=sp.success_params["steps"] - 10)[:, 1].sum()
    assert (ok0, ok_late, edge_in, edge_out) == (1, 0, 1, 0)


def test_criterion_without_channel_raises_and_fit_roles_cannot_resolve_test_criteria():
    specs, crit = resolve(REG, ["can_val_deadline"], "validation")
    with pytest.raises(KeyError):
        reward_matrix(specs, [])                                   # no silent fallback to benchmark success
    for role in ("train", "validation"):
        with pytest.raises(RewardAccessError):
            resolve(REG, ["can_test_tightplace"], role)


def test_square_calibrated_constants_follow_role_rules():
    align = REG.get("square_train_align", "train")
    assert not align.placeholder
    assert align.weights[6] == pytest.approx(0.0601444534084896)
    deadline = REG.get("square_val_deadline", "validation")
    assert not deadline.placeholder
    assert deadline.success_kind == "deadline" and deadline.success_params["steps"] == 215
    with pytest.raises(RewardAccessError):
        REG.get("square_val_deadline", "train")
    assert "square_train_align" in REG.ids("square", "train")
    assert "square_val_deadline" not in REG.ids("square", "train")
    assert "square_val_deadline" in REG.ids("square", "validation")
