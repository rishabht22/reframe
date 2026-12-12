"""PDF p.13 'Source and target isolation': test reward IDs are unreachable from train/validation roles."""
import numpy as np
import pytest

from reframe.envs.rewards import Registry, RewardAccessError

REG = Registry.load()


def test_roles_and_splits():
    for task in ("lift", "can", "square"):
        tests = REG.ids(task, "test", splits=["test"])
        assert len(tests) == 2
        for rid in tests:
            for role in ("train", "validation"):
                with pytest.raises(RewardAccessError):
                    REG.get(rid, role)
            assert REG.get(rid, "test").split == "test"
            assert REG.get(rid, "feasibility").split == "test"
        val = REG.ids(task, "validation", splits=["validation"])
        assert len(val) == 1
        with pytest.raises(RewardAccessError):
            REG.get(val[0], "train")
        assert REG.get(val[0], "validation").split == "validation"
        assert all(REG.get(i, "train").split == "train" for i in REG.ids(task, "train"))


def test_enumeration_is_role_filtered():
    for role in ("train", "validation"):
        for task in ("lift", "can", "square"):
            assert all(REG.get(i, role).split != "test" for i in REG.ids(task, role))
    assert len(REG.ids("can", "train")) == 3 and len(REG.ids("can", "validation")) == 4


def test_unknown_role_rejected():
    with pytest.raises(ValueError):
        REG.get("can_train_a", "root")


def _trace(T=6, succ_at=4, xy=(0.0, 0.0)):
    s = np.zeros(T); s[succ_at:] = 1
    pos = np.zeros((T, 3), dtype=np.float32); pos[:, :2] = xy; pos[:, 2] = 0.8
    return dict(prog=-np.linspace(1, 0.5, T).astype(np.float32), prog0=np.float32(-1.2), success=s.astype(np.float32),
                effort=np.full(T, 0.5, dtype=np.float32), obj_pos=pos, target_pos=np.zeros((T, 3), dtype=np.float32))


def test_reward_formula_first_success_only_and_discount():
    tr = _trace()
    spec = REG.get("can_test_w", "test")   # (1, 1, 0.15, 0.02)
    r = spec.step_rewards(tr, {"region_half": [0.1, 0.1], "floor": 0.8})
    prog = np.concatenate([[-1.2], tr["prog"]])
    exp = np.diff(prog) - 0.15 * 0.5 - 0.02
    exp[4] += 1.0                       # bonus only at the first success step (index 4), not at 5
    np.testing.assert_allclose(r, exp, atol=1e-6)
    g = 0.99
    assert spec.discounted_return(tr, g, {}) == pytest.approx(float(exp @ g ** np.arange(6)))


def test_tight_criterion_uses_pose_at_first_success():
    consts = {"region_half": [0.10, 0.10], "floor": 0.8}
    tight = REG.get("can_test_tightplace", "test")        # shrink 0.5 -> half extent 0.05
    inside = tight.channels(_trace(xy=(0.04, 0.0)), consts)[:, 1]
    outside = tight.channels(_trace(xy=(0.08, 0.0)), consts)[:, 1]
    assert inside.sum() == 1 and inside[4] == 1
    assert outside.sum() == 0
    bench = REG.get("can_test_w", "test").channels(_trace(xy=(0.08, 0.0)), consts)[:, 1]
    assert bench.sum() == 1
