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
        assert len(val) == {"lift": 1, "can": 2, "square": 1}[task]   # square deadline is a placeholder (not enumerated)
        with pytest.raises(RewardAccessError):
            REG.get(val[0], "train")
        assert REG.get(val[0], "validation").split == "validation"
        assert all(REG.get(i, "train").split == "train" for i in REG.ids(task, "train"))


def test_enumeration_is_role_filtered():
    for role in ("train", "validation"):
        for task in ("lift", "can", "square"):
            assert all(REG.get(i, role).split != "test" for i in REG.ids(task, role))
    assert len(REG.ids("can", "train")) == 5 and len(REG.ids("can", "validation")) == 7


def test_unknown_role_rejected():
    with pytest.raises(ValueError):
        REG.get("can_train_a", "root")


def _trace(T=6, succ_at=4, xy=(0.0, 0.0)):
    s = np.zeros(T); s[succ_at:] = 1
    pos = np.zeros((T, 3), dtype=np.float32); pos[:, :2] = xy; pos[:, 2] = 0.8
    return dict(prog=-np.linspace(1, 0.5, T).astype(np.float32), prog0=np.float32(-1.2), success=s.astype(np.float32),
                effort=np.full(T, 0.5, dtype=np.float32), obj_pos=pos, target_pos=np.zeros((T, 3), dtype=np.float32),
                obj_pos0=pos[0], eef_pos0=np.zeros(3, dtype=np.float32), eef_pos=np.zeros((T, 3), dtype=np.float32),
                clearance=np.zeros(T, dtype=np.float32), obj_quat=np.tile([1.0, 0, 0, 0], (T, 1)).astype(np.float32))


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


def test_span_tags():
    tag = lambda i: REG._specs[i].span
    assert tag("can_val_a") == "in" and tag("can_test_w") == "in" and tag("can_train_a") == "in"
    assert tag("can_val_deadline") == "out" and tag("can_test_tightplace") == "out"
    assert tag("can_train_clear") == "in"          # a training objective is trivially in its own span
    assert tag("square_val_deadline") == "out" and tag("square_test_tightinsert") == "out" and tag("square_test_w") == "in"
    from reframe.envs.rewards import RewardSpec, span_tag
    tr = [REG._specs[i] for i in ("can_train_a", "can_train_b", "can_train_c")]
    # the p.17 held-out weights are the combination (-2.5, 1.5, 2): in span; adding a clearance weight leaves the span
    mk = lambda w, **k: RewardSpec("x", "can", "test", tuple(w) + (0.0,) * (7 - len(w)), **k)
    assert span_tag(mk([1, 1, 0.15, 0.02]), tr) == "in"
    assert span_tag(mk([1, 1, 0.15, 0.02, 0.5]), tr) == "out"
    assert span_tag(mk([1, 2, 0, 0]), tr) == "out"
    assert span_tag(mk([1, 1, 0, 0], success_kind="deadline", success_params={"steps": 10}), tr) == "out"


def test_extra_channels_formulas():
    from reframe.envs.rewards import extra_channels
    T = 3
    tcfg = dict(progress=dict(dist_scale=0.5), extras=dict(h0=0.1, near_radius=0.1))
    obj = np.array([[0.1, 0, 0.8], [0.2, 0, 0.8], [0.2, 0.0, 0.8]], dtype=np.float32)
    tr = dict(success=np.zeros(T), obj_pos0=np.array([0.0, 0, 0.8], dtype=np.float32), obj_pos=obj, clearance=np.array([0.0, 0.05, 0.2]),
              eef_pos0=np.zeros(3, dtype=np.float32), eef_pos=np.array([[0.1, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0]], dtype=np.float32),
              obj_quat=np.tile([np.cos(0.25), np.sin(0.25), 0, 0], (T, 1)).astype(np.float32), target_pos=np.tile([0.2, 0, 0.8], (T, 1)).astype(np.float32))
    c = extra_channels("can", tr, tcfg)
    np.testing.assert_allclose(c[:, 0], [0.1 * 1.0 / 0.5, 0.1 * 0.5 / 0.5, 0.0], atol=1e-6)    # moved 0.1 at heights 0, 0.05, 0.2
    np.testing.assert_allclose(c[:, 1], [0.2, 0.0, 0.2], atol=1e-6)
    tilt = 0.5
    np.testing.assert_allclose(c[1:, 2], tilt / (np.pi / 2) * np.array([1.0, 1.0]), atol=1e-5)


def test_too_many_weights_rejected():
    import yaml
    cfg = yaml.safe_load(open("configs/rewards/registry.yaml"))
    cfg["tasks"]["can"]["rewards"][0]["weights"] = [1, 1, 0, 0, 0, 0, 0, 5.0]
    with pytest.raises(ValueError):
        Registry(cfg, "x")
