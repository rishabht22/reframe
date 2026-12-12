"""End-to-end with the real simulator and released Lift checkpoint (small): reward registry access, exact resume."""
import json

import numpy as np
import pytest
import torch

from reframe.experiments.adapt import AdaptConfig, AdaptRun, RewardedChunkEnv, _read_jsonl, get_reward, make_robomimic_env
from reframe.generators.registry import CHECKPOINTS, CKPT_ROOT
from reframe.steering import PPOConfig

pytestmark = pytest.mark.slow
if not (CKPT_ROOT / CHECKPOINTS["lift_dppo_e5000"][1]).exists():
    pytest.skip("checkpoint missing", allow_module_level=True)


def test_registry_access_and_values():
    from reframe.envs.rewards import RewardAccessError
    with pytest.raises(RewardAccessError):
        get_reward("can_val_a", "train")
    with pytest.raises(RewardAccessError):
        get_reward("can_test_w", "validation")
    with pytest.raises(ValueError):
        get_reward("success_original", "nonexistent")
    env = make_robomimic_env("can", 300, 0.99, 4, "can_train_b", "train")
    env.reset(3)
    tr = env.step_chunk(np.zeros((4, 7)))
    assert tr.steps == 4 and len(tr.rewards) == 4 and all(np.isfinite(tr.rewards))
    assert tr.reward == pytest.approx(sum(0.99 ** i * r for i, r in enumerate(tr.rewards)))
    env2 = make_robomimic_env("can", 300, 0.99, 4, "success_original", "train")
    env2.reset(3)
    assert env2.step_chunk(np.zeros((4, 7))).reward == 0.0


def _cfg(**kw):
    kw.setdefault("backend", "serial")
    return AdaptConfig(ckpt="lift_dppo_e5000", budget_steps=96, n_envs=2, eval_every=40, eval_episodes=2,
                       final_eval_episodes=2, ppo=PPOConfig(decisions_per_update=16, minibatch=8, epochs=2),
                       **kw)


def _strip(rows):
    return [{k: v for k, v in r.items() if not k.startswith("t_") and k != "wall_s"} for r in rows]


def test_lift_resume_reproduces_uninterrupted_run(tmp_path):
    AdaptRun(_cfg(), tmp_path / "a", log=lambda m: None).run()
    r = AdaptRun(_cfg(), tmp_path / "b", log=lambda m: None).run(max_updates=1)
    assert not r["finished"]
    assert AdaptRun(_cfg(), tmp_path / "b", resume=True, log=lambda m: None).run()["finished"]
    for n in ("train_log.jsonl", "eval_summary.jsonl", "eval_episodes.jsonl"):
        assert _strip(_read_jsonl(tmp_path / "a" / n)) == _strip(_read_jsonl(tmp_path / "b" / n)), n
    a = torch.load(tmp_path / "a" / "ckpt.pt", weights_only=False)["ppo"]
    b = torch.load(tmp_path / "b" / "ckpt.pt", weights_only=False)["ppo"]
    assert all(torch.equal(a["actor"][k], b["actor"][k]) for k in a["actor"])
    assert all(torch.equal(a["critic"][k], b["critic"][k]) for k in a["critic"])
    man = json.loads((tmp_path / "a" / "manifest.json").read_text())
    assert man["training_low_level_steps"] >= 96


def test_proc_backend_matches_serial(tmp_path):
    AdaptRun(_cfg(), tmp_path / "s", log=lambda m: None).run()
    AdaptRun(_cfg(backend="proc"), tmp_path / "p", log=lambda m: None).run()
    s = _strip(_read_jsonl(tmp_path / "s" / "train_log.jsonl"))
    p = _strip(_read_jsonl(tmp_path / "p" / "train_log.jsonl"))
    assert [r["steps"] for r in s] == [r["steps"] for r in p]
    assert [r["pg_loss"] for r in s] == [r["pg_loss"] for r in p]
