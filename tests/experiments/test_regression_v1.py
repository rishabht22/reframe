"""Version 1 seeding with kl_mode='cap' (the dataclass defaults) still reproduces the first update, and the initial
evaluation, of the finished run ppo_can_full_s0_100k, under that run's own configuration (read from its run_start.json:
two torch threads, process backend, 8 workers) with exact equality (real Can simulator, a few CPU-minutes)."""
import dataclasses
import json
from pathlib import Path

import pytest

from reframe.experiments.adapt import AdaptConfig, AdaptRun, _read_jsonl
from reframe.paths import RUNS_ROOT
from reframe.steering.ppo import PPOConfig

REF = RUNS_ROOT / "adapt/ppo_can_full_s0_100k"
pytestmark = pytest.mark.slow


def _reference_config():
    c = dict(json.loads((REF / "run_start.json").read_text())["config"])
    ppo = PPOConfig(**{k: v for k, v in c.pop("ppo").items() if k in {f.name for f in dataclasses.fields(PPOConfig)}})
    return AdaptConfig(ppo=ppo, **{k: v for k, v in c.items() if k in {f.name for f in dataclasses.fields(AdaptConfig)}})


@pytest.mark.skipif(not REF.exists(), reason="reference run missing")
def test_first_update_of_the_finished_run_is_reproduced(tmp_path):
    cfg = _reference_config()
    assert (cfg.torch_threads, cfg.backend, cfg.n_envs) == (2, "proc", 8)
    assert cfg.seed_version == 1 and cfg.ppo.kl_mode == "cap"
    AdaptRun(cfg, tmp_path / "r", log=lambda m: None).run(max_updates=1)
    skip = lambda r: {k: v for k, v in r.items() if not k.startswith("t_") and k != "wall_s"}
    new = [skip(r) for r in _read_jsonl(tmp_path / "r" / "train_log.jsonl")]
    old = [skip(r) for r in _read_jsonl(REF / "train_log.jsonl")][:1]
    # fields added after the reference run was made (D-035 logging) are not compared
    added = {"actor_epochs_used", "kl_epoch_cap_hit", "kl_step_scaled", "kl_interp_alpha"}
    new = [{k: v for k, v in r.items() if k not in added} for r in new]
    assert new == old
    ne = [skip(r) for r in _read_jsonl(tmp_path / "r" / "eval_episodes.jsonl")]
    oe = [skip(r) for r in _read_jsonl(REF / "eval_episodes.jsonl") if r["eval_label"] == "initial"]
    assert ne[:len(oe)] == oe
