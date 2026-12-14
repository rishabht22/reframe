"""Learning on a synthetic problem with a known optimum, accounting, seeds, resume, refusal to overwrite."""
import json
import shutil

import numpy as np
import pytest
import torch

from reframe.experiments import adapt
from reframe.experiments.adapt import AdaptConfig, AdaptRun, SeedStreams, _read_jsonl
from reframe.experiments.seeding import SeedStreamsV2
from reframe.steering import PPOConfig
from tests.experiments.toy import ToyGenerator, ToyEnv


def make(tmp_path, name="run", budget=2 * 256 * 6, eval_every=1000, gen_kw=None, ppo_kw=None, final_n=24, eval_late_after=None, eval_every_late=None, **kw):
    ppo = dict(decisions_per_update=256, minibatch=64, epochs=4, target_kl=0.02)
    ppo.update(ppo_kw or {})
    cfg = AdaptConfig(ckpt="toy", budget_steps=budget, n_envs=8, eval_every=eval_every, eval_late_after=eval_late_after, eval_every_late=eval_every_late, eval_episodes=16,
                      final_eval_episodes=final_n, backend="serial", env_factory="tests.experiments.toy:make_env",
                      generator_factory="x:y", ppo=PPOConfig(**ppo), **kw)
    gen = ToyGenerator()
    gen.env_kwargs.update(gen_kw or {})
    return cfg, gen, tmp_path / name


def test_learns_known_optimum(tmp_path):
    cfg, gen, d = make(tmp_path, budget=2 * 256 * 60, eval_every=4096, ppo_kw=dict(target_kl=0.02), final_n=600)
    run = AdaptRun(cfg, d, generator=gen, log=lambda m: None)
    run.run()
    ev = _read_jsonl(d / "eval_summary.jsonl")
    D = 4
    optimum = -D / 2                               # E r at mu* = c(s): -0.5 E||eps||^2
    start, end = ev[0]["mean_return"], ev[-1]["mean_return"]
    assert start < optimum - 1.5                   # untrained: -D/2 - E||c||^2/2
    assert end > optimum - 0.3 and end < optimum + 0.2
    # the learned mean is the known mean-shift optimum mu*(s) = c(s)
    rng = np.random.default_rng(0)
    S = rng.standard_normal((2000, 3))
    c = (S @ ToyEnv().W.T)
    with torch.no_grad():
        mu = run.actor(torch.as_tensor(S, dtype=torch.float32)).numpy()
    assert ((mu - c) ** 2).sum() / (c ** 2).sum() < 0.12
    # distance from the prior at the optimum is E||c||^2/2 and the logged distance is close to it
    tl = _read_jsonl(d / "train_log.jsonl")
    assert tl[-1]["prior_kl_new"] == pytest.approx(0.5 * (c ** 2).sum(1).mean(), rel=0.2)
    # D-012: the mean update KL stays within twice the target
    assert np.mean([r["kl_update"] for r in tl]) < 2 * 0.02
    assert tl[0]["prior_kl_old"] == 0.0 and tl[0]["mu_norm_old"] == 0.0


def test_natgrad_variant_learns(tmp_path):
    cfg, gen, d = make(tmp_path, budget=2 * 256 * 60, ppo_kw=dict(algo="natgrad", target_kl=0.02), final_n=600)
    AdaptRun(cfg, d, generator=gen, log=lambda m: None).run()
    ev = _read_jsonl(d / "eval_summary.jsonl")
    assert ev[-1]["mean_return"] > -2 - 0.6
    assert max(r["kl_update"] for r in _read_jsonl(d / "train_log.jsonl")) <= 0.02 * 1.001


def test_budget_accounting_and_eval_schedule(tmp_path):
    cfg, gen, d = make(tmp_path, budget=3000, eval_every=1000, gen_kw=dict(ep_decisions=3, truncate=True, substeps=3))
    run = AdaptRun(cfg, d, generator=gen, log=lambda m: None)
    run.run()
    tl = _read_jsonl(d / "train_log.jsonl")
    # every decision executes 3 low-level steps (he = 2 but substeps override): steps are counted, not decisions*he
    assert [r["steps_this_update"] for r in tl] == [256 * 3] * len(tl)
    assert run.steps == sum(r["steps_this_update"] for r in tl) == run.decisions * 3
    assert run.steps >= 3000 > run.steps - 256 * 3             # stops right after the first update at/over the budget
    ev = _read_jsonl(d / "eval_summary.jsonl")
    assert ev[0]["train_steps"] == 0 and ev[0]["eval_label"] == "initial"
    assert ev[-1]["eval_label"] == "final" and ev[-1]["n"] == 24 and ev[-1]["train_steps"] == run.steps
    mid = [e["train_steps"] for e in ev[1:-1]]
    # evaluation at the first update end at/above each multiple of 1000: [768, 1536, 2304, 3072]
    assert mid == [1536, 2304]                                  # 1000 -> 1536, 2000 -> 2304 (steps 768 and 3072 skip)
    assert all(e["low_level_steps_eval"] > 0 for e in ev)
    # evaluation never moved the budget counters: workers' own training counters agree
    man = json.loads((d / "manifest.json").read_text())
    assert man["training_low_level_steps"] == run.steps and man["eval_low_level_steps_total"] > 0
    assert len(_read_jsonl(d / "eval_episodes.jsonl")) == sum(e["n"] for e in ev)


def test_seed_streams_shared_across_methods_and_disjoint():
    a, b = SeedStreams(0, "can|r"), SeedStreams(0, "can|r")
    assert a.int_seed("environment", 3, 4) == b.int_seed("environment", 3, 4)
    assert a.int_seed("environment", 3, 4) != SeedStreams(1, "can|r").int_seed("environment", 3, 4)
    assert a.int_seed("environment", 3, 4) != SeedStreams(0, "lift|r").int_seed("environment", 3, 4)
    names = adapt.STREAM_NAMES
    assert len({a.int_seed(n, 0) for n in names}) == len(names)
    tr = {a.int_seed("environment", s, n) for s in range(16) for n in range(500)}
    ev = {a.int_seed("evaluation", e, 0) for e in range(100)}
    assert not (tr & ev)
    assert torch.equal(a.torch_gen("minibatch").get_state(), b.torch_gen("minibatch").get_state())


def test_method_does_not_change_environment_or_eval_streams(tmp_path):
    cfg1, gen, d1 = make(tmp_path, "m1", method="full_mean")
    cfg2, _, d2 = make(tmp_path, "m2", method="other")
    r1, r2 = AdaptRun(cfg1, d1, generator=gen, log=lambda m: None), AdaptRun(cfg2, d2, generator=gen, log=lambda m: None)
    assert r1.streams.entropy == r2.streams.entropy


def _strip(rows):
    return [{k: v for k, v in r.items() if not k.startswith("t_") and k != "wall_s"} for r in rows]


def test_resume_reproduces_uninterrupted_run_exactly(tmp_path):
    kw = dict(budget=2 * 256 * 6, eval_every=1000, gen_kw=dict(ep_decisions=3, truncate=True))
    cfg, gen, d_full = make(tmp_path, "full", **kw)
    AdaptRun(cfg, d_full, generator=gen, log=lambda m: None).run()
    cfg, gen, d_int = make(tmp_path, "int", **kw)
    r = AdaptRun(cfg, d_int, generator=gen, log=lambda m: None).run(max_updates=2)
    assert not r["finished"] and r["updates"] == 2
    # junk written after the last checkpoint (crash between log write and checkpoint) must be discarded on resume
    with open(d_int / "train_log.jsonl", "a") as f:
        f.write(json.dumps(dict(update=3, steps=999999)) + "\n")
    cfg, gen, _ = make(tmp_path, "int", **kw)
    r = AdaptRun(cfg, d_int, resume=True, generator=gen, log=lambda m: None).run()
    assert r["finished"]
    for name in ("train_log.jsonl", "eval_summary.jsonl", "eval_episodes.jsonl"):
        assert _strip(_read_jsonl(d_full / name)) == _strip(_read_jsonl(d_int / name)), name
    a = torch.load(d_full / "ckpt.pt", weights_only=False)
    b = torch.load(d_int / "ckpt.pt", weights_only=False)
    for part in ("actor", "critic"):
        for k in a["ppo"][part]:
            assert torch.equal(a["ppo"][part][k], b["ppo"][part][k]), (part, k)
    assert torch.equal(a["noise_gen"], b["noise_gen"]) and a["steps"] == b["steps"]


def test_refuses_to_overwrite_and_unsafe_resume(tmp_path, monkeypatch):
    cfg, gen, d = make(tmp_path, "r")
    AdaptRun(cfg, d, generator=gen, log=lambda m: None).run(max_updates=1)
    with pytest.raises(FileExistsError):
        AdaptRun(cfg, d, generator=gen, log=lambda m: None)
    cfg2, gen2, _ = make(tmp_path, "r", seed=1)
    with pytest.raises(RuntimeError, match="config hash"):
        AdaptRun(cfg2, d, resume=True, generator=gen2, log=lambda m: None).run()
    monkeypatch.setattr(adapt, "source_hashes", lambda: {"reframe/x.py": "0"})
    with pytest.raises(RuntimeError, match="source changed"):
        AdaptRun(cfg, d, resume=True, generator=gen, log=lambda m: None).run()
    with pytest.raises(FileNotFoundError):
        AdaptRun(cfg, tmp_path / "nothing", resume=True, generator=gen, log=lambda m: None)


def test_rollout_stores_true_discount_and_truncation_semantics(tmp_path):
    cfg, gen, d = make(tmp_path, "ro", gen_kw=dict(ep_decisions=2, truncate=True, substeps=3))
    run = AdaptRun(cfg, d, generator=gen, log=lambda m: None)
    run.run(max_updates=0)                       # opens envs, evaluates, checkpoints
    run._open_envs()
    init = {s: run._reset_slot(s) for s in range(run.N)}
    for s, o in run.vec.call("reset", init).items():
        run.slot_obs[s] = o
    buf, info = run._rollout()
    assert np.allclose(buf["disc"], 0.99 ** 3)
    assert (buf["term"] == 0).all()                                         # time-limit ends are never terminal
    assert (buf["done"][1::2] == 1).all() and (buf["done"][0::2] == 0).all()   # 2-decision episodes
    # the stored next-obs of a finished chunk is the FINAL observation (s + 0.1 t), not the reset observation
    s0 = buf["obs"][0, 0]                                                    # obs at t=0 is s; final obs is s + 0.2
    assert np.allclose(buf["nobs"][1, 0], s0 + 0.2, atol=1e-5)
    assert not np.allclose(buf["nobs"][1, 0], buf["obs"][2, 0])
    assert info["steps"] == 256 * 3


def test_late_evaluation_schedule(tmp_path):
    cfg, gen, d = make(tmp_path, "late", eval_every=1000, eval_late_after=4000, eval_every_late=2500)
    run = AdaptRun(cfg, d, generator=gen, log=lambda m: None)
    assert [run._next_eval(s) for s in (0, 999, 1000, 3999, 4000, 4100, 5000, 7500)] == [1000, 1000, 2000, 4000, 5000, 5000, 7500, 10000]


@pytest.mark.parametrize("version,mode", [(2, "cap"), (2, "target"), (1, "target")])
def test_resume_exact_with_seed_version_and_kl_mode(tmp_path, version, mode):
    kw = dict(budget=2 * 256 * 5, eval_every=1000, gen_kw=dict(ep_decisions=3, truncate=True), seed_version=version,
              ppo_kw=dict(kl_mode=mode, target_kl=0.01))
    cfg, gen, d_full = make(tmp_path, "full", **kw)
    AdaptRun(cfg, d_full, generator=gen, log=lambda m: None).run()
    cfg, gen, d_int = make(tmp_path, "int", **kw)
    AdaptRun(cfg, d_int, generator=gen, log=lambda m: None).run(max_updates=2)
    cfg, gen, _ = make(tmp_path, "int", **kw)
    AdaptRun(cfg, d_int, resume=True, generator=gen, log=lambda m: None).run()
    for name in ("train_log.jsonl", "eval_summary.jsonl", "eval_episodes.jsonl"):
        assert _strip(_read_jsonl(d_full / name)) == _strip(_read_jsonl(d_int / name)), name
    a = torch.load(d_full / "ckpt.pt", weights_only=False)["ppo"]
    b = torch.load(d_int / "ckpt.pt", weights_only=False)["ppo"]
    assert all(torch.equal(a["actor"][k], b["actor"][k]) for k in a["actor"])
    man = json.loads((d_full / "run_start.json").read_text())
    assert man["seeds"]["version"] == version and man["config"]["seed_version"] == version
    assert man["reset_seed_check"]["n_eval_seeds"] == 24
    if mode == "target":
        kls = [r["kl_update"] for r in _read_jsonl(d_full / "train_log.jsonl")]
        assert all(abs(k - 0.01) / 0.01 < 0.12 for k in kls), kls


def test_seed_versions_give_different_but_method_independent_streams(tmp_path):
    c1, g, d1 = make(tmp_path, "v1", seed_version=1)
    c2, _, d2 = make(tmp_path, "v2", seed_version=2)
    r1, r2 = AdaptRun(c1, d1, generator=g, log=lambda m: None), AdaptRun(c2, d2, generator=g, log=lambda m: None)
    assert r1.streams.manifest()["version"] == 1 and r2.streams.manifest()["version"] == 2
    # v2 packs (slot, episode) so a SeedSequence spawn-key collision cannot repeat a reset.
    assert r1.streams.int_seed("environment", 0, 0) != r2.streams.int_seed("environment", 0, 0)
    assert r2.streams.int_seed("environment", 0, 0) == SeedStreamsV2(r2.streams.seed, r2.streams.target_id).int_seed("environment", 0, 0)
    assert not torch.equal(r1.noise_gen.randn(4, 4), r2.noise_gen.randn(4, 4))
    with pytest.raises(ValueError):
        AdaptRun(make(tmp_path, "v3", seed_version=3)[0], tmp_path / "v3", generator=g, log=lambda m: None)
