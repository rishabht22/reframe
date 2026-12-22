"""D-035: KL-matched actor updates (kl_mode='target') and the unchanged old mode ('cap')."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from reframe.steering import PPO, PPOConfig, build_networks, gaussian_logp
from tests.steering.golden_update import run


def test_cap_mode_is_bit_identical_to_before():
    gold = json.loads((Path(__file__).parent / "golden_cap_update.json").read_text())
    for k in (8, 28):
        st, ha, hc = run(k)                               # default kl_mode is "cap"
        g = gold[str(k)]
        if ha == g["actor"] and hc == g["critic"]:      # same CPU kernels as the recorded run: bit-identical
            for key, v in g["stats"].items():
                assert st[key] == v, key
            continue
        for key, v in g["stats"].items():                # another CPU: rounding differs (4e-6 relative on 2026-12-22)
            if isinstance(v, float):
                assert st[key] == pytest.approx(v, rel=1e-4, abs=1e-8), key
            else:
                assert st[key] == v, key


@pytest.mark.parametrize("k", [8, 28])
@pytest.mark.parametrize("target", [0.01, 0.003])
def test_target_reached_for_k8_and_k28(k, target):
    st, _, _ = _run_target(k, target)
    assert st["kl_update"] == pytest.approx(target, rel=0.11) and not st["kl_epoch_cap_hit"]
    assert st["kl_update"] <= target * 1.1 + 1e-12
    assert st["n_actor_steps"] >= 1 and st["actor_epochs_used"] <= 20


def _run_target(k, target, **kw):
    torch.manual_seed(0)
    cfg = PPOConfig(kl_mode="target", target_kl=target, **kw)
    actor, critic = build_networks(10, k, 3, cfg.actor_hidden, cfg.critic_hidden)
    ppo = PPO(actor, critic, cfg, torch.Generator().manual_seed(5))
    g = torch.Generator().manual_seed(1)
    B = 1024
    obs, y = torch.randn(B, 10, generator=g), torch.randn(B, k, generator=g)
    adv = torch.randn(B, generator=g) + 0.5 * y[:, 0] + 0.3 * obs[:, 1]
    lo = gaussian_logp(y, actor(obs), actor.std_log()).detach()
    st = ppo.update(obs, y, lo, adv, torch.randn(B, generator=g))
    return st, actor, critic


def test_overshoot_is_scaled_back_and_reported():
    st, _, _ = _run_target(8, 0.01, lr=3e-2)               # a large step overshoots within one minibatch
    assert st["kl_step_scaled"] and 0 < st["kl_interp_alpha"] < 1
    assert st["kl_update"] == pytest.approx(0.01, rel=0.02)


def test_epoch_cap_flag_when_target_unreachable():
    st, _, _ = _run_target(8, 5.0, max_actor_epochs=3)
    assert st["kl_epoch_cap_hit"] and st["actor_epochs_used"] == 3 and st["kl_update"] < 5.0


def test_critic_is_unaffected_by_the_actors_stop():
    _, _, c1 = _run_target(8, 0.0005)                      # actor stops after a few steps
    _, _, c2 = _run_target(8, 0.05)                        # actor runs many more steps
    assert all(torch.equal(a, b) for a, b in zip(c1.parameters(), c2.parameters()))
    # and the critic keeps its own `epochs` epochs: 4 epochs x 4 minibatches of 256 steps in both
    st1, _, _ = _run_target(8, 0.0005)
    assert st1["n_actor_steps"] < 16 and st1["actor_epochs_used"] >= 4
