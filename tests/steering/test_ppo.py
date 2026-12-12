"""PDF p.13 row 'PPO likelihood' and chunk discounting / GAE against manual traces."""
import numpy as np
import pytest
import torch

from reframe.steering import (LatentSteering, MeanActor, PPO, PPOConfig, ValueCritic, build_networks, compute_gae,
                              gaussian_logp, kl_gauss, ppo_policy_loss)


# ---------------------------------------------------------------- likelihood
def test_ratio_is_one_before_update_and_score_by_hand():
    torch.manual_seed(0)
    actor = MeanActor(3, 1, hidden=(), learn_std=True)   # linear: mu = w.s + b
    with torch.no_grad():
        actor.net[0].weight.copy_(torch.tensor([[0.5, -1.0, 2.0]])); actor.net[0].bias.fill_(0.25)
        actor.log_std.fill_(np.log(2.0))
    s = torch.tensor([[1.0, 2.0, -1.0], [0.0, 1.0, 1.0]])
    y = torch.tensor([[0.3], [-1.0]])
    mu = actor(s)
    assert torch.allclose(mu, torch.tensor([[0.5 - 2 - 2 + 0.25], [-1 + 2 + 0.25]]))
    logp = gaussian_logp(y, mu, actor.std_log())
    hand = -0.5 * ((y - mu) / 2.0) ** 2 - np.log(2.0) - 0.5 * np.log(2 * np.pi)
    assert torch.allclose(logp, hand.squeeze(-1), atol=1e-6)
    # ratio one at the old policy, any batch composition
    logp_old = logp.detach()
    loss, ratio = ppo_policy_loss(gaussian_logp(y, actor(s), actor.std_log()), logp_old, torch.tensor([1.0, -2.0]), 0.2)
    assert torch.allclose(ratio, torch.ones(2), atol=1e-7)
    # score by hand: d logp / d w = (y - mu)/sigma^2 * s ; d/db = (y-mu)/sigma^2 ; d/d log_std = (y-mu)^2/sigma^2 - 1
    g = torch.autograd.grad(logp.sum(), [actor.net[0].weight, actor.net[0].bias, actor.log_std])
    r = (y - mu) / 4.0
    assert torch.allclose(g[0], (r * s).sum(0, keepdim=True), atol=1e-6)
    assert torch.allclose(g[1], r.sum(0), atol=1e-6)
    assert torch.allclose(g[2], (((y - mu) ** 2) / 4.0 - 1).sum(0), atol=1e-6)
    # sign: with positive advantage the loss gradient moves mu toward y
    adv = torch.tensor([1.0, 1.0])
    loss, _ = ppo_policy_loss(gaussian_logp(y, actor(s), actor.std_log()), logp_old, adv, 0.2)
    gw = torch.autograd.grad(loss, actor.net[0].bias)[0]
    assert (gw * (y - mu).sum()).item() < 0


def test_gradient_matches_finite_differences_float64():
    torch.manual_seed(1)
    actor = MeanActor(4, 3, hidden=(6,), learn_std=True).double()
    for p in actor.parameters():
        p.data.add_(0.3 * torch.randn_like(p))      # leave the zero point so every parameter has a gradient
    s, y = torch.randn(32, 4).double(), torch.randn(32, 3).double()
    adv = torch.randn(32).double()
    logp_old = gaussian_logp(y, actor(s) + 0.1, actor.std_log()).detach()   # ratio != 1, some clipped

    def loss_fn():
        return ppo_policy_loss(gaussian_logp(y, actor(s), actor.std_log()), logp_old, adv, 0.2)[0]

    ratio = ppo_policy_loss(gaussian_logp(y, actor(s), actor.std_log()), logp_old, adv, 0.2)[1]
    assert ((ratio - 1).abs() > 0.2).any() and ((ratio - 1).abs() < 0.2).any()
    params = list(actor.parameters())
    grads = torch.autograd.grad(loss_fn(), params)
    h = 1e-6
    for p, g in zip(params, grads):
        flat = p.data.view(-1)
        for i in np.random.default_rng(0).choice(flat.numel(), min(6, flat.numel()), replace=False):
            old = flat[i].item()
            flat[i] = old + h; lp = loss_fn().item()
            flat[i] = old - h; lm = loss_fn().item()
            flat[i] = old
            assert (lp - lm) / (2 * h) == pytest.approx(g.view(-1)[i].item(), abs=1e-6, rel=1e-5)


def test_no_gradient_through_frozen_model():
    from tests.experiments.toy import ToyGenerator
    from reframe.transforms import random_nonlinear_map
    T = random_nonlinear_map(4, seed=1)
    st = LatentSteering(torch.eye(4), T)
    assert all(not p.requires_grad for p in T.parameters())
    actor, _ = build_networks(3, 4, 0)
    obs = torch.randn(16, 3)
    mu = actor(obs)
    z, y = st.compose(mu, actor.std_log(), torch.randn(16, 4))
    x = st.native(z)
    assert not x.requires_grad                       # nothing flows from the actions back to the actor
    gen = ToyGenerator()
    assert not gen.decode(obs, x).requires_grad
    # the PPO loss uses only stored y: backward reaches the actor and nothing else
    loss, _ = ppo_policy_loss(gaussian_logp(y.detach(), mu, actor.std_log()), torch.zeros(16), torch.randn(16), 0.2)
    loss.backward()
    assert all(p.grad is None for p in T.parameters())
    assert actor.net[-1].weight.grad is not None


def test_real_generator_is_frozen():
    from reframe.generators import load_generator
    from reframe.generators.registry import CKPT_ROOT, CHECKPOINTS
    if not (CKPT_ROOT / CHECKPOINTS["lift_dppo_e5000"][1]).exists():
        pytest.skip("checkpoint missing")
    gen = load_generator("lift_dppo_e5000")
    assert all(not p.requires_grad for p in gen.parameters())
    x = torch.randn(2, 28, requires_grad=True)
    out = gen.decode(torch.zeros(2, 19), x)
    assert not out.requires_grad and all(p.grad is None for p in gen.parameters())


# ---------------------------------------------------------------- chunk discounting and GAE
def manual_gae(R, g, term, done, v, nv, lam):
    T = len(R)
    A = [0.0] * T
    nxt = 0.0
    for t in reversed(range(T)):
        delta = R[t] + g[t] * (0 if term[t] else 1) * nv[t] - v[t]
        nxt = delta + g[t] * lam * (0 if done[t] else 1) * nxt
        A[t] = nxt
    return np.array(A)


def test_chunk_discount_gae_against_manual_trace():
    gamma, lam = 0.99, 0.95
    # one slot: chunks of 4, 4, 2 (success terminates mid-chunk, m=2) | next episode: 4, 4 (truncated, m=4) | 4 (running)
    m = np.array([4, 4, 2, 4, 4, 4])
    R = np.array([0.0, 0.0, 1 * gamma ** 1 + 0, 0.0, 0.0, 0.0])      # success reward at the 2nd executed step of chunk 3
    g = gamma ** m
    term = np.array([0, 0, 1, 0, 0, 0.0])
    done = np.array([0, 0, 1, 0, 1, 0.0])                            # chunk 5 ends by time-limit truncation
    v = np.array([0.30, 0.35, 0.60, 0.20, 0.25, 0.40])
    nv = np.array([0.35, 0.60, 123.0, 0.25, 0.90, 0.5])              # 123: must be ignored (terminal); 0.90 = V(final obs)
    adv, ret = compute_gae(R[:, None], g[:, None], term[:, None], done[:, None], v[:, None], nv[:, None], lam)
    exp = manual_gae(R, g, term, done, v, nv, lam)
    assert np.allclose(adv[:, 0], exp)
    # explicit spot checks
    d3 = R[2] - v[2]                                                  # terminal: no bootstrap (nv ignored)
    assert adv[2, 0] == pytest.approx(d3)
    d5 = 0 + g[4] * 0.90 - 0.25                                       # truncation: BOOTSTRAPS from V(final obs)
    assert adv[4, 0] == pytest.approx(d5)
    d2 = 0 + g[1] * 0.60 - 0.35
    assert adv[1, 0] == pytest.approx(d2 + g[1] * lam * adv[2, 0])
    assert g[2] == pytest.approx(gamma ** 2)                          # true executed steps, not H
    assert adv[3, 0] == pytest.approx((g[3] * 0.25 - 0.20) + g[3] * lam * adv[4, 0])   # trace continues inside the episode
    assert adv[5, 0] == pytest.approx(g[5] * 0.5 - 0.40)              # rollout end: bootstrap, no trace beyond
    assert np.allclose(ret[:, 0], adv[:, 0] + v)


def test_traces_do_not_cross_slots_or_episode_ends():
    rng = np.random.default_rng(0)
    T, N = 7, 3
    R, v, nv = rng.random((T, N)), rng.random((T, N)), rng.random((T, N))
    g = 0.99 ** rng.integers(1, 5, (T, N))
    done = (rng.random((T, N)) < 0.3).astype(float)
    term = done * (rng.random((T, N)) < 0.5)
    adv, _ = compute_gae(R, g, term, done, v, nv, 0.9)
    for s in range(N):
        assert np.allclose(adv[:, s], manual_gae(R[:, s], g[:, s], term[:, s], done[:, s], v[:, s], nv[:, s], 0.9))


def test_rewarded_chunk_env_matches_manual_trace():
    from reframe.envs.robomimic_lowdim import StepResult
    from reframe.experiments.adapt import RewardedChunkEnv

    class Scripted:
        def __init__(self, success_at, max_steps):
            self.success_at, self.max_steps, self.t, self.done = success_at, max_steps, 0, True
        def reset(self, seed=None):
            self.t, self.done = 0, False
            return np.zeros(3)
        def step(self, a):
            assert not self.done
            self.t += 1
            succ = self.success_at is not None and self.t >= self.success_at
            self.done = succ or self.t >= self.max_steps
            return StepResult(np.full(3, float(self.t)), 0.0, succ, (not succ) and self.t >= self.max_steps, succ)

    g = 0.9
    chunk = np.zeros((4, 7))
    e = RewardedChunkEnv(Scripted(6, 100), dict(id="success_original", role="train"), g, 4)
    e.reset(0)
    t1 = e.step_chunk(chunk)
    assert (t1.steps, t1.discount, t1.reward, t1.done) == (4, pytest.approx(g ** 4), 0.0, False)
    t2 = e.step_chunk(chunk)                           # success at executed step 2 of this chunk -> mid-chunk termination
    assert t2.steps == 2 and t2.terminated and not t2.truncated and t2.success
    assert t2.discount == pytest.approx(g ** 2) and t2.reward == pytest.approx(g ** 1 * 1.0)
    assert e.train_steps == 6
    e2 = RewardedChunkEnv(Scripted(None, 6), dict(id="success_original", role="train"), g, 4)
    e2.reset(0); e2.step_chunk(chunk)
    t = e2.step_chunk(chunk)                           # time limit at step 6 -> truncated, 2 steps executed
    assert t.truncated and not t.terminated and t.steps == 2 and t.discount == pytest.approx(g ** 2)


# ---------------------------------------------------------------- natural gradient
def test_natgrad_step_is_exact_local_kl_step_for_linear_actor():
    torch.manual_seed(0)
    ds, k, B = 3, 2, 400
    cfg = PPOConfig(algo="natgrad", target_kl=0.01, cg_iters=50, cg_damping=0.0, actor_hidden=(), critic_hidden=(8,))
    actor = MeanActor(ds, k, hidden=())
    critic = ValueCritic(ds, (8,))
    ppo = PPO(actor, critic, cfg, torch.Generator().manual_seed(0))
    obs = torch.randn(B, ds)
    y = torch.randn(B, k)
    adv = torch.randn(B)
    logp_old = gaussian_logp(y, actor(obs), actor.std_log()).detach()
    st = ppo.update(obs, y, logp_old, adv, torch.zeros(B))
    # analytic natural gradient: mu = Phi theta with Phi = [s, 1], F = E[phi phi^T] (x) I_k, g = E[A (y-mu) phi]
    phi = torch.cat([obs, torch.ones(B, 1)], 1).double()
    an = (adv.double() - adv.double().mean()) / (adv.double().std() + 1e-8)
    g = (an[:, None, None] * y.double()[:, :, None] * phi[:, None, :]).mean(0)         # [k, ds+1]
    F = phi.T @ phi / B
    nat = g @ torch.linalg.inv(F)                                                      # F^{-1} g per output row
    shs = (nat @ F * nat).sum()
    beta = torch.sqrt(2 * 0.01 / shs)
    theta = torch.cat([actor.net[0].weight, actor.net[0].bias[:, None]], 1).double()
    assert torch.allclose(theta, beta * nat, atol=1e-4, rtol=1e-3)
    assert st["kl_update"] == pytest.approx(0.01, rel=1e-3) and st["ng_accepted"]
    assert st["prior_kl_new"] == pytest.approx(st["kl_update"], rel=1e-4)   # old policy was the prior


def test_ppo_early_stop_on_kl():
    torch.manual_seed(0)
    cfg = PPOConfig(target_kl=1e-4, lr=1e-2, actor_hidden=(16,), critic_hidden=(8,))
    actor, critic = build_networks(3, 2, 0, (16,), (8,))
    ppo = PPO(actor, critic, cfg, torch.Generator().manual_seed(0))
    B = 512
    obs, y = torch.randn(B, 3), torch.randn(B, 2)
    st = ppo.update(obs, y, gaussian_logp(y, actor(obs), actor.std_log()).detach(), obs[:, 0] + y[:, 0], torch.zeros(B))
    assert st["kl_stopped_early"] and st["n_actor_steps"] < cfg.epochs * (B // cfg.minibatch)
    assert st["kl_update"] > 1.5e-4
