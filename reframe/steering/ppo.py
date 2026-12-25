"""Mean-shift PPO with per-chunk discounting (PDF p.8, p.17) and an exact local-KL (natural-gradient) variant.

Chunk-level MDP.  One decision = one latent sample = one action chunk of which m low-level actions are executed
(m = he, or fewer if the episode ends inside the chunk).  The decision's reward is R = sum_{i<m} gamma^i r_i and
its discount is gamma^m with m the TRUE number of executed steps.  Generalised advantage estimation:

    delta_t = R_t + gamma^{m_t} (1 - terminated_t) V(s'_t) - V(s_t)
    A_t     = delta_t + gamma^{m_t} lambda (1 - done_t) A_{t+1}

``terminated`` (task success: a real absorbing state) masks the bootstrap; ``truncated`` (time limit) does NOT: it
bootstraps from V of the final observation s'_t (stored separately from the reset observation of the next episode),
but the advantage trace is cut at every episode end (``done`` = terminated or truncated).  At the end of a rollout
the trace is cut and the value of the last next-observation is bootstrapped.

KL control (precise statement).  Policy changes are measured by the EXACT per-state KL(pi_old || pi_new) of the
Gaussian family (for unit covariance this is ||mu_new - mu_old||^2 / 2) averaged over the whole rollout batch.  The
algorithm EARLY-STOPS the actor: after every minibatch step the batch-mean KL is recomputed, and once it exceeds
``kl_stop_factor * target_kl`` (default 1.5 * 0.01) all remaining actor steps of the update are skipped (the step
that crossed the threshold is kept, as in common PPO implementations, so the final KL can overshoot the threshold
by one step).  There is NO KL penalty term.  The critic keeps training for all epochs.  Actor and critic are
separate networks with separate Adam optimisers (same lr) and separate gradient-norm clipping (0.5).

Natural-gradient variant (``algo="natgrad"``, D-010).  One trust-region step per update on the unclipped surrogate
E[ratio * A]: g = grad surrogate, x = F^{-1} g by conjugate gradients with exact Fisher-vector products
(F = Hessian of the batch-mean KL at the current parameters = E_s[J^T J] for the mean-shift Gaussian), step
beta x with beta = sqrt(2 delta / x^T F x) so the quadratic KL model equals delta = target_kl, followed by a
backtracking line search on the exact KL (<= delta) and on surrogate improvement.  The critic is trained exactly as
in PPO.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np
import torch
from torch import nn

from .policy import gaussian_logp, kl_gauss, kl_to_prior


@dataclass
class PPOConfig:
    algo: str = "ppo"                 # "ppo" | "natgrad"
    gamma: float = 0.99               # per low-level step
    gae_lambda: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    decisions_per_update: int = 2048
    minibatch: int = 256
    epochs: int = 4
    max_grad_norm: float = 0.5
    target_kl: float = 0.01
    kl_stop_factor: float = 1.5
    norm_adv: bool = True             # normalise advantages over the whole rollout batch
    ent_coef: float = 0.0             # only matters with learned covariance
    actor_hidden: tuple = (128, 128)
    critic_hidden: tuple = (256, 256)
    learn_std: bool = False           # D-010 option; default is the fixed unit covariance
    init_log_std: float = 0.0
    cg_iters: int = 20
    cg_damping: float = 1e-3
    ls_steps: int = 12
    # KL handling of the actor update.  "cap" (the behaviour of every run before D-035): early-stop after the minibatch step that
    # exceeds kl_stop_factor * target_kl, at most `epochs` epochs.  "target" (D-035): take minibatch steps until the batch-mean
    # KL(old||new) reaches target_kl, at most `max_actor_epochs` epochs; a last step that overshoots by more than
    # `kl_overshoot` is scaled back by interpolating the actor parameters so that KL == target_kl.  The critic always
    # trains for exactly `epochs` epochs and never stops with the actor.
    kl_mode: str = "cap"
    max_actor_epochs: int = 20
    kl_overshoot: float = 0.10
    # Price of the noise (phase three): the learner maximises success - prior_price * KL(noise of the controller || N(0, I)).  The caller subtracts
    # the KL already paid at each decision from the rewards; here its direct gradient enters the loss, in units of the normalised advantage.
    prior_price: float = 0.0


def compute_gae(rewards, discounts, terminated, done, values, next_values, lam):
    """Arrays of shape [T, N] (T rounds, N parallel slots).  Returns (advantages, returns), float64 numpy."""
    R, g = np.asarray(rewards, np.float64), np.asarray(discounts, np.float64)
    term, dn = np.asarray(terminated, np.float64), np.asarray(done, np.float64)
    v, nv = np.asarray(values, np.float64), np.asarray(next_values, np.float64)
    delta = R + g * (1.0 - term) * nv - v
    adv = np.zeros_like(delta)
    last = np.zeros(delta.shape[1])
    for t in range(delta.shape[0] - 1, -1, -1):
        last = delta[t] + g[t] * lam * (1.0 - dn[t]) * last
        adv[t] = last
    return adv, adv + v


def ppo_policy_loss(logp, logp_old, adv, clip):
    """Clipped surrogate (to be minimised): -E[min(r A, clip(r, 1-c, 1+c) A)], r = exp(logp - logp_old)."""
    ratio = (logp - logp_old).exp()
    return -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean(), ratio


def _flat_grad(loss, params, create_graph=False, retain=False):
    g = torch.autograd.grad(loss, params, create_graph=create_graph, retain_graph=retain or create_graph, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if x is None else x).reshape(-1) for x, p in zip(g, params)])


def _set_flat(params, flat):
    i = 0
    for p in params:
        n = p.numel()
        p.data.copy_(flat[i:i + n].view_as(p))
        i += n


def _get_flat(params):
    return torch.cat([p.data.reshape(-1) for p in params]).clone()


class PPO:
    def __init__(self, actor: nn.Module, critic: nn.Module, cfg: PPOConfig, minibatch_gen: torch.Generator, device="cpu"):
        self.actor, self.critic, self.cfg, self.device = actor, critic, cfg, device
        self.gen = minibatch_gen
        self.opt_actor = torch.optim.Adam([p for p in actor.parameters() if p.requires_grad], lr=cfg.lr)
        self.opt_critic = torch.optim.Adam(critic.parameters(), lr=cfg.lr)

    # ---------------------------------------------------------------- helpers
    def _dist(self, obs):
        return self.actor(obs), self.actor.std_log()

    @torch.no_grad()
    def batch_kl(self, obs, mu_old, ls_old):
        mu, ls = self._dist(obs)
        return kl_gauss(mu_old, ls_old.expand_as(mu_old), mu, ls.expand_as(mu)).mean().item()

    def state_dict(self):
        return dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                    opt_actor=self.opt_actor.state_dict(), opt_critic=self.opt_critic.state_dict(),
                    gen=self.gen.get_state())

    def load_state_dict(self, sd):
        self.actor.load_state_dict(sd["actor"]); self.critic.load_state_dict(sd["critic"])
        self.opt_actor.load_state_dict(sd["opt_actor"]); self.opt_critic.load_state_dict(sd["opt_critic"])
        self.gen.set_state(sd["gen"])

    # ---------------------------------------------------------------- update
    def update(self, obs, y, logp_old, adv, ret) -> dict:
        """obs [B, ds] (normalised), y [B, k], logp_old [B], adv [B], ret [B]; all on ``self.device``."""
        c = self.cfg
        B = obs.shape[0]
        adv_raw_mean, adv_raw_std = adv.mean().item(), adv.std().item()
        price = c.prior_price / (adv_raw_std + 1e-8 if c.norm_adv else 1.0)
        if c.norm_adv:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        with torch.no_grad():
            mu_old, ls_old = self._dist(obs)
            ls_old = ls_old.detach().clone()
            v_old = self.critic(obs)
            prior_old = kl_to_prior(mu_old, ls_old).mean().item()
            mu_norm_old = mu_old.norm(dim=-1).mean().item()
        stats = dict(adv_raw_mean=adv_raw_mean, adv_raw_std=adv_raw_std, prior_kl_old=prior_old,
                     mu_norm_old=mu_norm_old,
                     explained_var=float(1 - ((ret - v_old).var() / (ret.var() + 1e-12)).item()))
        pg_l, vf_l, clipf, gn_a, gn_c, apx = [], [], [], [], [], []
        kl_traj = []
        n_actor_steps = 0
        stopped = False
        mb = min(c.minibatch, B)

        if c.algo == "natgrad":
            self._natgrad_step(obs, y, logp_old, adv, mu_old, ls_old, stats)
            kl_traj.append(stats["ng_kl_after"])
            stopped = False
        target_mode = c.kl_mode == "target"
        if c.kl_mode not in ("cap", "target"):
            raise ValueError(f"unknown kl_mode {c.kl_mode!r}")
        epochs = c.max_actor_epochs if (target_mode and c.algo == "ppo") else c.epochs
        actor_params = [p for p in self.actor.parameters() if p.requires_grad]
        interp_alpha, epochs_used = 1.0, 0
        for ep in range(epochs):
            if ep >= c.epochs and stopped:
                break
            epochs_used = ep + 1
            perm = (self.gen.randperm(B) if hasattr(self.gen, "randperm") else torch.randperm(B, generator=self.gen)).to(self.device)
            for s in range(0, B - mb + 1, mb):
                idx = perm[s:s + mb]
                o, yy, lo, a, r = obs[idx], y[idx], logp_old[idx], adv[idx], ret[idx]
                if ep < c.epochs:
                    vloss = 0.5 * ((self.critic(o) - r) ** 2).mean()
                    self.opt_critic.zero_grad(set_to_none=True)
                    vloss.backward()
                    gn_c.append(torch.nn.utils.clip_grad_norm_(self.critic.parameters(), c.max_grad_norm).item())
                    self.opt_critic.step()
                    vf_l.append(vloss.item())
                if c.algo != "ppo" or stopped:
                    continue
                theta_prev = _get_flat(actor_params) if target_mode else None
                mu, ls = self._dist(o)
                logp = gaussian_logp(yy, mu, ls)
                pg, ratio = ppo_policy_loss(logp, lo, a, c.clip)
                loss = pg
                if price:
                    loss = loss + price * kl_to_prior(mu, ls).mean()
                if c.learn_std and c.ent_coef:
                    ent = (ls + 0.5 + 0.5 * np.log(2 * np.pi)).sum()
                    loss = loss - c.ent_coef * ent
                self.opt_actor.zero_grad(set_to_none=True)
                loss.backward()
                gn_a.append(torch.nn.utils.clip_grad_norm_([p for p in self.actor.parameters() if p.requires_grad], c.max_grad_norm).item())
                self.opt_actor.step()
                n_actor_steps += 1
                pg_l.append(pg.item())
                clipf.append(((ratio - 1).abs() > c.clip).float().mean().item())
                apx.append((lo - logp).mean().item())
                kl = self.batch_kl(obs, mu_old, ls_old)
                if target_mode:
                    if kl >= c.target_kl:
                        stopped = True
                        if kl > (1.0 + c.kl_overshoot) * c.target_kl:   # scale the last step back: KL == target
                            theta_new = _get_flat(actor_params)
                            lo_a, hi_a = 0.0, 1.0
                            for _ in range(30):
                                mid = 0.5 * (lo_a + hi_a)
                                _set_flat(actor_params, theta_prev + mid * (theta_new - theta_prev))
                                if self.batch_kl(obs, mu_old, ls_old) < c.target_kl:
                                    lo_a = mid
                                else:
                                    hi_a = mid
                            interp_alpha = 0.5 * (lo_a + hi_a)
                            _set_flat(actor_params, theta_prev + interp_alpha * (theta_new - theta_prev))
                            kl = self.batch_kl(obs, mu_old, ls_old)
                    kl_traj.append(kl)
                else:
                    kl_traj.append(kl)
                    if kl > c.kl_stop_factor * c.target_kl:
                        stopped = True
        with torch.no_grad():
            mu_new, ls_new = self._dist(obs)
            kl_final = kl_gauss(mu_old, ls_old.expand_as(mu_old), mu_new, ls_new.expand_as(mu_new)).mean().item()
            prior_new = kl_to_prior(mu_new, ls_new).mean().item()
            mu_norm_new = mu_new.norm(dim=-1).mean().item()
            logp_new = gaussian_logp(y, mu_new, ls_new)
        stats.update(
            kl_update=kl_final, kl_max_in_update=max(kl_traj) if kl_traj else 0.0, kl_stopped_early=bool(stopped),
            actor_epochs_used=epochs_used, kl_epoch_cap_hit=bool(target_mode and c.algo == "ppo" and not stopped),
            kl_step_scaled=bool(interp_alpha < 1.0), kl_interp_alpha=float(interp_alpha),
            n_actor_steps=n_actor_steps, prior_kl_new=prior_new, mu_norm_new=mu_norm_new,
            pg_loss=float(np.mean(pg_l)) if pg_l else 0.0, vf_loss=float(np.mean(vf_l)) if vf_l else 0.0,
            clip_fraction=float(np.mean(clipf)) if clipf else 0.0, approx_kl_sample=float(np.mean(apx)) if apx else 0.0,
            actor_grad_norm=float(np.mean(gn_a)) if gn_a else 0.0, critic_grad_norm=float(np.mean(gn_c)) if gn_c else 0.0,
            mean_log_ratio_full=float((logp_new - logp_old).mean().item()),
            log_std_mean=float(ls_new.mean().item()))
        return stats

    # ---------------------------------------------------------------- natural gradient
    def _natgrad_step(self, obs, y, logp_old, adv, mu_old, ls_old, stats):
        c = self.cfg
        params = [p for p in self.actor.parameters() if p.requires_grad]

        def surrogate():
            mu, ls = self._dist(obs)
            return ((gaussian_logp(y, mu, ls) - logp_old).exp() * adv).mean()

        def kl_fn():
            mu, ls = self._dist(obs)
            return kl_gauss(mu_old, ls_old.expand_as(mu_old), mu, ls.expand_as(mu)).mean()

        g = _flat_grad(surrogate(), params)

        def fvp(v):
            kl = kl_fn()
            gk = _flat_grad(kl, params, create_graph=True)
            return _flat_grad((gk * v).sum(), params, retain=True) + c.cg_damping * v

        x = torch.zeros_like(g)
        r, p = g.clone(), g.clone()
        rs = r @ r
        for _ in range(c.cg_iters):
            if rs < 1e-20:
                break
            Ap = fvp(p)
            alpha = rs / (p @ Ap)
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = r @ r
            p = r + (rs_new / rs) * p
            rs = rs_new
        xFx = x @ fvp(x)
        stats.update(ng_grad_norm=float(g.norm()), ng_xFx=float(xFx))
        if not torch.isfinite(xFx) or xFx <= 0 or g.norm() < 1e-12:
            stats.update(ng_kl_after=0.0, ng_accepted=False, ng_backtracks=-1)
            return
        beta = torch.sqrt(2 * c.target_kl / xFx)
        theta0 = _get_flat(params)
        s0 = surrogate().item()
        accepted = False
        for i in range(c.ls_steps):
            _set_flat(params, theta0 + beta * (0.5 ** i) * x)
            with torch.no_grad():
                kl = kl_fn().item()
                s1 = surrogate().item()
            if kl <= c.target_kl * (1 + 1e-6) and s1 > s0:
                accepted = True
                break
        if not accepted:
            _set_flat(params, theta0)
            kl = 0.0
        stats.update(ng_kl_after=float(kl), ng_accepted=accepted, ng_backtracks=i, ng_beta=float(beta))
