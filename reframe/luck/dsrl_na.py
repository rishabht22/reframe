"""The variant "na" of the DSRL-style baseline (Wagenmaker et al., arXiv 2506.15799; class DSRL in github.com/ajwagen/stable-baselines3-dsrl).

Three learners: a critic Q(s, a) on the executed actions, trained with temporal differences on all recorded decisions; a critic Q(s, w) on the noise, fitted to Q(s, policy(s, w)) for fresh Gaussian noise w; and
an actor that chooses the noise and is trained with the critic on the noise, as in soft actor-critic.  Settings of the authors: 20 gradient steps for four decisions of four steps (Can, Square; half as many on
the walking robots), then 10 steps for the critic on the noise, target entropy 0, noise limited to [-1.5, 1.5].  They use layers of 2,048 units for the robot arms and 128 for Hopper; ours are given by
``hidden``.  Actions that the learner needs for its targets are decoded with reframe/generators/fast.py.
"""
from __future__ import annotations

import torch

from ..generators.fast import fast
from .dsrl_sac import SAC, Net, squashed


class NA(SAC):
    def __init__(self, gen, d, k, c, discount, seed):
        super().__init__(d, k, c, discount, seed)
        self.quick, self.he, m = fast(gen), gen.spec.execute, gen.spec.execute * gen.spec.action_dim
        with torch.random.fork_rng():
            torch.manual_seed(seed + 2)
            self.critic, self.target, self.on_noise = Net(2, d + m, c.hidden, c.layers, 1), Net(2, d + m, c.hidden, c.layers, 1), Net(2, d + k, c.hidden, c.layers, 1)
        self.target.load_state_dict(self.critic.state_dict())
        self.target.requires_grad_(False)
        self.opts = [torch.optim.Adam(p, lr=c.lr, foreach=True) for p in (self.actor.parameters(), self.critic.parameters(), [self.log_alpha], self.on_noise.parameters())]
        self.count = 0

    @torch.no_grad()
    def action(self, x, w):
        """Normalised observation and noise -> normalised executed actions"""
        return self.quick.decode_normalized(x, w)[:, :self.he].reshape(len(x), -1)

    def update(self, x, a, r, end, x2):
        c, (oa, oc, ot, on), alpha = self.c, self.opts, self.log_alpha.exp().detach()
        noise = torch.randn(2, len(x), self.k, generator=self.gen)
        new, lp = squashed(self.actor(x)[0], noise[0])
        ot.zero_grad(); (-self.log_alpha * (lp.detach().mean() + c.target_entropy)).backward(); ot.step()
        with torch.no_grad():
            w2, lp2 = squashed(self.actor(x2)[0], noise[1])
            y = r + (1 - end) * self.discount * (self.target(torch.cat([x2, self.action(x2, c.magnitude * w2)], -1))[..., 0].min(0).values - alpha * lp2)
        q = self.critic(torch.cat([x, a], -1))[..., 0]
        oc.zero_grad(); (0.5 * ((q - y) ** 2).mean(1).sum()).backward(); oc.step()
        self.on_noise.requires_grad_(False)
        oa.zero_grad(); (alpha * lp - self.on_noise(torch.cat([x, new], -1))[..., 0].min(0).values).mean().backward(); oa.step()
        self.on_noise.requires_grad_(True)
        with torch.no_grad():
            torch._foreach_lerp_(list(self.target.parameters()), list(self.critic.parameters()), c.tau)
        self.count += 1
        return float(q.mean()), float(-lp.mean()), float(alpha)

    def distil(self, x):
        """One step of the critic on the noise."""
        w = torch.randn(len(x), self.k, generator=self.gen)
        with torch.no_grad():
            q = self.critic(torch.cat([x, self.action(x, w)], -1))[..., 0]
        loss = 0.5 * ((self.on_noise(torch.cat([x, w / self.c.magnitude], -1))[..., 0] - q) ** 2).mean(1).sum()
        self.opts[3].zero_grad(); loss.backward(); self.opts[3].step()
        return float(loss)

    def state_dict(self):
        return super().state_dict() | dict(on_noise=self.on_noise.state_dict(), count=self.count)

    def load_state_dict(self, s):
        super().load_state_dict(s)
        self.on_noise.load_state_dict(s["on_noise"]); self.count = s["count"]
