"""Deterministic PPO update on random data; used to freeze the behaviour of kl_mode='cap' (finished runs)."""
import hashlib, json, sys
import numpy as np
import torch
from reframe.steering import PPO, PPOConfig, build_networks, gaussian_logp


def run(k=8, **cfg_kw):
    torch.manual_seed(0)
    cfg = PPOConfig(target_kl=0.01, **cfg_kw)
    actor, critic = build_networks(10, k, 3, cfg.actor_hidden, cfg.critic_hidden, cfg.learn_std)
    ppo = PPO(actor, critic, cfg, torch.Generator().manual_seed(5))
    g = torch.Generator().manual_seed(1)
    B = 1024
    obs = torch.randn(B, 10, generator=g); y = torch.randn(B, k, generator=g)
    adv = torch.randn(B, generator=g) + 0.5 * y[:, 0] + 0.3 * obs[:, 1]
    ret = torch.randn(B, generator=g)
    lo = gaussian_logp(y, actor(obs), actor.std_log()).detach()
    st = ppo.update(obs, y, lo, adv, ret)
    h = lambda m: hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in m.parameters())).hexdigest()
    return st, h(actor), h(critic)


if __name__ == "__main__":
    out = {}
    for k in (8, 28):
        st, ha, hc = run(k)
        out[str(k)] = dict(stats={a: b for a, b in st.items()}, actor=ha, critic=hc)
    json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)
