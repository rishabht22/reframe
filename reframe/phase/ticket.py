"""Constant-noise baseline, in the style of golden tickets (Patil et al., arXiv 2603.15757).

One noise vector replaces the random noise at every decision of every episode.  It is found by sequential halving: draw N
candidates, play M new episodes with each, keep the better half by total reward so far, repeat until one is left.  The search stops
early if it reaches the same number of robot steps as the learned methods.  The paper uses far larger searches (up to thousands of
candidates with 100 episodes each), so this is a small-budget version, not a reproduction.
"""
from __future__ import annotations

import numpy as np

SEARCH, CANDIDATES = 0, 1                # first index of the "map_init" stream, which no other method uses


def halving(candidates, play, episodes_per_round: int, budget_steps: int):
    """``play(candidate, episode) -> (reward, steps)``.  Returns (best index, log of rounds, steps used)."""
    alive, total, steps, ep, log = list(range(len(candidates))), np.zeros(len(candidates)), 0, 0, []
    while len(alive) > 1 and steps < budget_steps:
        for i in alive:
            for j in range(episodes_per_round):                  # every candidate meets the same new episodes
                r, n = play(candidates[i], ep + j)
                total[i] += r; steps += n
        ep += episodes_per_round
        alive = sorted(alive, key=lambda i: (-total[i], i))[:(len(alive) + 1) // 2]
        log.append(dict(episodes=ep, steps=steps, kept=len(alive), best_mean=float(total[alive[0]] / ep)))
    return alive[0], log, steps


def ticket_run(ckpt: str, seed: int, reward_id: str = "success_original", job_role: str = "train", budget_steps: int = 100_000,
               n_candidates: int = 48, episodes_per_round: int = 4, eval_episodes: int = 100, ddim_steps: int = 8) -> dict:
    import torch
    from reframe.envs import RobomimicLowdimEnv
    from reframe.experiments.adapt import get_reward
    from reframe.experiments.seeding import SeedStreamsV2
    from reframe.generators import load_generator, max_episode_steps, task_of
    gen, streams = load_generator(ckpt, ddim_steps=ddim_steps), SeedStreamsV2(seed, f"{ckpt}|{reward_id}")
    env, fn = RobomimicLowdimEnv(task_of(ckpt), max_episode_steps(ckpt)), get_reward(reward_id, job_role)

    def episode(w, reset_seed):
        obs, reward = env.reset(reset_seed), 0.0
        fn.reset(env)
        x = torch.as_tensor(w, dtype=torch.float32)[None]
        while not env.done:
            for a in gen.decode(torch.as_tensor(obs, dtype=torch.float32)[None], x)[0].numpy().astype(np.float64):
                res = env.step(a)
                reward += fn.step(env, a, res)
                obs = res.obs
                if env.done:
                    break
        return reward, env.t, bool(res.success), obs

    W = streams.np_gen("map_init", CANDIDATES).standard_normal((n_candidates, gen.spec.noise_dim))
    best, log, steps = halving(W, lambda w, e: episode(w, streams.int_seed("map_init", SEARCH, e))[:2], episodes_per_round, budget_steps)
    ev = [episode(W[best], streams.int_seed("evaluation", e, 0)) for e in range(eval_episodes)]     # initial states of the learned methods
    out = dict(steps=steps, final_success=float(np.mean([r[2] for r in ev])), outcomes="".join("1" if r[2] else "0" for r in ev), rounds=log,
               noise=np.round(W[best], 4).tolist(), eval_episodes=eval_episodes, lengths=[r[1] for r in ev], final_obs=[np.round(r[3], 4).tolist() for r in ev])
    if reward_id != "success_original":
        out |= dict(final_objective=float(np.mean([r[0] > 0.5 for r in ev])), objective_outcomes="".join("1" if r[0] > 0.5 else "0" for r in ev))
    return out
