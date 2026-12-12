"""Branching probes: restore a snapshot, draw independent x_i ~ N(0, I), execute the first chunk, continue with
the base policy using independent continuation noise to termination or the time limit.

Layout per state (one npz, written atomically):  B = n_total_draws + extra continuations branches, ordered by
(cont, draw).  All per-step arrays are concatenated over branches with ``offs`` [B+1].  A branch with cont > 0
shares its first chunk (same x_i, deterministic simulator) with cont 0 of the same draw: the shared steps are
executed once and counted once (``new_steps`` is 0 for the shared part of cont > 0).

Draw roles: draws [0, n_draws) are the A/B estimation draws, [n_draws, n_draws + n_norm) are extra independent
draws used only for the normaliser v (cont 0 only).  Second continuations (n_cont > 1) are run for the
estimation draws of the states flagged ``multi``.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from ..envs import ChunkEnv
from ..envs.rewards import FeatureRecorder, read_raw, task_constants
from ..envs.snapshot import restore_snapshot, take_snapshot
from .collect import env_seed
from .common import array_hash, torch_gen
from .rollout import step_chunk_recorded

FEATS = ("prog", "success", "effort", "clearance", "obj_pos", "obj_quat", "target_pos", "eef_pos", "gripper", "actions")


def replay_to_chunk(cenv: ChunkEnv, ep_data: dict, chunk: int, he: int):
    """Reset with the stored seed and re-execute the stored actions up to chunk boundary ``chunk``.
    Asserts the reached observation equals the stored one bit-for-bit."""
    renv = cenv.env
    renv.reset(seed=int(ep_data["env_seed"]))
    n = chunk * he
    acts = ep_data["actions"]
    for t in range(n):
        res = renv.step(acts[t].astype(np.float64))
        assert not (res.terminated or res.truncated), "replay ended before the selected state"
    obs = renv.last_obs
    ref = ep_data["obs_b"][chunk]
    if not np.array_equal(obs, ref):
        raise RuntimeError(f"replay mismatch at chunk {chunk}: max|diff|={np.abs(obs - ref).max():.3e}")
    return obs.copy()


class Branches:
    """Accumulates finished branches."""

    def __init__(self):
        self.items = []

    def add(self, draw, cont, rec: FeatureRecorder, noise, reason, new_steps):
        self.items.append(dict(draw=draw, cont=cont, arr=rec.arrays(), noise=np.asarray(noise, dtype=np.float32),
                               reason=0 if reason == "success" else 1, new_steps=new_steps, stage0=rec.start_stage))

    def pack(self) -> dict:
        it = sorted(self.items, key=lambda d: (d["cont"], d["draw"]))
        out = dict(br_draw=np.array([d["draw"] for d in it]), br_cont=np.array([d["cont"] for d in it]),
                   end_reason=np.array([d["reason"] for d in it]), new_steps=np.array([d["new_steps"] for d in it]),
                   T=np.array([len(d["arr"]["prog"]) for d in it]), prog0=np.array([d["arr"]["prog0"] for d in it], dtype=np.float32),
                   n_noise=np.array([len(d["noise"]) for d in it]))
        out["obj_pos0"] = np.stack([d["arr"]["obj_pos0"] for d in it]); out["eef_pos0"] = np.stack([d["arr"]["eef_pos0"] for d in it])
        out["offs"] = np.concatenate([[0], np.cumsum(out["T"])])
        out["noise_flat"] = np.concatenate([d["noise"] for d in it]).reshape(-1, it[0]["noise"].shape[-1])
        for k in FEATS:
            out[k] = np.concatenate([d["arr"][k] for d in it])
        return out


def _decode(gen, obs_list, x, device):
    s = torch.as_tensor(np.asarray(obs_list), dtype=torch.float32, device=device)
    return gen.decode(s, x.to(device)).cpu().numpy()


def run_state(gen, cenvs: list, sel: dict, ep_data: dict, cfg: dict, progress_cfg: dict, run_seed: int,
              multi: bool, device="cpu") -> dict:
    """Run all branches of one selected state.  ``cenvs``: K ChunkEnvs owned by this process (lockstep batch)."""
    t_wall = time.perf_counter()
    he, D = cfg["he"], gen.spec.noise_dim
    n_est, n_norm, n_cont = cfg["n_draws"], cfg["n_norm"], (cfg["n_cont"] if multi else 1)
    n_tot = n_est + n_norm
    n_blocks = int(cfg.get("n_blocks", 1))
    block_of = lambda d: (d * n_blocks) // n_est if d < n_est else n_blocks      # normaliser draws form their own pseudo-block
    K = len(cenvs)
    obs0 = replay_to_chunk(cenvs[0], ep_data, sel["chunk"], he)
    snap0 = take_snapshot(cenvs[0])
    consts = task_constants(cenvs[0].env)
    br, steps, calls, dec_s = Branches(), 0, 0, 0.0
    x_all = np.zeros((n_tot, D), dtype=np.float32)
    sid = sel["split_id"]
    for lo in range(0, n_tot, K):
        draws = list(range(lo, min(lo + K, n_tot)))
        envs = cenvs[: len(draws)]
        recs, noise, snaps, alive = [], [], [], []
        for e, d in zip(envs, draws):
            restore_snapshot(e, snap0)
            recs.append(FeatureRecorder(e.env, progress_cfg))
            x = torch.randn(1, D, generator=torch_gen(run_seed, "probe_noise", sid, d))
            x_all[d] = x[0].numpy()
            noise.append([x[0].numpy()])
            alive.append(True)
        # independent continuation seeds per block (block index in the stream key); single-block runs keep the old keys
        gens = {(d, c): torch_gen(run_seed, "cont_noise", sid, d, c, *((block_of(d),) if n_blocks > 1 else ()))
                for d in draws for c in range(n_cont)}
        # ---- first chunk (identical for every continuation of a draw)
        t0 = time.perf_counter()
        first = _decode(gen, [obs0] * len(draws), torch.as_tensor(np.stack([n[0] for n in noise])), device)
        dec_s += time.perf_counter() - t0
        calls += len(draws)
        reasons = [None] * len(draws)
        for k, (e, r) in enumerate(zip(envs, recs)):
            m, done, reasons[k] = step_chunk_recorded(e, r, first[k], he)
            steps += m
            alive[k] = not done
            snaps.append(take_snapshot(e) if (n_cont > 1 and d_is_est(draws[k], n_est) and not done) else None)
        post = [r.fork() for r in recs]   # features after the shared first chunk (for extra continuations)
        # ---- continuation 0 then the extra continuations from the post-first-chunk snapshot
        for c in range(n_cont):
            if c == 0:
                work = [(k, recs[k], noise[k], alive[k], reasons[k]) for k in range(len(draws))]
            else:
                work = []
                for k, d in enumerate(draws):
                    if not d_is_est(d, n_est):
                        continue
                    if snaps[k] is None:  # first chunk ended the episode: continuation identical and empty
                        r2 = post[k].fork()
                        work.append((k, r2, [noise[k][0]], False, reasons[k]))
                    else:
                        restore_snapshot(envs[k], snaps[k])
                        r2 = post[k].fork()
                        work.append((k, r2, [noise[k][0]], True, None))
            cur = {w[0]: dict(rec=w[1], noise=list(w[2]), alive=w[3], reason=w[4]) for w in work}
            n0 = {k: len(cur[k]["rec"].rows) for k in cur}
            while any(v["alive"] for v in cur.values()):
                ks = [k for k, v in cur.items() if v["alive"]]
                xs = torch.stack([torch.randn(D, generator=gens[(draws[k], c)]) for k in ks])
                obs_l = [envs[k].env.last_obs for k in ks]
                t0 = time.perf_counter()
                acts = _decode(gen, obs_l, xs, device)
                dec_s += time.perf_counter() - t0
                calls += len(ks)
                for j, k in enumerate(ks):
                    v = cur[k]
                    v["noise"].append(xs[j].numpy())
                    m, done, v["reason"] = step_chunk_recorded(envs[k], v["rec"], acts[j], he)
                    steps += m
                    v["alive"] = not done
            for k, v in cur.items():
                new = len(v["rec"].rows) - (0 if c == 0 else n0[k])
                new_total = len(v["rec"].rows) if c == 0 else new
                br.add(draws[k], c, v["rec"], v["noise"], v["reason"], new_total)
    out = br.pack()
    out.update(block=np.array([block_of(d) if d < n_est else -1 for d in range(n_tot)]), x=x_all, obs0=obs0.astype(np.float32), n_est=np.int64(n_est), n_norm=np.int64(n_norm), n_cont=np.int64(n_cont))
    meta = dict(sel, steps=int(steps), decoder_calls=int(calls), decode_s=dec_s, wall_s=time.perf_counter() - t_wall,
                multi=bool(multi), consts=consts, obs0_hash=array_hash(obs0), n_branches=int(len(out["T"])))
    out["meta_json"] = np.array(json.dumps(meta, default=float))
    assert meta["steps"] == int(out["new_steps"].sum()), (meta["steps"], int(out["new_steps"].sum()))
    return out


def d_is_est(d, n_est):
    return d < n_est
