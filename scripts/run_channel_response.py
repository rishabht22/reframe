#!/usr/bin/env python3
"""Experiment C1: what do response-ranked noise directions control, the gripper or the arm?  No training.

  python scripts/run_phase_response.py collect --config configs/redesign/c1_can.json     # rollouts of the frozen policy
  python scripts/run_channel_response.py --config configs/redesign/c1_can.json

Even episodes supply probe states, odd episodes supply test states.  A basis is built the way PSS builds it: 64 states drawn
from the rollouts, one noise sample per state, forward differences with step 0.05.  This is repeated for 20 independent
probe sets.  For the raw ranking (PSS) and the balanced, arm and gripper rankings the script reports, on test states,
  arm      share of the arm-motion response kept (mean over states, so no state dominates)
  gripper  share of the gripper response kept (mean over the states whose gripper responds at all)
  repeat   overlap of bases from different probe sets, 1 = same subspace, k / D = chance
and, over all test states, the gripper's share of the raw response and the share held by the top tenth of states.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from reframe.paths import REPO, RUNS_ROOT  # noqa: E402
from reframe.phase.response import GRIPPER, ranking_matrix, responses, top_basis  # noqa: E402

KINDS = ("raw", "balanced", "arm", "gripper")


def channel_kept(U, R, entries, floor=1e-6):
    """Mean over states of the kept share of the response in the given chunk entries; states without any are left out."""
    J = R[:, :, entries]
    total = (J ** 2).sum((1, 2))
    ok = total > floor
    return float(((np.einsum("dk,nda->nka", U, J[ok]) ** 2).sum((1, 2)) / total[ok]).mean()), int(ok.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    cfg = json.loads(Path(ap.parse_args().config).read_text())
    dst = REPO / "results" / cfg["name"] / "result.json"
    if dst.exists():
        sys.exit(f"{dst} exists; register a new name instead of overwriting")
    import torch
    torch.set_num_threads(1)
    from reframe.experiments.adapt import code_state, versions
    from reframe.generators import load_generator
    gen = load_generator(cfg["ckpt"], ddim_steps=8)
    D = gen.spec.noise_dim
    data = [np.load(RUNS_ROOT / "phase_response" / cfg["name"] / f"ep{e:04d}.npz") for e in range(cfg["episodes"])]
    split = [np.concatenate([d["obs"] for e, d in enumerate(data) if e % 2 == h]) for h in (0, 1)]
    rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], 1]))
    draw = lambda obs, n: (obs[rng.choice(len(obs), n, replace=False)], rng.standard_normal((n, D)))
    R = responses(gen, *draw(split[1], cfg["test_states"]), cfg["delta"], forward=True)
    grip = np.arange(R.shape[2]) % 7 == GRIPPER
    size = np.sort((R ** 2).sum((1, 2)))[::-1]
    probes = [responses(gen, *draw(split[0], cfg["probe_states"]), cfg["delta"], forward=True) for _ in range(cfg["probe_sets"])]
    table = {}
    for kind in KINDS:
        table[kind] = {}
        C = [ranking_matrix(P, kind) for P in probes]
        for k in cfg["k"]:
            U = [top_basis(c, k) for c in C]
            arm, gr = [channel_kept(u, R, ~grip)[0] for u in U], [channel_kept(u, R, grip)[0] for u in U]
            raw = [float((np.einsum("dk,nda->nka", u, R) ** 2).sum() / (R ** 2).sum()) for u in U]
            rep = [float(np.linalg.norm(U[i].T @ U[j]) ** 2 / k) for i in range(len(U)) for j in range(i)]
            stat = lambda v: dict(mean=float(np.mean(v)), min=float(np.min(v)), max=float(np.max(v)))
            table[kind][str(k)] = dict(arm=stat(arm), gripper=stat(gr), raw_response=stat(raw), repeat=stat(rep))
    out = dict(config=cfg, code=code_state(), versions=versions(), checkpoint_sha256=gen.checkpoint_sha256,
               successes=int(sum(bool(d["success"]) for d in data)), environment_steps=int(sum(int(d["steps"]) for d in data)),
               gripper_share_of_raw_response=float((R[:, :, grip] ** 2).sum() / (R ** 2).sum()),
               share_held_by_top_tenth_of_states=float(size[:len(size) // 10].sum() / size.sum()),
               states_with_gripper_response=channel_kept(np.eye(D), R, grip)[1] / len(R), table=table)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print(cfg["name"], {k: round(out[k], 3) for k in ("gripper_share_of_raw_response", "share_held_by_top_tenth_of_states", "states_with_gripper_response")})
    for kind in KINDS:
        print(f"  {kind:9s}", "  ".join(f"k{k}: arm {c['arm']['mean']:.2f} grip {c['gripper']['mean']:.2f} raw {c['raw_response']['mean']:.2f} rep {c['repeat']['mean']:.2f}"
                                         for k, c in table[kind].items()))


if __name__ == "__main__":
    main()
