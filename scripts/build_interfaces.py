#!/usr/bin/env python3
"""Build the steering interfaces of one policy from frozen-policy rollouts (the ``collect`` stage of run_phase_response.py).

  python scripts/build_interfaces.py --config configs/redesign/interfaces_can.json

Kinds, all with the same k and the same actor (rankings: ``reframe/phase/response.py``):
  full      all 28 directions (k = 28)
  raw       top-k directions by mean response (the PSS rule; mostly gripper directions, see D-049)
  balanced  the same, but every state counts equally
  arm       every state equal, only arm motion counted
  gripper   every state equal, only the gripper command counted
  random    one random basis
  phase     ``balanced`` computed separately for each phase and rotated to agree with ``balanced`` as far as possible
Only episodes listed as source episodes are used.  Writes artifacts/interfaces/<name>/<kind>_k<k>.npz and the hashes to
results/<name>/interfaces.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from reframe.paths import REPO, ROOT, RUNS_ROOT  # noqa: E402
from reframe.phase.interface import SteeringInterface  # noqa: E402
from reframe.phase.labels import PHASES, PhaseRule, phase_labels  # noqa: E402
from reframe.phase.response import align, ranking_matrix, responses, top_basis  # noqa: E402

KINDS = ("raw", "balanced", "arm", "gripper")


def make_bases(R, lab, k, seed):
    """R [N, D, A] responses of states drawn as they occur, lab [N] their phases -> {kind: [4, D, k]}."""
    D, P = R.shape[1], len(PHASES)
    same = lambda U: np.repeat(U[None], P, 0)
    out = {kind: same(top_basis(ranking_matrix(R, kind), k)) for kind in KINDS}
    out["random"] = same(np.linalg.qr(np.random.default_rng(seed).standard_normal((D, k)))[0])
    if min(np.bincount(lab, minlength=P)) >= 10:                     # too few states in a phase: no phase basis
        g = out["balanced"][0]
        out["phase"] = np.stack([align(top_basis(ranking_matrix(R[lab == p], "balanced"), k), g) for p in range(P)])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    cfg = json.loads(Path(ap.parse_args().config).read_text())
    from reframe.experiments.adapt import code_state
    from reframe.generators import load_generator
    gen, rule, D = load_generator(cfg["ckpt"], ddim_steps=8), PhaseRule(**cfg["phase_rule"]), 28
    src = [np.load(RUNS_ROOT / "phase_response" / cfg["source_run"] / f"ep{e:04d}.npz") for e in cfg["source_episodes"]]
    obs = np.concatenate([d["obs"] for d in src])
    rng = np.random.default_rng(cfg["seed"])
    pick = rng.choice(len(obs), cfg["n_states"], replace=False)
    lab = phase_labels(obs[pick], rule)
    R = responses(gen, obs[pick], rng.standard_normal((len(pick), D)), cfg["delta"], forward=True)
    out, dst = ROOT / "interfaces" / cfg["name"], REPO / "results" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True); dst.mkdir(parents=True, exist_ok=True)
    if (dst / "interfaces.json").exists():
        sys.exit(f"{dst}/interfaces.json exists; use a new name")
    made = {}
    for k in cfg["k"]:
        for kind, U in make_bases(R, lab, k, cfg["seed"] + k).items():
            made[f"{kind}_k{k}"] = SteeringInterface(U, rule, cfg["bound"], dict(kind=kind, k=k, ckpt=cfg["ckpt"], built_by=cfg["name"]))
    made["full_k28"] = SteeringInterface.full(D, rule, cfg["bound"])
    for n, itf in made.items():
        itf.save(out / f"{n}.npz")
    info = dict(config=cfg, code=code_state(), checkpoint_sha256=gen.checkpoint_sha256,
                states_per_phase=dict(zip(PHASES, np.bincount(lab, minlength=len(PHASES)).tolist())),
                source_environment_steps=int(sum(int(d["steps"]) for d in src)), decoder_calls=len(pick) * (D + 1),
                sha256={n: i.sha256() for n, i in made.items()}, bases={n: i.U.round(6).tolist() for n, i in made.items() if not n.startswith("full")})
    (dst / "interfaces.json").write_text(json.dumps(info))
    print(json.dumps({k: info[k] for k in ("states_per_phase", "source_environment_steps", "decoder_calls")}, indent=1))


if __name__ == "__main__":
    main()
