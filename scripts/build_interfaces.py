#!/usr/bin/env python3
"""Build the steering interfaces of one policy from frozen-policy rollouts (the ``collect`` stage of run_phase_response.py).

  python scripts/build_interfaces.py --config configs/redesign/interfaces_can.json

Kinds, all with the same k and the same actor:
  full          all 28 directions (k = 28)
  global        top-k response directions over all states, phases weighted as they occur (PSS-style)
  phase         top-k response directions of each phase, rotated to agree with ``global`` as far as possible
  shuffled      the phase bases assigned to the wrong phases (no phase keeps its own)
  random        one random basis for all phases
  random_phase  a different random basis per phase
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
from reframe.phase.response import align, response_grams, top_basis  # noqa: E402

SHIFT = (1, 2, 3, 0)        # phase p gets the basis of phase SHIFT[p]


def make_bases(C, share, k, seed, D):
    """C {phase: [D, D]} mean response per phase, share {phase: frequency} -> {kind: [4, D, k]}."""
    if set(C) != set(range(len(PHASES))):
        raise ValueError(f"need source states in every phase, got {sorted(C)}")
    rng = np.random.default_rng(seed)
    haar = lambda: np.linalg.qr(rng.standard_normal((D, k)))[0]
    g = top_basis(sum(share[p] * C[p] for p in C), k)
    phase = np.stack([align(top_basis(C[p], k), g) for p in range(len(PHASES))])
    one = haar()
    same = lambda U: np.repeat(U[None], len(PHASES), 0)
    return dict(phase=phase, shuffled=phase[list(SHIFT)], random=same(one), random_phase=np.stack([haar() for _ in PHASES]), **{"global": same(g)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    cfg = json.loads(Path(ap.parse_args().config).read_text())
    from reframe.experiments.adapt import code_state
    from reframe.generators import load_generator
    gen, rule, D = load_generator(cfg["ckpt"], ddim_steps=8), PhaseRule(**cfg["phase_rule"]), 28
    src = [np.load(RUNS_ROOT / "phase_response" / cfg["source_run"] / f"ep{e:04d}.npz") for e in cfg["source_episodes"]]
    obs = np.concatenate([d["obs"] for d in src])
    lab = phase_labels(obs, rule)
    rng = np.random.default_rng(cfg["seed"])
    C, share, used = {}, {}, {}
    for p in range(len(PHASES)):
        idx = np.flatnonzero(lab == p)
        pick = rng.permutation(idx)[:cfg["states_per_phase"]]
        if len(pick):
            C[p] = response_grams(gen, obs[pick], rng.standard_normal((len(pick), D))).mean(0)
            share[p], used[PHASES[p]] = len(idx) / len(lab), len(pick)
    out, dst = ROOT / "interfaces" / cfg["name"], REPO / "results" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True); dst.mkdir(parents=True, exist_ok=True)
    if (dst / "interfaces.json").exists():
        sys.exit(f"{dst}/interfaces.json exists; use a new name")
    made = {}
    for k in cfg["k"]:
        for kind, U in make_bases(C, share, k, cfg["seed"] + k, D).items():
            made[f"{kind}_k{k}"] = SteeringInterface(U, rule, cfg["bound"], dict(kind=kind, k=k, ckpt=cfg["ckpt"], built_by=cfg["name"]))
    made["full_k28"] = SteeringInterface.full(D, rule, cfg["bound"])
    for n, itf in made.items():
        itf.save(out / f"{n}.npz")
    info = dict(config=cfg, code=code_state(), checkpoint_sha256=gen.checkpoint_sha256, source_states=used,
                source_environment_steps=int(sum(int(d["steps"]) for d in src)), phase_share={PHASES[p]: s for p, s in share.items()},
                decoder_calls=sum(used.values()) * 2 * D, sha256={n: i.sha256() for n, i in made.items()},
                bases={n: i.U.round(6).tolist() for n, i in made.items() if n.split("_k")[0] in ("phase", "global")})
    (dst / "interfaces.json").write_text(json.dumps(info))
    print(json.dumps({k: info[k] for k in ("source_states", "phase_share", "source_environment_steps", "decoder_calls")}, indent=1))


if __name__ == "__main__":
    main()
