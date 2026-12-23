"""Build every steering interface for one checkpoint and one set of source rollouts.

    python scripts/make_interfaces.py --ckpt can_dppo_e5000 --source source_r11_400

Output: $REFRAME_RUNS/itf/<ckpt>/<source>/<name>.npz and report_k<k>.json with the response energy and the subspace overlaps.
"""
import argparse
import itertools
import json
import pickle

import numpy as np


def main():
    from reframe.steer.interface import ResidualInterface, SteeringInterface, full, random_basis, save_interface, top_directions
    from reframe.steer.phases import N_PHASES, PHASES, RULES
    from reframe.steer.response import energy, overlap, response_matrix
    from reframe.steer.rollout import Policy
    from reframe.steer.seeds import runs_root
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--states", type=int, default=64, help="states per response matrix")
    ap.add_argument("--source", required=True, help="which source file, e.g. source_r11_400")
    ap.add_argument("--residual-scale", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0, help="for the sampled states and the random bases")
    a = ap.parse_args()
    out = runs_root() / "itf" / a.ckpt / a.source
    out.mkdir(parents=True, exist_ok=True)
    pol, rng = Policy(a.ckpt), np.random.default_rng([a.seed, 6])
    rule = RULES[pol.task]
    with open(runs_root() / "base" / f"{a.ckpt}_{a.source}.pkl", "rb") as f:
        eps = pickle.load(f)
    obs = np.concatenate([e["obs"][e["start"]] for e in eps])
    ph = rule(obs)

    def save(name, itf):
        itf.name = name
        save_interface(out / f"{name}.npz", itf)

    # phase gates on the full noise space: every non-empty subset of the four phases
    for n in range(1, N_PHASES + 1):
        for sub in itertools.combinations(range(N_PHASES), n):
            act = np.isin(np.arange(N_PHASES), sub)
            name = "full" if n == N_PHASES else "gate_" + "+".join(PHASES[p] for p in sub)
            save(name, full(pol.D, N_PHASES, act))
    on = np.ones(N_PHASES, bool)
    save("residual", ResidualInterface("", a.residual_scale, on, pol.D))

    # noise directions: one basis for all phases, one per phase, the same bases given to the wrong phases, and random ones
    pick = lambda idx: obs[rng.choice(idx, min(a.states, len(idx)), replace=False)]
    C_all = response_matrix(pol, pick(np.arange(len(obs))), rng)
    C_ph = [response_matrix(pol, pick(np.flatnonzero(ph == p)), rng) for p in range(N_PHASES)]
    U_all, U_ph = top_directions(C_all, a.k), np.stack([top_directions(C, a.k) for C in C_ph])
    tag = f"k{a.k}"
    save(f"global_{tag}", SteeringInterface("", np.repeat(U_all[None], N_PHASES, 0), on))
    save(f"phase_{tag}", SteeringInterface("", U_ph, on))
    save(f"shuffled_{tag}", SteeringInterface("", U_ph[[2, 3, 0, 1]], on))
    r = np.random.default_rng([a.seed, 5])
    save(f"random_{tag}", SteeringInterface("", np.repeat(random_basis(pol.D, a.k, r)[None], N_PHASES, 0), on))
    save(f"randphase_{tag}", SteeringInterface("", np.stack([random_basis(pol.D, a.k, r) for _ in range(N_PHASES)]), on))
    rep = dict(ckpt=a.ckpt, source=a.source, k=a.k, states=a.states, phases=PHASES,
               spectrum={n: (np.sort(np.linalg.eigvalsh(C))[::-1] / np.trace(C)).round(4).tolist() for n, C in zip(("all", *PHASES), (C_all, *C_ph))},
               response=[float(np.trace(C)) for C in C_ph],
               energy=dict(global_=[energy(C, U_all) for C in C_ph], phase=[energy(C, U) for C, U in zip(C_ph, U_ph)],
                           random=a.k / pol.D),
               overlap=[[overlap(U, V) for V in U_ph] for U in U_ph], overlap_global=[overlap(U_all, U) for U in U_ph])
    (out / f"report_{tag}.json").write_text(json.dumps(rep, indent=1))
    np.set_printoptions(precision=2, suppress=True)
    print(a.ckpt, "states per phase", np.bincount(ph, minlength=N_PHASES), "mean response", np.array(rep["response"]))
    print(" energy kept, global basis", np.array(rep["energy"]["global_"]), " own basis", np.array(rep["energy"]["phase"]))
    print(" overlap between phase bases\n", np.array(rep["overlap"]), "\n with the global basis", np.array(rep["overlap_global"]))


if __name__ == "__main__":
    main()
