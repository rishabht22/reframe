#!/usr/bin/env python3
"""Initial evaluation of the frozen trained map with z = T^{-1}(x) for the shared noise x (D-037 check).

At zero mean shift the linear methods hand the decoder the shared noise x = eps.  The trained map hands it T(eps), a different
draw from the same distribution.  Here the policy is composed in the other direction, z = T^{-1}(eps + U mu), so that the native
noise is T(z) = eps + U mu again (computed in float64 and rounded once): at mu = 0 this evaluation must be identical,
episode by episode, to that of the linear methods.  Evaluation only; nothing is trained.
"""
import argparse, json, sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
SEL = Path("/ICONAS/users/rishabh/reframe/runs/gonogo_real/selection")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--name", required=True); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from reframe.experiments.adapt import AdaptRun, RUNS_ROOT, load_config
    from reframe.steering.policy import LatentSteering, load_selection_map, load_steering
    cfg = load_config(REPO / "configs/rl/default.yaml", ["ckpt=can_dppo_e5000", f"seed={a.seed}", f"n_envs={a.workers}", "method=trained_map_inverse_noise",
                                                       f"U_path={SEL / 'U.npy'}", f"T_path={SEL / 'map.pt'}"])
    base = load_steering(28, cfg.U_path, cfg.T_path)

    class InverseNoise(LatentSteering):
        """z is kept in float64 between compose and native, so that T(T^{-1}(x)) returns x up to ~1e-15 and rounds back to
        the float32 x exactly (rounding z to float32 first would perturb x at 1e-7 and change a few episodes)."""

        def compose(self, mu, log_std, eps):
            x, _ = super().compose(mu, log_std, eps)                   # the shared noise a linear method would use
            with torch.no_grad():
                z = self.T64.inverse(x.double())
            return z, (z @ self.U.double()).float()

        def native(self, z, obs_norm=None):
            with torch.no_grad():
                x = self.T64(z).float()
            return x

    T64, _ = load_selection_map(SEL / "map.pt", SEL / "U.npy")      # a fresh float64 copy: LatentSteering rounds the buffers of its map
    InverseNoise.T64 = T64.double()                                  # to float32 (T(T^-1(x)) - x is then ~5e-7, not ~1e-14)
    st = InverseNoise(base.U, base.T, "cpu", base.U_sha256, base.T_sha256, base.U_name, base.T_name)
    run = AdaptRun(cfg, Path(RUNS_ROOT) / a.name, steering=st, log=lambda m: print(m, flush=True))
    print(json.dumps(run.run(max_updates=0)))


if __name__ == "__main__":
    main()
