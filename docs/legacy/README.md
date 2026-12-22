# First research phase (2026-12-12 to 2026-12-14): historical record

These files belong to the first REFRAME phase, which studied nonlinear Gaussian-preserving maps of diffusion-policy
noise. They were moved here on 2026-12-22 (D-045) and are not edited. Where another old document names a file in the
repository root, look for it here. `AGENTS_lab_phase.md` is the former root `AGENTS.md`; its server rules applied to the
lab machine only.

Main findings of that phase, as committed. The raw data are on a lab file server that the new phase cannot reach, so none
of these numbers has been re-verified since the move.

- Can e5000: the trained nonlinear map had a held-out accessible-energy gain of -9.7% [-22.0%, +4.9%] over the
  validation-selected linear basis (`docs/results/gonogo_result.md`).
- The synthetic fitting gate succeeded on 5 of 60 datasets with a 30% ideal gain (`docs/results/gonogo_gate_results.md`).
- Matched-KL PPO, 100,000 steps, 3 seeds: informed 8-direction steering stayed within 0.05 mean AUC of 28-direction
  steering on Can e5000, Can e8000 and Square. On Square no method moved success (`docs/results/linear_generality.md`).
- Accessible energy did not order the learning curves on Can e8000 and Square (D-039, D-043).

The first phase's manuscript is in `paper_icml/`, moved unchanged on 2026-12-22. `scripts/plot_phase2_bandit.py`, `plot_p2seq_track.py` and
`plot_square_matched_kl.py` still write its figures to `paper/figures/`.
