# KL-matched source check (D-035): full mean against PSS-style at equal KL per update

Written and committed BEFORE any of these runs started. Runs not yet started when this was written.

## Design

can_dppo_e5000, plain success (`success_original`, a source objective), 100,000 steps, seeds 10, 11, 12, 8 workers, seeding
version 2, `kl_mode: target` (the actor takes minibatch steps until the batch-mean latent KL to the old policy reaches
0.01, at most 20 epochs; a final step that overshoots by more than 10% is scaled back by interpolating the actor
parameters; the critic keeps its own 4 epochs), everything else as `configs/rl/default.yaml`. Methods: full mean (k = 28,
U = I) and the PSS-style basis (k = 8) saved for the pilot (`bases/can_e5000_v1/U_pss.npy`, unchanged). New run
directories; seeds 10-12 are new (the pilot used 0-2), so no pairing with the earlier runs is claimed. Paired comparisons
are made between the two methods on the same seed (same environment and evaluation seeds, same initial evaluation).

## Questions

1. Do both methods really spend 0.01 per update? (KL reached per update, number of actor steps, how often the 20-epoch cap is hit, how often the last step is scaled back.)
2. Is learning stable at that KL (no divergence, no collapse, update KL on target, critic explained variance)?
3. At equal KL, how does full mean compare with k = 8? (Normalised AUC to 100,000 steps, start and final success, paired gains and losses on the 50 shared evaluation seeds, per seed.)

## Expectation (stated before seeing any run)

1. Full mean reaches 0.01 in about 16 to 24 actor steps (the pilot runs spent 0.014 with early stopping at a threshold of 0.015, and
   about 32 steps when not stopped). k = 8 needed all 32 steps for 0.008 at lr 3e-4, so I expect it to need roughly
   1.3 to 2 times as many steps (7 to 10 epochs), well below the cap of 20; the cap should not be hit. Scaled-back last steps are
   expected in a minority of updates for both methods. If the cap is hit in k = 8 updates, the learning rate rather than
   the target limits it and this will be reported.
2. Learning is stable: update KL within 0.0090 to 0.0110 in every update by construction; success rises over 13 updates;
   critic explained variance near 0.7 as before. A larger number of actor steps per batch (the 2048-sample batch is reused for
   up to 20 epochs) raises the ratio clip fraction (I expect 0.15 to 0.35 for k = 8, against about 0.10 before) and may
   make the surrogate gradient noisier; I do not expect divergence.
3. At equal KL, full mean and PSS-style learn at similar speed in early learning, because the first-order gain per unit KL is
   sqrt(energy) and the energy of the PSS basis (0.044 per-state normalised, 0.060 pooled) is of the same order as that of all
   28 directions (0.079, 0.066): expected AUC difference (PSS minus full mean) within +-0.05, sign not predicted, with three
   seeds no significance claim. If full mean learns faster at equal KL this indicates that the eight PSS directions miss
   useful directions; if PSS learns faster it indicates that concentrating the KL budget helps. Either would be a
   finding; a tie is the expectation.

Not used for: selecting hyperparameters of the main suite (the target KL, learning rate and epochs stay as registered).
