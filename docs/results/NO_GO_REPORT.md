# No-go report for the linear generality study (D-037, D-043)

Written 2026-12-14, 14:06 PST, after the Square matched-KL audit. This file is the p.15 outcome of D-037. It does not regrade the Can e5000 map, and it does not close the separate phase authorized by D-041.

## What was measured

D-037 items 1 to 3 are finished.

1. Can e5000 matched KL, including the frozen trained map (`docs/results/kl_matched_check.md`, D-038). The map does not learn faster than the PSS-style basis. Informed 8-direction bases stay within 0.05 mean AUC of full steering. Random is slower on every seed.
2. The energy-to-learning link on that policy is only a coarse split: random frames, which have lower energy, learn more slowly. Among the informed bases, reward-linear has lower test energy than PSS-style and higher AUC.
3. Can e8000 and Square use the same linear protocol (D-039, D-043, `docs/results/linear_generality.md`). Informed 8-direction means stay within 0.05 AUC of full steering on both policies. PSS-style and reward-linear stay within 0.05 of each other. Random is slower on one of three seeds on each policy. On both policies the success rate barely moves in 100,000 steps. On Square every final Wilson interval contains that run's start rate.

The sealed test energies still rank random frames below the informed bases. Those energy gaps do not appear in the Can e8000 or Square learning curves.

## The bounded result

Informed steering in 8 directions matches full steering in 28 directions in mean AUC, at a latent KL of 0.01 per update, on three frozen policies. On Square that match is a match of flat curves. A paper that claims the choice of linear basis determines robosuite adaptation is not supported. A paper is not forced from this study.

## What this report does not do

D-037's map gain of −9.7% [−22.0%, +4.9%] stands. The test splits of `ext_can_e5000_v1`, `ext_can_e8000_v2`, and `ext_square_td100_e3000_v2` stay sealed. No further linear run is added to obtain the missed random-slower prediction.

D-041 authorized a new phase on new data. Its bandit results are a different question and are not evidence for the claim this report declines.
