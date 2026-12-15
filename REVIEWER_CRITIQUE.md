# Reviewer critique

Written 2026-12-14 as an internal objection list. It is not a review of a finished paper.

## Major

1. The robot result is negative, and it is the only naturally trained policy on which a source-trained nonlinear map was compared with linear steering. Three seeds and a flat Square curve do not support a general claim about diffusion-policy adaptation.
2. `p2f_discover_v1` scored 8/8 on one sign-interaction reward at unit noise. It recovers the pair through D=28, including after a permutation, and it refuses a linear reward. A dense rotation leaves the identity. Told-pair closed-loop leads are still not evidence of coordinate discovery. This scan has not been run on a robot policy, on a second reward family, or at the noise level where the told pair collapsed.
3. Accessible energy does not rank the learning curves the paper cares about: reward-linear versus PSS-style on Can, the product reward at update 40, and the D=16 schedule, whose selected energy is 0.862 and whose update-40 return matches the identity.
4. The synthetic gate recovered a 30% planted gain in 5 of 60 datasets. That procedure is what failed on Can. A new scan has to be judged on a fresh sample, not by relaxing the old 80% rule.
5. Several manuscript numbers were worded past the artifacts. The corrections in `b54e013` fix the ones checked here. An interval on the trained-map energy is still not traced to a field in the frozen json. A reviewer who finds one more such gap will discount the tables.

## Minor

1. "Strongest linear basis" was stronger than the comparison, which was the better of two validation scores.
2. The nominal 100,000-step budget and the executed 105,827–106,313 training steps were easy to confuse. AUC does not include the overshoot except as an interpolation knot. Final success does.
3. The D-026 step-total read is a real, limited leak. Keeping the states and reporting the sensitivity is the right disclosure. It is not a clean split.
4. D-029's repeated vectors are real: 354 in the fit and validation files. The low 32 bits of one reproduced pair are not equal, so the written mechanism is not the whole story. Version 2 separates that pair.
5. Three training seeds are stated as not a significance claim. That disclaimer does not make the robot comparison precise.

## What would still justify rejection

A source-only method that works only on the axis-aligned sign interaction used to design it, with no robot transfer and no account of when a dense rotation makes the family useless, is a note on a construction. The rotated cells of the current run are the control for that objection. They are not scored yet.

## What is already solid

The identity and the oracle residual have different finite-horizon returns on the mixed reward, in closed form and in stochastic runs. Preservation is a property of a stated map class, not of an unconstrained network. The historical Can failure is reported with its interval.
