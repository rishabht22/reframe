# Fit-failure study: reading of the finished cells

The design and the permitted readings are `docs/results/fit_failure_study.md`, committed before these runs. This file applies those readings to the finished raw files. Nothing here is applied to real policies, and no map setting is changed (D-037).

Inventory, checked by `docs/design/checks/fit_failure_audit.py`: 396 files in `runs/fit_failure/raw` and 45 in `raw_a4`, each matching its registered job. The full cell table is `docs/results/fit_failure_audit_table.md`. Cells are paired by dataset seed. With 3 to 5 datasets per structure, only differences on the order of the ideal gain are interpretable. Smooth and varying are not copies of each other: ideal gains differ, and a field-by-field comparison that ignores the structure label found no identical pair.

## Representation

Regression onto one known map, in a random coordinate layout (a1), does not recover the gain. Relative residuals are about 0.86 to 1.00, and the regressed gain is about 0 except for adapted sequential on smooth and varying (share 0.14 and 0.17), which is still a no-go on every dataset. The pre-registered reading says this does not by itself prove the family cannot represent a good map.

The aligned-pairing control (a3) does recover it. The standard map, with the planted pair aligned to the first layer, reaches shares 0.97, 1.00, and 1.00, residuals 0.019, 0.000, and 0.000, and a go on all 15 datasets. Relative to a1, the regression failure in the random layout is about the pairing schedule, not about the angle-network optimiser.

Direct fitting of the planted feature (a4) changes that conclusion for representation of the feature itself. Mean squared correlations are 0.46 to 0.71, against 0.00 to 0.12 for the identity map. Minima are lower on flip: adapted sequential reaches 0.055 on one dataset, and the standard map reaches 0.000 on one dataset. The typical dataset, not every dataset, puts the planted feature in the basis. The same fits have large negative reward gains (about −0.24 to −0.80). The registered reading of that combination is: the feature can be reproduced while the rest of `U^T T^{-1}(x)` is damaged, so reward gain needs more than the feature correlation.

The hypothesis that the basis-adapted forms cannot represent an inside-inside rotation is not supported. Those forms reach mean feature correlations of 0.58 to 0.71. Part of the earlier gate failure is still the pairing used by regression onto one particular map (a1 against a3). It is not a general inability of these families to express the planted feature.

## A good map is not kept under the real noisy budget

Started at the regressed adapted-sequential map (a2), noiseless data at 128 states keep a share of 0.36, 0.45, and 0.54 (flip, smooth, varying). Smooth is a go on 5/5. Flip is mostly no-go. The same start on noisy data at the real budget falls to shares 0.01, 0.22, and 0.31, with no go. The procedure leaves the good map once the advantages are noisy. At 128 noiseless states it already gives up a substantial fraction of the ideal gain, so that start is only partly stable even without noise.

## Optimisation is not the limit when the data are easy

Noiseless advantages and 8× states (b1), true subspace, three starts: every structure is a go on 4/4, shares 0.76 to 1.17. A longer run without early stopping (b2) matches the first start. When data are not the limit, most starts reach a large share of the ideal gain. The failure of the frozen procedure is not the optimiser in that regime.

## Where the gain collapses

In the true subspace (c):

| Cell | What changed | Share of ideal | Goes |
|---|---|---|---|
| c1 | noiseless, 128 × 256 | 0.31, 0.39, 0.55 | mixed |
| c2 | noisy, 128 × 256 (the real budget) | 0.02, 0.03, 0.01 | none |
| c3 | noisy, 1024 × 256 | 0.20, 0.33, 0.30 | none |
| c4 | noisy, 128 × 1024 | 0.18, 0.28, 0.22 | none |

The sharp collapse is the move from noiseless to noisy at the real state and draw counts (c1 to c2). Eight times as many states (c3) or draws (c4) lifts the share from about 0.02 to about 0.2–0.3 and still produces no go in these samples. The two enlargements are similar, so this study does not separate the number of states from the number of draws. Neither enlargement restores the noiseless result.

## The estimated basis is not the binding constraint at the real budget

At the noisy real budget, `U_R` with k = 8 (d1) reaches shares 0.04, 0.09, and 0.08. k = 16 (d2) reaches −0.06, 0.00, and 0.03. Both fail, as does the true subspace at the same budget (c2). Widening the basis does not close the gap. The planted coordinates are not recovered by fitting at this budget even when the basis is the true three-dimensional subspace.

When the data are noiseless and 8× larger, `U_R` with k = 8 (d3) does reach shares 0.60, 0.63, and 0.84, all goes, against 0.76 to 1.17 in the true subspace (b1). k = 16 is slightly worse (0.54, 0.55, 0.77). The estimated basis costs some gain in the regime where fitting otherwise works. It does not explain the collapse at the real noisy budget.

## Signal strength

Raising the linear loading of the planted pair (e1) does not give a usable ladder. At the higher loadings the ideal gain itself becomes small or negative (about −0.02 to −0.55). No e1 setting puts 80% of datasets at half their own positive ideal gain. Shares in that cell are not interpretable once the ideal gain crosses zero.

Raising the nonlinear strength (e2), with the ideal gain measured per dataset:

- Nominal 60% ideal: 0/24 datasets reach half the ideal gain. No goes.
- Nominal 120% ideal: 0/24 reach half the ideal. Go verdicts appear (11/15 for `U_R`, 6/9 for the true subspace), which is the 15% gate, not half the planted gain. Mean shares are 0.10 to 0.28.
- Nominal 240% ideal: every dataset is a go, but only 5/24 reach half the ideal gain (3/15 for `U_R`, 2/9 for the true subspace). Mean shares are 0.15 to 0.73.

The registered 80% half-ideal rule is met at none of the tested strengths, for either basis. A go under an enormous planted gain still leaves most of that gain unrecovered. The 30% ideal gain used in the gate is below what this fitting procedure resolves at the real budget.

## What this explains, and what it does not

On this planted family, a good map can be found when the advantages are noiseless and the states are plentiful, including from the ordinary initialisation. At the real noisy budget the same procedure, started at a good map or from scratch, in the true subspace or in `U_R`, does not keep a useful share of the ideal gain. More draws or more states, by a factor of eight, are not enough. The architecture can express the planted feature under a direct feature objective, and an aligned pairing can regress the known map, but that feature fit damages the reward gain.

These statements are about one rotated pair with an angle given by one other coordinate. They do not say that every nonlinear structure would fail, or that a different architecture, objective, or budget would fail. They are an explanation of the synthetic gate, not a new real-data method.
