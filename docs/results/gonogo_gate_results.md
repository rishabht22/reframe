# Synthetic go/no-go gate: results

Protocol: gonogo_gate_protocol.md. Decisions: D-024, D-028, D-030, D-031. Raw files: runs/gonogo_gate/tuning_complete on the NAS.

## Noiseless fits, basis-adapted parallel form (24 datasets, 30% ideal gain)

Mean gain over the linear basis, counting a dataset without a selected map as zero.

| Structure | Known ideal map, true subspace | Fitted, true subspace | Fitted, estimated U_R |
|---|---|---|---|
| flip | 0.377 | 0.022 | 0.050 |
| smooth | 0.369 | 0.013 | 0.055 |
| varying | 0.327 | 0.015 | 0.063 |

No fit reached a go.

## Tuning (15 datasets per candidate, 30% ideal gain, noisy data)

| Form | Setting | Score on validation | Verdicts on the synthetic test states |
|---|---|---|---|
| parallel | p.8 values | +0.0308 | 15 no-go |
| parallel | hidden 16 | +0.0315 | 13 no-go, 2 no map selected |
| sequential | p.8 values | +0.0500 | 15 no-go |
| sequential | hidden 16 | +0.0495 | 14 no-go, 1 inconclusive |

Chosen by the committed rule: sequential form, p.8 values. The lead over hidden 16 is 0.0005, so the choice is weak. None of the 60 runs gave a go. The validation score is optimistic, because checkpoints are selected on the same states.

## Power study

Settings: configs/probes/gonogo_power_settings.json. Jobs: configs/probes/gonogo_power_jobs.json (20 datasets per structure at 30% and at 15%, 100 at 0%, fresh seeds from 500000). Committed before the first dataset (05435a6). All 220 datasets finished on 2026-12-12 at 17:06, without errors. Raw files: runs/gonogo_gate/power on the NAS.

| Ideal gain | Structure | Datasets | Go | No-go | No map selected | Mean measured gain |
|---|---|---|---|---|---|---|
| 30% | flip | 20 | 2 | 15 | 3 | 0.011 |
| 30% | smooth | 20 | 2 | 16 | 2 | 0.026 |
| 30% | varying | 20 | 1 | 17 | 2 | 0.014 |
| 15% | flip | 20 | 0 | 14 | 6 | -0.006 |
| 15% | smooth | 20 | 0 | 16 | 4 | -0.005 |
| 15% | varying | 20 | 0 | 18 | 2 | -0.009 |
| 0% | none | 100 | 0 | 54 | 46 | -0.016 |

The mean gain counts a dataset without a selected map as zero.

**The gate failed.** The rule asks for at least 80% go at a 30% ideal gain in each structure. The shares are 10%, 10% and 5% (Wilson 95% intervals [3%, 30%], [3%, 30%] and [1%, 24%]).

- False go: 0 of 100 at zero gain (Wilson 95% interval up to 3.7%). A go from this procedure would be credible.
- False no-go: 48 of 60 at a 30% ideal gain. In these cases the interval excludes a 15% gain for the fitted map, although a much better map exists. A no-go therefore says something about the fitted map and nothing about the best possible map.
- The linear energy was detected in all 220 datasets.

Consequence (D-028, D-031): gate_passed is false. On the real data, "no-go" and "no map selected" are reported as inconclusive about nonlinear maps.

