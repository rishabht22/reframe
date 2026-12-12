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

Settings: configs/probes/gonogo_power_settings.json. Jobs: configs/probes/gonogo_power_jobs.json (20 datasets per structure at 30% and at 15%, 100 at 0%, fresh seeds from 500000). Committed before the first dataset. Results: pending.
