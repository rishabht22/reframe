# Phase-2 status

Continuation note. If a later session has only this file, it should still read `GOAL.md` and D-041 before acting.

## 2026-12-14, 02:20 PST

- D-041 is registered. P2-A is specified and not run.
- Square branching pid 1426010 was alive at 02:13 PST, 33/320 states. Do not stop it. Do not read its test split.
- Next command, after the registration commit and the unit tests:

```
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
nice -n 15 /home/rishabh/.conda/envs/reframe/bin/python scripts/run_controlled_adapt.py \
  --config configs/phase2/p2a_controlled_v1.json \
  --out /ICONAS/users/rishabh/reframe/runs/phase2/p2a_controlled_v1
```

- Do not point `--out` at an existing directory.
- After the run, write the check table from `result.json` into `docs/results/p2a_controlled.md`. Do not change the config if a check fails.
