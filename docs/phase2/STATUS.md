# Phase-2 status

Continuation note. If a later session has only this file, it should still read `GOAL.md` and D-041 before acting.

## 2026-12-14, 02:40 PST

- Ridge addendum passed 4/4. Sign reward: best linear axis 3.9997, step map 5.6569. Product reward: that axis reaches 16 and wins at update 40.
- P2-B is registered and not run. After this commit, launch it on GPU 3 only if `nvidia-smi` shows no other user's process there. GPU 2 had another user's process at 02:28 PST; recheck. Do not start a second GPU.

```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/rishabh/.conda/envs/reframe/bin/python scripts/run_gpu3.py \
  /home/rishabh/.conda/envs/reframe/bin/python scripts/run_p2b_learn.py \
  --config configs/phase2/p2b_learn_v1.json \
  --out /ICONAS/users/rishabh/reframe/runs/phase2/p2b_learn_v1
```

## 2026-12-14, 02:30 PST

- P2-A is complete: 14/15 checks, C14 missed. Do not edit `configs/phase2/p2a_controlled_v1.json`.
- Next: run `p2a_ridge_v1` only after this registration is committed. Output directory must be new.
- Then learn the step map on the sign reward (H4), same objective first, with a noise sweep. Use GPU 3 if `nvidia-smi` shows it empty. Do not use GPU 2 while another user's process is on it. One GPU until a `#server` notice exists; the owner said not to avoid a free GPU.

```
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
nice -n 15 /home/rishabh/.conda/envs/reframe/bin/python scripts/run_controlled_adapt.py \
  --config configs/phase2/p2a_ridge_v1.json \
  --out /ICONAS/users/rishabh/reframe/runs/phase2/p2a_ridge_v1
```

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
