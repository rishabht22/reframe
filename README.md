# REFRAME: adapting frozen diffusion policies for robot manipulation

Pretrained diffusion policies can imitate manipulation skills, but a new objective (place more precisely, finish faster)
usually means retraining. REFRAME studies a lighter option: keep the policy frozen and train a small controller that steers
the random noise the policy starts from. The current question is whether the useful steering directions change with the
phase of the task, such as grasping or placing.

**Status (2026-12-22):** redesigned, with no new results yet. `CONTINUE.md` has the current state, `RESEARCH_PLAN.md` the
protocol and `REFRAME_REDESIGN.md` the specification. The first phase, on nonlinear noise maps, ended with a mostly negative
result and is preserved in `docs/legacy/README.md`.

## Setup

Ubuntu 24.04, Python 3.11, [uv](https://docs.astral.sh/uv/). No GPU needed.

```bash
bash scripts/setup_cloud.sh
source ../reframe_work/venv/bin/activate
export MUJOCO_GL=osmesa OMP_NUM_THREADS=1
```

```bash
python scripts/fetch_checkpoints.py   # released DPPO/DSRL policies, verified by SHA-256
```

```bash
python -m pytest -q
```

Large files go to `artifacts/`; set `REFRAME_ROOT` to use another location.

## Existing training entry point

The PPO steering runner from the first phase works here once the checkpoints are present:

```bash
python scripts/train_target.py --help
```

Commands for the redesigned method, its evaluation and its analysis will be added with the code.

## Layout

| Path | Content |
|---|---|
| `reframe/generators`, `reframe/envs` | Frozen diffusion policies; robosuite environments, rewards, snapshots |
| `reframe/steering`, `reframe/experiments` | Steering actor, PPO, resumable runner, seeding, statistics |
| `reframe/transforms`, `reframe/geometry`, `reframe/probes`, `reframe/examples` | First-phase code, partly reusable |
| `configs`, `scripts`, `tests` | Configurations, entry points, tests |
| `docs`, `paper` | Records of the first phase; the manuscript, not yet rewritten |
