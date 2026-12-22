# REFRAME: adapting frozen diffusion policies for robot manipulation

Pretrained diffusion policies can imitate manipulation skills, but a new objective (place more precisely, finish faster)
usually means retraining. REFRAME studies a lighter option: keep the policy frozen and train a small controller that steers
the random noise the policy starts from. The current question is what a very small controller should steer: the timing of
the gripper, which the usual ranking of noise directions favours, or the motion of the arm.

**Status (2026-12-22):** redesigned; first measurements done, training experiments running, no conclusion yet. `CONTINUE.md` has
the current state, `EXPERIMENTS.md` every registered run, `RESEARCH_PLAN.md` the protocol and `REFRAME_REDESIGN.md` the
specification. The first phase, on nonlinear noise maps, ended with a mostly negative result and is preserved in
`docs/legacy/README.md`.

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

## Running the experiments

Every experiment has a configuration in `configs/redesign/` and writes compact results to `results/<name>/`.

1. Roll out a frozen policy and save its observations.

```bash
python scripts/run_phase_response.py collect --config configs/redesign/b1_can.json
```

2. Rank the noise directions and build the steering interfaces.

```bash
python scripts/build_interfaces.py --config configs/redesign/interfaces_can_v1.json
```

3. Train a matrix of interfaces and seeds. The same command resumes it; `--status` shows progress.

```bash
python scripts/run_matrix.py --config configs/redesign/b2_can_learner.json
```

4. Summarise it seed by seed.

```bash
python scripts/summarise_matrix.py --config configs/redesign/b2_can_learner.json
```

Finished results are never overwritten. To repeat a run, use a configuration with a new name.

## Layout

| Path | Content |
|---|---|
| `reframe/generators`, `reframe/envs` | Frozen diffusion policies; robosuite environments, rewards, snapshots |
| `reframe/phase` | The redesigned study: phase labels, response rankings, steering interface, soft actor-critic, runner |
| `reframe/steering`, `reframe/experiments` | First-phase steering with PPO; seeding and statistics are still used |
| `reframe/transforms`, `reframe/geometry`, `reframe/probes`, `reframe/examples` | First-phase code, partly reusable |
| `configs`, `scripts`, `tests` | Configurations, entry points, tests |
| `results` | Compact results of the redesigned study, one folder per experiment |
| `paper` | The manuscript, in progress; `make -C paper` builds it |
| `docs` | Literature review; records of the first phase in `docs/legacy` |
