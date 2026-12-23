# REFRAME: adapting frozen diffusion policies for robot manipulation

Pretrained diffusion policies can imitate manipulation skills, but a new objective (place more precisely, finish faster)
usually means retraining. REFRAME studies a lighter option: keep the policy frozen and train a small controller that steers
the random noise the policy starts from. The current question is what a very small controller should steer: the timing of
the gripper, which the usual ranking of noise directions favours, or the motion of the arm.

**Status (2026-12-23):** the protocol is frozen and the final training runs are in progress; there is no conclusion yet. `CONTINUE.md` has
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

Every experiment has a configuration in `configs/redesign/` and writes compact results to `results/<name>/`. Every command can be
stopped and started again; it continues where it was.

1. Roll out the frozen policies and rank their noise directions (the same for `can_e8000` and `square`).

```bash
python scripts/run_phase_response.py collect --config configs/redesign/b1_can.json
```

```bash
python scripts/build_interfaces.py --config configs/redesign/interfaces_can_v1.json
```

2. Train the final comparison, 135 runs of about 50 minutes each. `--status` shows progress.

```bash
python scripts/run_matrix.py --workers 4 --config configs/redesign/d1_can_success.json configs/redesign/d2_can_precise.json configs/redesign/d3_can_fast.json
```

3. Run the registered analysis, then the secondary measures.

```bash
python scripts/confirmatory.py --spec configs/redesign/confirmatory.json
```

```bash
python scripts/secondary.py --spec configs/redesign/confirmatory.json
```

4. Follow-up experiments: number of directions (E1), position error (E2), recorded paths (E3), no random noise (E4).

```bash
python scripts/run_matrix.py --workers 4 --config configs/redesign/e1_number_of_directions.json
```

```bash
python scripts/replay_controllers.py --config configs/redesign/e2_object_error.json
```

`EXPERIMENTS.md` names the configuration and the analysis script of every experiment, including the development runs.

5. Regenerate every number, table and figure of the paper, then build it.

```bash
python scripts/make_numbers.py
```

```bash
python scripts/make_tables.py
```

```bash
make -C paper
```

The figure scripts are in `scripts/figures/`; each names its command in its first lines.

Finished results are never overwritten. To repeat a run, use a configuration with a new name.

## Layout

| Path | Content |
|---|---|
| `reframe/generators`, `reframe/envs` | Frozen diffusion policies; robosuite environments, rewards, snapshots |
| `reframe/phase` | The redesigned study: response rankings, steering interface, objectives, baselines, training runner |
| `reframe/steering`, `reframe/experiments` | First-phase steering with PPO; seeding and statistics are still used |
| `reframe/transforms`, `reframe/geometry`, `reframe/probes`, `reframe/examples` | First-phase code, partly reusable |
| `configs`, `scripts`, `tests` | Configurations, entry points, tests |
| `results` | Compact results of the redesigned study, one folder per experiment |
| `paper` | The manuscript, in progress; `make -C paper` builds it |
| `docs` | Literature review; records of the first phase in `docs/legacy` |
