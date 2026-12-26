> README of phase two (finished 24 December 2026), kept as it was. Its paper is now in this folder, so `make -C paper` below means `make -C paper/phase_two`. The current phase is described in the main `README.md`.

# REFRAME: adapting frozen diffusion policies for robot manipulation

Pretrained diffusion policies can imitate manipulation skills, but a new objective (place more precisely, finish faster)
usually means retraining. REFRAME studies a lighter option: keep the policy frozen and train a small controller that steers
the random noise the policy starts from. The current question is what a very small controller should steer: the timing of
the gripper, which the usual ranking of noise directions favours, or the motion of the arm.

**Status (2026-12-24):** all experiments are finished and the manuscript is complete. In three settings of the simulated task Can, four "balanced" directions learn better than the four
directions the usual ranking picks: +0.080 in the area under the success curve, 95% interval [0.064, 0.095], ten training seeds. The usual ranking does about as well as steering the gripper alone. An
important limit: on the original task, simply halving the noise of the frozen policy works as well as training. Training pays off for the two new objectives, where less noise hardly helps. On the task Square no form of
steering helped, so it has no training comparison. `EXPERIMENTS.md` lists every registered run with its prediction and outcome, `RESEARCH_PLAN.md` the protocol, `CONTINUE.md` the current state and `REFRAME_REDESIGN.md` the specification.
The first phase, on nonlinear noise maps, ended with a mostly negative result and is preserved in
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

4. Follow-up experiments. E1 trains with two and eight directions; the others evaluate the finished controllers again.

```bash
python scripts/run_matrix.py --workers 4 --config configs/redesign/e1_number_of_directions.json
```

```bash
for c in configs/redesign/e2_object_error.json configs/redesign/e[3-6]_d*.json; do python scripts/replay_controllers.py --workers 4 --config $c; done
```

| | Question | Analysis |
|---|---|---|
| E1 | two, four or eight directions | `scripts/number_of_directions.py` |
| E2 | a wrong object position | `scripts/replay_table.py --config configs/redesign/e2_object_error.json` |
| E3 | how episodes fail | `scripts/failure_analysis.py --config configs/redesign/e3_failures.json` |
| E4 | acting without any random noise | `scripts/replay_table.py`, the three `e4_*` files |
| E5 | acting without the random noise in the steered directions | `scripts/own_noise.py --config configs/redesign/e5_acting_without_own_noise.json`, `scripts/failure_analysis.py --config configs/redesign/e5_failures.json` |
| E6 | acting with less random noise | `scripts/replay_table.py`, the three `e6_*` files |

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
| `paper` | The manuscript; `make -C paper` builds it |
| `docs` | Literature review; records of the first phase in `docs/legacy` |
