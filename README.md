# REFRAME: An Efficiency Law for Noise Steering of Pretrained Robot Diffusion Policies

A pretrained robot diffusion policy can succeed or fail from exactly the same initial state, depending on the random noise it draws. Noise steering trains a small controller that chooses this noise while the policy itself stays
frozen. It works very well on some policies and makes others worse. This project asks what decides this, and whether it can be known before training.

**The answer in four sentences.**

1. The outcome of a frozen policy varies with the initial state and with the noise, and only the second part can be steered.
2. The gain of a small change is set by a correlation: how well the controller's critic predicts the outcome on held-out rollouts of the frozen policy (its *efficiency*).
3. The KL divergence that PPO accumulates is the number of updates times the KL limit times the decisions per episode, whether the policy improves or not.
4. A steered policy is a frozen policy again, so one can roll out, train a critic, take a step whose size follows from the critic's efficiency, and repeat until nothing can be predicted any more (*iterative noise steering*). The same number compares
   critics on recorded rollouts, before any controller is trained.

**Status:** the paper is in `paper/`; the final algorithm is being tested on all 14 held-out policies (stage Y16, D-075), followed by ablations and policies that see through a camera. Every experiment was registered with a pass rule before it ran. `CONTINUE.md` has the current state, `EXPERIMENTS.md` every run with its outcome,
including the predictions that failed, `RESEARCH_PLAN.md` (section 10) the protocol, `DECISIONS.md` (from D-055) the reasons, `docs/phase3/THEORY.md` the theory in plain steps, and `docs/phase3/GUIDE.md` a guide to explaining it. All results are from simulation, with released policies for
RoboMimic manipulation and locomotion.

Earlier phases are kept: the second paper, on which noise directions to steer, is in `paper/phase_two/` with its own `README.md`; the first phase is in `docs/legacy/`. `REFRAME_REDESIGN.md` is the owner's specification.

## Setup

Ubuntu 24.04, Python 3.11, [uv](https://docs.astral.sh/uv/). No GPU needed; everything ran on four CPU cores.

```bash
bash scripts/setup_cloud.sh
source ../reframe_work/venv/bin/activate
export MUJOCO_GL=osmesa OMP_NUM_THREADS=1
```

```bash
python scripts/fetch_checkpoints.py   # released DPPO and DSRL policies, verified by SHA-256
```

```bash
python -m pytest -q
```

Large files go to `artifacts/` (not in git), compact results to `results/<name>/`. Finished files are skipped, so a stopped command goes on when it is started again. To repeat an experiment, copy its configuration and change
the name.

## Running the experiments

Each stage has a configuration in `configs/phase3/`. Hypotheses H1 to H11 are in `RESEARCH_PLAN.md` and `DECISIONS.md`.

**Record the frozen policies, fit controllers, predict, then run them** (H1, H2, H4, H5):

```bash
python scripts/start_luck.py configs/phase3/y1_recordings.json --workers 4
```

```bash
python scripts/measure.py configs/phase3/y2_law.json --workers 4   # efficiencies and predictions, no simulator
```

```bash
python scripts/deploy.py configs/phase3/y2_law.json --workers 4    # the same controllers on new starts
```

**Train with PPO** (H3, H7, H8):

```bash
python scripts/train_matrix.py configs/phase3/y3_training.json --workers 4
```

```bash
python scripts/train_matrix.py configs/phase3/y6_budget.json --workers 4   # with a KL limit per episode
```

**Scale the trained controllers to one nat** (H6): the steps `measure`, `run` and `judge` of

```bash
python scripts/trained_law.py configs/phase3/y4_trained.json measure
```

**Iterative noise steering** (H9, H10), with the control that uses only the first iteration, and PPO with as many simulator steps (H11):

```bash
python scripts/path.py configs/phase3/y7_rounds.json run --workers 4
```

```bash
python scripts/one_big_step.py configs/phase3/y7_rounds.json --workers 4
```

```bash
python scripts/train_matrix.py configs/phase3/y9_long_ppo.json --workers 4
```

The runs above belong to the first version of the algorithm (mean shift, six steps of three nats). **The final algorithm** (`scripts/steer.py`, `reframe/luck/td.py`) on 14 held-out policies, and PPO with as many simulator steps (H23 to H27):

```bash
python scripts/steer.py configs/phase3/y16_ours.json --workers 4
```

```bash
python scripts/train_matrix.py configs/phase3/y14_ppo.json --workers 4   # nine policies; y16_ppo.json has the other five
```

```bash
python scripts/final.py configs/phase3/y16_final.json --workers 4   # every final controller on the same new initial states
```

**Policies that see through a camera** (H21, H22); the checkpoints need `python scripts/fetch_checkpoints.py --images`:

```bash
python scripts/steer.py configs/phase3/y15_ours.json --workers 4
```

**Development of the final algorithm:** complete runs with `configs/phase3/x56_final.json` (chosen; rule in `scripts/choose.py`), ablations with `x59_ablations.json`, the comparison of 21 critics on recorded rollouts with `scripts/critic_bench.py`, and the gain of a step
as a function of its size with `scripts/step_response.py configs/phase3/x60_step_response.json`.

**Apply the registered rules:**

| Hypotheses | Command |
|---|---|
| H1 to H5 | `python scripts/stage_y.py` |
| H6 | `python scripts/trained_law.py configs/phase3/y4_trained.json judge` |
| H7 | `python scripts/walk.py configs/phase3/y5_walk.json judge` |
| H8 | `python scripts/budget.py configs/phase3/y6_budget.json configs/phase3/y3_training.json` |
| H9, H10 | `python scripts/rounds_judge.py configs/phase3/y7_rounds.json` |
| H11 | `python scripts/long_ppo.py judge configs/phase3/y7_rounds.json` |
| H16 to H20 (final algorithm with its earlier critic) | `python scripts/judge_y14.py` |
| H21, H22 | `python scripts/stage_y15.py judge` |
| H23 to H27 | `python scripts/judge_y14.py y16` |

Checks: `scripts/recheck_law.py` computes the main test a second time with separate code, `scripts/compare_simulators.py` runs the same episodes in the compiled simulator and in RoboSuite, `scripts/persistence.py`
measures how much successive PPO updates have in common, `scripts/importance.py` compares the law with importance sampling.

## Building the paper

```bash
make -C paper   # writes every number and table from results/, then compiles
```

The figures are drawn by `scripts/figures/`; each script names its command in its first lines. `claim_manifest.json` lists for every number in the paper the file it comes from.

## Layout

| Path | Content |
|---|---|
| `reframe/luck` | This phase: critics ("judges" in the code), efficiency, controllers, training with PPO and temporal differences |
| `reframe/fastsim` | Compiled control loop for the RoboMimic tasks, 4 to 5 times faster than RoboSuite, locomotion, and the camera (`vision.py`) |
| `reframe/generators`, `reframe/envs` | The frozen diffusion policies; RoboSuite environments |
| `reframe/steering` | PPO |
| `reframe/phase`, `reframe/transforms`, `reframe/geometry`, `reframe/probes`, `reframe/examples`, `reframe/experiments` | Earlier phases, partly used here |
| `configs`, `scripts`, `tests`, `results` | Configurations, entry points, tests, compact results |
| `paper`, `docs` | Manuscript; theory, literature, records |
