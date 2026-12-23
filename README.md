# REFRAME: where to steer a frozen diffusion policy

A pretrained diffusion policy can be adapted to a new objective without changing its weights, by choosing its input noise instead of
drawing it at random. This repository studies **in which phase of a manipulation task (reach, grasp, transport, place) this
steering pays off, and whether that phase can be found from the pretrained policy's own rollouts**.

What we found: one phase carries most of the improvement in benchmark success, the grasp on Can and the reach on Square, and a score from the frozen policy's rollouts names it before
adaptation. Steering only this phase saves training, but with enough training steering all phases ends higher. On Can, halving the noise in the grasp without any learning already gives most of the gain.
On Square and for a second Can policy it does not. The numbers are in `results/summary.txt`, the paper is in `paper/main.pdf`.

Tasks: Can and Square from robosuite/robomimic, with the released DPPO and DSRL diffusion policies. Everything runs on four CPU cores.

## Setup

Ubuntu with Python 3.11. No GPU.

    bash environment/setup.sh ~/reframe_ws      # packages, checkpoints (hash-checked), writes ~/reframe_ws/env.sh
    . ~/reframe_ws/env.sh
    python -m pytest -q tests/steer tests/envs/test_fast_env.py

## Reproduce

    bash scripts/run_main.sh                        # all runs, about 24 hours on 4 cores, restartable
    bash scripts/pack_results.sh                    # raw runs -> results/, and the analysis
    make -C paper                                   # analysis, figures, tables, numbers and PDF from results/

`results/` holds the per-episode records of the registered runs, so the last line works without running any experiment. The protocol was
registered in `RESEARCH_PLAN.md` before the first main run. `EXPERIMENTS.md` lists every run, including the failed pilots.
`python scripts/check_claims.py` compares every claim in `claim_manifest.json` with the results.

## Layout

| Path | Content |
|---|---|
| `reframe/steer/` | phases, steering score, steering interfaces, learner, adaptation runs, analysis |
| `reframe/envs/` | simulator wrapper, with a fast C++ stepper that reproduces the original |
| `reframe/generators/` | loader for the released diffusion policies |
| `scripts/` | data collection, runs, analysis, figures |
| `results/` | per-episode records of every registered run |
| `paper/` | manuscript |
| `docs/legacy/` | the first REFRAME project (nonlinear noise maps), kept as a record |

`CONTINUATION.md` says where the work stands.
