# Where the work stands

Updated 2026-12-22. Read this first after an interruption, then act on "Next action". Keep it short and current.

## State

- Stage A (audit) is under way. The simulator, renderer and existing PPO runner work on this CPU container.
- No experiment of the redesigned project has run. No jobs are running.
- The method in `RESEARCH_PLAN.md` is provisional.

## Next action

1. Get the released checkpoints: `python scripts/fetch_checkpoints.py`. This needs `drive.google.com` and
   `drive.usercontent.google.com` in the environment's allowed hosts. Without them no robot experiment can run.
2. Run the checkpoint-dependent tests, then the base success of `can_dppo_e5000`, `can_dppo_e8000` and
   `square_dsrl_td100_e3000` (`scripts/eval_base.py`). Compare with
   `docs/legacy/EXPERIMENTS.md`.
3. Finish the literature check from the papers themselves (needs `arxiv.org`). Closest so far: PSS (2609.33765), LoRN
   (2611.23628), LP-DS (2606.01151), DSRL (2506.15799).
4. B1 (response per phase) is coded and tested on synthetic data: `scripts/run_phase_response.py`. Set the phase thresholds
   from development rollouts, commit `configs/redesign/b1_*.json`, add the rows to `EXPERIMENTS.md`, then run. It decides G1.

## Restarting in a new container

    bash scripts/setup_cloud.sh
    source ../reframe_work/venv/bin/activate
    export MUJOCO_GL=osmesa OMP_NUM_THREADS=1
    python scripts/fetch_checkpoints.py
