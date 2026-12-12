# Mean-shift PPO source check: Can e5000, original success reward, full mean

Objective: `success_original` (benchmark success, a source objective; role "train"). Checkpoint `can_dppo_e5000`
(SHA-256 `61851045...`), DDIM 8, full mean (U = I, k = D = 28, T = identity), defaults of `configs/rl/default.yaml`
(2 x 128 tanh actor with zero final layer, 2 x 256 critic, clip 0.2, GAE 0.95, gamma 0.99 per low-level step with chunk
discount gamma^m, Adam 3e-4, 2048 decisions per update, minibatch 256, 4 epochs, grad clip 0.5, target KL 0.01,
8 simulator slots, CPU). Runs: `/ICONAS/users/rishabh/reframe/runs/adapt/ppo_can_full_s{0,1,2}_100k`.

Protocol facts. Training stops after the first update that ends at or above 100,000 low-level steps (13 updates,
106,114 to 106,204 steps; the overshoot is below one update). Evaluation uses the stochastic steering policy on 50
fixed evaluation-stream seeds (the same 50 at every evaluation of a seed), 100 episodes at the end (the first 50 are
the same seeds). KL control: exact Gaussian KL(old||new) on the rollout batch, actor early-stop after the minibatch
step that exceeds 1.5 x target; no penalty. The 500,000-step continuation is NOT done yet (it waits for the source-probe
extension to end, per the CPU quota).

## Learning curves (success rate, evaluation episodes n = 50, final n = 100; Wilson 95%)

| steps (seed 0) | succ | | steps (seed 1) | succ | | steps (seed 2) | succ |
|---|---|---|---|---|---|---|---|
| 0 | 0.42 | | 0 | 0.38 | | 0 | 0.46 |
| 16.3k | 0.40 | | 16.4k | 0.44 | | 16.3k | 0.48 |
| 24.5k | 0.48 | | 24.5k | 0.48 | | 24.5k | 0.54 |
| 32.7k | 0.50 | | 32.7k | 0.54 | | 32.7k | 0.50 |
| 40.9k | 0.48 | | 40.9k | 0.44 | | 40.8k | 0.52 |
| 57.2k | 0.50 | | 57.2k | 0.52 | | 57.2k | 0.48 |
| 65.3k | 0.54 | | 65.4k | 0.50 | | 65.3k | 0.60 |
| 73.5k | 0.58 | | 73.5k | 0.58 | | 73.5k | 0.62 |
| 81.7k | 0.60 | | 81.7k | 0.52 | | 81.6k | 0.74 |
| 98.0k | 0.62 | | 98.0k | 0.58 | | 98.0k | 0.72 |
| 106.2k (n=100) | 0.59 [0.49, 0.68] | | 106.2k (n=100) | 0.60 [0.50, 0.69] | | 106.1k (n=100) | 0.70 [0.60, 0.78] |

(Evaluations happen at the first update end past each multiple of 10,000 steps; updates end at about 8.2k step
spacing, so some multiples share an update and do not appear. Each Wilson interval at n = 50 is about +-0.13; it
quantifies evaluation noise only, not across-seed variability.)

Paired comparison, first versus final evaluation on the 50 shared seeds (same initial states):

| seed | fail -> success | success -> fail | success first | success final (same 50 seeds) |
|---|---|---|---|---|
| 0 | 12 | 1 | 0.42 | 0.64 |
| 1 | 14 | 0 | 0.38 | 0.66 |
| 2 | 17 | 2 | 0.46 | 0.76 |

Pooled over the three independent seeds: 43 episodes improved, 3 got worse (sign test p about 1e-9 on episodes; the
seeds are the unit for inference and all three go the same way). Mean success: 0.42 at step 0, 0.63 at the end
(n = 100 each: 0.59, 0.60, 0.70). Normalised AUC over 0 to 100k steps with fixed bounds [0, 1]: 0.511, 0.497, 0.567
(mean 0.525; a policy flat at its own start would give 0.42, 0.38, 0.46). With three seeds no interval or bootstrap is
attached (D-009); the per-seed values above are the result.

## Optimisation diagnostics (per update, 13 updates)

* Update KL (exact, old to new): 0.011 to 0.016 in every update, mean 0.014 (1.4 x target; limit in D-012 is 2 x).
  The actor early-stopped in 5, 2 and 4 of 13 updates (seeds 0, 1, 2); clip fraction about 0.10.
* Distance from the prior ||mu||^2/2 (mean over rollout states): 0.011, then +0.01 to +0.03 per update, 0.28, 0.23, 0.26
  at the end. Mean ||mu||: 0.14-0.17 after update 1, 0.67-0.74 after update 13 (grows roughly linearly, about 0.05 per
  update). Note this is far below the Gaussian-noise scale of 1 per coordinate (|z| about 5.3).
* Critic explained variance on returns, mean over updates: 0.67, 0.73, 0.73. Training-episode success rises from about
  0.4-0.5 to 0.6-0.8, consistent with the evaluations.

## Is 100,000 steps adequate?

It is a measurable learning budget, not a saturated one. Evidence: all three seeds improve on identical-state paired
episodes, and success rises from about 0.42 to about 0.63; the KL budget, not reward sparsity, limits the speed: the
base success is 0.4 to 0.5 so the sparse reward is dense in the advantage sense, the critic explains about 70% of the
variance, and every update spends its full KL allowance (about 0.014) so the distance from the prior grows linearly.
Advantage noise and step size are therefore not the bottleneck at k = D with this objective; the target KL of 0.01 is
(with 13 updates) the binding quantity. Consequences for the suite: 100k steps lies in the early, roughly linear phase,
where AUC differences between methods are driven by the gain per unit KL (which is what the proposal's theory is
about), and a method that needs several more KL units will not reach its plateau in this budget. I do NOT recommend
changing any hyperparameter on this evidence; the 500k continuation (pending) will show where the curve saturates and
whether a longer budget or a larger target KL deserves a validation-objective test. Any such change must be tested on
source or validation objectives only and apply to all methods.

Caveats: three seeds of one objective; evaluation intervals are wide (+-0.13 at n = 50); the 100-episode final point uses
a different n than the others; seed 0 ran under heavy CPU contention (same results by construction, only slower).

## Reproducibility checks

* Regression (edit of `RegistryReward` and the late-evaluation option, commit 382b67e, after seed 0 had run on the
  earlier code): `regress_can_full_s0` (seed 0, new code, 2 updates, 2 evaluations) equals the first two updates and
  first two evaluations of `ppo_can_full_s0_100k` exactly: all training statistics, evaluation summaries and all 100
  per-episode evaluation records are identical (timing fields excluded). So `success_original` training is
  bit-identical before and after the edit; seeds 1 and 2 ran on the new code, seed 0 on the old code.
* Exact resume: `tests/experiments` (toy problem and real Lift) reproduce an uninterrupted run exactly after an
  interruption. Seed streams are shared across methods for a (seed, target): worker count `n_envs` changes the
  noise draws, so all seeds use 8.

## Cost (CPU time is the quota; measured when nothing else of ours ran)

Single process, serial backend, Can, 4 slots, one thread (`cpu_measure.py`, process CPU time):

| part | CPU-s per 1,000 low-level steps |
|---|---|
| training rollout (simulator + batched decode + policy) | 7.5 |
| PPO update (4 epochs on 2048 decisions) | 0.09 |
| evaluation | 7.8 |

Whole runs, process-tree CPU (8 workers): seed 1: 2157 CPU-s for 106,204 training + 142,528 evaluation steps; seed 2:
2136 CPU-s for 106,114 + 139,084; that is 8.7 CPU-s per 1,000 steps counting training and evaluation steps alike (the
parallel version costs about 15% more than the single process because of idle polling and inter-process transfer).
Evaluation is as large as the training: 50 evaluation episodes cost about 12,000 steps (25% of an episode budget per
evaluation at 40-50% success), about 1.35 x the training steps over a 100k run. Wall time at 8 workers without
contention: about 0.65 s per 1,000 training steps for rollouts (seeds 1 and 2: 171 s and 180 s for the 13 rollouts)
and about 1.7 s per 1,000 evaluation steps per run in the same conditions; under contention (seed 0) 7.3 s.
A full 100k run with 50-episode evaluations costs about 2,150 CPU-s (36 CPU-min); with 6 cores that is 6 minutes of
wall time at best.

Device profile: GPU 3 was occupied by another user (`run_gpu3.py` refused: others at 91% compute), so the GPU was
not profiled and nothing waited for it. On CPU the policy part (actor, critic, batched decode) is about 10% of the
rollout time and the PPO update 1%; the simulator is about 90% of the CPU. A GPU could therefore free at most about
10% of the quota, and CPU stays the default device (`--device` is accepted by `scripts/train_target.py`).
