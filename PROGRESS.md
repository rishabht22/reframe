# Progress

Facts only, newest at the bottom. The first phase's log is `docs/legacy/PROGRESS.md`.

## Log

### 2026-12-22

- The owner redesigned the project. The specification is saved verbatim in `REFRAME_REDESIGN.md` (D-045).
- Cloud container: 4 CPU cores (Xeon, 2.3 GHz), 15 GB RAM, no GPU, no access to the lab file server.
- CPU environment built from PyPI: Python 3.11.18, torch 2.4.0, MuJoCo 3.1.6, robosuite 1.4.1 (`scripts/setup_cloud.sh`).
  Headless rendering of Can works with OSMesa.
- Large-file paths now come from `REFRAME_ROOT` (`reframe/paths.py`).
- Tests: the environment, steering, reward, seeding, runner and example tests pass. Tests that load a released checkpoint
  cannot run yet, and parity tests against the DPPO and DSRL code need clones that are not here.
- `test_cap_mode_is_bit_identical_to_before` stored weight hashes from the lab CPU. Here the same update agrees to 4e-6
  relative, so the test now compares numbers when the hashes differ.
- Simulator speed with random actions: 87 to 109 steps/s for each of four parallel processes, about 390 in total.
- Phase labels, response matrices and the B1 runner are written and tested on synthetic decoders (`tests/phase`). The
  rehearsal found two problems before any real data: the global basis ignored natural phase frequencies (fixed), and the
  largest of many noisy gains could pass G1 by luck (the gate now also needs an interval above zero).
- The released checkpoints could not be downloaded: `drive.google.com` is blocked by the network policy.
- The owner then allowed the needed hosts. All ten released files were downloaded and match the recorded sizes and SHA-256.
- Web searches found no paper that conditions a noise-steering subspace on the task phase. This is a first pass from search
  results only; no paper has been read for the redesign yet.
- Base success reproduced (200 episodes each, first-phase seeds and protocol): Can e5000 95, Can e8000 151, Square td100 98.
  The first phase had 96, 149 and 97; all lie inside the new 95% intervals. Per-episode outcomes: `results/base_success/result.json`.
- Tests with checkpoints present: everything passes except 20 parity tests that need clones of the DPPO/DSRL code. Those now
  skip with that reason instead of failing.
- Literature: twelve papers downloaded; PSS mostly read, the others searched or abstracts only (`docs/literature/REDESIGN_REVIEW.md`).
  PhaForce already routes force corrections by phase in action space, so only the noise-space version is open.
- Added a small SAC learner, a phase-aware steering interface, a resumable runner, an interface builder, a matrix driver and
  a per-seed summary, all tested on toy problems. One gradient step costs about 13 ms of CPU (2 layers of 256, batch 256).
- LaTeX with IEEEtran is installed in this container; a robotics venue is the target, so the ICML style is not needed.

- B1 (phase-specific directions): gate passed on Square's transport phase only, prediction missed. The cause is that the gripper
  command dominates the response everywhere else. The question was changed (D-049).
- C1 (40 fresh episodes per policy): the gripper holds 97 to 98% of the raw response on all three policies. A raw-ranked basis of four
  directions keeps 0.45 to 0.53 of the arm motion, a balanced one 0.63 to 0.73. At k = 8 the gap is 0.04 to 0.07.
- The training runner works on the real simulator, including resume (short run, not a result).
- B2 (learner selection) started.
- Measured cost with learning: about 1,200 environment steps per minute and run, four runs at a time. A 100,000-step run takes about 80
  minutes, so four cores finish about three runs per hour.
- One first-phase test (`test_tf_parity.py`) needed 12 GB because it kept autograd state, and was killed by the kernel while training ran.
  Training was not affected. The test now runs without autograd and passes.
- `tests/geometry` (20 tests) and `tests/transforms` (78 tests) pass here, so every test folder has now been run in this container.
- First paper figure generated from committed results: `scripts/figures/channel_response.py`.
- Literature gate passed with a narrowed claim (`docs/literature/REDESIGN_REVIEW.md`): high sensitivity near gripper switches is already
  known, its effect on choosing steering directions is not covered by any paper found.
- New manuscript started in `paper/` (IEEE style, three pages, compiles). Related work, method, setup and the C1 section are written;
  parts that need training results are marked in red. Its numbers come from `scripts/make_numbers.py`, which also fills
  `claim_manifest.json`. The ICML draft moved unchanged to `docs/legacy/paper_icml/`.
- B2, seed 100: full steering with soft actor-critic lowered Can success in all four settings (0.60 before; 0.27, 0.13, 0.45, 0.22 after).
  The critic overestimates; no coding error found. Fallback registered before seed 101 finished (D-050, B2b).
- B2 finished: gate G2 failed. Full steering with soft actor-critic lost 17 to 38 points of success in every setting, two seeds each.
  B2b, the same test with PPO, started.
- B2b finished: gate G2 passed. The best of four PPO settings took full steering on Can from 0.46 to 0.65 (two seeds). Both predictions
  missed: the first phase's setting gained only 0.09, and larger updates gave worse learning, not better.
- The balanced and arm-only bases turn out to be the same subspace at k = 4 (overlap above 0.99), so only balanced is trained. B3 started.
- C2 (policy evaluations only): for a one-unit shift inside four directions, balanced directions move the commanded hand 21, 19 and 11 mm, raw
  directions 8, 5 and 7 mm (Can 5000, Can 8000, Square). The gripper flips about equally often on Can and less often on Square. One of two predictions failed.
- B3 finished, 15 runs: mean AUC 0.525 raw, 0.556 balanced, 0.552 gripper-only, 0.446 random, 0.534 all 28. Two repeated runs were identical to B2b.
- The new objective, the residual baseline and the constant-noise baseline are merged; all 35 tests in `tests/phase` pass, one of them on real Can episodes.
- Audit of the PPO learner (stage A, read in the code): only executed training steps count toward the budget; an episode that ends by the time limit
  bootstraps from the critic, one that ends in success does not; advantages are cut at episode ends; evaluation uses its own reset and noise streams. All
  planned resets for seeds 200 to 209 were checked in advance: no repeats and no overlap between training and evaluation, for D1, D2 and D3.
- Confirmatory protocol written before B4 to B6 reported (D-052). B4, B5 and B6 started at 19:43 UTC.
- B4: full steering does not improve Square (0.54 to 0.43 in 200,000 steps). Square has no training comparison (D-053).
- B5 and B7: full steering improves two new objectives with Can e8000, precise placement (0.40 to 0.68) and a deadline (0.34 to 0.51).
- B6 and B6b: residual actions gain nothing at any of four sizes. A constant noise vector found by search reached 0.58 and 0.79 on Can e5000, level with full steering.

### 2026-12-23

- B8: without the random part of the noise the frozen policy and every trained controller fail (success 0.01 to 0.07). The robot stops at the can with the gripper open.
- All development experiments have reported. Plan 1.0 frozen at commit 3f7ba8d; D1 to D3 (135 runs, seeds 200 to 209) started at 00:40 UTC.
- C3, C3b, C4, C4b and C5, all on frozen policies or development controllers: the policies need some noise, but on Can less than they have, and it matters which directions
  it lies in. Several predictions failed (`EXPERIMENTS.md`). C5 repeats a published test (DS-GRPO) and is credited to it.

### 2026-12-24

- D1 to D3 finished at 05:23 UTC, all 135 runs. The registered comparison: balanced minus raw is +0.080 AUC, 95% interval [0.064, 0.095], ten seeds, every seed positive.
  Raw and gripper-only directions cannot be told apart. Four balanced directions are at least level with all 28. Outcome, failed predictions and caveats: `EXPERIMENTS.md`.
- E1 (number of directions) started at about 05:30 UTC.
- Literature check repeated (`docs/literature/SEARCH_LOG.md`, section 9): no paper found that asks which steering directions move the gripper. One more paper is cited.
- E1: the lead of the balanced ranking shrinks from 0.061 AUC with two directions to 0.033 with four and disappears with eight, as predicted, but no single interval excludes zero.
- E2: trained controllers are not more tolerant of a wrong object position than the frozen policy; they stay ahead because they start higher. Both predictions held.
- E3: training for benchmark success mostly removes episodes in which the can is never lifted. For the two new objectives, balanced directions turn missed objectives into met ones and raw directions hardly do. All three predictions held.
- E4: without any random noise every method gets worse on average. One of two predictions failed as worded (one balanced controller still reached 0.54).
- E5: without the noise in their own directions, balanced controllers gain 13, 17 and 8 points in D1 to D3; raw ones change by -43, +2 and -17 and in D1 no longer lift the can in 81% of the episodes. Three of four predictions held.
- E6: with half of its noise the frozen policy reaches 0.72 in D1, more than any controller with full noise. In D2 and D3 less noise does almost nothing, and balanced controllers lead by 34 points. Two of three predictions held.
- All 315 replays of E4 to E6 finished at 21:14 UTC. The manuscript (ICML 2027 style) is complete except for one sentence that only the authors can write.

## Completion criteria (`REFRAME_REDESIGN.md`, section 21)

| # | Criterion | Status |
|---|---|---|
| 1 | Research question established and justified | done (D-049, plan 1.0) |
| 2 | Contribution checked against the literature | done, last on 2026-12-24 (`docs/literature/SEARCH_LOG.md`) |
| 3 | Method implemented | done (`reframe/phase`) |
| 4 | Tests pass | done: 370 pass, 28 skipped (they need the original DPPO/DSRL code, `robomimic` or first-phase runs, none of which is in this container) |
| 5 | Robot manipulation experiments | done in simulation: 135 final training runs, 20 for E1, 430 replays of finished controllers and frozen policies, and the development runs |
| 6 | Strong baselines | done: PSS-style ranking, gripper-only, random, all 28 directions, residual actions, constant noise, scaled noise |
| 7 | Independent data and protocol | done: development seeds 100 to 109, final seeds 200 to 209, plan frozen before the final runs |
| 8 | Uncertainty, independent seeds | done: ten seeds for the main comparison, five elsewhere, 95% intervals |
| 9 | Ablations and failure analysis | done: E1, C4, C5, E4 to E6; E3 and the episode endings of E5 |
| 10 | Resources and limitations | done (`results/cost/cost.json`, Limitations section) |
| 11 | Numerical claims reproducible | done: every number comes from `scripts/make_numbers.py` or `make_tables.py`, sources in `claim_manifest.json` |
| 12 | Manuscript rewritten | done (`paper/`); one sentence in the AI statement is left for the authors |
| 13 | Only necessary mathematics | done: two displayed equations, no proofs |
| 14 | Robotics figures | done: 11 figures, four with images from the simulator or positions of the can |
| 15 | Manuscript compiles | done: 12 pages, main part 8 |
| 16 | Setup and experiment instructions | done (`README.md`) |
| 17 | Skeptical review | done (`docs/review/REVIEW_LOG.md`) |
| 18 | Resolvable issues addressed | done; what cannot be resolved here is listed in the paper as a limitation |

## Phase three (since 2026-12-25)

### 2026-12-25

- New question (D-055, D-056): how much can any noise controller gain on a given frozen policy, and can this be known before training? Theory in `docs/phase3/THEORY.md`.
- A compiled control loop for the simulators (`reframe/fastsim`), 4 to 5 times faster than robosuite per robot step.
- More released policies added and checked by hash (Lift, Transport, other chunk lengths, U-Nets, locomotion): 18 in all.
- Exploratory stage X on four opened policies; protocol frozen at 10:27 UTC (D-057), then all recordings, fits and committed predictions of the 14 held-back policies.

### 2026-12-26

- Y2b finished: 192 cells. H1, H2 and H4 pass, H5 fails.
- X17: at three nats the law is far closer to the measured gains than importance sampling on the same recordings.
- Y3 finished: 32 PPO runs. H3 fails, PPO improves only Lift e5000 and damages Can mh most.
- H7 registered after 14 of these runs and passed on the other 18: the cost of PPO is about updates x limit x decisions per episode.
- X14 passes: compiled simulator and robosuite give the same success rates.
- Y4 finished: H6 passes, the law holds for PPO controllers scaled to one nat, but only Lift e5000 gives it something to predict.
- The container restarted at about 08:27 UTC. No finished result was lost.
- Y6 finished: H8 passes. A limit per episode prevents the damage of PPO but does not improve the policies, and it costs three times as much as the formula says.
- X20: with a small limit, successive PPO updates share most of their direction because of Adam's momentum; without momentum they do not. With the shared part measured, the formula gives the cost of all eight runs within 21%.
- X18: steering in rounds takes Can e5000 from 41 to 88%, Hopper from 1,156 to 1,656 and Square td100 from 51 to 58%, every step predicted beforehand (correlation 0.90, slope 0.90).
- D-060 registers rounds on nine held-back policies (Y7), a control with one big step (Y8) and PPO with equally many simulator steps (Y9). Y7 started at 12:58 UTC, hung in a worker pool at 13:05 and went on at 13:17.
- A complete draft of the new paper went to the owner.
- Y7 finished at 22:19 UTC: H9 and H10 pass. Six held-back policies gain 0.55 standard deviations in six rounds, 0.34 more than in one. Y8: rounds beat one large step on all six.
- D-061 registers a second seed for the rounds and the long PPO runs, before any result of Y9.

### 2026-12-27

- Y9 finished at 01:30 UTC: H11 passes. Rounds end 12.8 points above PPO with the same simulator steps, averaged over three policies; PPO is 1.3 points better on Lift e5000 and far behind on both Can policies.
- The paper of phase three is complete in `paper/`, and `docs/phase3/GUIDE.md` explains it for its author.
- Titles and text rewritten for robot policies only, in standard terms (D-063). Draft sent to the owner at 15:47 UTC.
- DSRL's published curves for six identical checkpoints were read from its paper: they end higher than version 1 of our algorithm on the three policies that both use (D-067). Work on a stronger algorithm began, on the development policies only.
- X26 to X44 (exploratory): choosing among 32 proposals of the frozen policy with a critic (D-068), then a learned shift of the noise on top, reuse of all rollouts, the efficiency as the rule for the size of every step, and the decision-wise estimate of
  the efficiency. Several variants rose fast and fell again; these runs and the flaws found in X27 and X33 are in `EXPERIMENTS.md`.

### 2026-12-28

- X45: less noise for the finished controller makes it worse. Not included.
- X46 and X47: the variant `pull` wins by the registered rule. Can e5000 45 to 98.5%, Square td100 46 to 81.8%, Hopper 1,168 to 2,852 in one million simulator steps, one seed each. **The final algorithm is frozen (D-069).**
- Y14 registered and started: nine held-out policies, three seeds, two variants of PPO with equally many steps, H16 to H20. Y15 registered: three policies that see through a camera, H21 and H22. X49: ablations.
- The remaining repetitions of version 1 were stopped; H12 and H13 stay undecided (D-072).
- First held-out run of the final algorithm: Lift e5000, seed 430, 75 to 99% success.
- D-073: the comparison with PPO uses the controller chosen within a strict limit of 1.0 million steps, because a run of our algorithm goes on until the end of its iteration.
- X53 to X58: a critic trained by temporal differences, compared with 20 other critics on recorded rollouts before any robot run (D-074). **Version 5 with this critic is the final algorithm (D-075, 18:21 UTC).** Y16 registered and started: all 14 held-out policies, H23 to H27.
- D-076: no step when all measured outcomes are equal (needed for Transport). D-077 registers H28 for the small steps of the second and third seed.

### 2026-12-29

- Y16, first seed: finished on all 14 policies and scored on 1,024 new initial states, together with the frozen policies. Twelve policies improve clearly, the two Transport policies do not. Half the noise without learning is better than our algorithm on HalfCheetah and Transport MLP.
- The predictions of single steps during training are much too high (slope 0.12 over all steps, 0.30 over the small ones). Measurement error accounts for 82% of the variance of the measured correlations. H25 will fail; the paper says so.
- The success rate of the frozen policy indicates the final result better than its efficiency does (rank correlations 0.93 and 0.78); given the success rate, the efficiency still adds information (partial 0.63). All three numbers go into the paper.
- X60: one step of the final critic gains what is predicted on Can and Square up to 12 nats, and more than predicted on Hopper (first expectation missed, two held). Our step size reaches 85% of the best gain.

### 2026-12-30

- Y16: PPO with its first seed finished on all policies and scored on all but Transport. Our algorithm (first seed) is above the better PPO variant on all twelve scored policies; on Lift e5000 the difference is only 0.1 points.
- Related work: RTN (2612.03730), TRQAM (2605.27079), DLSRL (2609.11270) and a study of critics under best-of-K selection (2607.27422) added. None measures in advance how much a policy can gain.
- Paper: the main table shows the better PPO variant and half noise; the complete table is in the appendix. The main text is close to the limit of eight pages.
- X59, ablations of the final algorithm on three development policies: fixed steps and full steps make the robot significantly worse in 11 and 12 of 50 iterations, our rule in none of 102. The pull towards the frozen policy changes only the distance, not the score.
- **Y17 registered (D-078):** the same comparison on all 14 held-out policies, H29 and H30, one seed.
- X28 complete: our DSRL reaches 2,991 on Hopper after one million steps, the published curve 3,031.
- X61 registered: the constant b halved and doubled. A critical reading of the draft showed that this was never tested for the final version.
- Y16, second seed: the first runs agree with the first seed (mean of the last four iterations: Lift e5000 99.4 and 99.7%, Can mh 91.6 and 92.0%, Walker2d 3,684 and 3,715, HalfCheetah 4,288 and 4,274).

### 2026-12-31

- Y16, second seed: all runs and scores complete. Ten manipulation policies, Walker2d and HalfCheetah agree with the first seed. Transport MLP ends at 0.3% against 2.1% of the frozen policy, so H24 may fail.
- The owner asked that nothing is cut; the order of the queue is now Y17, the remaining seeds of Y16 and PPO, X61, the policies with camera images, then the runs of version 4.

### 2027-01-01

- **Y17: H29 passes, H30 fails.** With fixed steps of 12 nats, 26 of 237 iterations make the robot significantly worse, on 11 of 14 held-out policies; with the efficiency rule none of 241. The average score during training is the same (+0.04 standard deviations, interval -0.04 to 0.16). The final controllers do not differ clearly either (+0.05, interval -0.01 to 0.12). The paper now says that the rule makes training safer, not faster.
- PPO, second seed: finished on twelve policies; the four Transport runs are 30 to 40% done. The container restarted at 13:04 UTC during these runs; they continued from their last checkpoints (every 100,000 steps), nothing else was lost.

### 2027-01-02

- Y16: our algorithm has finished all 42 runs (14 policies, three seeds). The third seed agrees with the other two on the twelve policies that improve. All 42 controllers are scored on the 1,024 new initial states.
- **H24 fails.** Transport MLP ends at 1.1% on average over the seeds, the frozen policy at 2.1% (2.03 standard errors below, the limit is two). The paper says so in the results and in the limitations.
- Comparison with the published curves, three seeds on the held-out policies: averaged over the first million steps our algorithm is ahead of DSRL on the three manipulation policies and behind on the three locomotion policies; after one million steps DSRL is ahead on five of six.
- PPO, third seed: Lift e5000, Lift e8000, Can ph, Can mh, Walker2d and HalfCheetah finished.
- A dry run of the final evaluation on the results so far worked, and the second computation agrees with the first one. The output was deleted; the hypotheses are judged when the third seed of PPO is complete.
- **Y18 registered (D-079).** Our rule moves only in a third of the iterations and by 5 nats on average, so the comparison with steps of 12 nats (Y17) does not show whether the measured efficiency matters or only the smaller steps. Y18 uses fixed steps of 5 nats on all 14 held-out policies.
