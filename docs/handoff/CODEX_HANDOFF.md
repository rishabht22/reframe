# REFRAME: handoff to the next coding agent

Written 2026-12-12, about 21:00 PST, by the previous agent (Claude Code, Opus 5.5 coordinating Sonnet 5.5 workers), at the
owner's request. Read it whole before you act. With `docs/handoff/ORIGINAL_GOAL.md`, `RESEARCH_PLAN.md`, `DECISIONS.md`,
`PROGRESS.md` and `EXPERIMENTS.md` it is everything the previous agent knew. When this file and the tracking documents disagree,
the tracking documents and the raw data win. This file is a snapshot.

Agent roster (also in `AGENTS.md`): Claude Code started the project; Codex continued from this handoff; Grok (Grok 4.7 in
Cursor) joined on 2026-12-13, about 23:00 PST, as the third agent. All three work under this handoff.

**State on 2026-12-14, 00:45 PST (this supersedes section 5's process list).** Can e8000 matched-KL is finished: 12/12 runs, driver exited `all done` at 00:43 PST. Mean AUC is full mean 0.7681, PSS-style 0.7667, reward-linear 0.7573, random 0.7639. D-039 records the misses, including that random was slower on only one seed. Do not read `ext_can_e8000_v2` test states again; use `runs/generality/can_e8000/result.test_arrays.npz`. Square base collection is running (`ext_square_td100_e3000_v2`, pid 921071, `--stage base`). Calibrate the two Square registry placeholders from fit episodes before branching. Fit-failure reading is `docs/results/fit_failure_result.md`. No GPU job is running. The persistent checklist is `GOAL.md`.

---------------------------------------------------------------------------------------------------------------------------

## 0. First 30 minutes: checklist

1. Read `docs/handoff/ORIGINAL_GOAL.md`. It is the standing directive. Then read sections 1 to 6 of this file.
2. `cd /home/rishabh/reframe && git status -sb && git log --oneline -15`. The branch is `main`, and the remote is a **public**
   GitHub repo (https://github.com/rishabht22/reframe). Push with `git push origin main` (never force).
3. See what is running (section 5): `ps -u $(id -un) -o pid,etime,ni,args | grep -E "run_probe|fitfail|train_target|run_linear|run_kl" | grep -v grep`
4. Check the Can e8000 probe's progress:
   `ls /ICONAS/users/rishabh/reframe/data/probes/ext_can_e8000_v2/states | sed 's/_[0-9]*\.npz//' | sort | uniq -c`
   When `fit` = 128 and `validation` = 64, do section 6, step A.
5. Check the fit-failure study: `ls /ICONAS/users/rishabh/reframe/runs/fit_failure/raw | wc -l` (396 when done) and
   `ls /ICONAS/users/rishabh/reframe/runs/fit_failure/raw_a4 2>/dev/null | wc -l` (45 when done).
6. Run the fast test suite once to see that your environment works (section 4).
7. Add a dated entry to PROGRESS.md saying that the work changed agents, and continue with section 6.

---------------------------------------------------------------------------------------------------------------------------

## 1. The project in one page

**The proposal.** REFRAME_Research_Proposal.pdf (18 pages, in the repo root) is the binding specification. A frozen
diffusion/flow robot policy maps state and Gaussian noise to an action chunk: a = f(s, x), x ~ N(0, I_D), with D = H * da = 4 * 7 = 28.
The method adapts the policy with RL by steering the noise. A Gaussian latent z = U mu_psi(s) + eps (eps ~ N(0, I), U a D x k
basis, k = 8) is passed through a **fixed, source-trained, exactly Gaussian-preserving nonlinear map** T_phi (pair rotations
whose angles are given by small networks of the other coordinates), and a = f(s, T_phi(z)). At mu = 0 the action distribution
is exactly the pretrained one. That holds by construction, and it was verified numerically. The map is trained on a *source*
objective, then frozen. RL (PPO) learns only mu_psi on *held-out target* objectives.

**Theory.** The quantity is the "accessible energy" rho = ||U^T g_T||^2 / (E b^2 + eps), where g_T = E[T^{-1}(x) b(x)] and b is
the advantage of the noise draw. A linear basis captures only the linear part of b. A nonlinear map can bring nonlinear structure
into reach. rho_NS (no subspace restriction) is an upper bound for any Gaussian-preserving map. The map loss is eq. 8 (per-state
normalized energy, lambda 1e-3, Adam 3e-4, 2000 updates, group batch 16). Derivations: `docs/theory/DERIVATIONS.md`; paper
draft: `paper/sections/theory.tex`, `paper/appendix/proofs.tex`.

**Kill test (p.14).** The proposal requires a 72-hour go/no-go test by Dec 14. It asks for real source data and a nonlinear map
whose held-out source-validation energy beats the strongest reward-aware linear baseline by at least 15%, with a paired 95%
interval above zero and a positive sign in at least 2 of 3 replicate blocks. Failing any criterion means "kill or narrow". p.15
lists the narrowing options and the stop rules.

**What happened (all on Dec 12; details in DECISIONS.md D-023 to D-038):**
- The real source probe on can_dppo_e5000 (128 fit, 64 validation and 128 test states, 256 + 32 noise draws per state) finds a
  real linear signal. On test, the PSS-style energy is 0.0261 [0.0179, 0.0357] and U_R (all-pairs reward-linear) 0.0209.
- The synthetic **gate failed**. On planted structures with a known map of 30% gain, the frozen fitting procedure gave a go in
  only 2/20, 2/20 and 1/20 datasets, with no false go in 0/100. So the procedure cannot reliably find good maps at this budget.
- **Verdict** (methods frozen at 67c1f99, test states opened once at 17:36): the trained map's gain over PSS-style is
  **-9.7% [-22.0%, +4.9%]** (pooled -12.9%), with 1 of 3 blocks positive. The rule says no-go. It is reported as
  **inconclusive about nonlinear maps in general**, because the gate failed. The narrower claim, that "this trained map does not
  beat linear steering", stands. All sensitivity analyses agree. `docs/results/gonogo_result.md`.
- **Narrowing (D-037).** The claim that the source-trained nonlinear map improves adaptation is dropped, with no more map forms,
  tuning, data or extensions. New question: *for naturally trained policies, is linear steering in a few directions already
  sufficient? Does accessible energy predict learning speed? What makes a nonlinear interface hard to learn from realistic source
  data?* It is to be supported by theory, diagnostics and matched RL runs. Stop rule: if the evidence is not consistent, write a
  documented no-go report and do not force a paper (p.15).
- **Matched-KL RL on Can (D-038)**, 15 runs at 100k steps, seeds 10 to 12, with every update spending KL 0.0100 to 0.0110.
  Normalized AUC means: reward-linear 0.585, PSS-style 0.558, full mean (k = 28) 0.546, trained map 0.516, random 0.468. The
  trained map was not faster than PSS-style in any seed (+0.001, -0.038, -0.087), and random was slower than PSS-style in every
  seed. Energy predicted informed versus random, but not the order among the informed bases. Three seeds support no
  significance claim (per-point evaluation noise is about 0.07).

**Where the project stands:** the kill test is decided (SCH-01 done). The narrowed study is in progress: the generality check
on two more policies (can_dppo_e8000, square_dsrl_td100_e3000), the fit-failure explanation study, then the decision between a
bounded negative-result paper and a no-go report.

**Dates (PDF schedule, DECISIONS.md D-013):** Dec 15-20 is the held-out source-validation stage. Dec 21-27: at least one natural
checkpoint shows an adaptation benefit or a strong mechanistic negative finding; freeze the target protocol. Dec 28-Jan 3: main
Can/Square target suite. Jan 4-10: missing seeds and ablations. No new direction after Jan 13. **ICML 2027 abstract deadline
Jan 14, 2027; full paper Jan 22, 2027.** Main body 8 pages; an AI-use disclosure is mandatory; the author list freezes at the
abstract deadline. Re-check the ICML 2027 call after its Dec 15 update; no ICML 2027 style file exists in the repo yet (the
paper uses the plain article class for now).

---------------------------------------------------------------------------------------------------------------------------

## 2. Rules that are not obvious from the code (follow them)

**Science.**
- **Predictions before runs.** Every experiment gets its question, design and expected outcome committed *before* the first
  run (git timestamps prove the order). Predictions that fail are reported as failed. All runs are reported, whatever they show.
- **Sealed test splits.** Each probe run has fit, validation and test states. The test split is read **once**, after the bases
  (and any map) are frozen by `scripts/probe_write_freeze.py`. The code refuses a test read without `freeze.json`, after any
  frozen file changes, or a second time (`test_opened.json`). **The test split of `ext_can_e5000_v1` was opened on Dec 12 and must
  never be read again.** Use the saved arrays `runs/gonogo_real/result.test_arrays.npz` for re-analysis.
- **Rehearse first.** Any new final-analysis chain is rehearsed on a `REHEARSAL_*` run built from fit states only
  (`scripts/probe_make_rehearsal.py`, `scripts/probe_rehearse_linear.py`) before it touches a real run.
- **Never reuse a run directory.** A failed or superseded run keeps its directory (rename to `*_SUPERSEDED` only if needed), and
  a new run gets a new name (`_v2`, ...). Retain failed runs and negative findings; EXPERIMENTS.md lists them.
- **Matching in RL.** Equal seeds, budget (100,000 low-level steps), evaluation protocol (50 episodes at start, 100 at the end,
  evaluation every 10k steps), and **equal KL spent per update** (`kl_mode: target`, 0.01 per update; D-035). Compare k = 8
  methods with each other. Full mean (k = 28) is reported beside them. Before training, the linear methods must reproduce the
  full-mean initial evaluation episode by episode (zero shift gives identical behavior). The drivers check this and stop with exit
  code 3 if it fails.
- **Advantage baseline (D-034):** b = G - mean of the state's 32 independent normalizer draws, v = their sample variance. Energy
  estimates use the all-pairs U-statistic, normalized per state as in eq. 8 (primary), with the pooled normalization reported
  beside it (D-033).
- **Strongest linear comparator (D-033):** the stronger, on validation states, of U_R (all-pairs reward-linear basis) and the
  PSS-style basis (top decoder-response directions; reward-free). On can e5000, PSS-style won.
- **Map-question closure (D-037).** Do not train, tune or test new nonlinear maps on real data. The fit-failure study is
  synthetic and explanatory only; nothing from it may be applied to real data.
- **Deviations** from the PDF go into DECISIONS.md with the reason and consequences, and are flagged in its index table
  ("Deviation from the PDF: yes/no"). Never silently weaken a requirement. Requirements that become moot because of the narrowing
  are *not* "done": mark them in RESEARCH_PLAN.md as "not applicable after D-037", with the reason, or "blocked".
- **Disclosure precedent (D-026):** if anything sealed is ever touched by accident, record it at once as its own decision entry.

**Resources.**
- **CPU quota: 6 cores for this account (D-021).** The host has 64 CPUs and 377 GiB but is shared (load average 35 to 50). Run
  with `nice -n 10` (main work) or `nice -n 15` (background studies), `OMP_NUM_THREADS=1`, and `CUDA_VISIBLE_DEVICES=""` for CPU
  jobs. One heavy job at a time, plus at most a nice-15 background pool. The RL runs use 8 env workers but fit the quota in
  practice.
- **GPU: only GPU 2 or GPU 3, one job at a time in total, only through `scripts/run_gpu3.py`** (GPU 3 by default; `REFRAME_GPU=2`
  for GPU 2). The launcher checks nvidia-smi, takes a lock, refuses to start beside another user's process unless that is
  explicitly allowed, duty-cycles to about 25% when shared, and runs uncapped when alone. Run `nvidia-smi` yourself right before
  any GPU launch. At last check (Dec 12, 20:00) both GPUs were busy with other users. Almost all of this project runs fine on
  CPU; the GPU only speeds up decoding at large batches.
- **Storage:** large data, checkpoints, runs and logs go on the NAS under `/ICONAS/users/rishabh/reframe/` (D-001), never in
  home or in git.
- No LLM/VLA components in the research method.

**Git.**
- Commit by explicit path: `git commit -m "..." -- path1 path2`. No `git add -A`, `--amend`, rebase, reset, stash or force-push.
  Commit messages are descriptive ("what and why"). The owner expects about 400-500 commits over the project, through real
  granularity.
- The repo is **public**. Never commit secrets, datasets, checkpoints, large raw files, the owner's email, or names of other lab
  members (write "another lab user").
- `.gitignore` covers LaTeX build outputs and `__pycache__`.

**Writing style (owner's preference).** Plain, concise, honest, and specific. Numbers with intervals. No hype. In reports to the
owner: the result first, then what it means, then what happens next; say plainly what failed.

---------------------------------------------------------------------------------------------------------------------------

## 3. Map of the repository and the NAS

**Tracking documents** (repo root):
- `RESEARCH_PLAN.md`: requirements register (about 226 requirement rows plus ambiguities, IDs such as LIT-, SET-, ARCH-, EXA- to
  EXD-, BL-, STAT-, PAP-, STOP-, RSK-, SCH-, MIN-, GO-). Status is one of not started / in progress / done (only after an audit) /
  evaluated / blocked. Most rows are still "not started" or "in progress"; updating them after the narrowing is pending work.
- `DECISIONS.md`: D-001 to D-038, with an index table at the top and full entries below. The format of an entry: title, date and
  time, context, decision, PDF reference, deviation yes/no, status. **Read D-009, D-021, D-023, D-033 to D-038 at least.**
- `PROGRESS.md`: dated log, gate status, schedule table (SCH rows), next actions.
- `EXPERIMENTS.md`: run status table and one section per experiment, with outcome and links.

**Results** (`docs/results/`): `gonogo_result.md` (verdict), `gonogo_gate_protocol.md`, `gonogo_gate_results.md` (synthetic gate),
`linear_pilot.md`, `ppo_source_check.md`, `kl_matched_check.md` (15 RL runs; predictions and outcome), `linear_generality.md`
(predictions for the next 24 RL runs, written before any run), `fit_failure_study.md` (design, committed before the run),
`experiment_a.md`, `probe_pilot.md`, `tuning_separate/` (raw tuning JSON).
**Design and audits:** `docs/design/PROBE_POWER.md`, `docs/design/checks/*.py` (independent audit scripts of the coordinator:
`extension_signal.py`, `linear_basis_comparison.py`, `freeze_audit.py`, ...). **Literature:** `docs/literature/REVIEW.md`,
`SEARCH_LOG.md` (novelty review; D-016 narrowed the claims). **Theory:** `docs/theory/DERIVATIONS.md`. **Environment:**
`docs/environment/`.

**Package** `reframe/`:
- `generators/`: frozen DPPO/DSRL policy adapters (`registry.py` lists checkpoints: can_dppo_e5000, can_dppo_e8000,
  square_dppo_td20_e8000, square_dsrl_td100_e3000, lift_*). Parity with the reference code below 1e-5; DDIM 8 steps; initial
  noise never clipped (D-018).
- `envs/`: robomimic environments, action chunking, bit-exact snapshot restore.
- `transforms/`: Gaussian-preserving pair-rotation maps (exact inverse, Jacobian 1), shared angle networks (D-025),
  `adapted.py` (basis-adapted forms of D-031).
- `geometry/`: energies, the all-pairs U-statistic, bases (`reward_linear_basis_allpairs`, PSS-style, random).
- `probes/`: source probes, advantage and normalizer baseline (`advantage.py: normalizer_baseline`), estimators, labels, sealed
  loading (`load_source` refuses the test split without a freeze).
- `rewards/` + `configs/rewards/registry.yaml`: objective registry (train / validation / test objectives per task; Square has
  two PLACEHOLDER entries that must be calibrated, see section 6 step C).
- `steering/`: `policy.py` (LatentSteering, `load_steering`, `load_selection_map`), `ppo.py` (actor 2x128 tanh, critic 2x256,
  clip 0.2, 2048 decisions per update, `kl_mode: target`).
- `experiments/`: `adapt.py` (AdaptRun, RL runs), `source_gonogo.py`, `source_fit.py`, `seeding.py` (seeding version 2 = numpy
  generators on the full SeedSequence; D-029).

**Scripts** (`scripts/`, the ones that matter now):
- `run_probe.py` + `run_probe_supervised.sh CONFIG NWORKERS`: source probe runs (resumable).
- `probe_gonogo_real.py select|test [--linear-only] --run RUN --out ...`: final analysis (select on fit and validation; test
  once). `probe_write_freeze.py --run RUN --selection DIR --yes-confirmed-by-coordinator`: writes the freeze. You are the
  coordinator now: confirm only after you have audited the selection.
- `probe_rehearse_linear.py --run REHEARSAL_... --work DIR`: rehearsal of the linear-only chain (passed on REHEARSAL_can_v6).
- `probe_calibrate_rewards.py --run RUN --task square`: calibration of registry placeholders from fit-split episodes.
- `train_target.py run ...`: one RL run. `run_kl_matched.py` (done), `run_linear_generality.py --policy can_e8000|square_e3000
  --u-pss P --u-reward-linear R [--u-random-dir DIR] [--init-only]`: the next RL driver (resumable, identity gate, seed-major).
- `summarize_kl_matched.py`: summary table of RL runs (adapt it for the generality runs).
- `probe_fitfail.py pool|work|summary DIR`: fit-failure study.
- `run_experiment_a.py`: synthetic Experiment A.
- `run_gpu3.py`: the only GPU launcher.

**Configs:** `configs/rl/default.yaml` (`kl_mode: target`, `seed_version: 2` are the defaults here; the dataclass defaults stay at
version 1 so old runs reproduce), `configs/probes/*.yaml|json`, `configs/experiment_a/`.

**NAS** `/ICONAS/users/rishabh/reframe/`:
- `checkpoints/{dppo_drive,dsrl_drive}`: released checkpoints and normalization files.
- `external/`: reference repos dppo (cc7234a), dsrl (8d21b9c), robomimic (d309eae).
- `data/probes/`: `pilot_can_e5000_v1`, `ext_can_e5000_v1` (**test opened; never read again**), `REHEARSAL_can_v1..v6`,
  `ext_can_e8000_v1` (stopped after 6 states, superseded, keep), `ext_can_e8000_v2` (running).
- `runs/adapt/`: all RL runs (`ppo_can_*`, `lin_can_*`, `kl_can_*`), and `bases/`.
- `runs/gonogo_real/`: `selection/` (U.npy = PSS-style comparator, U_other.npy = U_R, map.pt, settings.json, selection.json),
  `result.json`, `result.test_arrays.npz`, logs.
- `runs/gonogo_gate/`: tuning and power study. `runs/fit_failure/`: running study. `runs/experiment_a/`. `logs/`. `cache/`.

**Environment:** Python at `/home/rishabh/.conda/envs/reframe/bin/python` (torch 2.4.0+cu121, robomimic, mujoco). Always set
`PYTHONPATH=/home/rishabh/reframe`. pdflatex and latexmk are installed.

---------------------------------------------------------------------------------------------------------------------------

## 4. Tests

```
cd /home/rishabh/reframe
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
PY=/home/rishabh/.conda/envs/reframe/bin/python
nice -n 10 $PY -m pytest -q tests/transforms tests/geometry tests/probes tests/steering tests/rewards     # fast-ish
nice -n 10 $PY -m pytest -q tests/experiments tests/envs tests/generators                                 # slower, simulator
```
Known counts from Dec 12: tests/probes 73 pass, tests/steering 42 pass, the transform, generator and environment suites pass. The
v1 regression test (`tests/experiments/test_regression_v1.py`) requires exact equality with the reference run and reads that
run's thread/process config. Fix root causes; never loosen a tolerance to get green.

---------------------------------------------------------------------------------------------------------------------------

## 5. What is running right now (Dec 12, about 21:00)

| What | Process | Output | Expected end |
|---|---|---|---|
| Source probe can_dppo_e8000, v2 (fit, then validation, then test states) | `run_probe_supervised.sh configs/probes/linear_can_e8000_v2.yaml 4` (PIDs were 3600813 / 3600819), 4 workers, nice 10 | `data/probes/ext_can_e8000_v2/` | fit and validation states about 01:00-02:00 Dec 13; test states about 04:00-05:00 |
| Fit-failure study, main pool (396 synthetic datasets) | `probe_fitfail.py pool configs/probes/fitfail_jobs.json --dir .../runs/fit_failure/raw --procs 2` (PID 1901317), nice 15 | `runs/fit_failure/raw/*.json`, `pool.log` | about 10-14 h, Dec 13 morning |
| Fit-failure a4 cells (45 datasets), chained to start when the pool ends | bash waiter (PID 2035259) then `probe_fitfail.py pool configs/probes/fitfail_jobs_a4.json --dir .../raw_a4` | `runs/fit_failure/raw_a4/` | after the main pool |

The previous agent's subagents and waiters are gone with its session; nothing else runs. Each job above is resumable: rerunning
the same command skips finished items. If a process died, check its log, then restart the same command (never under a new
directory).

---------------------------------------------------------------------------------------------------------------------------

## 6. What to do next, in order

### Step A. Can e8000 bases, as soon as fit (128) and validation (64) states exist
1. Select on fit and validation states only (no map):
   ```
   nice -n 10 $PY scripts/probe_gonogo_real.py select --linear-only --run ext_can_e8000_v2 \
       --out /ICONAS/users/rishabh/reframe/runs/generality/can_e8000/selection --rand-seeds 20 21 22
   ```
   (Check `--help` for the required `--settings` and `--k` arguments; mirror the go/no-go call recorded in
   `runs/gonogo_real/select.log`.) **Use `--rand-seeds 20 21 22`** so that the random bases whose energy is measured are the
   ones the RL uses (RL seeds for Can e8000 are 20, 21, 22). The selection's default is 30 31 32, which are the Square seeds. For
   Square, pass `--rand-seeds 30 31 32`.
2. Audit the selection yourself before freezing: basis orthonormality, the shapes, that the comparator choice follows the
   validation energies, and that only fit and validation states were loaded (log). Then
   `scripts/probe_write_freeze.py --run ext_can_e8000_v2 --selection <dir> --yes-confirmed-by-coordinator`.
3. Start the RL (no test state is needed, so it can run while the probe writes test states; CPU quota permitting):
   ```
   nice -n 10 $PY scripts/run_linear_generality.py --policy can_e8000 --u-pss <sel>/U_pss.npy \
       --u-reward-linear <sel>/U_R.npy --u-random-dir <sel>
   ```
   (Check the actual file names in the selection directory; the driver expects `U_rand_s{seed}.npy` in `--u-random-dir`.) Run
   it as a background job with a log on the NAS. It runs the identity gate first (exit code 3 means the linear methods' initial
   evaluations differ: do not train; diagnose). 12 runs, about 2 h wall at full quota, longer while the probe still runs.
   Running the probe (4 workers) and RL (8 workers) together exceeds 6 cores; prefer starting RL after the probe finishes, or
   run RL with fewer workers only if the driver keeps all other settings identical (worker count changes episode order:
   then all methods of a policy must use the same worker count).
4. When all 320 states exist, read the test split once:
   `probe_gonogo_real.py test --linear-only --run ext_can_e8000_v2 --selection <sel> --out <dir>/result.json`. Report energies of
   every basis and of all 28 directions, primary and pooled, with intervals.

### Step B. Square (square_dsrl_td100_e3000), after the Can probe is done
1. Run Square base episodes on the fit split and calibrate the two registry placeholders by the rules in the registry comments:
   `square_train_align` weight and the `square_val_deadline` deadline (median success time of fit-split episodes). Use
   `scripts/probe_calibrate_rewards.py`. Record the values and the episode IDs used. Edit `configs/rewards/registry.yaml`
   (remove the placeholder flags) and rerun `tests/rewards`.
2. The registry digest (hash of the whole file) changes with this edit. Frozen results reproduce at their frozen commit
   (`freeze.json` records it). Record the old and new digests in a new `docs/results/linear_generality_probe.md`, and check that
   `docs/design/checks/freeze_audit.py` still passes on a temporary worktree of commit 67c1f99
   (`git worktree add /tmp/.../wt 67c1f99`, run, `git worktree remove`).
3. Start the Square probe: `bash scripts/run_probe_supervised.sh configs/probes/linear_square_td100_e3000.yaml 4` (run name
   `ext_square_td100_e3000_v1`, seed 20261217). The config was changed on Dec 12 at 23:50, before any Square run existed, to
   `interleave: false` (fit, validation, test order). Expected 10-12 h.
4. Then steps A1 to A4 for Square, with `--rand-seeds 30 31 32` and `--policy square_e3000` (RL seeds 30, 31, 32; about 2.5 h).
   The Square RL cost was measured: about 2,700 CPU-s per 100k run, which fits the budget, so it stays at 100,000.

### Step C. Analyse the generality runs against the predictions
`docs/results/linear_generality.md` holds the predictions (committed 60114bc before any run): (1) informed 8-direction bases
within 0.05 AUC of full mean; (2) PSS-style and reward-linear within 0.05 of each other; (3) random slower in at least 2 of 3
seeds per policy; plus KL, actor steps, clip fraction and headroom predictions. Recompute everything from raw records
(`eval_summary.jsonl`, `train_log.jsonl`, `run_start.json` per run) with your own code, not only the drivers' summaries. AUC =
trapezoid of success rate over training steps up to 100,000, divided by 100,000. Report all 24 runs, every prediction held or
missed, with no significance claim from three seeds. Add the results to EXPERIMENTS.md and a new decision entry (D-039).

### Step D. Fit-failure study (when raw/ has 396 and raw_a4 has 45 files)
`$PY scripts/probe_fitfail.py summary /ICONAS/users/rishabh/reframe/runs/fit_failure/raw` (and raw_a4). Read the registered
readings in `docs/results/fit_failure_study.md` and apply them exactly. Key hypothesis to settle: the two map forms specified in
D-031 (basis-adapted parallel and sequential) pair a basis coordinate with an outside coordinate, so they may be unable to rotate
two inside coordinates, which the planted structure needs. Cell a3 (standard map, aligned pairing) recovered the full ideal gain
in early results (for example ideal 0.351, gain 0.351). A quick unregistered check found the adapted sequential form reached
squared correlation 0.44 with the planted feature, so the hypothesis may be wrong; a4 decides. If the pairing choice explains
part of the gate failure, say so plainly in the report: the coordinator specified those forms. Then rerun the D = 28 part of
Experiment A with shared networks (5 seeds, D-025; `scripts/run_experiment_a.py`, update `docs/results/experiment_a.md`).

### Step E. Decide the outcome (D-037 stop rule), then write
After steps C and D: if linear sufficiency is consistent across the three policies (energy and RL), the project becomes a bounded
negative result: "Linear noise steering is already sufficient for naturally pretrained diffusion policies; why source-trained
Gaussian-preserving nonlinear maps do not help", with the theory (when nonlinear maps can and cannot help, rho_NS bound,
counterexamples), the probe diagnostics, the matched-KL RL evidence and the fit-failure analysis. If the picture is not
consistent, write a documented no-go report (`docs/results/NO_GO_REPORT.md`) instead and do not force a paper. Record the choice
as a decision with evidence. Then:
1. Update RESEARCH_PLAN.md row by row: done (audited), not applicable after D-037 (with reason), blocked, or still needed.
   Requirements that the narrowed paper still needs include, at least: the statistics plan (STAT-), figures and tables (PAP-),
   reproducibility (configs, seeds, hashes, manifests), the minimum credible submission rules (MIN-, STOP-14), and the PDF's
   rules for a negative result (p.15: "investigate a bounded negative result only if robust and informative"). Decide explicitly
   about Experiment B (literature/structural check), the external baselines (DSRL, PSS, LARBRID; D-012) and the ablations
   (D-010, D-017): which still matter for the narrowed claim, which are dropped and why.
2. Manuscript in `paper/` (currently a plain-article draft of about 6 pages with theory, proofs and references, compiling but
   with overfull lines; the theory needs tightening to about 1.5 pages). Switch to the ICML 2027 style when available; 8-page
   main body; anonymous; AI-use disclosure (the method has no LLM/VLA; the engineering used AI coding agents); all numbers
   generated from raw files by scripts; figures publication quality (learning curves with per-seed lines, energy bar charts with
   intervals, fit-failure cells).
3. Final audit: every claim traced to a file and commit; tests pass; results reproduce from the raw data; remaining and blocked
   requirements listed.

---------------------------------------------------------------------------------------------------------------------------

## 7. Key numbers (for reference; the source documents are authoritative)

- Base success (DDIM 8, n = 200, Wilson 95%): Can e5000 48.0% [41.2, 54.9]; Can e8000 74.5% [68.0, 80.0]; Square td20 e8000
  38.0%; Square td100 e3000 48.5% [41.7, 55.4]. All inside the headroom range of D-009 (10-90%).
- Can e5000 signal check (fit + validation, D-030): linear 0.041 [0.028, 0.055] of the variance; second order 0.023 [-0.002, 0.047].
- Real selection (validation): PSS-style 0.0429, U_R 0.0365. The map (tuned sequential p8, adapted_sequential, 100 updates) had
  validation energy 0.0488 (+13.8% [-29%, 42%]; pooled -5.8%).
- Test (opened once): PSS-style 0.0261 [0.0179, 0.0357]; U_R 0.0209 [0.0138, 0.0294]; map 0.0236; gain over PSS-style -9.7%
  [-22.0%, 4.9%]; over U_R +12.5% [-7.2%, 36.2%] (not part of the verdict).
- Synthetic gate (220 datasets): go at 30% ideal gain 2/20 flip, 2/20 smooth, 1/20 varying (16/20 needed); 0/60 at 15%; 0/100 false
  go at 0%.
- 500k-step PPO run on Can e5000: 21/50 to 80/100, not clearly levelled off; 100k remains the primary budget.
- Linear RL pilot (seeds 0-2; KL capped, not matched): random slower than both informed bases in all seeds; full mean spent
  more KL, so not comparable (which led to D-035).
- Matched-KL RL (seeds 10-12): see section 1. Actor steps per run: about 18 for full mean, 53-67 for k = 8; the 20-epoch cap was never
  hit.

---------------------------------------------------------------------------------------------------------------------------

## 8. Mistakes made so far (so they are not repeated)

- 32-bit hashing of seeds produced repeated noise draws (D-029). Fixed with numpy generators on the full SeedSequence (seeding
  version 2). Effect on old results was negligible and is documented.
- An early claim (D-024) about shared second-order structure was wrong and was corrected (D-030).
- The first linear comparator considered only U_R; corrected to the stronger of U_R and PSS-style (D-033).
- KL was only capped, not matched, in the pilot, which made full mean incomparable (D-035).
- A test run with a float32 copy of the map changed a few episode lengths in the inverse-noise identity check; fixed with a float64
  copy before any training.
- Agent reports ("no warnings", "all pass") were sometimes wrong. Verify everything yourself from raw outputs.
- The Can e8000 probe was first started with interleaved splits; restarted as v2 with fit, validation, test order (v1 kept).
- The commit `02288ce "added some stuff"` (19:38 Dec 12, made under the owner's account, not by the agents) added
  `docs/results/tuning_separate/*.json`, `scripts/probe_gonogo_centering2.py` and `scripts/summarize_kl_matched.py`. Harmless;
  it only added files.

---------------------------------------------------------------------------------------------------------------------------

## 9. Open questions waiting on the owner (do not block on them)

1. Whether a GPU job of another lab user ended early on Dec 12 because of our first small GPU test (cause unknown; the owner was
   told). Until known, the launcher does not start beside another user's job.
2. One NeurIPS 2026 poster ("Rotations on Latent Hyperspheres") could not be read for the novelty review (LIT rows stay "in
   progress").
3. Author list and OpenReview profiles for ICML (freezes Jan 14).
4. Whether the GitHub repo should be private (it is public now).
5. Optionally a higher CPU quota, which would shorten every run.

---------------------------------------------------------------------------------------------------------------------------

## 10. How the previous agent worked (to keep continuity)

- Planned, audited and decided in the main loop; delegated implementation to workers with precise written specs; recomputed every
  reported number from raw files before accepting it; recorded each decision before acting on it.
- Reports to the owner were short: result first, plain language, what it means, what runs next, what failed.
- Background jobs were always detached, resumable and logged on the NAS, with a waiter set so their end was noticed.
- When a gate failed, the order was: diagnose, one justified and documented correction at most, then accept the stop rule. The
  map question has used its corrections. Do not reopen it.
