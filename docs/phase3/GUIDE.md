# How to explain and defend this paper

For the owner. Plain words first, then every figure, then the questions people will ask. The proofs in small steps are in `THEORY.md`. The words are those of the paper.

## In one minute

A diffusion policy turns random noise into robot actions. *Noise steering* keeps the pretrained policy frozen and trains a small controller that chooses the noise. Some papers report large gains from this, but on other policies it does nothing or makes them worse,
and the authors of DSRL, the best-known method, write that they cannot say in advance how much a given policy will improve.

We give that answer. Record rollouts of the frozen policy with the noise it drew. Train a critic: a small network that says, for a state and a noise vector, whether the outcome will be better than average. Then measure on held-out rollouts how well the critic's
total score of a rollout predicts its outcome. The squared correlation is the *efficiency*. It says how much success a small change of the noise in the critic's direction buys, before any controller has run on the robot.

The steered policy is again a policy that draws Gaussian noise. So the same measurement can be repeated on it: roll out, fit the critic, take a small step whose gain was predicted, repeat. That is our method, *iterative noise steering*.

## The words

| Word | Meaning |
|---|---|
| nat, KL divergence | How far the steered noise is from standard Gaussian noise, added up over the episode. 1 nat is small: shifting the noise of a whole episode by a vector of length 1.4 |
| critic | A score for noise in a state. Every noise controller has one, also those trained by reinforcement learning: the derivative of its log-density |
| efficiency, R² | Squared correlation between the critic's total score of a rollout and the outcome. Between 0 and 1, in practice 0 to 0.2 |
| variance from the initial state / from the noise | How much of the variation of success comes from where the episode starts, and how much from the noise the policy draws. Only the second part can be steered |
| standard deviation (s.d.) | Unit for gains, so that success rates and walking returns can be compared. For a policy that succeeds half of the time, 0.1 s.d. are 5 percentage points |
| held-out policy | A policy we did not touch until hypotheses, pass rules and the analysis script were fixed |

## The three formulas

1. **Minimum KL cost:** guaranteed success from an initial state with success rate V costs at least −log V nats. V = 0.5 costs 0.7 nats. *Why:* the cheapest controller reproduces the frozen policy's successful rollouts.
2. **Efficiency law:** gain = sqrt(2 · R² · c), in standard deviations, for c nats. Example: R² = 0.02 and c = 3 gives sqrt(0.12) = 0.35 s.d. *Why:* a small change moves the outcome in proportion to its covariance with the critic's score, and costs half the
   variance of the score.
3. **KL cost of PPO:** c ≈ K · δ · T: number of updates times KL limit per update times decisions per episode. *Why:* updates that are mostly estimation error are unrelated to each other, so their squared lengths add.

## The final algorithm, step by step (D-075)

One iteration, on every robot with the same settings:

1. **Act.** In every decision the frozen policy turns 32 noise vectors into 32 action chunks. The robot executes one of them; chunks with a higher score L(s, a) are chosen more often. The 32 noise vectors are drawn around a learned mean G(s), and the
   choice corrects for that, so G only makes the candidates better, it does not change what the controller prefers. At the start L and G are zero, and this is the frozen policy.
2. **Collect** about 64,000 simulator steps (a few hundred rollouts) and keep all rollouts of the past.
3. **Undo, if needed.** The rollouts also show how good the present controller is. If it is clearly worse than the best one so far (by more than two standard errors), go back to the best one.
4. **Train the critic** Q(s, a): how well will this episode end if the robot executes chunk a now and follows the present controller afterwards? It is trained by *temporal differences*: the value now should equal the reward plus the value at the next decision.
   Half of the training happens before the critic sees the newest rollouts.
5. **Measure the efficiency** of the step on those newest rollouts. The critic has not learned from them, so the number is honest. Then finish the training with all rollouts.
6. **Choose the size of the step.** Every nat must bring at least 1% of a standard deviation of the outcome. For a square-root gain this has a closed solution: size = R² · Var(y) / (2 b²). No signal means no step.
7. **Predict** the next score, then change L: the new L is a mixture of the old L and the critic Q. The bigger the step, the more of Q.

*Why temporal differences?* The earlier version compared whole rollouts with each other: a rollout with a good end made all its actions look a bit better. That is noisy, because one rollout has a hundred decisions and only one outcome. With temporal differences
the critic learns decision by decision, and it can also learn from old rollouts of weaker controllers. In every recorded decision we stored all 32 candidates. So we can ask: which one would the *present* controller choose there? The critic then learns the
value of the present controller, although the data came from an older one.

*How do you know that this critic is better?* We measured it before running the robot: 21 critic designs, five controllers, the same new rollouts for all. The efficiency tells which design predicts the outcome best. The old critic reaches a correlation of 0.06, the new ones up to 0.18.
This is the use of our measure for people who build such methods: compare critics on recorded rollouts instead of by whole training runs.

*Why 32 candidates and a moved mean?* Choosing among candidates handles any kind of preference between actions, but cannot go further than the best of 32. With a moved mean, the 32 candidates already lie where good actions are.

*Why does it stop by itself?* When the robot succeeds almost always, or when the critic no longer predicts the outcome on unseen rollouts, the measured efficiency is zero and the controller stays as it is. Before this rule our runs improved
quickly and then got worse again (X32 and X39 in `EXPERIMENTS.md`).

*Is this not soft actor-critic?* With the largest possible step in every iteration it would be soft policy iteration, the scheme behind soft actor-critic, with the frozen policy as the starting point. Ours goes only as far as the measured efficiency allows. The ablation `full` in X59
shows what this is worth: with full steps 12 of 50 iterations made the robot significantly worse, with our rule none of 102.

*How were the settings chosen?* On three development policies (Can e5000, Square td100, Hopper) with rules that were written down before the runs (X43 to X58). The held-out policies were not used, with two exceptions that the paper states: the idea of a critic
on actions came from a measurement on frozen policies that included held-out ones, and we looked for a better critic after the first held-out runs of the earlier version were behind the published results of DSRL.

## The figures

Main text:

1. **Before and after.** Left: the frozen policy and the steered one start from the same state with the same noise samples; the first fails, the second succeeds. It is the first pair of this kind in the recorded order, not a chosen one. Right: 24 rollouts from each
   of twelve initial states. From most states the frozen policy both succeeds and fails.
2. **Variance.** One bar per policy. Blue: initial state. Grey: noise, not predicted. Orange: noise, predicted by the best critic. The point: orange is small, and it is what differs between policies.
3. **Predicted against measured gain.** Every dot is one controller. If the law were exact, the dots would lie on the line. They lie a bit below it: gains are about three quarters of the prediction.
4. **How large should a step be?** One step, five sizes, same initial states. On Can and Square 12 nats are about the best, more is worse. On Hopper more is always better. No single size is right for all robots; the arrows show what our rule chooses.
5. **Learning curves** of our algorithm next to the published ones of DSRL and DPPO.

Appendix: complete runs with the measured efficiency and the size of every step (`trace`), three rules for the step size (`step_rules`), the KL cost of PPO, and which policies improve most (`known`).

**The ablation table in one sentence each.** Steps of 12 nats or full steps: about every fourth iteration makes the robot significantly worse and is undone; with our rule none. **On the 14 held-out policies** the same test gives 26 of 237 against 0 of 241, but the average score during training is equal. So the rule makes training safer, not faster; say it like that. No KL cost to the frozen policy: same scores, but the controller ends twice as far away. Candidates
drawn from the frozen noise: Hopper loses 12%. Regression critic (version 4): Square ends ten points lower. The second seed shows how much two runs of the same algorithm differ.

## What was predicted, and what came out

The first eleven hypotheses with pass rules, each written down before its runs. **Failed: H3 and H5.** H3 said that the policies with the most predictable outcome gain most from PPO; they do not, because the KL cost of PPO hides the effect. H5 said that the
rollouts of the frozen policy tell whether halving the noise helps; they do not, because halving the noise is far too large a change for the law. H1, H2, H4 and H6 to H11 passed. Later ones (H12 on) are in `DECISIONS.md` and `EXPERIMENTS.md`.

## Hard questions, honest answers

**Is the law not just the natural gradient?** The gain of a small step is known since Kakade (2001), and we cite it. New is dividing by the variance of the outcome. That turns it into a number between 0 and 1 that can be measured in rollouts of the frozen policy and compared between policies,
and the test that it predicts 82 controllers and 54 steps before they run.

**Is iterative noise steering not just policy iteration or TRPO?** It belongs to that family, and the paper says so. New is that every step comes with a predicted gain, and that the predictions were tested.

**Does this hold for all diffusion policies?** The proofs only use that the policy turns Gaussian noise into actions. Tested it is only on simulated robot policies, and the paper claims results only for these.

**Does one policy carry the main correlation?** Largely. Without Lift e5000 it falls from 0.76 to 0.57. If the law were exactly true, sampling error in the tests alone would limit it to about 0.71 there. The paper says both.

**Why are the predictions too optimistic?** The law holds for tiny steps. At one to three nats the curve already bends, so we get about 70 to 75% of the predicted gain.

**And during training? The predictions of single steps are much worse there.** Yes, and the paper says so. An iteration measures the efficiency on about 200 rollouts, the test of the law used about 3,000. With 200 rollouts the measured correlation has a standard error of about 0.05 to 0.07, often as large as the
correlation itself. The controller only moves when the measured value is positive. So the steps are taken more often when the value came out too high by chance, and on average the gain is then smaller than predicted. The rule for the size of the step still works, because it only has to be roughly right.

**Could you not simply look at the success rate of the frozen policy to know which policies are worth steering?** For the final result of a whole training run, the success rate is even the better indicator (rank correlation 0.93 against 0.78 with the first seed). A policy that already succeeds often gives the critic many
successes to learn from. The efficiency adds something: among policies with the same success rate, those with the higher efficiency improve more. And the success rate cannot do the two other jobs of the efficiency: tell which critic is best, and how large a step should be.

**HalfCheetah: half the noise is better than your training?** With the first seed, yes (4,507 against 4,292). Halving the noise costs nothing and helps on both locomotion robots; on Walker2d our training is far better (3,700 against 2,813), and on Lift e5000 halving the noise is harmful. The table shows both columns.

**Is that not a lot of rollouts for a real robot?** One iteration takes 200 to 500 rollouts for the arm tasks. The first one or two iterations bring most of the gain, but it is still a lot, and the paper is about simulation. On a robot one would use the measurement first: recorded rollouts show whether steering is worth trying.

**How does it compare with DSRL?** DSRL's paper has curves for six policies that we also use. We draw them beside ours, counted in the same way. On the development policies ours is faster on Can and about level on Hopper and Square at one million steps. The held-out ones follow with Y16.

**Was PPO treated fairly?** Same number of simulator steps, two settings, and for every policy the better one counts. The second setting (large batches, KL limit per episode) follows our own analysis of what goes wrong. We did not search over many settings.

**Why do you believe the fast simulator?** 600 episodes were run in both simulators: 98% end the same way, and the success rates differ by 0.2 points. For the policies with a camera, the rendered images are those of robosuite pixel by pixel, except for the one-percent reflection in the floor, which we leave out to save time.

**How do we know that the numbers are right?** Every number in the paper is written by `scripts/paper_numbers.py` from committed result files. `claim_manifest.json` lists the file for each. The main test was computed a second time with separate code (`scripts/recheck_law.py`).

## Words in the code

The code was written before the wording of the paper was settled. "Judge" in the code is the critic, "round" an iteration, "dose" the KL budget of a step, and "luck" the package with everything about noise and variance.

## Check it yourself (good preparation for questions)

1. Take one policy in `results/y2_law/`, read an efficiency, compute sqrt(2 · R² · 1), and compare with the measured gain in `results/y2_deploy/`.
2. Open `results/y7_rounds/can_mh_h1__s420.json`: `predicted` of round 0 against `score` of round 1.
3. In `git log`, find the commit with the predictions of a policy and check that its controllers were committed later.
