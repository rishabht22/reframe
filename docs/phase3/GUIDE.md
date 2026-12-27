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

## The figures

1. **Same initial state, different noise.** Two real episodes of the same policy. Nothing was picked by hand: first initial state from which exactly half of the rollouts succeed, its first success, its first failure.
2. **Variance.** One bar per policy. Blue: initial state. Grey: noise, not predicted. Orange: noise, predicted by the best critic. The point: orange is small, and it is what differs between policies.
3. **Predicted against measured gain.** Every dot is one controller. If the law were exact, the dots would lie on the line. They lie a bit below it: gains are about three quarters of the prediction.
4. **Choosing by efficiency, against halving the noise.** Halving the noise is the strongest simple method. Same average, but it ruins Lift e5000 (79% to 40%).
5. **KL divergence during PPO.** Left: it grows in proportion to the number of updates on seven policies and faster on Lift e5000, the one PPO improves. Right: it can be computed before training.
6. **Iterative noise steering.** Nine held-out policies. Open circles were written down before each iteration ran.

## What was predicted, and what came out

Eleven hypotheses with pass rules, each written down before its runs. **Failed: H3 and H5.** H3 said that the policies with the most predictable outcome gain most from PPO; they do not, because the KL cost of PPO hides the effect. H5 said that the
rollouts of the frozen policy tell whether halving the noise helps; they do not, because halving the noise is far too large a change for the law. H1, H2, H4 and H6 to H11 passed. Later ones (H12 on) are in `DECISIONS.md` and `EXPERIMENTS.md`.

## Hard questions, honest answers

**Is the law not just the natural gradient?** The gain of a small step is known since Kakade (2001), and we cite it. New is dividing by the variance of the outcome. That turns it into a number between 0 and 1 that can be measured in rollouts of the frozen policy and compared between policies,
and the test that it predicts 82 controllers and 54 steps before they run.

**Is iterative noise steering not just policy iteration or TRPO?** It belongs to that family, and the paper says so. New is that every step comes with a predicted gain, and that the predictions were tested.

**Does this hold for all diffusion policies?** The proofs only use that the policy turns Gaussian noise into actions. Tested it is only on simulated robot policies, and the paper claims results only for these.

**Does one policy carry the main correlation?** Largely. Without Lift e5000 it falls from 0.76 to 0.57. If the law were exactly true, sampling error in the tests alone would limit it to about 0.71 there. The paper says both.

**Why are the predictions too optimistic?** The law holds for tiny steps. At one to three nats the curve already bends, so we get about 70 to 75% of the predicted gain.

**2,048 rollouts per iteration is a lot for a real robot.** Yes. The result is about simulation. On a robot one would use the measurement first: a few hundred recorded rollouts show whether steering is worth trying. X21 in `EXPERIMENTS.md` tests the method with 512 and 128 rollouts per iteration.

**Was PPO treated fairly?** Same number of simulator steps, two settings, and for every policy the better one counts. The second setting (large batches, KL limit per episode) follows our own analysis of what goes wrong. We did not search over many settings.

**Why do you believe the fast simulator?** 600 episodes were run in both simulators: 98% end the same way, and the success rates differ by 0.2 points. For the policies with a camera, the rendered images are those of robosuite pixel by pixel, except for the one-percent reflection in the floor, which we leave out to save time.

**How do we know that the numbers are right?** Every number in the paper is written by `scripts/paper_numbers.py` from committed result files. `claim_manifest.json` lists the file for each. The main test was computed a second time with separate code (`scripts/recheck_law.py`).

## Words in the code

The code was written before the wording of the paper was settled. "Judge" in the code is the critic, "round" an iteration, "dose" the KL budget of a step, and "luck" the package with everything about noise and variance.

## Check it yourself (good preparation for questions)

1. Take one policy in `results/y2_law/`, read an efficiency, compute sqrt(2 · R² · 1), and compare with the measured gain in `results/y2_deploy/`.
2. Open `results/y7_rounds/can_mh_h1__s420.json`: `predicted` of round 0 against `score` of round 1.
3. In `git log`, find the commit with the predictions of a policy and check that its controllers were committed later.
