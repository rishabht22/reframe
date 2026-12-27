# How to explain and defend this paper

For the owner. Plain words first, then every figure, then the questions people will ask. The proofs in small steps are in `THEORY.md`.

## In one minute

A diffusion policy turns random noise into robot motion. Start it twice from exactly the same position: it may succeed once and fail once, because it drew different noise. So one can improve a frozen policy without touching its
weights, by choosing the noise. Some papers report large gains from this. On other policies it does nothing or breaks them.

We found what decides it. Record the frozen policy, write down which noise it drew and whether it succeeded, and train a small network (a *judge*) to say which noise was good. Then ask: how well does the judge's score predict the
outcome on episodes it has not seen? The square of that correlation is the *efficiency*. It tells you, before any controller runs, how much success a small push in the judge's direction buys. **You can only steer what you can predict.**

And because a steered policy is again a policy that draws noise, you can do it again: record, fit, take a small predicted step, repeat.

## The words

| Word | Meaning |
|---|---|
| nat | Unit for how far the controller's noise is from normal random noise, added up over the episode. 1 nat is small: shifting all the noise of a whole episode by a total length of 1.4 |
| judge | A score for noise in a state. Every noise controller has one, also those trained by reinforcement learning |
| efficiency, R² | Squared correlation between an episode's total score and its outcome. Between 0 and 1, in practice 0 to 0.2 |
| start luck, noise luck | How much of the variation in success comes from where the episode starts, and how much from the noise |
| standard deviation (s.d.) | Unit for gains, so that success rates and running scores can be compared. For a policy that succeeds half of the time, 0.1 s.d. are 5 percentage points |
| held-back policy | A policy we did not touch until hypotheses, pass rules and the analysis script were fixed |

## The three formulas

1. **Price:** certain success from a start with success rate V costs −log V nats. V = 0.5 costs 0.7 nats. *Why:* the best controller is the frozen policy, looked at only when it succeeds.
2. **Efficiency law:** gain = sqrt(2 · R² · c), in standard deviations, for c nats. Example: R² = 0.02 and c = 3 gives sqrt(0.12) = 0.35 s.d. *Why:* a small push changes the outcome in proportion to the covariance with the score, and costs half the
   variance of the score.
3. **PPO's bill:** c ≈ K · δ · T: updates times limit per update times decisions per episode. *Why:* unrelated steps add up like a random walk, so their squared lengths add.

## The figures

1. **Same start, different noise.** Two real episodes of the same policy. Nothing was picked by hand: first start that succeeds in exactly half of its episodes, its first success, its first failure.
2. **Luck.** One bar per policy. Blue: start. Grey: noise, not predicted. Orange: noise, predicted by our best judge. The point: orange is small, and it is what differs between policies.
3. **Predicted against measured gain.** Every dot is one controller. If the law were perfect, dots would lie on the line. They lie a bit below it: gains are about three quarters of the prediction.
4. **Choosing by efficiency, against half noise.** Half noise is the strongest simple trick. Same average, but it ruins Lift e5000 (79% to 40%).
5. **PPO's walk.** Left: distance from the frozen policy grows like a random walk on seven policies and faster on Lift e5000, the one PPO improves. Right: the bill can be computed before training.
6. **Rounds.** Nine held-back policies. Open circles were written down before each round ran.

## What was predicted, and what came out

Eleven hypotheses with pass rules, each written down before its runs. Passed: H1, H2, H4, H6, H7, H8, H9, H10. **Failed: H3 and H5.** H3 said the most predictable policies gain most from PPO; they do not, because PPO's bill hides the effect. H5 said the
recordings tell whether half noise helps; they do not, half noise is far too large a step. H11 (rounds against PPO with the same data): see `EXPERIMENTS.md`, outcome of Y9.

## Hard questions, honest answers

**Is the law not just the natural gradient?** The gain of a small step is known since Kakade (2001), and we cite it. New is dividing by the variance of the outcome. That turns it into a number between 0 and 1 that can be measured in recordings and compared between policies,
and the test that it predicts 82 controllers and 54 steps before they run.

**Are the rounds not just policy iteration or TRPO?** They belong to that family, and the paper says so. New is that every step comes with a predicted gain, and that the predictions were tested.

**Does this hold for all diffusion policies?** The proofs only use that the policy turns Gaussian noise into actions, so they hold for others, too. Tested it is only on 18 simulated robot policies, and the paper claims results only for these.

**Does one policy carry the main correlation?** Largely. Without Lift e5000 it falls from 0.76 to 0.57. If the law were exactly true, noise in the tests alone would limit it to about 0.71 there. The paper says both.

**Why are the predictions too optimistic?** The law holds for tiny steps. At one to three nats the curve already bends, so we get about 70 to 75% of the predicted gain.

**2,048 episodes per round is a lot for a real robot.** Yes. The result is about simulation. On a robot one would use the measurement first: a few hundred recorded episodes show whether steering is worth trying.

**Was PPO treated fairly?** Same number of simulator steps, two settings, and for every policy the better one counts. The second setting (large batches, limit per episode) follows our own analysis of what goes wrong. We did not search over many settings. Soft actor-critic, which DSRL
uses, was tried in an earlier phase and ended below the frozen policy in 8 of 8 runs; we did not tune it further and say so.

**Why do you believe the fast simulator?** 600 episodes were run in both simulators: 98% end the same way, and the success rates differ by 0.2 points.

**How do we know that the numbers are right?** Every number in the paper is written by `scripts/paper_numbers.py` from committed result files. `claim_manifest.json` lists the file for each. The main test was computed a second time with separate code (`scripts/recheck_law.py`).

## Check it yourself (good preparation for questions)

1. Take one policy in `results/y2_law/`, read an efficiency, compute sqrt(2 · R² · 1), and compare with the measured gain in `results/y2_deploy/`.
2. Open `results/y7_rounds/can_mh_h1__s420.json`: `predicted` of round 0 against `score` of round 1.
3. In `git log`, find the commit with the predictions of a policy and check that its controllers were committed later.
