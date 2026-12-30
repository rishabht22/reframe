# The efficiency law of noise steering: the theory in plain steps

In one sentence: you can only steer what you can predict.

Working document of phase three (exploratory). Code: `reframe/luck/limits.py`, `law.py`, `energy.py`; checks on solvable cases: `tests/luck/`.

## 0. Setting

- A frozen policy turns the state `s` and fresh noise `x ~ N(0, I)` into an action chunk. An episode has a random start `s0` and noises `x_1, x_2, ...`.
  The simulator adds no randomness of its own, so start and noises decide everything. The outcome `y` is 1 (success) or 0.
- `V(s)`: success probability of the frozen policy from state `s`. `p = E V(s0)`: its success rate.
- `A*(s, x) = P(success | s, x) - V(s)`: how much this noise vector helps or hurts. Its average over `x` is zero.
- A **controller** replaces the noise distribution by its own. Its **cost** `c` is the KL divergence between its noise and the frozen noise, added up over
  the episode, in nats. Every method that steers through the noise is a controller in this sense.

## 1. Luck adds up exactly

`y - p = [V(s0) - p] + sum_t A*(s_t, x_t) `

The terms are uncorrelated, because each one has mean zero given everything before it. So the variances add:

`p(1 - p) = Var V(s0) + sum_t E A*(s_t, x_t)^2` = start luck + noise luck.

A noise controller cannot touch the first part.

## 2. The price of success

**Bound.** For every start and every controller, `kl(J(s0) || V(s0)) <= c(s0)`, where `kl` is the KL divergence between two coins.
*Why:* the outcome is a function of start and noise, and processing data never increases a KL divergence.

**It is tight.** Drawing noise from the frozen policy *conditioned on success* gives `J = 1` at cost `-log V(s0)`, which is what the bound demands.

Consequences: a start with `V = 0` cannot be repaired at any cost; certain success costs `-log V(s0)` nats, less than one nat when `V > 0.37`.

## 3. The efficiency law

A **judge** is any centred score `A(s, x)`. Its controller draws `x` with density proportional to `exp(lam A(s, x))` times the frozen density. A shift of the
mean by `mu(s)` is the judge `mu(s) . x`; choosing among candidates with a critic is a judge too. Let `Z = sum_t A(s_t, x_t)` over an episode of the *frozen* policy.

For small `lam`: gain `J - p = lam Cov(y, Z)`, cost `c = lam^2 Var(Z) / 2`. Dividing,

`kl(J || p) / c  ->  Corr(y, Z)^2 = R2`.

*Why:* the density ratio of an episode is `1 + lam Z + ...`, so the change of the mean of `y` is `lam E[y Z]`; the KL of a small tilt is half its variance; and
`kl(p + d || p) = d^2 / (2 p (1 - p)) + ...`.

In words: **the share of a controller's nats that buys success equals the share of the outcome's variance that its judge predicts.** Both are measured on
recorded episodes. The best judge is `A*`; it reaches 1 minus the share of start luck. Everything else is lost to one of these:

1. the start (cannot be steered);
2. the family (a shift sees only the linear part of `A*`; `k` directions see only their part of the gradient `g(s) = E[x A*(s, x)]`);
3. what the judge has learned from limited data.

## 4. Why few directions can help although they contain less

Let a family have true efficiency `eta` and `d` parameters, fitted on `N` episodes. The fitted parameters are truth plus noise of size `1/N` each (in units of the
outcome's variance), so on new episodes

`eta_learned = eta^2 / (eta + d / N)`.

A family with fewer directions has a smaller `eta` and a smaller `d`. With little data the second effect wins, with much data the first. Directions that hold much
of `|g|^2` (the *steering energy*) are the ones to keep; how strongly a direction moves the action matters only as far as it goes along with that.

## 5. Testing a controller without running it

The frozen policy's noise density is known exactly, and so is the controller's. The success of a cheap controller can therefore be computed from recorded episodes with
importance weights `exp(sum_t log q/p)`. The effective number of episodes shrinks roughly like `exp(-2c)`: controllers of about one nat can be tested on paper, controllers of
twenty cannot. Section 2 says that one nat is often enough.

## 6. Steer, record, repeat

A policy steered by a shift `mu_1(s)` is again a fixed policy with fresh noise: call `x = eps + mu_1(s)` part of the policy and `eps ~ N(0, I)` its noise. So sections 1 to 3 hold for it, with a new
success rate, a new split of luck and new efficiencies. Recording it, fitting `mu_2` to `eps` and adding it gives the next policy, and so on. The costs of the rounds add up only roughly: the total KL to the first
policy is `sum_t |mu_1 + ... + mu_r|^2 / 2` over the episodes of the last one. Success can rise until the noise luck that a shift can predict is used up.

## 7. Less noise

Shrinking the noise is a controller too, with the judge `A = -(|x|^2 - D)`. For a small change, success rises exactly when episodes with more noise energy than usual fail more often:
the sign of `Corr(y, sum_t (|x_t|^2 - D))` is the sign of the effect. Halving the noise is not a small change (about 9 nats per decision for 28 coordinates), so for it the sign is a guess that has to be tested.
It also shows what cost does not mean: cost limits what a controller can gain, it does not say how much it harms. Half noise costs hundreds of nats per episode and still helps on Can.

## 8. What reinforcement learning spends

PPO improves the controller in `K` updates and allows each of them `delta` nats per decision. Let `mu = D_1 + ... + D_K` be the shift that results in some state, with `|D_k|^2 / 2 = delta`. One decision costs

`|mu|^2 / 2 = K delta + sum_{j<k} D_j . D_k`.

- All updates point the same way: `K^2 delta`. Four times the updates cost sixteen times as much, but they also go somewhere.
- The updates have nothing to do with each other: the second term is zero on average, `K delta`. This is a random walk. An episode of `T` decisions costs `K delta T` nats.
- Two updates `j` apart share a part `C_j` of their direction: `K delta (1 + 2 sum_j C_j)`. Adam's momentum does this when an update consists of only a few gradient steps.

All three numbers in `K delta T` are known before training. An update follows an estimate of the same advantage that a judge has to predict. Where the outcome cannot be predicted, this estimate is mostly noise, so a random walk is
what to expect. Its price grows with `T`: a limit per decision does not protect a policy that decides often. A limit per episode, `delta = c / (K T)`, does.

Example: Can mh decides 227 times per episode. With `delta = 0.01` and 196 updates the walk costs about 446 nats; the PPO runs paid 712 on average and success fell from 54% to 26%.

## 9. Choosing among candidates (D-068)

In every decision the frozen policy draws `n` noise vectors, which give `n` action chunks. A controller executes candidate `i` with probability proportional to `exp(lam Q(s, x_i))`.

**It is a noise controller, so sections 2 and 3 apply.** Call the candidate set together with the choice "the noise of the decision". The frozen policy chooses uniformly, which is the same as drawing one noise vector.
The critic of this controller is `A_i = Q(s, x_i) - average of Q over the candidates`; its mean is exactly zero in every candidate set, and the KL divergence of the choice is known exactly. The KL divergence between the
executed noise and the frozen noise is at most as large, because forgetting the other candidates never increases it. One decision costs at most `log n`.

**What does restricting to n candidates lose?** A share of `1/n` of the efficiency. *Why:* let `q_i` be the centred values `Q(s, x_i) - E Q`. Subtracting the average of `n` independent numbers leaves the
share `1 - 1/n` of their variance: `E (q_i - mean q)^2 = (1 - 1/n) Var Q`. In the same way `E (q_i - mean q) A*(s, x_i) = (1 - 1/n) Cov(Q, A*)`, because the other candidates say nothing about the executed one. So

`efficiency with n candidates = [(1 - 1/n) Cov]^2 / [(1 - 1/n) Var Q  Var y] = (1 - 1/n) x efficiency without the restriction.`

32 candidates keep 97%, 4 keep 75%, 2 keep half. The gain at a fixed small cost is proportional to the square root: 98%, 87%, 71%.

**What does a mean shift lose?** Everything about `Q` that is not linear in the noise. A shift by `mu(s)` is the critic `mu(s) . x`, so its efficiency is that of the linear part of `A*`. On Can e5000 the shift finds 0.05 where a
critic on actions, chosen among candidates, finds 0.11 to 0.14.

**Many steps.** Each step multiplies the probabilities by `exp(lam_k Q_k)`, so the controller after `K` steps chooses with `exp(sum_k lam_k Q_k)`. This is a frozen policy again, and section 6 applies.

**Why old rollouts stay useful.** `Q(s, a)` asks what happens after action `a` in state `s`. The robot does not change, so a decision recorded under an earlier controller answers the same question. Two things do change: the value of the
later states (the value function is therefore fitted to the newest rollouts) and, when the advantage looks more than one decision ahead, the later decisions of that rollout.

**Which advantage estimate?** Generalised advantage estimation has a factor between 0 (look one decision ahead and trust the value function) and 1 (use the outcome of the rollout). The best factor is 0.5 on Can and 0.95 on Hopper.
The efficiency on held-out rollouts compares them without any new rollout, and by section 3 the one with the highest efficiency has the largest expected gain.

**The limit of `log n`, and how to remove it for the linear part.** With 32 candidates a decision can change by at most 3.5 nats. In the runs on Hopper this limit was reached: with steps of 12 nats the score stopped near 2,100. Split
the critic into a part on the action and a part that is linear in the noise, `Q = q(s, a) + g(s) . x`. The controller we want has the density `N(x; 0, I) exp(sum lam_k q_k + G . x)` with `G = sum lam_k g_k`. Because

`N(x; 0, I) exp(G . x) = N(x; G, I) exp(|G|^2 / 2)`,

drawing the proposals from `N(G, I)` instead of `N(0, I)` applies the linear part exactly, for any number of candidates, at the cost `|G|^2 / 2`. The selection then only has to apply `q`. A mean shift (all of `q` is zero) and selection
(`g` is zero) are the two special cases. Tested in `tests/luck/test_select.py`.

## 10. How large should a step be?

By section 3 a step of `c` nats gains `sd sqrt(2 c R2)`, where `sd` is the standard deviation of the outcome. The first nats of a step gain the most, and without evidence (`R2 = 0`) a step gains nothing. But it is not free: the
controller moves away from the frozen policy in a random direction (section 8), and far away the frozen policy produces bad actions.

Suppose every nat must bring at least a gain of `b`. Then the best step maximises `sd sqrt(2 c R2) - b c`. Setting the derivative to zero, `sd sqrt(R2 / (2 c)) = b`, gives

`c = R2 sd^2 / (2 b^2)`.

So **the best step is proportional to the efficiency and to the variance that is left.** We fix `b` once, as a share of the standard deviation `sd_0` of the frozen policy: `b = sd_0 / sqrt(2 k)`. Then

`c = k R2 Var(y) / Var_0(y)`.

We use `k = 480` and at most 12 nats. This means `b = sd_0 / 31`: for a policy that succeeds half of the time, a nat must bring at least 1.6 percentage points. When the controller succeeds in 99% of the rollouts, `Var(y)` is 25 times
smaller and so is the step: there is almost nothing left to gain. For returns the variance can grow; the ratio then counts as one.

`R2` is estimated by cross-validation on the newest `N` rollouts and counts as zero when the correlation is negative. Without any signal, the squared correlation of `N` rollouts is `1/N` on average. We subtract it. The average step
without a signal is then `0.24 k / N`: 0.6 nats for 200 rollouts, instead of 12 with a fixed step.

**Pooling.** A weak signal cannot be seen in one iteration: with 220 rollouts the standard error of a correlation is 0.07, and an efficiency of 0.005 is a correlation of 0.07. We therefore average the correlation over the newest four
iterations and square the average; `N` is then the number of all their rollouts. The controller changes little from one iteration to the next, so the four correlations estimate almost the same quantity.

**The cost of the step itself.** The shift `lam g` costs exactly `lam^2 |g|^2 / 2`. It must not be estimated from the candidates: once earlier changes make the selection prefer one candidate strongly, the others no longer show how far a
shift moves the noise, and the estimate is too low (by a factor of two in late iterations on Can and Hopper). Only the cost of the new selection is computed from them.

## 11. Measuring the efficiency decision by decision (X39)

The efficiency is a squared correlation, `R2 = r^2` with `r = Corr(y, Z)` and `Z = sum_t A_t`. Here `A_t` is the critic's value of the chosen noise minus its average over the noise that could have been drawn, so it has mean zero given
everything that happened before decision `t`. One number per rollout is wasteful: with 200 rollouts the standard error of `r` is 0.07. Every decision can be used on its own.

**Statement.** Let `G_t` be what the rollout still earns from decision `t` on and `b_t` any number that is known before decision `t`. Then

`Cov(y, Z) = E sum_t A_t (G_t - b_t)`.

*Why:* write `y = (earned before t) + G_t`. What was earned before `t`, and `b_t`, are fixed when the noise of decision `t` is drawn, and `A_t` has mean zero. So `E[A_t (earned before t)] = 0` and `E[A_t b_t] = 0`, and
`E[A_t y] = E[A_t (G_t - b_t)]`. Sum over `t`; `E Z = 0`, so the left side is the covariance.

The right side holds for every `b_t`, but its noise differs. We take `b_t = V(s_t)`, the expected remaining outcome, which removes what the start and the earlier decisions contribute to `y`. `V` comes from networks that were trained
without this rollout. Dividing by the standard deviations of `y` and `Z` gives `r`; the spread between rollouts gives its standard error `e`.

**A small bias for much less noise.** `G_t - V(s_t)` still contains the noise of all later decisions. The generalised advantage estimate with a factor of 0.95 counts what happens `m` decisions later with the weight `0.95^m`. This is
exact if `V` is exact, and otherwise misses a part of late effects. On 17 recorded iterations the average is close to that of the correlation on Hopper (0.087 against 0.086) and Square (0.051 against 0.054) and higher on Can (0.123
against 0.088), and the standard error falls from 0.099 to 0.044, from 0.068 to 0.031 and from 0.057 to 0.042. A factor of 0.8 has still less noise but reads too high on Hopper (0.134), so we do not use it for the measurement.

In the step rule, `E[estimate^2] = r^2 + e^2`, so `e^2` replaces `1/N`.

**One value function for many controllers.** The value of a state depends on the controller that acts from there on. Old rollouts come from weaker controllers. Training on all of them gives values that are too low; training on the newest
ones only wastes data. We give the networks one more input: the average score of the controller that made the rollout. They learn from all rollouts how values rise with it, and are then asked for the newest controller. In iteration 3 of
X38 on Hopper this explains 82% instead of 63% of the variance of the return still to come.

## 12. Every nat of distance must pay (X42, X43)

The step rule of section 10 charges the distance from the current controller. But a controller is the sum of the critics of all iterations. Each critic starts from the previous one, so their errors point in the same direction and add up.
On Square td100 in X39, steps of 64 nats in total moved the controller 222 nats away from the frozen policy, and success fell from 78% to 64%. Halving all weights afterwards (53 nats) brought it back to 82%.

So the distance from the frozen policy gets the same charge `b` per nat. Let `Phi = log(pi_k / pi_0)` be the log-ratio of the current controller and the frozen policy, and `A` the critic. The next controller maximises, in every state,

`E_new[A] - b' KL(new, pi_k) - b KL(new, pi_0)`.

This is a standard problem: the maximum of `E_new[f] - (b + b') KL(new, pi)`-type objectives is an exponential reweighting. Its solution is

`log(new / pi_0) = (b' Phi + A) / (b' + b) = (1 - lam b) Phi + lam A`, with `lam = 1 / (b' + b)`.

*Check:* the objective is `E_new[A + b' Phi] - (b + b') KL(new, pi_0)`, because `KL(new, pi_k) = KL(new, pi_0) - E_new[Phi]`. Its maximum is `new = pi_0 exp((A + b' Phi) / (b + b'))` up to a constant.

What this means: old critics fade by the factor `1 - lam b`, and the process stops moving when `A = b Phi`, which is when no further nat pays. `b` is the constant of section 10. We do not choose `b'` but the size of the step, `c = k R2 Var(y) / Var_0(y)`
nats, and that fixes `lam`. Without evidence (`R2 = 0`) nothing changes at all.

## What is known already

- KL limits for noise steering: LP-DS (2606.01151). Not new here.
- Found on 30 December: RTN (2612.03730, 2 December 2026) steers with the same target, the noise prior reweighted by a critic of actions, and fits a Gaussian to it; its temperature is a fixed setting. TRQAM (2605.27079, NeurIPS 2026) fine-tunes flow policies with a fixed KL budget
  and reports that the best budget differs between tasks; it is tuned for each domain. Neither says in advance how much a policy can gain, and neither measures how large a step should be. Both are cited.
- The gain of the best small step under a KL limit is the natural gradient's (Kakade 2001); regressing returns on summed scores is the episodic natural actor-critic (Peters and
  Schaal 2008). New here, as far as our searches show: normalising by the outcome's variance, which turns it into an efficiency with a hard limit of one, the
  start/noise split for released policies, and its use to compare steering interfaces before training.
- Conditioning on success is the optimal control as inference view (Todorov, Kappen, Levine 2018).
- Splitting returns into skill and luck: Pan and Schoelkopf, ICLR 2024 (2402.12874).

## Limits

- The law is about small doses. At larger doses the curve bends, and a learned judge is asked about noise it has never seen; on Can, 133 nats spent on the best of 16
  candidates lowered success from 0.51 to 0.16.
- Nats are not robot time. A controller with a poor efficiency can still learn quickly if each update is cheap to estimate. Section 4 is the link, and only a rough one.

## 13. What the requirement "every nat must pay" can cost

**Statement.** Let `J_max` be the share of initial states from which the frozen policy succeeds at least sometimes, and `C` the average of `-log V(s0)` over these states. The controller that maximizes `J - b c` succeeds with a rate of at least `J_max - b C`.

*Why:* by Proposition 1 there is a controller that always succeeds from these states and costs `C` nats on average (it draws noise as the frozen policy does in its successful rollouts). Its value of `J - b c` is `J_max - b C`. The maximizer `m` has at
least this value, and `J(m) >= J(m) - b c(m)`, because a KL cost is never negative.

**Numbers.** `C` is between 0.1 and 2.2 nats on our manipulation policies, and `b` is 1/100 of the standard deviation of the frozen outcome. So the requirement costs at most 0.022 standard deviations, about one percentage point of success.

**What this does not say.** It is a statement about the best possible controller, not about ours. Our controllers spend far more nats than the minimum, because a learned critic points only roughly in the right direction. For them the requirement matters, and that is
its purpose. The update also ignores that a decision changes the KL cost of later decisions.

## 14. Version 5: one score, better proposals, a critic trained by temporal differences (D-074, D-075)

**The controller has a density that we can write down.** `p(x | s)` is proportional to `N(x; 0, I) exp(L(s, a(x)))`, where `a(x)` are the actions that the frozen policy makes from the noise `x`. `L = 0` is the frozen policy.

**Proposals from another place do not change it.** We cannot draw from `p` directly. We draw 32 vectors from `N(G, I)` instead and choose among them with weights. The right weight is the ratio of the density we want and the density we drew from:

`N(x; 0, I) exp(L) / N(x; G, I) = exp(L - G.x + |G|^2 / 2)`.

The last term is the same for all 32 vectors, so it cancels. What remains is `exp(L - G.x)`. Any `G` is allowed. A good `G` puts the 32 vectors where `p` has its mass, so the choice among them is less of a lottery. We train `G` as the average noise that the
controller chooses in each state.

**The target of the critic.** `Q(s, a)` is the score still to come if chunk `a` is executed now and the present controller acts afterwards. So `Q(s, a) = reward + discount * average of Q(s', a')`, where `a'` is what the present controller would choose in the next state `s'`.
We recorded all 32 candidates in `s'` and can compute the probability that the present controller gives to each of them. Drawing `a'` with these probabilities gives the average that we need, although the rollout came from an older controller. The robot
does not have to run again, and the frozen policy does not have to decode again.

**Why measure before learning.** The efficiency is a correlation on rollouts. A critic that has already learned from these rollouts would look better than it is. So half of the gradient steps come first, on older rollouts; then the correlation is measured on the new
ones; then the other half follows, on all. The critic that makes the step has therefore learned a little more than the one that was measured, which makes the prediction slightly pessimistic.

**The relation to soft policy iteration.** Section 12 gives `L_new = (1 - lam b) L + lam Q`, with `lam` at most `1 / b`. At `lam = 1 / b` this is `L_new = Q / b`: forget the old controller and take the best one for the critic at temperature `b`. That is one step of soft
policy iteration with the frozen policy as prior. Our step is smaller whenever the measured efficiency does not justify the full one.
