# Experiment A: analytical and synthetic controls

> **DIAGNOSTIC, NOT MAIN EVIDENCE.** Everything here is a synthetic bandit with an identity decoder (or a hand-built
> one). It validates the mathematics and the implementation in `reframe/transforms` and `reframe/geometry`
> (see `docs/theory/DERIVATIONS.md`). It says nothing about robot policies; the proposal's evidence is Experiments B-D.

Raw data (outside the repo): `/ICONAS/users/rishabh/reframe/runs/experiment_a/` , subdirectories `full-a` (twist, recovery,
rotations, KL steps), `full-b` (D=2 rewards, parity), `full-c` (separation, stationarity), `full-c-fine` (escape from identity at
10-step resolution), `hd-shared`, `hd-disjoint` (D=28). Each has `results.json` and `manifest.json` (commit, config hash, seeds,
versions). Code: `scripts/run_experiment_a.py`, config `configs/experiment_a/default.json`; tables below are produced
by `python scripts/run_experiment_a.py --summarize <run dirs>` (every number is read from `results.json`; the numbers in the
prose are generated from the same files). Commits recorded in manifests: full-a `a6a2841b`, full-c `a6a2841b`,
hd-shared `878082f7`. Torch 2.4.0+cu121, CPU only, 1 thread(s) per process.
Stopped/incomplete runs kept for the record: `full-main` (D=2 batches too large for the CPU budget, replaced by full-a/b/c) and
`full-highdim` (G=16, 5 seeds; no output after ~2h50m, stopped; replaced by the smaller `hd-*` configuration: 3 seeds, G=8, 1500 steps, two trainings).
Intervals are 95% Student-t over independent seeds (or independent noise chunks) unless stated.

## Registered D = 28 rerun with shared angle networks

Question. Does the D = 28 result survive the switch to the shared angle networks specified in D-025?

Design. Rerun only `highdim` after the fit-failure study, with the same configuration as `hd-shared` and
`hd-disjoint`, using seeds 0–4 in each mode. Seeds 0–2 overlap the earlier run and allow a paired architecture comparison.
Each of the four layers uses a shared 64-unit angle network with a fixed pair label. This applies to the trained and random
nonlinear controls. Keep both starts, the same fixed reward-linear basis within a seed, 1,500 training updates, the two
source/held-out feature splits, and the same evaluation draws. Use distinct NAS run tags `hd-shared-net-v1` and
`hd-disjoint-net-v1`. Run on CPU at nice 15 with one numerical thread per process.

Predictions. Relative to identity steering in the same eight directions, both trained starts have positive mean paired
held-out energy differences in the shared-feature split. Both differences are smaller in the disjoint split, where the
mean improvements are at most zero. In the shared-feature split, expanding the trained map's readout to all 28 directions
increases mean held-out energy for both starts. Report the signed differences for all seeds, means, and 95% paired t
intervals. Treat the intervals as descriptive for these synthetic tasks.

```bash
scripts/run_experiment_a.py --config configs/experiment_a/default.json --parts highdim --tag hd-shared-net-v1 \
  --override highdim.shared_angle_networks=true 'highdim.modes=["shared"]' 'highdim.seeds=[0,1,2,3,4]'
scripts/run_experiment_a.py --config configs/experiment_a/default.json --parts highdim --tag hd-disjoint-net-v1 \
  --override highdim.shared_angle_networks=true 'highdim.modes=["disjoint"]' 'highdim.seeds=[0,1,2,3,4]'
```

## Result of the shared-network rerun

Recorded 2026-12-14, 16:55 PST, from `hd-shared-net-v1/results.json` and `hd-disjoint-net-v1/results.json`. Shared finished in 2606.8 s at commit `e134e86`. Disjoint finished in 2611.2 s at commit `642c7f8`. Both ran on CPU, one thread, nice 15, before D-044. Five seeds. Differences are trained minus the named baseline. Intervals are 95% paired Student-t, descriptive.

Shared features, eight-direction readout versus reward-linear identity:

| Start | Seed differences | Mean |
|---|---|---|
| identity | +0.0088, −0.0002, +0.0604, +0.0165, −0.0682 | +0.0034 ± 0.0576 |
| init 0.05 | +0.0072, −0.0003, +0.0596, +0.0164, −0.0676 | +0.0031 ± 0.0569 |

Disjoint features, same comparison:

| Start | Seed differences | Mean |
|---|---|---|
| identity | −0.0130, −0.0001, −0.0398, −0.0500, −0.0822 | −0.0370 ± 0.0400 |
| init 0.05 | −0.0135, −0.0002, −0.0425, −0.0495, −0.0856 | −0.0383 ± 0.0414 |

Shared features, the same trained map read out in all 28 directions minus its eight-direction readout:

| Start | Seed differences | Mean |
|---|---|---|
| identity | +0.0991, +0.0003, +0.0795, +0.0683, +0.0917 | +0.0678 ± 0.0491 |
| init 0.05 | +0.1001, +0.0003, +0.0800, +0.0677, +0.0920 | +0.0680 ± 0.0494 |

The means inside eight directions are positive, which is the sign the prediction named, and both intervals cover zero. Two seeds are negative. That is not a detected gain over reward-linear steering. The disjoint means are negative and smaller than the shared means, which is the second prediction. Expanding the shared-split readout from 8 to 28 directions raises the mean for both starts, and those two intervals stay positive. Seed 1 does not move. The map can place quadratic energy outside the eight steering directions. It does not beat linear steering inside them.

1. **Twist gradient (closed form `(1 + i kappa)^-2`)**: the score estimator, the inverse-map form and Richardson-extrapolated central
   finite differences (common random numbers) agree with the closed form within their 95% intervals for all five kappa
   (covered: score 5/5, inverse form 5/5, FD 5/5; each with 2,000,000 samples x 5 seeds).
   The PDF's `(1 - i kappa)^-2` is the conjugate (g2 has the opposite sign); magnitudes agree.
2. **A learned map undoes the twist only up to the bounded angle**: trained rho 0: 1.001, 0.5: 0.999, 1: 0.985, 2: 0.782, 4: 0.348 (kappa: rho; identity map
   would give `(1+kappa^2)^-2` = 1.0000, 0.6400, 0.2500, 0.0400, 0.0035). The shortfall at kappa = 2, 4 is the `pi*tanh` bound: the needed angle `kappa r^2/2` wraps around
   (a sawtooth), which a bounded smooth angle net cannot represent. A negative result for large twists.
3. **Zero-first-order rewards in D=2 cannot be exposed** (architectural, parity/harmonic theory): for `x1*x2`, `x1^2-x2^2`, even quartic and radial,
   max |rho| over identity / random nonlinear maps = 3.7e-05 and over trained maps = 1.8e-05 (Monte Carlo noise); the antithetic
   estimator is exactly zero (max 3e-16). The pure radial reward is the explicit negative control. **Positive control inside D=2**: the odd
   cubic `He3(x1)` has zero Gaussian-linear projection but angular `m=1` content; a trained map reaches rho = 0.436 +- 0.003
   against the analytic single-layer supremum 0.4396.
4. **D>=3 breaks parity.** D=4 maps with an angle that depends on the untouched block expose even products x_i x_j (rho up to 0.076);
   the same networks made even in the block (odd map) give |rho| <= 4.1e-05; identity gives |rho| <= 3.2e-05.
5. **Strict separation (D=3, b = w v1)**: every linear map has rho = 0 (MC identity 6.4e-07, random orthogonal 8.7e-06); the
   step rotation `alpha = pi 1[w<0]` gives MC rho = 0.6360 +- 0.0016 vs `2/pi` = 0.6366; the bounded smooth
   `pi tanh(c relu(-w))` reaches 0.6366 (c = 100) and 200 random smooth angles of (w) never exceed 0.428. A single trained layer from
   identity init reaches 0.636; the default 4-layer parallel D=3 map reaches 0.856 +- 0.035
   (above `2/pi`, below the normal-score bound 0.906).
6. **Identity initialisation is a stationary point but not a trap here.** Gradient norm at identity decays like N^(-0.51) (pure sampling noise; 0.0034 at N=2^20),
   versus 0.725 for a last layer perturbed at scale 0.1. Yet from exact identity, Adam leaves the stationary point quickly:
   first step with rho>0.1 at lr 3e-4: [40, 40, 50], at lr 3e-3: [10, 10, 10] (3 seeds; 10-step resolution), and final rho
   after 2000 steps is the same from identity and from perturbed starts (table). This holds for this one-layer D=3 reward; it is not evidence for rewards whose Jacobian J = dg/dphi is also ~0, nor for the robot setting.
7. **Orthogonal rotations**: g_Q = Q^T g_I to 4e-14 relative; the best KL-ball value of the full mean-shift family is the same
   with coupled noise (max gap 1e-06) and within Monte Carlo error with independent noise.
8. **Local-KL / natural-gradient steps**: Fisher = I (MC dev <= 6e-04); realized KL equals delta; the gap between realized gain and `sqrt(2 delta)|U^T g|` is O(delta) with gap/delta (for delta = 0.002, 0.01, 0.05, 0.2): D2 identity [0.608, 0.604, 0.602, 0.601]; D2 twist kappa=1 [0.356, 0.314, 0.258, 0.17]; D4 k=2 identity [0.614, 0.606, 0.603, 0.602]; D3 step layer [0.024, 0.011, 0.005, 0.002]. For the identity-map cases this is the constant `2c = 0.6` of the quadratic term (c = 0.3), as derived; for the twisted map it is smaller and drifts with delta (different Hessian). In the separation case the gap is ~0 since the reward is exactly linear in the exposed coordinate.
9. **D=28, k=8 mixed linear + quadratic (diagnostic; mostly negative / inconclusive)**: held-out mean rho, reward-linear basis vs trained map (same U),
   shared quadratic features: 0.358 +- 0.146 vs 0.392 +- 0.085 (paired differences per seed [0.044, -0.001, 0.058], n=3: not significant);
   disjoint quadratic features between source and held-out: 0.490 +- 0.109 vs 0.471 +- 0.131 (paired [-0.012, -0.001, -0.046]: no transfer, if anything a loss). Evaluated with all D=28 directions the trained map
   (shared) gives 0.448 vs 0.358: the map does move quadratic signal, but the fixed k=8 basis (4 reward-linear + 4 noise directions) cannot see most of it.
   Random nonlinear mixing and a fixed orthogonal rotation both lose most of the energy (0.014, 0.099). The linear matrix estimate was indefinite in every seed (min eigenvalue < 0); reported, not repaired.

## Full tables

### Twist gradient, D=2, b=x1 (95% t-intervals over seeds; n samples each)

| kappa | exact (g1, g2) | score estimate g1 | score g2 | inverse-form g1 | inverse-form g2 | FD (Richardson) g1 | FD g2 | score covers | FD covers |
|---|---|---|---|---|---|---|---|---|---|
| 0 | (1.00000, 0.00000) | 0.99976 +- 0.00102 | 0.00031 +- 0.00140 | 0.99953 +- 0.00152 | 0.00002 +- 0.00050 | 1.00000 +- 0.00000 | 0.00000 +- 0.00000 | True | True |
| 0.5 | (0.48000, -0.64000) | 0.47973 +- 0.00086 | -0.64043 +- 0.00155 | 0.48064 +- 0.00070 | -0.63968 +- 0.00051 | 0.48002 +- 0.00086 | -0.64002 +- 0.00043 | True | True |
| 1 | (0.00000, -0.50000) | -0.00018 +- 0.00039 | -0.50031 +- 0.00058 | -0.00017 +- 0.00084 | -0.50064 +- 0.00112 | -0.00031 +- 0.00135 | -0.49968 +- 0.00104 | True | True |
| 2 | (-0.12000, -0.16000) | -0.12013 +- 0.00078 | -0.16004 +- 0.00133 | -0.12083 +- 0.00115 | -0.15947 +- 0.00076 | -0.11951 +- 0.00160 | -0.16047 +- 0.00204 | True | True |
| 4 | (-0.05190, -0.02768) | -0.05225 +- 0.00049 | -0.02746 +- 0.00228 | -0.05197 +- 0.00172 | -0.02705 +- 0.00205 | -0.05092 +- 0.00363 | -0.02900 +- 0.00517 | True | True |

### Trained map vs twisted decoder (rho of reward a1; 1 = fully recovered)

| kappa | rho identity map (closed form) | rho identity map (MC) | rho trained (mean over seeds) |
|---|---|---|---|
| 0 | 1.0000 | 1.0033 +- 0.0046 | 1.0008 +- 0.0019 |
| 0.5 | 0.6400 | 0.6386 +- 0.0075 | 0.9988 +- 0.0019 |
| 1 | 0.2500 | 0.2477 +- 0.0085 | 0.9848 +- 0.0048 |
| 2 | 0.0400 | 0.0388 +- 0.0046 | 0.7823 +- 0.0040 |
| 4 | 0.0035 | 0.0036 +- 0.0004 | 0.3478 +- 0.0030 |

### D=2 rewards with zero Gaussian-linear projection (rho, held-out cross-fitted; cubic oracle sup = 0.4396)

| reward | identity | random nonlinear | trained (mean over seeds) | antithetic |g_hat| |
|---|---|---|---|---|
| linear_x1 | 1.00071 +- 0.00281 | 0.35266 +- 0.37498 | 1.00066 +- 0.00107 | 3.3e-01 |
| x1*x2 | -0.00001 +- 0.00004 | -0.00001 +- 0.00004 | 0.00001 +- 0.00003 | 2.8e-17 |
| x1^2-x2^2 | -0.00000 +- 0.00007 | -0.00000 +- 0.00002 | -0.00001 +- 0.00004 | 1.4e-16 |
| x1^2*x2^2-1 (even quartic) | -0.00004 +- 0.00006 | -0.00000 +- 0.00006 | -0.00002 +- 0.00004 | 2.7e-16 |
| radial r^2-2 | -0.00000 +- 0.00007 | -0.00001 +- 0.00002 | -0.00000 +- 0.00004 | 1.1e-16 |
| cubic He3(x1) (odd, m=1 content) | -0.00001 +- 0.00011 | 0.06983 +- 0.08392 | 0.43635 +- 0.00286 | 3.3e-01 |

### Strict separation, D=3, b = w*v1

* 2/pi = 0.63662; normal-score bound (all measure-preserving maps) = 0.9062
* MC identity rho = 0.00000 +- 0.00002; random orthogonal = 0.00001 +- 0.00001; MC step layer rho = 0.63601 +- 0.00162
* quadrature rho for hand angles: step: 0.63662, pi*tanh(1*relu(-w)): 0.45712, pi*tanh(3*relu(-w)): 0.60457, pi*tanh(10*relu(-w)): 0.63347, pi*tanh(30*relu(-w)): 0.63627, pi*tanh(100*relu(-w)): 0.63659
* best of 200 random tanh angles: 0.4277

Stationarity (gradient norm of -rho_hat wrt layer parameters):

| setting | mean +- 95% |
|---|---|
| identity_N=1024 | 0.1359 +- 0.0608 |
| identity_N=4096 | 0.0598 +- 0.0325 |
| identity_N=16384 | 0.0256 +- 0.0153 |
| identity_N=65536 | 0.0133 +- 0.0062 |
| identity_N=262144 | 0.0084 +- 0.0046 |
| identity_N=1048576 | 0.0034 +- 0.0024 |
| identity_slope_loglog | -0.513 |
| last_scale=0.0_N=1048576 | 0.0041 +- 0.0019 |
| last_scale=0.001_N=1048576 | 0.0062 +- 0.0024 |
| last_scale=0.01_N=1048576 | 0.0657 +- 0.0291 |
| last_scale=0.1_N=1048576 | 0.7251 +- 0.2632 |
| last_scale=1.0_N=1048576 | 1.9280 +- 1.6398 |

Training the single (v1,v2 | w) layer on b = w*v1, per (lr, init scale of last layer, batch): final held-out rho, first step with rho > 0.1 (None = never)

| lr | init last-layer scale | batch | final rho | first step rho>0.1 (per seed) |
|---|---|---|---|---|
| 0.0003 | 0 | 4096 | 0.632 +- 0.001 | [200, 200, 200] |
| 0.0003 | 0 | 32768 | 0.633 +- 0.001 | [200, 200, 200] |
| 0.0003 | 0.01 | 4096 | 0.632 +- 0.001 | [200, 200, 200] |
| 0.0003 | 0.01 | 32768 | 0.633 +- 0.000 | [200, 200, 200] |
| 0.0003 | 0.1 | 4096 | 0.629 +- 0.005 | [200, 200, 200] |
| 0.0003 | 0.1 | 32768 | 0.631 +- 0.002 | [200, 200, 200] |
| 0.003 | 0 | 4096 | 0.636 +- 0.000 | [200, 200, 200] |
| 0.003 | 0 | 32768 | 0.636 +- 0.001 | [200, 200, 200] |
| 0.003 | 0.01 | 4096 | 0.636 +- 0.000 | [200, 200, 200] |
| 0.003 | 0.01 | 32768 | 0.636 +- 0.000 | [200, 200, 200] |
| 0.003 | 0.1 | 4096 | 0.636 +- 0.001 | [200, 200, 200] |
| 0.003 | 0.1 | 32768 | 0.636 +- 0.000 | [200, 200, 200] |

Default 4-layer parallel map, D=3, from identity: lr 0.0003: rho 0.850 +- 0.032; lr 0.003: rho 0.856 +- 0.035

### Parity

* max |T(-z)+T(z)|: D=2 random map 0.0e+00; D=2 twist 0.0e+00; D=4 conditioned 7.53; D=4 even-angle 0.0e+00

| even reward x_i x_j (D=4) | rho identity | rho random map (conditioned) | rho evenised map |
|---|---|---|---|
| x0 x1 | -1.59e-05 | 0.0002 | -4.12e-05 |
| x0 x2 | -2.12e-06 | 0.0658 | -1.19e-05 |
| x0 x3 | 3.24e-05 | 0.0576 | 2.64e-05 |
| x1 x2 | 1.40e-05 | 0.0756 | 3.14e-05 |
| x1 x3 | -1.67e-05 | 0.0317 | -3.07e-05 |
| x2 x3 | 1.45e-05 | 0.0035 | 1.21e-05 |

### Orthogonal rotations (k = D)

| D | max rel diff of |g| (coupled) | max rel diff g_Q vs Q^T g_I | best-j gap, independent noise | best-j gap, coupled |
|---|---|---|---|---|
| D=2 | 4.2e-14 | 4.4e-14 | -0.0009 +- 0.0011 | 5.8e-09 |
| D=8 | 2.5e-14 | 3.2e-14 | 0.0046 +- 0.0075 | 1.1e-06 |

### Natural-gradient / exact local-KL steps

| case | delta | predicted sqrt(2d)|U^T g| | realized gain (CRN) | gap | gap/delta | KL exact | KL MC |
|---|---|---|---|---|---|---|---|
| D2 identity, b=x1+0.3(x1^2-1)+0.2x1x2 (|U^T g|=1.000, Fisher dev 6.2e-04) | 0.002 | 0.0632 | 0.0644 +- 0.0001 | +0.0012 | +0.608 | 0.0020 | 0.0020 |
| D2 identity, b=x1+0.3(x1^2-1)+0.2x1x2 (|U^T g|=1.000, Fisher dev 6.2e-04) | 0.01 | 0.1414 | 0.1474 +- 0.0001 | +0.0060 | +0.604 | 0.0100 | 0.0100 |
| D2 identity, b=x1+0.3(x1^2-1)+0.2x1x2 (|U^T g|=1.000, Fisher dev 6.2e-04) | 0.05 | 0.3161 | 0.3462 +- 0.0003 | +0.0301 | +0.602 | 0.0500 | 0.0500 |
| D2 identity, b=x1+0.3(x1^2-1)+0.2x1x2 (|U^T g|=1.000, Fisher dev 6.2e-04) | 0.2 | 0.6322 | 0.7524 +- 0.0007 | +0.1202 | +0.601 | 0.2000 | 0.2001 |
| D2 twist kappa=1, same reward (|U^T g|=0.499, Fisher dev 6.2e-04) | 0.002 | 0.0316 | 0.0323 +- 0.0001 | +0.0007 | +0.356 | 0.0020 | 0.0020 |
| D2 twist kappa=1, same reward (|U^T g|=0.499, Fisher dev 6.2e-04) | 0.01 | 0.0706 | 0.0737 +- 0.0003 | +0.0031 | +0.314 | 0.0100 | 0.0100 |
| D2 twist kappa=1, same reward (|U^T g|=0.499, Fisher dev 6.2e-04) | 0.05 | 0.1578 | 0.1707 +- 0.0010 | +0.0129 | +0.258 | 0.0500 | 0.0500 |
| D2 twist kappa=1, same reward (|U^T g|=0.499, Fisher dev 6.2e-04) | 0.2 | 0.3157 | 0.3497 +- 0.0022 | +0.0340 | +0.170 | 0.2000 | 0.1999 |
| D4 k=2 identity (|U^T g|=1.000, Fisher dev 3.0e-04) | 0.002 | 0.0632 | 0.0645 +- 0.0000 | +0.0012 | +0.614 | 0.0020 | 0.0020 |
| D4 k=2 identity (|U^T g|=1.000, Fisher dev 3.0e-04) | 0.01 | 0.1414 | 0.1474 +- 0.0001 | +0.0061 | +0.606 | 0.0100 | 0.0100 |
| D4 k=2 identity (|U^T g|=1.000, Fisher dev 3.0e-04) | 0.05 | 0.3161 | 0.3463 +- 0.0002 | +0.0302 | +0.603 | 0.0500 | 0.0500 |
| D4 k=2 identity (|U^T g|=1.000, Fisher dev 3.0e-04) | 0.2 | 0.6322 | 0.7526 +- 0.0004 | +0.1203 | +0.602 | 0.2000 | 0.1999 |
| D3 step layer, b=w*v1 (linear map gain is zero) (|U^T g|=0.797, Fisher dev 6.3e-04) | 0.002 | 0.0504 | 0.0505 +- 0.0001 | +0.0000 | +0.024 | 0.0020 | 0.0020 |
| D3 step layer, b=w*v1 (linear map gain is zero) (|U^T g|=0.797, Fisher dev 6.3e-04) | 0.01 | 0.1127 | 0.1128 +- 0.0002 | +0.0001 | +0.011 | 0.0100 | 0.0101 |
| D3 step layer, b=w*v1 (linear map gain is zero) (|U^T g|=0.797, Fisher dev 6.3e-04) | 0.05 | 0.2520 | 0.2523 +- 0.0005 | +0.0002 | +0.005 | 0.0500 | 0.0501 |
| D3 step layer, b=w*v1 (linear map gain is zero) (|U^T g|=0.797, Fisher dev 6.3e-04) | 0.2 | 0.5040 | 0.5045 +- 0.0010 | +0.0005 | +0.002 | 0.2000 | 0.2002 |



### Escape from the identity initialisation at 10-step resolution (`full-c-fine`, D=3, b = w v1, single layer, batch 4096, zero-initialised last layer)

| lr | first step with rho > 0.1 (3 seeds) | final rho at step 300 |
|---|---|---|
| 0.0003 | [40, 40, 50] | 0.533 |
| 0.003 | [10, 10, 10] | 0.631 |

## D=28, k=8: shared quadratic features (`hd-shared`)

**quadratic features: shared between source and held-out rewards**

| method | held-out rho |
|---|---|
| identity+U_lin (reward-linear) | 0.3578 +- 0.1461 |
| identity, k=D (all linear energy) | 0.3580 +- 0.1462 |
| fixed orthogonal + U_lin | 0.0990 +- 0.0327 |
| random nonlinear (untrained) + U_lin | 0.0135 +- 0.0078 |
| trained lr=0.003 init=identity + U_lin | 0.3917 +- 0.0848 |
| trained lr=0.003 init=identity, eval k=D | 0.4485 +- 0.1381 |
| trained lr=0.003 init=0.05 + U_lin | 0.3920 +- 0.0852 |
| trained lr=0.003 init=0.05, eval k=D | 0.4488 +- 0.1395 |

U_lin captures 0.999 of the linear-feature span; indefinite M_hat in 3/3 seeds (min eigenvalue -3.45e-04).



## D=28, k=8: disjoint quadratic features (`hd-disjoint`)

**quadratic features: disjoint between source and held-out rewards**

| method | held-out rho |
|---|---|
| identity+U_lin (reward-linear) | 0.4901 +- 0.1092 |
| identity, k=D (all linear energy) | 0.4903 +- 0.1091 |
| fixed orthogonal + U_lin | 0.1621 +- 0.1031 |
| random nonlinear (untrained) + U_lin | 0.0192 +- 0.0057 |
| trained lr=0.003 init=identity + U_lin | 0.4705 +- 0.1314 |
| trained lr=0.003 init=identity, eval k=D | 0.4759 +- 0.1260 |
| trained lr=0.003 init=0.05 + U_lin | 0.4700 +- 0.1338 |
| trained lr=0.003 init=0.05, eval k=D | 0.4740 +- 0.1324 |

U_lin captures 1.000 of the linear-feature span; indefinite M_hat in 3/3 seeds (min eigenvalue -4.05e-04).



Design (diagnostic): `b_q(x) = sum_m w_qm phi_m(x) + 0.5 xi`, features = 4 orthonormal linear forms and 6 products `x_i x_j` on disjoint
random coordinate pairs; 12 source rewards, 8 held-out rewards (new random weights); state-independent advantages, i.i.d. noise batches
(G=8 groups x N=512) drawn fresh every step; U = top-8 eigenvectors of the cross-fitted symmetrised matrix from source data
(it recovers 0.999-1.000 of the linear span); training: eq. 8, Adam lr 3e-3, 1500 steps, 4 parallel layers, from identity (and from a last layer at scale 0.05);
evaluation on fresh noise (3 chunks x 2^17 per held-out reward). The PDF's lr 3e-4 / 2000 updates was not used for D=28
(CPU budget; lr 3e-3 chosen without tuning). Seeds: 3 (not 5), so intervals are wide.

## Caveats

* Single global map, state-independent advantages: the state-conditioning and A/B group structure of the real pipeline are not exercised.
* D=2 "rho identity MC" of linear_x1 slightly above 1 is Monte Carlo noise of the unbiased cross-product (never clipped).
* FD intervals include O(h^2) bias only after Richardson; at kappa=4 the FD interval is wide (oscillatory `j(mu)`).
* Escape-from-identity conclusion is for this reward; the D=28 runs started from identity and from a small perturbation gave the same held-out rho.
