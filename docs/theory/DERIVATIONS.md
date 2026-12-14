# REFRAME: independent derivations and audit of the proposal's mathematical claims

Scope: proposal pages 3, 5, 6, 7, 8, 11, 12, 13, 16, 17. Every claim below was re-derived from scratch;
numerical confirmations refer to `tests/` and to `docs/results/experiment_a.md`
(raw data: `/ICONAS/users/rishabh/reframe/runs/experiment_a/`). Where the PDF is wrong, imprecise or
silent on an assumption this is stated in a paragraph beginning **PDF audit**. A consolidated list is in
Section 14.

Notation. `gamma_D = N(0, I_D)`. `T` is a measurable bijection of `R^D` (the state `s` is fixed and
suppressed). `x = T(z)` maps steering coordinates `z` to native noise. `b(x)` is the native-noise advantage,
`E b = 0`. `h = b o T`, so `h(z) = b(T(z))`. `U in R^{D x k}` has orthonormal columns.
`g_T = E_{z~gamma}[ z h(z) ] = E_{x~gamma}[ T^{-1}(x) b(x) ]`.

---------------------------------------------------------------------------------------------------

## 1. Pair rotations: exact preservation and invertibility

**Layer.** Partition the coordinates into disjoint pairs `v_1,...,v_P` (each `v_p in R^2`), an untouched
block `w`, and (possibly) other coordinates that this layer does not read. Let `c = (w, o)` where `o` is an
optional observation vector that is independent of `z`. Let `r_p^2 = |v_p|^2`. Define

    T(z):  v_p  ->  R(alpha_p) v_p,    alpha_p = A_p(c, r_p^2),   w -> w,

with `A_p` any measurable function (here `pi*tanh(MLP_p(c, r_p^2))`). Note what `A_p` may read: the
untouched block, the observation and *its own pair's* squared radius. It may not read the pair's angle,
nor any coordinate that this layer changes (other pairs).

**Proposition 1.1 (invertibility).** `T` is a bijection with inverse `T^{-1}(x): v_p -> R(-alpha_p) v_p` with the
*same* `alpha_p = A_p(c, r_p^2)` evaluated on the output.

*Proof.* The rotation does not change `|v_p|`, and `w`, `o` are untouched, so the arguments of `A_p` are
identical on input and output: `A_p(c, |R v_p|^2) = A_p(c, |v_p|^2)`. Hence applying `R(-alpha_p)` to the
output returns `v_p`; the same computation proves `T o T^{-1} = id`. QED.

If `A_p` read the pair's angle `theta_p`, the output angle would be `theta_p + A(theta_p)`, which need not be
injective, and the inverse could not recompute `A` from the output. If `A_p` read another pair's
coordinates (changed in the same layer) the arguments would differ between input and output and `T^{-1}` would
need a fixed-point solve. The tests `tests/transforms/test_tf_leakage.py` build both leaky variants and show
that the inverse fails (error > 1e-2) and that a dependence check flags them.

**Proposition 1.2 (exact Gaussian preservation).** For every `o`, `T_# gamma_D = gamma_D`.

*Proof A (conditional-uniformity).* Write `v_p = r_p (cos theta_p, sin theta_p)`. The density of
`z = (v_1,...,v_P, w, rest)` is `prod_p (2 pi)^{-1} e^{-r_p^2/2} r_p dr_p dtheta_p x gamma(w) gamma(rest)`.
So `(r_1,...,r_P, w, rest)` and `(theta_1,...,theta_P)` are independent, the `theta_p` are i.i.d. uniform on the
circle `S^1`. Conditional on `(r, w, rest)` the output angles are `theta_p + a_p mod 2 pi` where `a_p` is a
deterministic function of `(r_p, w, o)` only. Translation by a constant is a measure-preserving bijection of the
uniform law on `S^1`. Therefore the conditional law of the output angles given `(r, w, rest)` is again i.i.d.
uniform, `r`, `w`, `rest` are unchanged, and the joint law is unchanged. QED.

*Proof B (change of variables, independent check).* `T` is a bijection, `|T z| = |z|` (rotations of pairs,
identity elsewhere), so `gamma(T z) = gamma(z)` pointwise. It remains to show `|det J_T| = 1` where it is
differentiable (`A_p` is smooth for the MLP, `r_p^2` is smooth). Order the coordinates as `(v_1,...,v_P | w)`.
The output of pair `p` depends on `v_p` and `w` (and `o`), not on other pairs. So the Jacobian is block
triangular: the `v`-rows have blocks `d out_p / d v_p` on the diagonal and `d out_p/dw` in the last block
column, the `w`-rows are `(0 | I)`. Hence `det J = prod_p det(d out_p/d v_p)`. With `R' = R(alpha) K`,
`K = [[0,-1],[1,0]]`, and `out = R(a(r^2)) v`:

    d out / d v = R + (R K v)(2 a'(r^2) v)^T = R (I + 2 a' (K v) v^T),

    det = det R * (1 + 2 a' v^T K v) = 1 * (1 + 0) = 1,     since v^T K v = 0 (K antisymmetric).

(matrix determinant lemma). Thus `|det J_T| = 1`; the change-of-variables formula gives
`density(T z) |det J| = density(z)`. QED. (The same lemma shows the determinant is exactly 1 for arbitrarily sharp angle
networks; `tests/transforms/test_tf_jacobian.py` verifies it to 1e-7 for a map with last-layer weights x20.)

*Remarks.* (i) The conditioning on the *radii of other pairs* would also be legitimate for preservation (radii
are unchanged inside the layer), but it makes the Jacobian non-triangular and is not used here, following the
stricter rule. (ii) Observations: `o` is a fixed parameter of `T_o`; preservation holds for each `o`, so the
observation-conditioned map is a family of preserving maps, one per state. (iii) For a state-dependent map the
statement is per state; nothing is claimed about the stationary law of a whole trajectory beyond the
conditional-kernel induction in the PDF.

**Corollary 1.3.** Compositions of such layers, coordinate permutations and fixed orthogonal matrices preserve
`gamma_D` and are bijections (preservation is closed under composition: `(T_2 T_1)_# gamma = T_{2#} gamma = gamma`;
orthogonal maps preserve `gamma_D` by rotation invariance, `det = +-1`). All of them preserve `|z|`, hence the
global radius.

**Pairing schedule and full coupling** (PDF audit, p.7: "four layers with a fixed conditioning block must still
let every coordinate interact"). In a layer, a rotated coordinate depends on itself, its pair partner and the
whole untouched block, never on other rotated coordinates. A seeded permutation splits the coordinates into groups
`A` (size `2*(D//4)`, at least 2) and `B`. Layers alternate: odd layers rotate pairs inside `A` conditioned on `B`;
even layers rotate pairs inside `B` (plus one `A` coordinate when `|B|` is odd, so each coordinate is rotated
somewhere) conditioned on the remaining `A`. Dependence set (output on input) after

* layer 1: `A` outputs depend on own pair and all of `B`; `B` outputs: only themselves;
* layer 2: `B` outputs depend on own pair and on all of `A`, whose layer-1 values depend on `B`. So every `B` output
  depends on every input. `A` outputs unchanged;
* layer 3: `A` outputs depend on own pair and all of `B` (which already depends on everything). So every output
  depends on every input.

Hence 3 layers suffice with this schedule and 2 do not (`A` outputs after 2 layers see only their pair and `B`);
the default 4 keeps one spare layer and ends on a `B` layer. The claim is verified numerically (autodiff Jacobian
nonzero pattern for a randomly initialized last layer) for `D in {2,...,9,12,15,16,28,31,40}` and three seeds, and
the negative statement (2 layers fail, zero-init gives a diagonal pattern) is also tested. D=2 has no untouched
block: the angle is a function of the radius only (and that has consequences, Section 10). With a *single pair per
layer* and everything else untouched, `D-1` layers along a path are needed.

**Finite precision.** The proof is for exact arithmetic. In float32 the recomputed radius differs from the input
radius by a rounding error `delta`, so the inverse angle differs by about `Lip(A) * delta` and the reconstruction
error is `|v| * Lip(A) * delta`: it is controlled by the Lipschitz constant of the angle network times the
unit roundoff times `r^2`. Measured errors are in `docs/results/experiment_a.md` and `tests/transforms/test_tf_inverse.py`;
sharp (trained or large-weight) angle networks and large radii (tails) amplify it. This is an engineering
approximation, not a failure of the proof.

---------------------------------------------------------------------------------------------------

## 2. Proposition 1 (steering gradient) with the regularity actually needed

**Claim.** Let `T` be a measurable `gamma`-preserving bijection and assume `h = b o T in L^p(gamma)` for some
`p > 1` (finite second moment, as stated in the PDF, is the case `p = 2`). Then
`j(mu) = E_{z~N(U mu, I)}[h(z)]` is real-analytic on `R^k` and `grad j(0) = U^T E_gamma[z h(z)] = U^T g_T`,
with `g_T = E_{x~gamma}[T^{-1}(x) b(x)]`.

*Proof.* The likelihood ratio of `N(U mu, I)` with respect to `N(0, I)` is
`L_mu(z) = exp(mu^T U^T z - |mu|^2 / 2)` (uses `U^T U = I`). So `j(mu) = E_gamma[h L_mu]`, which is finite for every
`mu`: by Holder, `E|h| L_mu <= ||h||_p || L_mu ||_{p'}` and `L_mu in L^{p'}(gamma)` because Gaussian
integrals of `exp(c |z|)` converge. For the derivative, `d_mu L_mu = (U^T z - mu) L_mu` and for `|mu| <= R`

    |h| |U^T z - mu| L_mu  <=  |h| (|z| + R) e^{R|z|}       (up to the factor e^{-|mu|^2/2} <= 1),

which belongs to `L^1(gamma)` by the same Holder argument with `(|z| + R) e^{R|z|} in L^{p'}(gamma)`. Dominated
convergence gives differentiation under the integral. For complex `mu`, replace `|mu|^2` in the exponent by
`mu^T mu`, without conjugation. On `|mu| <= R`, the absolute series of the exponential is bounded by
`exp(R |z| + R^2/2)`. Multiplication by `|h|` gives an integrable envelope, so the series can be integrated term by
term and defines an analytic extension. At `mu = 0`, `L_0 = 1` and `grad j(0) = E[h(z) U^T z]`. Finally
`E_z[z b(T z)] = E_x[T^{-1}(x) b(x)]` by the
substitution `x = T(z)` (valid because `T_# gamma = gamma` and `T` is a bijection). QED.

**PDF audit.** (a) "the regularity needed to differentiate the Gaussian mean family" is more than needed:
no smoothness of `b` or of `T` is required, only `b in L^p(gamma)` for some `p > 1`; the smoothness in `mu` comes
from the Gaussian density. (b) `E b = 0` is not needed for the gradient (a constant shift `c` contributes
`c E[z] = 0`); it is needed only for `j(0) = 0` and for `E b^2` to equal a variance. (c) The proof sketch ("the
score at zero is `U^T z`, change variables") is correct. (d) The identity is for the *first step of a single-state
policy change*, i.e. `b` must be the advantage of the chunk followed by the base policy; it is not a statement
about a multi-state controller.

---------------------------------------------------------------------------------------------------

## 3. Proposition 2 (local KL-constrained gain) and the O(delta) remainder

*KL.* `T` is a bimeasurable bijection, KL is invariant under bijections, and `T_# gamma = gamma`; so
`KL( T_# N(U mu, I) || gamma ) = KL( N(U mu, I) || N(0, I) ) = |U mu|^2/2 = |mu|^2/2`, exactly, **also in native
noise space**. The action KL is at most this (data processing for the non-injective decoder `f`). Equality of action
KL is not implied (agreement with the PDF).

*Maximiser.* On `|mu| <= sqrt(2 delta)`, `max mu^T a = sqrt(2 delta) |a|` attained at `mu = sqrt(2 delta) a/|a|`
(Cauchy-Schwarz), `a = U^T g_T`. The Fisher information of the family `N(U mu, I)` is `U^T U = I_k`, so the
natural-gradient direction equals the Euclidean gradient and this is also the natural-gradient step of KL-radius
`delta`.

**Remainder.** By Taylor with Lagrange remainder along the segment `[0, mu]`, for `|mu| <= R = sqrt(2 delta)`:

    | j(mu) - mu^T U^T g_T |  <=  (1/2) sup_{|nu| <= R} ||Hess j(nu)||_op |mu|^2  <=  C(R) delta,
    C(R) = sup_{|nu|<=R} ||Hess j(nu)||_op.

The Hessian is `Hess j(nu) = E_gamma[ h ( (u - nu)(u - nu)^T - I ) L_nu ]`, `u = U^T z`. By Cauchy-Schwarz
`||Hess j(nu)|| <= ||h||_{L^2} ( e^{|nu|^2} E_{N(2 nu,I)}[ ((|u-nu|^2 + 1)^2 ] )^{1/2}`, a finite continuous function
of `|nu|` times `||b||_{L^2}`. So **boundedness of the Hessian is automatic** for `b in L^2` on every ball, with
`C(R) = O(||b||_2 poly(k,R) e^{R^2/2})`. Consequently

    max_{|mu|<=sqrt(2delta)} j(mu) = sqrt(2 delta) |U^T g_T| + O(delta),

and the first-order prediction is informative when `|U^T g_T| >> C sqrt(delta)`; when `|U^T g_T|` is small the
remainder dominates (relative error `O(sqrt(delta) C/|U^T g|)`). Exact example (identity map,
`b = x_1 + c (x_1^2 - 1)`): `j(mu) = mu_1 + c mu_1^2`, so the gap at the maximiser is exactly `2 c delta`.

**PDF audit.** "A smooth local objective has an O(delta) remainder when its Hessian is bounded": true, and the
boundedness hypothesis is redundant for `L^2` advantages (imprecise, not wrong). The remainder constant scales
with `||b||_2`, not with `|g|`; hence for rewards with tiny first-order energy the "gain" `sqrt(2 delta)|U^T g|` can
be smaller than the neglected `delta` term already at moderate `delta` (measured in Experiment A, `klsteps`).

---------------------------------------------------------------------------------------------------

## 4. `0 <= rho <= 1`

`rho = |U^T g_T|^2 / (E b^2 + eps)`. Let `u_j = (U^T z)_j`; the `u_j` are orthonormal in `L^2(gamma)`
(`E u_i u_j = (U^T U)_{ij}`). `<h, u_j> = (U^T g_T)_j`. Bessel's inequality gives
`sum_j <h,u_j>^2 <= ||h||_2^2`, and `||h||_2^2 = E[b(T z)^2] = E b^2` by preservation. Because `E b = 0` and the
`u_j` are also orthogonal to the constant function, one has even `<= Var(h) = E b^2`. Hence `0 <= rho <= E b^2/(E b^2 + eps) < 1` for `eps > 0`
(equal to the PDF's bound `rho <= 1` when `eps = 0`; with `eps = 0`, `rho = 1` iff `h` is an exactly linear function of
`U^T z`). 

**What is not bounded.** The *estimates* `e_hat`, `e_hat/(v_hat + eps)` are unbiased but noisy: they can be negative
or exceed 1, and must not be clipped (PDF p.8 says this correctly). Also the bound is `E b^2`, i.e. a *second
moment*; the PDF's `v_q(s)` in `M` is undefined and equals the variance only when `E b = 0` (true for an exact
on-policy baseline, only approximately for a fitted one).

---------------------------------------------------------------------------------------------------

## 5. Optimality of the top-`k` eigenvectors of `M`

Let `M` be symmetric `D x D` with eigenvalues `l_1 >= ... >= l_D` and orthonormal eigenvectors `m_i`. For `U` with
orthonormal columns, `tr(U^T M U) = sum_i l_i |U^T m_i|^2 = sum_i l_i w_i` with `w_i = |U^T m_i|^2 in [0,1]` and
`sum_i w_i = k` (since `U U^T` is a rank-`k` projector with trace `k`, and `w_i = m_i^T U U^T m_i <= 1`). The linear
program `max sum l_i w_i` over `{0 <= w_i <= 1, sum w_i = k}` is solved by putting `w = 1` on the `k` largest `l_i`
(Ky Fan). Attained by `U = [m_1..m_k]`. The proof never uses `M >= 0`, so it holds for an **indefinite** estimate: the
top-`k` eigenvectors still maximise the trace of the estimate; the maximum value is `sum_{i<=k} l_i`
(which may include negative terms only if fewer than `k` eigenvalues are positive).

What this optimises. `tr(U^T M U) = E_{s,q}[ |U^T g_{I,q}(s)|^2/(v_q+eps) ]`, the weighted average of the linear-map
`rho` over states/tasks with the stated weights. It is not optimal for other aggregates (worst case over tasks, or
unweighted energy). **Unbiasedness**: for independent `A,B` given the state, `E[ (1/2)(gA gB^T + gB gA^T) ] = g g^T`
entrywise, so `M_hat` is unbiased for `M` (for fixed `v`), but eigen-decomposition is nonlinear: (i) the estimate
has negative eigenvalues of order the noise level even when `M` is PSD (reported by `top_k_eigh`, tested);
(ii) the in-sample energy of the selected eigenvectors is biased upward (selection effect, "winner's curse"), so
the quality of `U` must be measured on held-out groups. The PDF's treatment (take top eigenvectors, report
eigenvalue uncertainty, do not repair) is therefore correct; the PDF does not note (ii).

---------------------------------------------------------------------------------------------------

## 6. Orthogonal maps are a change of subspace

Let `T(z) = Q z`, `Q` orthogonal. Then `T^{-1}(x) = Q^T x` and `g_Q = E[Q^T x b(x)] = Q^T g_I`. So
`|U^T g_Q|^2 = |(Q U)^T g_I|^2` and `rho_{Q,U} = rho_{I,QU}`, where `QU` is again an orthonormal `D x k` basis. The
mean-shift family itself: `T_# N(U mu, I) = N(Q U mu, I)`, i.e. exactly the identity-map family for subspace `QU`.
For `k = D`, `{QU mu}` = `R^D`: **the set of reachable noise laws is identical to the unrotated one**, and the
maximal energy over any `k = D` orthonormal basis is `|g_I|^2` for every orthogonal `Q`.

Caveats (PDF audit, p.5, "rotation alone should not yield a fundamental improvement"): correct for the
reachable family and first-order energy. It does *not* say the optimisation problem is identical: with a fixed
`U`, `Q` selects the subspace `QU`; and coordinate-wise optimisers (Adam, diagonal covariance) are not rotation
equivariant, so `Q` can change *training dynamics* for the same family. Only rotation-invariant procedures (plain SGD with an isotropic
initialisation, natural gradient) are equivariant.

---------------------------------------------------------------------------------------------------

## 7. Unbiasedness of the cross-product, and the independence it needs

Fix a state `s`. Samples `i = 1..N`: first noise `x_i ~ gamma` i.i.d., return `R_i = Q(x_i) + xi_i`, where `Q(x) =
E[R | x]` and the continuation noise has `E[xi_i | x_i] = 0`. Baseline `V_hat`, advantage estimate
`b_i = R_i - V_hat`, `z_i = T^{-1}(x_i)`, `g_A = |A|^{-1} sum_{i in A} z_i b_i`.

**Assumptions.** (I1) the pairs `(x_i, xi_i)` are mutually independent across `i`, and `A, B` are disjoint index
sets (no common random numbers, no reuse of a rollout, no shared environment noise between samples of `A` and `B`);
(I2) `V_hat` is independent of `{x_i : i in A union B}` (it may be random and may depend on other episodes and on `s`; it may even
depend on the continuation noises, shown below); (I3) finite second moments, `E|z b|^2 < inf`.

**Claim.** `E[ (U^T g_A)^T (U^T g_B) ] = |U^T g_T|^2`.

*Proof.* Condition on `V_hat` (fixed state). Under (I2) `x_i` is still `gamma`-distributed. `E[z_i b_i | V_hat] =
E[z_i Q(x_i)] - V_hat E[z_i] = g_T`, because `Q(x) - V(s)` is the advantage `b` up to a constant, and `E z_i = 0` (this is
why *any* baseline error that does not depend on `x_i` is harmless: `E[z] = 0`). By (I1) `g_A, g_B` are conditionally
independent with the same mean `g_T`; so `E[g_A^T U U^T g_B | V_hat] = g_T^T U U^T g_T`. Integrate out `V_hat`. QED.

(If `V_hat` depends on the continuation noises `xi_i` but not on `x_i`, the cross terms
`E[g_A^{raw} . z_B V_hat]` still vanish because `z_B` is independent of everything else with mean zero.)

**What breaks it.**
1. `A` and `B` sharing samples: the cross term contains the squared per-sample terms, a positive bias (tested: overlap gives a significant positive bias).
2. Baseline fitted on the same episodes. For the pooled-mean baseline `V_hat = mean_{A u B} R` with `|A| = |B| = n`, `E b = 0`
   the exact computation (using `E[z_B] = 0`, `E[z b] = g`) gives bias `-|g|^2/n + |g|^2/(2 n^2)`: a small
   **downward** bias of relative size `1/n`. It vanishes only for a baseline fitted on separate episodes
   (PDF p.16: "separate source episodes"), which is what is required. A baseline that depends on `x_i` (e.g. an
   action-dependent critic of the first noise) is not allowed: it changes the mean.
3. Ratio objective: even with `v_hat` independent of `e_hat`, `E[e_hat/(v_hat + eps)] = E[e_hat] E[1/(v_hat+eps)]`, which
   exceeds `rho` by Jensen's inequality. It is unbiased only for a *fixed* `v` (the PDF says "independent or fixed");
   for training weights this is a positive task-dependent rescaling, harmless for the ordering inside one task,
   not harmless when averaging tasks of very different `v`.
4. Optimising the map on the same batch: for a *fixed* `phi`, `e_hat` is unbiased; after maximising over `phi` on the
   batch it is biased upward (optimiser's curse). The PDF's independent validation groups are therefore required.

**Variance of the estimate.** For independent `U_A, U_B` with means `g` and covariances `S_A = Sigma/|A|`,
`S_B = Sigma/|B|` (projected by `U`):
`Var(U_A . U_B) = tr(S_A S_B) + g^T S_A g + g^T S_B g`. This is what the SNR in `reframe.geometry.snr` summarises.

---------------------------------------------------------------------------------------------------

## 8. Variance and the Chebyshev statement

For `n` i.i.d. pairs and `g_hat = n^{-1} sum z_i b_i`, `E|g_hat - g|^2 = tr Cov(z b)/n` exactly (variance of an i.i.d.
mean). So
`Pr(|g_hat - g| >= eta |g|) <= tr(C_1)/(n eta^2 |g|^2)` (Markov on the squared norm), with `C_1` the **per-sample**
covariance. **PDF audit (p.6):** "for a projected estimator with covariance `C`" is ambiguous: if `C` is the
covariance of the estimator the factor `1/n` must not appear; with `C` per-sample it must. The displayed bound
corresponds to the latter. It is a valid but loose bound, not a sample-complexity result (PDF says so).

*Variance depends on the map only through the projection.* All maps here satisfy `|T^{-1}(x)| = |x|`, so
`tr Cov(z b) = E[|x|^2 b(x)^2] - |g|^2` where the first term is the same for every radius-preserving map and the
unprojected (`k = D`) estimator's single-sample noise is map-independent: only the signal `|g|^2` changes. For the
projected estimator the first term becomes `E[|U^T T^{-1}x|^2 b^2]`, which does depend on `T`. If
`|U^T z|^2 ~ chi^2_k` were independent of `b^2` the single-sample SNR would be about `rho/(k - rho)`; the dependence
is generally nonzero, so "a higher `rho` may help but variance may change" (PDF) is correct and is measured
by `snr`.

---------------------------------------------------------------------------------------------------

## 9. Invariance and impossibility limits

1. **Absorption.** For an unrestricted controller family `F` of noise laws, `{T_# q : q in F}` and `F` describe the same
   set of action laws whenever `F` is closed under `T_#`; any invertible `T` can be absorbed by a pushforward. No new
   actions: the support of the action law is inside `f(supp)`. (PDF correct.)
2. **Radius-only rewards (any `D`, any radius-preserving `T`).** If `b = phi(|x|)` and `|T^{-1}x| = |x|`, then
   `g_T = E[T^{-1}(x) phi(|x|)] = E[T^{-1}(x) phi(|T^{-1}x|)] = E_z[z phi(|z|)] = 0`
   (since `T^{-1}_# gamma = gamma` and the integrand is odd). All maps of this architecture (and every orthogonal map)
   preserve the global radius; so a pure radial reward has exactly zero first-order energy, for every `D`. The PDF states it for
   `D = 2` pair rotations; the proof above needs no 2-D structure. **Quantitative form:** decompose
   `b = E[b | |x|] + b_perp`; the radial part contributes nothing, so for every radius-preserving `T`
   `|g_T|^2 <= E[b_perp^2] = E b^2 - E[(E[b | |x|])^2]` (Bessel). `rho` can never exceed the fraction of the variance
   that is not radial.
3. **A reward orthogonal to the chosen coordinate functions.** For any fixed `T` there are rewards with `g_T = 0`
   (take `b = h o T^{-1}` with `h` orthogonal to the linear functions of `z`). This is true but weaker than "no
   map helps for every reward": the reward `b` is a counterexample *for that `T`*; another `T'` can expose it (Section 11).
4. **Parity** and **harmonic** limits: Section 10. 5. **Family dependence**: since `rho_T(b)` is a property of the pair `(T, b)`,
   any benefit of learning `T` depends on the law of future tasks `b` (PDF correct).

---------------------------------------------------------------------------------------------------

## 10. Parity limitation and the D = 2 harmonic limitation

**Proposition 10.1 (parity).** Suppose `T(-z) = -T(z)` (T odd) and `b(-x) = b(x)` (b even). Then `h = b o T` is even and
`g_T = E[z h(z)] = 0` (odd integrand under the symmetric law). More generally, every odd-in-`z` Hermite component of `h`
vanishes.

*Which layers are odd.* A pair-rotation layer `z -> (R(A(c,r^2)) v, w)` satisfies `T(-z) = (R(A(-w,o,r^2)) (-v), -w)`
(obs `o` is not negated: it is not part of `z`), which equals `-T(z)` iff `A(-w, o, r^2) = A(w, o, r^2)`, i.e. iff the
angle is **even in the untouched block**. For `D = 2` there is no untouched block, `A = A(o, r^2)`, so every
layer, every stack, any `kappa r^2/2` twist, any angle network, is odd. Permutations and orthogonal maps are odd. So:

> In `D = 2` no map of this architecture (nor the twist family) has nonzero first-order signal for any even reward:
> `x1 x2`, `x1^2 - x2^2`, `x1^2 x2^2 - 1`, `|x|^2 - 2`, ... This is an *architectural limit*, wider than the radial negative
> control in the PDF (which it contains). It is not a training failure.

For `D >= 3` a conditioning block exists and an angle that is **odd** (or merely not even) in `w` breaks parity. Identity
is odd, so training must leave the odd class. The strict-separation example (Section 11) uses `alpha(w) = pi 1[w<0]`.

**Proposition 10.2 (D = 2: exact harmonic selection rule).** In polar form `b(r e^{i theta}) = sum_m b_m(r) e^{i m theta}`.
A layer `T(r e^{i theta}) = r e^{i(theta + a(r))}` maps `z`-space harmonic `m` to `m`; hence
`g_T = E[T^{-1}(x) b(x)]` in complex form `g_1 + i g_2` depends on `b` only through the harmonics `m = +-1`: it involves only the `m = +-1` harmonics
of `b`. Writing `b_1 + b_{-1} = f(r) cos(theta)` + `(...) sin(theta)` content, for `b = f(r) cos theta` one gets `g_T = (1/2) E[ r f(r) e^{-i a(r)} ]`. Rewards with no `m = +-1` content (`m = 0` radial, `m = 2` quadratics `x1 x2`, `x1^2 - x2^2`, `m = 3`
`Re z^3`, ...) have `g_T = 0` for **every** angle function `a(r)`. Rewards with `m = 1` content but zero linear Hermite
projection, e.g. `He_3(x_1) = x_1^3 - 3 x_1 = (3/4 r^3 - 3 r) cos(theta) + (r^3/4) cos(3 theta)`, *can* be exposed: with
`a(r) = pi 1[ r f(r) < 0 ]` `g_T = (1/2) E[r |f(r)|]` where `f(r) = (3/4) r^3 - 3r`. This is odd (parity does not forbid) and is the
D = 2 positive control used in Experiment A. (Parity is the dimension-free statement; the harmonic rule is its exact 2-D sharpening.)

**Stationarity of the identity initialisation (PDF audit).** Population energy is `|g(phi)|^2`, a squared norm. If
`g(phi_0) = 0`, then `grad_phi |g|^2 = 2 (d g/d phi)^T g = 0` at `phi_0`. The identity initialisation has
`g(phi_0) = g_I`, so for every reward with zero linear Gaussian projection (all even `b` with zero mean, `He_3`,
...) the identity is a **stationary point of eq. 8**, and a global *minimum* of the energy (`rho = 0`, the least possible),
i.e. a maximum of the loss: an unstable stationary point with Hessian `2 J^T J` (`J = d g / d phi`) in the maximisation sense,
nonzero whenever `J != 0`, i.e. whenever some perturbation of the map can create signal. For rewards where `J` itself vanishes
(radial, any D=2 even reward) the point is truly flat and nothing can be learned, consistent with Section 9-10.

Moreover, `phi` enters only through the last layer at identity initialisation (all earlier layers get zero gradient
because the last layer is zero), the expected minibatch gradient is zero and its noise has scale `|J| sigma_g/sqrt(N)`.
The cross-fit gradient is unbiased for the population gradient (`grad[e_hat] = (d g_A)^T g_B + (d g_B)^T g_A`, `g_A` indep. of `g_B`), so
**SGD noise is the only force at the identity**. How quickly it escapes with Adam and what a small non-identity start does
was measured in Experiment A. For `b = w v_1` the gradient norm at identity falls like `N^-0.51` (pure noise), is 0.73 at last-layer scale 0.1, and yet Adam leaves the identity within 40-50 steps at lr 3e-4 and 10 steps at lr 3e-3 (3 seeds), ending at the same `rho` as perturbed starts. So for this reward the stationary point is unstable enough that minibatch noise suffices; this says nothing about rewards with `J ~ 0`. The default (zero-init, as the PDF specifies) is not changed; a small
random last layer is reported as a *proposed deviation* (it preserves the prior exactly: Section 1 holds for any
`A`).

---------------------------------------------------------------------------------------------------

## 11. Twist example (PDF p.6) and strict separation from every linear subspace

### 11.1 Twist

`D = 2`, `f(z) = z`, `b(x) = x_1`, `T_kappa(r, theta) = (r, theta + kappa r^2/2)`. Complex notation `z = r e^{i theta}`;
`T z = z e^{i kappa |z|^2/2}`, `b(Tz) = Re(z e^{i kappa |z|^2/2}) = r cos(theta + kappa r^2/2)`.

    g_1 + i g_2 = E[ z b(T z) ] = E[ r e^{i theta} r cos(theta + phi) ],  phi = kappa r^2/2.

Averaging over `theta` (independent of `r`): `e^{i theta} cos(theta + phi) = (e^{i(2 theta + phi)} + e^{-i phi})/2`, average
`e^{-i phi}/2`. With `u = r^2/2 ~ Exp(1)`: 

    g = (1/2) E[ r^2 e^{-i kappa r^2/2} ] = E[ u e^{-i kappa u} ] = 1/(1 + i kappa)^2.

Components: `g_1 = (1 - kappa^2)/(1 + kappa^2)^2`, `g_2 = -2 kappa/(1 + kappa^2)^2`, `|g| = 1/(1+kappa^2)`,
`rho = (1+kappa^2)^{-2}` (`E b^2 = 1`). Small-`kappa` check by direct expansion: `b(Tz) = z_1 - (kappa r^2/2) z_2 + O(kappa^2)`,
`g_2 = -(kappa/2) E[r^2 z_2^2] = -(kappa/2) * 4 = -2 kappa` consistent. Notable: `g_1 = 0` exactly at `kappa = 1` (the gradient is
orthogonal to the reward direction `e_1`, and then `|g| = 1/2`).

**PDF audit.** The PDF writes `E[r^2 e^{i kappa r^2/2}]/2 = (1 - i kappa)^{-2}` "up to the sign convention for rotation".
The *expectation identity* is correct (`E[2 u e^{i kappa u}]/2 = (1 - i kappa)^{-2}`), but it is the complex conjugate of the
quantity `E[z b(Tz)]` for the map `T_kappa` as the PDF defines it (counter-clockwise by `+kappa r^2/2`, with `g_T = E[z b(T z)]`
= `E[T^{-1}(x) b(x)]`). With those conventions the gradient is `(1 + i kappa)^{-2}`; `(1 - i kappa)^{-2}` is the
gradient for `T_{-kappa}` (or if `g_2` is read with the opposite orientation). The magnitude `1/(1+kappa^2)` is
convention-independent and correct. "proportional to" should be "equal to" (the constant is exactly 1).
Orthogonal rotations cannot repair this: they leave `|g|` unchanged; the nonlinear inverse twist restores `|g| = 1`
(Experiment A, `recovery`).

### 11.2 Strict separation (nonlinear map vs every linear subspace, even `k = D`)

Take `D = 3`, coordinates `(v_1, v_2, w) = (x_1, x_2, x_3)`, `b(x) = w v_1` (`E b = 0`, `E b^2 = 1`).

*Linear.* `g_I = E[x b] = (E[w v_1^2]... ) = (E[v_1^2 w], E[v_1 v_2 w], E[w^2 v_1]) = 0`. For any orthogonal `Q`, `g_Q = Q^T g_I = 0`
(Section 6), so every linear subspace, including `k = D`, has first-order energy exactly 0.

*Single pair-rotation layer.* Rotate `(v_1, v_2)` by `alpha(w, r)` (`r^2 = v_1^2 + v_2^2`). `T^{-1}x = (v_1 cos a + v_2 sin a,
-v_1 sin a + v_2 cos a, w)`. Using polar `v = r (cos t, sin t)` with `t` uniform and independent of `(r, w)`:

    g_1 = E[ w (v_1^2 cos a + v_1 v_2 sin a) ] = E[ w (r^2/2) cos a(w,r) ],
    g_2 = E[ w (-v_1^2 sin a + v_1 v_2 cos a) ] = -E[ w (r^2/2) sin a(w,r) ],     g_3 = E[w^2 v_1] = 0.

So `g_1 - i g_2 = E[ w (r^2/2) e^{i a(w,r)} ]` and `|g| <= E[ |w| r^2/2 ] = E|w| E[r^2/2] = sqrt(2/pi) * 1`, since `r` and `w` are
independent and `E r^2 = 2`. Equality iff `e^{i a(w,r)} = e^{i c} sign(w)` a.e. **Therefore** `sup rho = (2/pi) / 1 = 2/pi ~ 0.6366`
over *all* measurable `alpha(w, r)` in a single layer, attained by `alpha = pi 1[w < 0]` (plus any constant phase). The
coordinator's value is confirmed: `T^{-1}(x)_1 = sign(w) v_1`, `g_{T,1} = E|w| E v_1^2 = sqrt(2/pi)`, `rho = 2/pi`.

*Bounded smooth angle.* `alpha(w) = pi tanh(c relu(-w))` is continuous, in `[0, pi)`, equals 0 for `w >= 0` and increases to `pi` for
`w < 0` as `c -> inf`. With `phi_c(w) = E[...]`: `rho(c) = |E[w e^{i alpha_c(w)}]|^2 -> (E|w|)^2 = 2/pi` by dominated convergence
(`|w e^{i alpha}| <= |w|`), and for `w < 0`, `cos alpha_c(w) -> -1`. Quadrature values: `c = 1, 3, 10, 30, 100` give `rho = 0.457, 0.605, 0.633, 0.636, 0.6366` (`docs/results/experiment_a.md`). A tanh MLP with
a ReLU-like kink realises this arbitrarily well; the final-layer parameterisation `alpha = pi tanh(o)` needs `o(w) = c relu(-w)`.

*Beyond one layer.* For every `gamma`-preserving map `T` (bijection or not): `rho_T <= rho_NS(b)`, the normal-score bound (Section 11.3). For
`b = w v_1` Monte Carlo (4e6 samples) gives `rho_NS ~ 0.906 > 2/pi`; the default 4-layer D=3 map trained from identity reaches `0.856 +- 0.035`: the single-layer sup `2/pi` is not the global supremum, and
multi-layer maps (or non-pair-rotation maps) may exceed it.

### 11.3 When can a nonlinear map beat the best linear subspace in first-order energy at `k = D`?

At `k = D`, `U = I` (WLOG), `rho_T = |P_1 (b o T)|^2 / E b^2` where `P_1` is the `L^2(gamma)`-projection on linear functions.

* **Orthogonal (linear) `T`: never.** `rho_Q = |Q^T g_I|^2/E b^2 = rho_I` (Section 6).
* **Nonlinear `T`: possible.** The function `h = b o T` has the same law as `b`
  under `gamma` for every preserving `T`, but its linear projection can differ. *Upper bound* (rearrangement): for `h` with law `mu_b`
  and any unit `u`, `E[h (u^T z)] <= E[F_b^{-1}(Phi(G)) G]` with `G ~ N(0,1)` (Hardy-Littlewood/Cambanis: the comonotone coupling
  maximises the correlation). Hence for **any** `gamma`-preserving `T`

        rho_T <= rho_NS(b) := ( integral_0^1 F_b^{-1}(t) Phi^{-1}(t) dt )^2 / E b^2,

  the squared normal-score correlation of a nondegenerate centered `b`. For continuous `F_b`, the integral equals
  `E[b Phi^{-1}(F_b(b))]`. Cauchy–Schwarz gives `rho_NS = 1` precisely when the quantile functions are proportional,
  hence when `b` is Gaussian. Attainment by a bijection would require the comonotone coupling to be realized on
  the latent space. The inequality alone does not establish that.
* **Gap condition.** A nonlinear `T` beats the best linear subspace at `k = D` iff `|P_1 (b o T)|^2 > |P_1 b|^2`. Since
  `rho_I(b) = |P_1 b|^2/E b^2 <= rho_NS(b)` (the identity is one measure-preserving map), the room for improvement is
  upper bounded by `rho_NS(b) - rho_I(b)`. It is zero for a linear advantage. A nonlinear increasing function
  of one coordinate can also saturate the bound under the identity.
* **For a family of tasks `{b_q}`** a single `T` must increase `E_q[rho_T(b_q)]`. Common structure, such as the same
  product features across rewards, may help a single map expose more energy on average.
* **Architectural constraints** can lower the attainable energy. Pair rotations preserve the radius (Section 9.2).
  In two dimensions they also obey the parity and harmonic limits (Section 10).

---------------------------------------------------------------------------------------------------

## 12. Other PDF statements checked

* p.3 "Exact equivalence at initialization": at `mu = 0` `z ~ gamma`, so the action law equals the base law for *any* trained `T`
  (not only at initialisation): correct and stronger than stated. The "equal trajectory laws" induction needs the same
  conditional kernel at each step and independent decoder randomness: correct as stated.
* p.7 "Conditioned on w and the pair radius, the angle ... is uniform. Adding a deterministic angle preserves that conditional
  distribution": correct (Prop. 1.2). "Do not condition simultaneous rotations on coordinates that change within the same layer":
  correct and necessary (Prop. 1.1 fails). Conditioning on the *radii* of other pairs would be admissible
  (unchanged within the layer) but is not used.
* p.16 "The reward-to-go baseline is independent of the sampled first noise; baseline errors can increase variance but do not change
  the population score expectation": correct under (I2); a baseline fitted on the same episodes is not independent (Section 7).
* p.8/p.13: `rho`, eq. (8): negative cross-products must not be clipped: correct; they are unbiased noise around a nonnegative mean.
* p.11 Experiment A: "centered radial or quadratic objective ... test whether allowed maps can expose useful first-order signal":
  for `D = 2` this is **impossible** for quadratics (even rewards, Section 10) as well as for radial rewards; the PDF
  singles out only the radial case. A `D >= 3` positive control is needed (Section 11.2).

## 13. Assumptions summary (what each result needs)

| result | needs |
|---|---|
| exact preservation | `A` reads only untouched block, obs, own radius; any measurable `A` |
| invertibility | same; exact arithmetic (float32 only approximately) |
| Prop. 1 | `T` measurable `gamma`-preserving bijection, `b o T in L^p`, `p>1`; no smoothness |
| Prop. 2 remainder | same; `C(R) <= c(k,R) ||b||_2` automatic |
| `rho in [0,1]` | `b in L^2`, preservation; population quantity only |
| top-`k` eigenvectors | symmetric `M` (not necessarily PSD) |
| cross-product unbiased | A, B disjoint independent; `V_hat` independent of the `x_i`; fixed `v` for the ratio |
| Chebyshev | per-sample covariance `C_1`, i.i.d. samples |
| radial limit | radius-preserving `T` (any `D`) |
| parity limit | `T` odd, `b` even; D=2 angle only a function of the radius |

## 14. Consolidated PDF audit

1. Twist sign: `(1 - i kappa)^{-2}` is the conjugate of the gradient for the stated map; correct is `(1 + i kappa)^{-2}`;
   "proportional to" -> "equal to"; magnitude correct. (Sec. 11.1)
2. Prop. 2 remainder: Hessian boundedness hypothesis is redundant for `b in L^2`; the constant scales with `||b||_2`. (Sec. 3)
3. Prop. 1: "regularity needed to differentiate" - only `L^p`, `p>1`; no smoothness. (Sec. 2)
4. Chebyshev: `C` ambiguous (per-sample vs estimator covariance); `1/n` only for per-sample. (Sec. 8)
5. Cross-product: "baseline fitted on separate episodes" - the exact condition is independence from `x_i`, `A`/`B`; pooled baseline
   gives `-|g|^2/n` bias; the ratio `e/(v + eps)` is biased even for independent `v_hat`; optimiser's curse. (Sec. 7)
6. `M`: `v_q(s)` is undefined (equals `E b^2` only if `E b = 0`); top-`k` eigenvectors optimise only the weighted average of `rho`.
   (Sec. 4, 5)
7. Radial negative control holds for all `D` and for every radius-preserving map; plus the bound `|g|^2 <= E[b_perp^2]`. (Sec. 9)
8. Experiment A: 2-D quadratics cannot be exposed (parity); the PDF's wording suggests they might. D>=3 required. (Sec. 10)
9. Identity initialisation is a stationary point of eq. 8 for every reward with zero linear projection. (Sec. 10)
10. Orthogonal rotation "equivalent to a subspace": true for the reachable family; not for Adam/diagonal-covariance dynamics. (Sec. 6)
11. "four layers ... every coordinate interact": true with the alternating schedule (3 layers suffice, 2 do not). (Sec. 1)
