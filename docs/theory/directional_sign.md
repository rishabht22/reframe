# A sign interaction in an unknown frame

Let `q0, q1, q2` be orthonormal vectors in `R^D` and let `Zi = qi · z` for `z ~ N(0, I)`. The reward

```
r(z) = Z0 + sign(Z2) Z1
```

has mean zero. Its mean-shift gradient at the origin is `q0`, because

```
E[r z] = E[Z0 z] = q0.
```

The sign term is invisible to every linear statistic. Define

```
g(v) = E[r(z) sign(v · z) z]
```

for a unit vector `v`. At `v = q2`, `sign(v · z) = sign(Z2)`, so

```
g(q2) = E[Z0 sign(Z2) z] + E[Z1 z] = q1.
```

The first summand is zero: `Z0` is independent of `sign(Z2)` and has mean zero, and `E[sign(Z2)] = 0`. Thus `||g(q2)|| = 1`, and `g(q2)` is already orthogonal to `q2` and to `q0`.

The reflection that sends `z` to `z - 2 1_{q2·z < 0} (q1·z) q1` is an involution. Off the hyperplane `q2·z = 0` its Jacobian determinant has absolute value 1. It preserves `N(0, I)` because `q1·z` is symmetric and independent of `q2·z`. After the reflection the reward is `Z0 + Z1`, whose gradient has norm `sqrt(2)`. Forty natural-gradient steps of latent KL `0.01` therefore reach return `8`, against `40 * sqrt(0.02) = 5.65685` for the identity.

Removing the estimated linear direction before the search does not remove `q1`, because `q1` is orthogonal to `q0`. A purely linear reward `q0·z` has `g(v)` parallel to `q0` when `v` is parallel to `q0`, and that component is removed, so the procedure has no population direction left to reflect.

This identity picks out one reward. It does not say that every nonlinear reward has a sign reflection of this form, and it does not use a robot decoder.
