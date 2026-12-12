# Probe budget power analysis (2026-12-12, before any robot probe data)

Question: can the starting budget in the proposal (p.9: 64 states x 16 draws, at most
128 x 32) detect the provisional go threshold (p.14: 15% relative gain in accessible energy)?

Setup (`scripts/power_probe_budget.py`): synthetic advantage with known accessible energy `r`
under the true map and `r / 1.15` under the identity, using the twist of proposal section 5.
k = 8, A/B cross-product estimator (eq. 7), noise paired between maps, one-sided 5% t-test
over states, 400 repetitions per cell.

| true energy r | 64 x 16 | 128 x 32 | 256 x 64 | 512 x 64 |
|---|---|---|---|---|
| 0.05 | 0.11 | 0.38 | 0.95 | 1.00 |
| 0.10 | 0.26 | 0.72 | 1.00 | 1.00 |
| 0.30 | 0.65 | 1.00 | 1.00 | 1.00 |

Reading:
- 64 x 16 is underpowered at every energy tested. A null result there would not be evidence
  against the method, and a positive one would be fragile.
- These are optimistic figures. The map is known, not fitted; states are independent; rewards
  are not correlated across objectives. Monte Carlo continuation noise enters `Var(b)` and so
  lowers the effective `r`.
- Draws per state help more than states at equal total cost in this regime.

Consequence: use 64 x 16 for pipeline checks only. Size the confirmatory probe from measured
throughput, aiming for about 256 states x 64 draws in the validation/test evaluation. If that
is unaffordable, report the minimum detectable effect next to any go/no-go decision. The
proposal's condition "only if runtime permits" still applies, and every branch is counted in
the source budget.
