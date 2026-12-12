"""Statistics for target-adaptation runs (PDF p.10, DECISIONS D-009).

* ``normalized_auc``      area under a learning curve over a FIXED budget, with fixed normalisation bounds.
* ``paired_differences``  seed-level paired differences between two methods (same seeds, same target).
* ``wilson_interval``     binomial interval for evaluation noise only (not across-training-seed variability).
* ``hierarchical_bootstrap`` target -> seed bootstrap; REFUSES to run below 5 seeds per target or 3 targets.
* ``steps_to_threshold``  first step at which a learning curve reaches a threshold (censored if never).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np

MIN_SEEDS = 5
MIN_TARGETS = 3


def wilson_interval(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    from statistics import NormalDist
    if n <= 0:
        return (float("nan"), float("nan"))
    z = NormalDist().inv_cdf(0.5 + conf / 2)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _curve(steps, values):
    s, v = np.asarray(steps, float), np.asarray(values, float)
    if s.ndim != 1 or s.shape != v.shape or len(s) < 2:
        raise ValueError("need matching 1-D steps and values with at least two points")
    if np.any(np.diff(s) <= 0):
        raise ValueError("steps must be strictly increasing")
    return s, v


def normalized_auc(steps, values, budget: float, lo: float, hi: float, clip: bool = False) -> float:
    """Mean of the normalised curve over [0, budget]:  (1/budget) * integral_0^budget (v(t) - lo)/(hi - lo) dt.

    v is the piecewise-linear interpolation of the evaluation points (the first must be at step 0 and the last at or
    beyond ``budget``; nothing is extrapolated).  ``lo``/``hi`` are FIXED bounds chosen in advance (success rate:
    0 and 1), never the observed extrema; a value outside them raises unless ``clip``.
    """
    s, v = _curve(steps, values)
    if hi <= lo or budget <= 0:
        raise ValueError("need hi > lo and budget > 0")
    if s[0] != 0:
        raise ValueError("the curve must start at step 0")
    if s[-1] < budget:
        raise ValueError(f"curve ends at step {s[-1]} < budget {budget}; refusing to extrapolate")
    n = (v - lo) / (hi - lo)
    if clip:
        n = np.clip(n, 0.0, 1.0)
    elif n.min() < -1e-12 or n.max() > 1 + 1e-12:
        raise ValueError("values outside the fixed normalisation bounds [lo, hi]")
    grid = np.concatenate([s[s < budget], [budget]])
    vals = np.interp(grid, s, n)
    return float(np.trapz(vals, grid) / budget)


def steps_to_threshold(steps, values, threshold: float, interpolate: bool = False) -> Optional[float]:
    """First evaluation step with value >= threshold (``interpolate``: linear crossing between points).
    Returns None when the threshold is never reached (right-censored: report it as such, not as the budget)."""
    s, v = _curve(steps, values)
    idx = np.nonzero(v >= threshold)[0]
    if len(idx) == 0:
        return None
    i = int(idx[0])
    if not interpolate or i == 0:
        return float(s[i])
    return float(s[i - 1] + (threshold - v[i - 1]) * (s[i] - s[i - 1]) / (v[i] - v[i - 1]))


def paired_differences(a: Mapping[int, float], b: Mapping[int, float]) -> dict:
    """a - b over the seeds present in both (any other seed is reported, not silently dropped).  With fewer than 5
    seeds no interval is attached: show the raw per-seed differences."""
    common = sorted(set(a) & set(b))
    if not common:
        raise ValueError("no common seeds")
    d = np.array([a[s] - b[s] for s in common], float)
    out = dict(seeds=common, diffs=d.tolist(), mean=float(d.mean()), n=len(d), n_positive=int((d > 0).sum()),
               n_negative=int((d < 0).sum()), only_in_a=sorted(set(a) - set(b)), only_in_b=sorted(set(b) - set(a)),
               sd=float(d.std(ddof=1)) if len(d) > 1 else float("nan"))
    if len(d) >= MIN_SEEDS:
        from statistics import NormalDist
        # t-based interval via the t quantile of scipy if available, normal otherwise (flagged)
        try:
            from scipy import stats as sps
            q = float(sps.t.ppf(0.975, len(d) - 1)); how = "t"
        except Exception:
            q = NormalDist().inv_cdf(0.975); how = "normal"
        se = out["sd"] / math.sqrt(len(d))
        out["ci95"] = [out["mean"] - q * se, out["mean"] + q * se]; out["ci_kind"] = how
    else:
        out["ci95"] = None
        out["note"] = f"{len(d)} < {MIN_SEEDS} paired seeds: no interval, raw differences only"
    return out


def hierarchical_bootstrap(values: Mapping[str, Mapping[int, float]], n_boot: int = 10000, conf: float = 0.95,
                           seed: int = 0) -> dict:
    """Bootstrap of the grand mean of per-target means: resample targets with replacement, then seeds within each
    drawn target with replacement.  ``values[target][seed]`` may hold per-seed AUCs or paired differences.

    Refuses to run with fewer than ``MIN_TARGETS`` targets or fewer than ``MIN_SEEDS`` seeds in any target (D-009);
    below that show the raw per-seed values."""
    targets = sorted(values)
    if len(targets) < MIN_TARGETS:
        raise ValueError(f"hierarchical bootstrap needs >= {MIN_TARGETS} targets, got {len(targets)}; show raw per-seed results")
    short = {t: len(values[t]) for t in targets if len(values[t]) < MIN_SEEDS}
    if short:
        raise ValueError(f"hierarchical bootstrap needs >= {MIN_SEEDS} seeds per target, got {short}; show raw per-seed results")
    arrs = [np.array([values[t][s] for s in sorted(values[t])], float) for t in targets]
    rng = np.random.default_rng(seed)
    T = len(arrs)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        ti = rng.integers(0, T, T)
        boots[b] = np.mean([rng.choice(arrs[i], size=len(arrs[i]), replace=True).mean() for i in ti])
    a = (1 - conf) / 2
    return dict(mean=float(np.mean([x.mean() for x in arrs])), ci=[float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))],
                n_targets=T, seeds_per_target={t: len(values[t]) for t in targets}, n_boot=n_boot, conf=conf)


# ------------------------------------------------------------------ reading runs
def load_eval_curve(run_dir, use_updates_at_or_below: Optional[int] = None) -> dict:
    """Success curve of a run from its eval_summary.jsonl: steps (actual training steps), rate, Wilson interval."""
    rows = [json.loads(l) for l in Path(run_dir, "eval_summary.jsonl").read_text().splitlines() if l.strip()]
    if use_updates_at_or_below is not None:
        rows = [r for r in rows if r["update"] <= use_updates_at_or_below]
    return dict(steps=[r["train_steps"] for r in rows], rate=[r["rate"] for r in rows], n=[r["n"] for r in rows],
                successes=[r["successes"] for r in rows], wilson95=[r["wilson95"] for r in rows])
