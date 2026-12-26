import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from importance import episode_terms  # noqa: E402

from reframe.luck.law import replayed  # noqa: E402


def test_reweighted_episodes_give_the_score_of_the_shifted_noise():
    """Episodes of three decisions with outcome 1 if the first noise coordinates add up to more than 1: the shifted probability is known."""
    from scipy.stats import norm
    r, n = np.random.default_rng(0), 200_000
    x, row = r.standard_normal((3 * n, 2)), np.repeat(np.arange(n), 3)
    y = (np.bincount(row, x[:, 0]) > 1).astype(float)
    mu = np.tile([0.4, 0.1], (3 * n, 1))
    z, q = episode_terms(mu, x, row, n)
    J, se, ess, cost = replayed(y, z - q)
    assert abs(J - norm.sf((1 - 1.2) / 3 ** 0.5)) < 4 * se < 0.02
    assert abs(cost - q[0]) < 0.02 and abs(ess / n - np.exp(-2 * q[0])) < 0.05
