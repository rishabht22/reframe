import numpy as np
from reframe.experiments.source_gonogo import hermite2_energy, hermite2_features


def data(S, n, qn, seed, D=10):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((S, n, D))
    b = np.sqrt(qn) * x[..., 1] * x[..., 3] + 0.3 * x[..., 0] + np.sqrt(1 - qn) * rng.standard_normal((S, n))
    return x, b


def test_features_orthonormal_in_expectation():
    x = np.random.default_rng(0).standard_normal((200000, 4))
    H = hermite2_features(x)
    G = H.T @ H / len(H)
    assert np.abs(G - np.eye(G.shape[0])).max() < 0.03


def test_shared_energy_matches_planted_value_and_null_is_centered():
    est = []
    for seed in range(6):
        x, b = data(40, 128, 0.04, seed)
        r = hermite2_energy(x, b, n_perm=60, seed=seed)
        est.append((r["shared"], r["per_state"], r["null_shared"][0], r["null_shared"][1], r["p_shared"]))
    est = np.array(est)
    assert abs(est[:, 0].mean() - 0.04) < 0.006 and abs(est[:, 1].mean() - 0.04) < 0.006      # unbiased for the planted energy
    assert (est[:, 4] < 0.1).all()                                                          # detected
    assert np.abs(est[:, 2]).max() < 3 * est[:, 3].max()                                    # permutation null centred on zero
    x, b = data(40, 128, 0.0, 11)
    r0 = hermite2_energy(x, b, n_perm=100, seed=1)
    assert abs(r0["shared"]) < 3 * r0["null_shared"][1] and r0["p_shared"] > 0.01
