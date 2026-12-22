"""Confining the noise to a few directions: the kept and the dropped part add up to the sampled noise."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import noise_parts  # noqa: E402

from reframe.phase.interface import SteeringInterface  # noqa: E402
from reframe.phase.labels import PhaseRule  # noqa: E402

RULE = PhaseRule(target_xy=(0.0, 0.0), rest_z=0.8, lift=0.02, near=0.03, hold=0.08, place=0.1)


def test_keep_and_drop_split_the_noise(tmp_path, monkeypatch):
    U = np.linalg.qr(np.random.default_rng(0).standard_normal((28, 4)))[0]
    (tmp_path / "interfaces/x").mkdir(parents=True)
    SteeringInterface(np.repeat(U[None], 4, 0), RULE).save(tmp_path / "interfaces/x/b.npz")
    monkeypatch.setattr(noise_parts, "ROOT", tmp_path)
    keep, drop = (noise_parts.noise_filter({how: "b"}, "x") for how in ("keep", "drop"))
    eps = np.random.default_rng(1).standard_normal(28)
    assert np.allclose(keep @ eps + drop @ eps, eps) and np.allclose(U.T @ (drop @ eps), 0) and np.allclose(U @ (U.T @ eps), keep @ eps)
    assert np.array_equal(noise_parts.noise_filter({"scale": 0}, "x"), np.zeros((28, 28)))
