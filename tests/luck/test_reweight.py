import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from reweight import reweighted  # noqa: E402


def test_weights():
    w = np.r_[np.full(3, 1.0), np.full(3, 0.5)]
    assert np.allclose(reweighted(w, "all", 0.5), w / 2)
    n = reweighted(w, "newest", 0.5)
    assert np.allclose(n[:3], 0) and np.allclose(n[3:], 0.5 * 4.5 / 3) and np.allclose(w[:3], 1.0)
