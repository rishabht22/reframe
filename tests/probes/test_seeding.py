"""D-029: noise streams.  Version 2 (numpy, 128-bit) has no repeats at the size of the extension; version 1 still reproduces the
existing extension run."""
import json
from pathlib import Path

import numpy as np
import pytest

from reframe.paths import PROBE_ROOT
from reframe.probes.common import NoiseStream, set_seeding_version

RUN = PROBE_ROOT / "ext_can_e5000_v1"


def test_version2_has_no_repeated_vectors_at_extension_size():
    seen = set()
    for sid in list(range(128)) + [100000 + i for i in range(64)] + [200000 + i for i in range(128)]:    # 320 states
        for d in range(288):
            x = NoiseStream(20261215, "probe_noise", sid, d, version=2).randn(1, 28)
            seen.add(x.numpy().tobytes())
            y = NoiseStream(20261215, "cont_noise", sid, d, 0, d * 3 // 256, version=2).randn(28)
            seen.add(y.numpy().tobytes())
    assert len(seen) == 320 * 288 * 2


def test_version2_moments_and_independence_of_streams():
    x = np.stack([NoiseStream(7, "probe_noise", 5, d, version=2).randn(1, 28).numpy()[0] for d in range(20000)])
    assert abs(x.mean(0)).max() < 0.03 and np.abs(np.cov(x.T) - np.eye(28)).max() < 0.05
    a = NoiseStream(7, "cont_noise", 5, 1, 0, version=2).randn(28); b = NoiseStream(7, "cont_noise", 5, 1, 0, 1, version=2).randn(28)
    assert not np.array_equal(a.numpy(), b.numpy())          # the block index changes the stream
    assert np.array_equal(a.numpy(), NoiseStream(7, "cont_noise", 5, 1, 0, version=2).randn(28).numpy())    # reproducible


def test_process_default_version_is_1_until_set():
    from reframe.probes import common
    assert common.SEEDING_VERSION == 1
    set_seeding_version(2)
    try:
        assert NoiseStream(1, "probe_noise", 2).version == 2
    finally:
        set_seeding_version(1)
    with pytest.raises(ValueError):
        set_seeding_version(3)


@pytest.mark.skipif(not (RUN / "states" / "validation_0000.npz").exists(), reason="extension run not on this machine")
def test_version1_reproduces_existing_validation_state_noise():
    cfg = json.loads((RUN / "run_start.json").read_text())["config"]
    assert "seeding_version" not in cfg                                     # old run: version 1 by default
    z = np.load(RUN / "states" / "validation_0000.npz")                     # a validation file (never a test file)
    sid = 1 * 100000 + 0
    for d in (0, 5, 100, 287):
        x = NoiseStream(cfg["seed"], "probe_noise", sid, d).randn(1, 28).numpy()[0]
        assert np.array_equal(x, z["x"][d])
