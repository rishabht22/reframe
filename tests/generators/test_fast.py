import numpy as np
import pytest
import torch

from reframe.generators.fast import HalfNet, Mish, fast
from reframe.generators.registry import load_generator


def test_mish():
    x = torch.linspace(-30, 60, 2001)
    assert torch.allclose(Mish()(x), torch.nn.functional.mish(x), atol=1e-5)


@pytest.mark.parametrize("name", ["can_dppo_e5000", "square_dsrl_td100_e3000", "hopper"])
def test_fast_decoding_is_close_and_leaves_the_policy_unchanged(name):
    try:
        gen = load_generator(name)
    except (FileNotFoundError, OSError) as e:
        pytest.skip(f"released checkpoint is not here: {e}")
    g = np.random.default_rng(0)
    lo, hi = gen.obs_min.numpy(), gen.obs_max.numpy()
    o, x = (lo + (hi - lo) * g.uniform(0.3, 0.7, (400, len(lo)))).astype(np.float32), g.standard_normal((400, gen.spec.noise_dim)).astype(np.float32)
    before = gen.decode(o, x)
    quick = fast(gen)
    a, after = quick.decode(o, x), gen.decode(o, x)
    assert isinstance(quick.net, HalfNet) and torch.equal(before, after)
    assert float((a - before).pow(2).mean().sqrt()) < 0.03 * float(before.std(0).mean())
