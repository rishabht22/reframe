"""Parity limitation: T odd and b even  =>  g_T = 0.  D = 2 pair maps are always odd."""
import os

import torch

torch.set_num_threads(min(6, int(os.environ.get("OMP_NUM_THREADS", 6))))
from reframe.transforms import Compose, TwistMap, random_nonlinear_map


class EvenAngle(torch.nn.Module):
    """angle(z) -> (angle(z) + angle(z with the untouched block negated)) / 2 : even in the block."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def angles(self, z, obs=None):
        z2 = z.clone()
        z2[:, self.layer.cond] = -z2[:, self.layer.cond]
        return 0.5 * (self.layer.angles(z, obs) + self.layer.angles(z2, obs))

    def forward(self, z, obs=None):
        return self.layer._rotate(z, self.angles(z, obs))

    def inverse(self, x, obs=None):
        return self.layer._rotate(x, -self.angles(x, obs))


EVEN = {
    "x1x2": lambda x: x[:, 0] * x[:, 1],
    "x1^2-x2^2": lambda x: x[:, 0] ** 2 - x[:, 1] ** 2,
    "radial": lambda x: (x ** 2).sum(-1) - x.shape[1],
    "quartic": lambda x: x[:, 0] ** 2 * x[:, 1] ** 2 - 1,
}


def test_D2_maps_are_odd_for_every_depth_and_steepness():
    z = torch.randn(2000, 2, dtype=torch.double)
    for n_layers in (1, 4, 9):
        T = random_nonlinear_map(2, n_layers=n_layers, seed=n_layers, last_scale=5.0).double()
        assert (T(-z) + T(z)).abs().max() == 0
    assert (TwistMap(3.0)(-z) + TwistMap(3.0)(z)).abs().max() == 0


def test_antithetic_sum_vanishes_exactly_for_even_rewards_in_D2():
    """z b(T z) + (-z) b(T(-z)) = 0 sample by sample, so ANY symmetric sample gives g_hat = 0."""
    torch.manual_seed(0)
    T = random_nonlinear_map(2, seed=3, last_scale=3.0).double()
    z = torch.randn(5000, 2, dtype=torch.double)
    zz = torch.cat([z, -z])
    for name, b in EVEN.items():
        g = (zz * b(T(zz)).unsqueeze(-1)).mean(0)
        assert g.abs().max() < 1e-12, name


def test_conditioning_block_can_break_parity_and_even_angle_cannot():
    torch.manual_seed(1)
    z = torch.randn(3000, 4, dtype=torch.double)
    T = random_nonlinear_map(4, seed=1, last_scale=3.0).double()
    assert (T(-z) + T(z)).abs().max() > 0.1                       # D >= 3: parity is broken
    Te = Compose([EvenAngle(l) for l in T.maps])
    assert (Te(-z) + Te(z)).abs().max() < 1e-12                   # angle even in the block => odd map
    zz = torch.cat([z, -z])
    for name, b in EVEN.items():
        assert (zz * b(Te(zz)).unsqueeze(-1)).mean(0).abs().max() < 1e-12, name
    # and the unrestricted D=4 map really does create signal for some even product: compare with the Monte Carlo null given by the
    # even-angle (hence odd) map on the SAME draws, in units of the standard error over 20 independent chunks
    big = torch.randn(400_000, 4, dtype=torch.double)
    chunks = big.reshape(20, -1, 4)

    @torch.no_grad()                                              # otherwise autograd keeps about 12 GB of intermediates
    def stat(F):
        best = (0.0, 0.0)
        for i in range(4):
            for j in range(i + 1, 4):
                gc = torch.stack([(F(c) * (c[:, i] * c[:, j]).unsqueeze(-1)).mean(0) for c in chunks])   # [20, 4] per-chunk g
                n2 = (gc.mean(0).norm() ** 2).item()
                se = (gc.norm(dim=1) ** 2).std().item() / 20 ** 0.5
                if n2 > best[0]:
                    best = (n2, se)
        return best
    sig, _ = stat(T.inverse)
    null, se_null = stat(Te.inverse)
    assert sig - null > 20 * max(se_null, 1e-6), (sig, null, se_null)
