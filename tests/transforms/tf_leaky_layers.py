"""Deliberately WRONG layers used by the leakage tests (never import from library code)."""
import torch

from reframe.transforms import PairRotationLayer


class LeakyAngleLayer(PairRotationLayer):
    """Angle network additionally sees a forbidden quantity.

    leak="own_angle":        (cos, sin) of the pair 0's original angle.
    leak="other_pair_coord": the first coordinate of pair 0 (changed in this same layer), a coordinate that
                             is changed in this same layer.
    """

    def __init__(self, dim, pairs, cond, leak="own_angle", **kw):
        n_leak = 2 if leak == "own_angle" else 1
        super().__init__(dim, pairs, cond, obs_dim=n_leak, zero_init=False, **kw)
        self.leak = leak

    def _leak_features(self, z):
        if self.leak == "own_angle":
            i, j = int(self.pairs[0, 0]), int(self.pairs[0, 1])
            th = torch.atan2(z[:, j], z[:, i])
            return torch.stack([torch.cos(th), torch.sin(th)], -1)
        i = int(self.pairs[0, 0])               # first coordinate of pair 0, read by every pair
        return z[:, i:i + 1]

    def angles(self, z, obs=None):
        return super().angles(z, self._leak_features(z))
