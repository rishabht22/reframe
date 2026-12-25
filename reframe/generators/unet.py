"""The released DPPO 1-D U-Net for action chunks (inference only); parameter names match the released checkpoints."""
from __future__ import annotations

import torch
from torch import nn


class _Conv(nn.Module):
    """Convolution, group normalisation, Mish."""

    def __init__(self, c_in, c_out, kernel, groups):
        super().__init__()
        self.block = nn.Sequential(nn.Conv1d(c_in, c_out, kernel, padding=kernel // 2), nn.Identity(), nn.GroupNorm(groups, c_out), nn.Identity(), nn.Mish())

    def forward(self, x):
        return self.block(x)


class _Residual(nn.Module):
    def __init__(self, c_in, c_out, cond, kernel, groups):
        super().__init__()
        self.c_out = c_out
        self.blocks = nn.ModuleList([_Conv(c_in, c_out, kernel, groups), _Conv(c_out, c_out, kernel, groups)])
        n = 2 * c_out
        self.cond_encoder = nn.Sequential(nn.Linear(cond, n), nn.Mish(), nn.Linear(n, n), nn.Mish(), nn.Linear(n, n))
        self.residual_conv = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, cond):
        scale, bias = self.cond_encoder(cond).reshape(len(x), 2, self.c_out, 1).unbind(1)
        return self.blocks[1](scale * self.blocks[0](x) + bias) + self.residual_conv(x)


class _Wrap(nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.conv = conv

    def forward(self, x):
        return self.conv(x)


class DiffusionUNetNet(nn.Module):
    """Two resolutions (channel factors 1 and 2), large condition encoder, scale-and-bias conditioning."""

    def __init__(self, spec, posemb, kernel: int = 5, groups: int = 8):
        super().__init__()
        d, da, t = spec.unet_dim, spec.action_dim, spec.time_dim
        cond = t + spec.obs_dim * spec.cond_steps
        res = lambda a, b: _Residual(a, b, cond, kernel, groups)
        self.time_mlp = nn.Sequential(posemb(t), nn.Linear(t, 4 * t), nn.Mish(), nn.Linear(4 * t, t))
        self.mid_modules = nn.ModuleList([res(2 * d, 2 * d), res(2 * d, 2 * d)])
        self.down_modules = nn.ModuleList([nn.ModuleList([res(da, d), res(d, d), _Wrap(nn.Conv1d(d, d, 3, 2, 1))]),
                                           nn.ModuleList([res(d, 2 * d), res(2 * d, 2 * d), nn.Identity()])])
        self.up_modules = nn.ModuleList([nn.ModuleList([res(4 * d, d), res(d, d), _Wrap(nn.ConvTranspose1d(d, d, 4, 2, 1))])])
        self.final_conv = nn.Sequential(_Conv(d, d, kernel, groups), nn.Conv1d(d, da, 1))

    def forward(self, x, t, state):
        g = torch.cat([self.time_mlp(t), state.reshape(len(x), -1)], -1)
        x, skip = x.transpose(1, 2), []
        for a, b, down in self.down_modules:
            x = b(a(x, g), g)
            skip.append(x)
            x = down(x)
        for m in self.mid_modules:
            x = m(x, g)
        for a, b, up in self.up_modules:
            x = up(b(a(torch.cat((x, skip.pop()), 1), g), g))
        return self.final_conv(x).transpose(1, 2)
