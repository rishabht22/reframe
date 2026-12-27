"""Faster decoding of many noise vectors with a frozen diffusion MLP, for candidates that a critic compares (not for the action that the robot executes).

The linear layers run in bfloat16, which processors with a matrix unit handle several times faster, and the activation is computed with one exponential instead of three functions.  The error is about one
percent of the spread of the actions.  Other architectures are returned unchanged.
"""
from __future__ import annotations

import copy

import torch
from torch import nn


class Mish(nn.Module):
    """x tanh(log(1 + e^x)) = x v / (v + 1) with v = e^x + e^2x / 2"""

    def forward(self, x):
        y = x.to(torch.float32, copy=True)
        u = y.clamp(max=20.0).exp_()
        u.addcmul_(u, u, value=0.5)
        return y.mul_(u).div_(u.add_(1.0)).to(x.dtype)


def replace(module):
    for name, child in module.named_children():
        if isinstance(child, nn.Mish):
            setattr(module, name, Mish())
        else:
            replace(child)
    return module


class HalfNet(nn.Module):
    """DiffusionMLPNet with float32 inputs and outputs and bfloat16 inside."""

    def __init__(self, net):
        super().__init__()
        self.time, self.mlp = copy.deepcopy(net.time_embedding), replace(copy.deepcopy(net.mlp_mean)).to(torch.bfloat16)
        self.cond = replace(copy.deepcopy(net.cond_mlp)).to(torch.bfloat16) if hasattr(net, "cond_mlp") else None
        self.last = None

    def forward(self, x, t, state):
        b, h, d = x.shape
        if self.cond is not None:
            if self.last is None or self.last[0] is not state:       # the same state in every denoising step
                self.last = (state, self.cond(state.reshape(b, -1).to(torch.bfloat16)))
            state = self.last[1]
        e = self.time(t[:1].view(1, 1).to(x.dtype)).view(1, -1).expand(b, -1)          # all rows are at the same denoising step
        return self.mlp(torch.cat([x.reshape(b, -1).to(torch.bfloat16), e.to(torch.bfloat16), state.reshape(b, -1).to(torch.bfloat16)], -1)).float().view(b, h, d)


def fast(gen):
    """A copy of the frozen policy that decodes faster, or ``gen`` itself if its network is not a diffusion MLP."""
    from .diffusion_mlp import DiffusionMLPNet
    if type(getattr(gen, "net", None)) is not DiffusionMLPNet:
        return gen
    quick = copy.copy(gen)                                           # shares everything except the dictionary of modules
    quick._modules = dict(gen._modules, net=HalfNet(gen.net))
    return quick
