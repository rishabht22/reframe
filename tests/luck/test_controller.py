import numpy as np
import torch

from reframe.luck.controller import Controller


class Shift(torch.nn.Module):
    def __init__(self, m, ls): super().__init__(); self.m, self.ls = torch.tensor(m), torch.tensor(ls)
    def forward(self, o): return self.m.expand(len(o), -1)
    def std_log(self): return self.ls


def test_frozen_controller_passes_the_noise_through_for_free():
    c = Controller(np.eye(5)[:, :2])
    e = np.random.default_rng(0).standard_normal((7, 5)).astype(np.float32)
    w, _ = c.act(np.zeros((7, 3)), e)
    assert np.allclose(w.numpy(), e, atol=1e-6) and abs(c.spent) < 1e-5 and c.decisions == 7


def test_distribution_and_cost():
    B = np.linalg.qr(np.random.default_rng(1).standard_normal((5, 2)))[0]
    m, sd, rest = np.array([1.0, -0.5], np.float32), np.array([0.5, 2.0], np.float32), 0.7
    c = Controller(B, Shift(m, np.log(sd)), lambda o: o, rest)
    e = np.random.default_rng(2).standard_normal((200000, 5)).astype(np.float32)
    w = c.act(np.zeros((len(e), 3)), e)[0].numpy()
    S = rest ** 2 * (np.eye(5) - B @ B.T) + B @ np.diag(sd ** 2) @ B.T
    assert np.allclose(w.mean(0), B @ m, atol=0.02) and np.allclose(np.cov(w.T), S, atol=0.03)
    kl = 0.5 * (np.trace(S) + m @ m - 5 - np.linalg.slogdet(S)[1])
    assert np.isclose(c.spent / len(e), kl, rtol=1e-4)
