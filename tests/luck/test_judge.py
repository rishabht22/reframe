"""The residual must not use anything about starts outside the fitted rows, and a judge must find an effect that is there."""
import numpy as np
import torch

from reframe.luck.judge import Judge, Logs, Shift


class Gen:
    class spec: execute, action_dim, noise_dim = 1, 2, 2
    normalize_obs = staticmethod(lambda o: o)
    def decode(self, obs, w): return torch.as_tensor(np.asarray(w)).reshape(-1, 1, 2)


def _recordings(E=400, T=5, seed=0):
    r = np.random.default_rng(seed)
    x = r.standard_normal((E, T, 2)).astype(np.float32)
    obs = np.concatenate([np.zeros((E, 1)), np.cumsum(x[..., 0], 1)[:, :-1]], 1)[..., None].astype(np.float32)
    y = x[..., 0].sum(1) + 0.3 * r.standard_normal(E) > 0
    return dict(obs=obs.reshape(-1, 1), noise=x.reshape(-1, 2), row=np.repeat(np.arange(E), T), step=np.tile(np.arange(T), E), start=np.arange(E) // 4, success=y), y


def test_residual_ignores_other_starts():
    d, y = _recordings()
    rows = np.flatnonzero(d["start"][d["row"]] % 2 == 0)
    a = Logs(Gen(), d).residual(rows)
    e = dict(d, success=np.where(d["start"] % 2 == 0, y, ~y))
    b = Logs(Gen(), e).residual(rows)
    assert np.array_equal(a[rows], b[rows]) and np.isnan(a[np.setdiff1d(np.arange(len(a)), rows)]).all()


def test_later_value_stops_at_the_end_of_the_episode():
    d, y = _recordings(60)
    L = Logs(Gen(), d)
    a, b = L.residual(later=4), L.residual(later=None)
    last = np.flatnonzero(d["step"] >= 1)                     # four decisions later the five-decision episode is over
    assert np.allclose(a[last], b[last]) and not np.allclose(a, b)


def test_judge_and_shift_find_the_useful_direction():
    d, _ = _recordings(3000)
    L = Logs(Gen(), d)
    r = L.residual()
    mu = Shift(L, r, epochs=8, batch=256)(L.S)
    assert mu[:, 0].mean() > 5 * abs(mu[:, 1].mean())
    q = Judge(L, "action", r, members=1)
    z = np.zeros((1, 2, 2), np.float32); z[0, 0, 0], z[0, 1, 0] = 1.5, -1.5
    s = q(L.S[1:2], z)
    assert s[0, 0] > s[0, 1] + 0.1
