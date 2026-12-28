"""Iterative steering by selection among action candidates: probabilities, reproducibility, KL divergence, step size, and learning from another controller's rollouts."""
import numpy as np
import torch

from reframe.luck import select as se

D, DS, N = 4, 2, 16


class Policy:
    """A "frozen policy" whose action is the noise itself."""
    spec = type("S", (), dict(execute=1, noise_dim=D))

    @staticmethod
    def normalize_obs(o):
        return o

    @staticmethod
    def decode(obs, x):
        return torch.as_tensor(x).view(-1, 1, D)


def critic(seed, n=3):
    torch.manual_seed(seed)
    c = se.Critic(n, DS + 1, D, D, 8).requires_grad_(False)
    for q in (c.q, c.g):
        q.w[-1].normal_(0, 0.5)                                      # critics start at zero; these should have preferences
    return c


def selector(seed=None, lam=1.0):
    s = se.Selector(10, N, np.zeros(D, np.float32), np.ones(D, np.float32))
    s.gen = Policy
    if seed is not None:
        s.add(critic(seed), lam)
    return s


def draw(s, n, seed=0):
    g = np.random.default_rng(seed)
    obs, eps = g.normal(size=(n, DS)).astype(np.float32), g.normal(size=(n, D)).astype(np.float32)
    s.kept = {}
    x = s(obs, eps, None, np.zeros(n))
    q = [s.kept[e.tobytes()] for e in eps]
    return obs, eps, x, *(np.stack([v[i] for v in q]) for i in range(3))


def test_without_a_critic_it_is_the_frozen_policy():
    s = selector()
    _, eps, x, a, p, i = draw(s, 4000)
    assert np.allclose(p, 1 / N) and s.spent < 1e-3
    assert abs(x.mean()) < 0.03 and abs(x.std() - 1) < 0.03
    assert abs((i == 0).mean() - 1 / N) < 0.02 and np.allclose(a[:, 0], eps, atol=1e-2)


def test_choice_probabilities_and_cost():
    s = selector(0, 3.0)
    obs, eps, x, a, p, i = draw(s, 500)
    S = s.state(obs, np.zeros(500))
    w, _ = s.candidates(eps, S)
    rows = torch.as_tensor(w.reshape(-1, D))                         # here the action is the noise
    q = critic(0)(torch.as_tensor(np.repeat(S, N, 0)), rows, rows).mean(0).view(500, N).numpy()
    assert q.std() > 0.1
    e = np.exp(3 * q); e /= e.sum(1, keepdims=True)
    assert np.allclose(p, e, atol=1e-4) and np.isclose(s.spent, (e * np.log(e * N)).sum(), rtol=1e-3)
    assert (x == w[np.arange(500), i]).all()
    t = selector(0, 3.0)                                             # the same noise gives the same rollout, whatever else is in the batch
    assert (t(obs[7:9], eps[7:9], None, np.zeros(2)) == x[7:9]).all()


def test_changes_add_up():
    both, w = selector(0, 1.0), np.array([1 / 3] * 3, np.float32)
    both.add(critic(1, n=2), 0.5)
    g = np.random.default_rng(0)
    S, a, x = g.normal(size=(20, DS + 1)).astype(np.float32), g.normal(size=(20, N, D)).astype(np.float32), g.normal(size=(20, N, D)).astype(np.float32)
    one, two = both.phi(critic(0), w, S, a, x), both.phi(critic(1, n=2), np.array([.5, .5], np.float32), S, a, x)
    assert np.allclose(both.phi(both.nets, both.weights, S, a, x), one + 0.5 * two, atol=1e-5)


def test_step_size_and_its_cost():
    g = np.random.default_rng(0)
    q, p = g.normal(size=(300, N)), g.dirichlet(np.ones(N), size=300)
    A = q - (p * q).sum(1, keepdims=True)
    lam = se.step_size(A, p, 30, 2.0)
    new = p * np.exp(lam * A); new /= new.sum(1, keepdims=True)
    assert np.isclose((new * np.log(new / p)).sum() / 30, 2.0, rtol=1e-3)
    assert np.isclose(se.cost(A, p, 1e-3).sum(), 0.5e-6 * (p * A ** 2).sum(), rtol=1e-2)      # half the variance for a small step


def test_learns_from_rollouts_of_another_controller():
    """Outcome: larger first action component is better.  All data comes from a controller with random preferences; the critic must still rank candidates correctly."""
    s = selector(0, 2.0)
    n = 6000
    obs, eps, x, a, p, i = draw(s, n)
    y = (x[:, 0] + 0.5 * np.random.default_rng(1).normal(size=n) > 0).astype(float)
    T = dict(obs=obs, action=x, noise=x, reward=y, row=np.arange(n), step=np.zeros(n, int), score=y)
    d = se.Rollouts([T], s, 1)
    nets = se.fit(d, s, se.Settings(epochs=40, value_steps=100, hidden=32), 0, (0.5, 0.9))
    A, B = (se.judged(net, s, d.S[:500], a[:500], a[:500].astype(np.float32), p[:500]) for net in nets)
    assert np.allclose(A, B)                                         # with one decision per rollout the factor does not matter
    mixed = se.fit(d, s, se.Settings(epochs=40, value_steps=100, hidden=32, mix=True), 0, ["mix"])
    assert len(mixed) == 1 and np.allclose(A, se.judged(mixed[0], s, d.S[:500], a[:500], a[:500].astype(np.float32), p[:500]))
    assert np.abs((p[:500] * A).sum(1)).max() < 1e-4
    assert np.mean([np.corrcoef(A[k], a[k, :, 0])[0, 1] for k in range(500)]) > 0.8


def test_n_candidates_keep_the_share_one_minus_one_over_n_of_the_efficiency():
    """One decision per rollout; the outcome depends on a quadratic function of the executed noise and on chance, the critic knows this function only partly."""
    g, m = np.random.default_rng(0), 200_000
    for n in (2, 4, 16):
        x, i = g.normal(size=(m, n)), g.integers(n, size=m)
        k = np.arange(m)
        A, Q = 0.5 * x + 0.3 * (x ** 2 - 1), 0.2 * x + 0.5 * (x ** 2 - 1)
        y = A[k, i] + g.normal(size=m)
        limited, free = np.corrcoef(y, Q[k, i] - Q.mean(1))[0, 1] ** 2, np.corrcoef(y, Q[k, i])[0, 1] ** 2
        assert abs(limited / free - (1 - 1 / n)) < 0.04


def test_without_reuse_old_rollouts_do_not_matter():
    s, g = selector(), np.random.default_rng(0)
    def table(n, flip):
        x = g.normal(size=(n, D)).astype(np.float32)
        y = (flip * x[:, 0] > 0).astype(float)
        return dict(obs=np.zeros((n, DS), np.float32), action=x, noise=x, reward=y, row=np.arange(n), step=np.zeros(n, int), score=y)
    old, other, new = table(500, 1), table(500, -1), table(500, 1)
    c = se.Settings(value_steps=30, hidden=16, reuse=False)
    a, b = (se.fit(se.Rollouts([first, new], s, 1), s, c, 0, (0.5,))[0] for first in (old, other))
    assert all(torch.equal(u, v) for u, v in zip(a.state_dict().values(), b.state_dict().values()))
    c = se.Settings(value_steps=30, hidden=16)
    a, b = (se.fit(se.Rollouts([first, new], s, 1), s, c, 0, (0.5,))[0] for first in (old, other))
    assert not torch.equal(a.q.w[-1], b.q.w[-1])


def test_a_huge_budget_means_the_best_candidate():
    g = np.random.default_rng(0)
    q, p = g.normal(size=(300, N)), np.full((300, N), 1 / N)
    lam = se.step_size(q - q.mean(1, keepdims=True), p, 300, 1000.0)
    assert np.isfinite(lam) and np.allclose(se.cost(q, p, lam), np.log(N), rtol=1e-6)


def test_the_newest_critic_can_be_trained_further():
    s = selector(0, 1.0)
    s.add(critic(1, n=2), 0.5)
    last = s.newest(2)
    g = np.random.default_rng(0)
    S, a = torch.as_tensor(g.normal(size=(20, DS + 1)).astype(np.float32)), torch.as_tensor(g.normal(size=(20, D)).astype(np.float32))
    want = critic(1, n=2)(S, a, a)
    assert torch.allclose(last(S, a, a), want) and selector().newest(2) is None
    x = g.normal(size=(300, D)).astype(np.float32)
    y = (x[:, 0] > 0).astype(float)
    d = se.Rollouts([dict(obs=np.zeros((300, DS), np.float32), action=x, noise=x, reward=y, row=np.arange(300), step=np.zeros(300, int), score=y)], s, 1)
    net = se.fit(d, s, se.Settings(value_steps=30, members=2), 0, (0.5,), init=last)[0]
    assert not torch.allclose(net(S, a, a), want) and torch.allclose(s.newest(2)(S, a, a), want)       # the controller itself is not changed


def shifted(net, lam, n):
    s = se.Selector(10, n, np.zeros(D, np.float32), np.ones(D, np.float32), shift=True)
    s.gen = Policy
    s.add(net, lam)
    return s


def test_a_linear_critic_is_applied_exactly_by_moving_the_proposals():
    """With q = 0 the executed noise is N(G(s), I) for any number of candidates, at the cost |G|^2 / 2; without the shift, few candidates fall short of it."""
    net = critic(0)
    net.q.w[-1].zero_(); net.q.b[-1].zero_()
    s = shifted(net, 10.0, 4)
    S = s.state(np.random.default_rng(0).normal(size=(6000, DS)), np.zeros(6000))
    assert np.abs(s.mean(S)).max() == s.limit                        # no noise coordinate is moved further than the limit
    s.limit = 100.0
    obs, eps, x, a, p, i = draw(s, 6000)
    G = s.mean(s.state(obs, np.zeros(len(obs))))
    assert np.abs(G).mean() > 0.5
    assert np.allclose(p, 1 / 4) and np.abs((x - G).mean(0)).max() < 0.05 and abs((x - G).std() - 1) < 0.02
    assert np.isclose(s.spent / len(x), (G ** 2).sum(1).mean() / 2, rtol=0.1)
    few = se.Selector(10, 4, np.zeros(D, np.float32), np.ones(D, np.float32))
    few.gen = Policy
    few.add(net, 10.0)
    reached = lambda x: float((G * x).sum() / (G ** 2).sum())  # noqa: E731
    assert abs(reached(x) - 1) < 0.05 and reached(draw(few, 6000)[2]) < 0.7


def test_with_many_candidates_the_shift_changes_nothing():
    net = critic(1)
    a, b = shifted(net, 1.0, 512), se.Selector(10, 512, np.zeros(D, np.float32), np.ones(D, np.float32))
    b.gen = Policy
    b.add(net, 1.0)
    x, y = draw(a, 6000)[2], draw(b, 6000, 0)[2]
    assert np.abs(x.mean(0) - y.mean(0)).max() < 0.06 and np.abs(x.std(0) - y.std(0)).max() < 0.05 and np.abs(y.mean(0)).max() > 0.1
    assert np.isclose(a.spent, b.spent, rtol=0.1)


def test_the_step_costs_what_it_should_also_when_the_selection_is_concentrated():
    """A shift of 2 nats, for a controller that already prefers one candidate strongly."""
    first, net = critic(0), critic(1)
    first.g.w[-1].zero_(); first.g.b[-1].zero_()                       # selection only
    net.q.w[-1].zero_(); net.q.b[-1].zero_()                           # shift only
    s = shifted(first, 500.0, N)
    obs, eps, x, a, p, i = draw(s, 4000)
    assert (p.max(1) > 0.8).mean() > 0.5
    S = s.state(obs, np.zeros(4000))
    w = s.candidates(eps, S)[0]
    B, shift = se.parts(net, s, S, a, w, p)
    lam, naive = se.step_size(B, p, 4000, 2.0, shift), se.step_size(se.judged(net, s, S, a, w, p), p, 4000, 2.0)
    cost_of = lambda lam: (lam * net.g(torch.as_tensor(S)).mean(0)).pow(2).sum(1).mean().item() / 2  # noqa: E731
    assert np.isclose(cost_of(lam), 2.0, rtol=1e-3) and cost_of(naive) > 3.0        # the estimate from the candidates alone takes too large a step


def test_pull_back_to_the_frozen_policy():
    """The change A - b Phi: its two parts match the controller that results, and it is zero when the critic asks for no more than b per nat of what the controller already does."""
    g, m, b, lam = np.random.default_rng(3), 200, 0.2, 0.7
    s = se.Selector(10, N, np.zeros(D, np.float32), np.ones(D, np.float32), shift=True)
    s.gen = Policy
    s.add(critic(0), 0.5)
    S = s.state(g.normal(size=(m, DS)).astype(np.float32), np.zeros(m))
    x = s.candidates(g.normal(size=(m, D)).astype(np.float32), S)[0]
    a = s.actions(np.zeros((m * N, DS), np.float32), x.reshape(m * N, -1)).reshape(m, N, -1)
    p = np.exp(s.phi(s.nets, s.weights, S, a, x, linear=False)); p /= p.sum(1, keepdims=True)
    centred = lambda v: v - (p * v).sum(1, keepdims=True)  # noqa: E731
    net = critic(1)
    net.scale = 0.6
    B, shift = se.pulled(net, s, S, a, x, p, b)
    g_D = net.scale * net.g(torch.as_tensor(S)).mean(0).detach().numpy() - b * s.mean(S)
    assert np.allclose(se.direction(net, s, S, a, x, p, b), B + centred(np.einsum("md,mnd->mn", g_D, x)), atol=1e-4)      # selection and shift together
    before, G = centred(s.phi(s.nets, s.weights, S, a, x, linear=False)), s.mean(S)
    s.limit = 100.0
    s.add(net, lam * net.scale, 1 - lam * b)
    assert len(s.weights) == 6 and np.allclose(s.weights[:3], (1 - lam * b) * 0.5 / 3)
    assert np.allclose(centred(s.phi(s.nets, s.weights, S, a, x, linear=False)) - before, lam * B, atol=1e-4)
    assert np.allclose(((s.mean(S) - G) ** 2).sum(1) / 2, lam ** 2 * shift, atol=1e-4)

    same = critic(0)
    same.scale, t = 0.5 * b, se.Selector(10, N, np.zeros(D, np.float32), np.ones(D, np.float32), shift=True)
    t.gen, t.limit = Policy, 100.0
    t.add(critic(0), 0.5)
    B, shift = se.pulled(same, t, S, a, x, p, b)
    assert np.abs(B).max() < 1e-5 and shift.max() < 1e-9


def test_less_noise_around_the_learned_mean():
    g, m = np.random.default_rng(4), 50
    s = se.Selector(10, N, np.zeros(D, np.float32), np.ones(D, np.float32), shift=True)
    s.gen = Policy
    s.add(critic(0), 1.0)
    S, eps = s.state(g.normal(size=(m, DS)).astype(np.float32), np.zeros(m)), g.normal(size=(m, D)).astype(np.float32)
    x, u = s.candidates(eps, S)
    s.spread = 0.5
    y, v = s.candidates(eps, S)
    G = s.mean(S)[:, None]
    assert np.allclose(y - G, 0.5 * (x - G), atol=1e-5) and np.allclose(u, v)


def test_the_ablation_with_a_linear_critic_only_moves_the_mean():
    s = selector(0, 2.0)
    n = 4000
    obs, eps, x, a, p, i = draw(s, n)
    y = (x[:, 0] + 0.5 * np.random.default_rng(1).normal(size=n) > 0).astype(float)
    d = se.Rollouts([dict(obs=obs, action=x, noise=x, reward=y, row=np.arange(n), step=np.zeros(n, int), score=y)], s, 1)
    c = se.Settings(epochs=20, value_steps=100, hidden=32, mix=True, linear=True)
    first = se.fit(d, s, c, 0, ["mix"])[0]
    for net in (first, se.fit(d, s, c, 1, ["mix"], init=first)[0]):  # also when training goes on
        S, A = torch.as_tensor(d.S[:300]), torch.as_tensor(a[:300].astype(np.float32))
        assert torch.equal(net(S, A[:, 0], A[:, 0]), (net.g(S) * A[:, 0]).sum(-1))
        g = net.g(S).mean((0, 1))
        assert g[0] > 5 * g[1:].abs().max()
    assert not torch.equal(first.g.w[-1], net.g.w[-1])
