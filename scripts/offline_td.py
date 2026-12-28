#!/usr/bin/env python3
"""Would a bootstrapped critic see more than ours?  Recorded runs of scripts/iterate.py, no new simulation (X52).

    python scripts/offline_td.py x47_newest/hopper__pull__s351 [--steps 20000] [--hidden 256]

For every iteration q >= 1 of the run, both critics know the rollouts of the iterations before q, and both are judged on the rollouts of iteration q, which the controller of iteration q made:

  ours   the critic with which the run took its last step: regression on advantage estimates of a separate value function
  td     Q(s, a), an ensemble of three networks, trained by temporal differences: Q(s_t, a_t) -> r_t + discount * Q'(s_t+1, a'), with a' drawn from the controller of iteration q among the recorded candidates of s_t+1 and
         Q' a slowly following copy, as in DSRL.  A candidate x that was drawn around the mean of an older controller j gets the weight exp(L_q(s, x) - G_j(s) . x), which makes up for the difference of the two controllers.

The direction that is judged is the critic alone (without the pull towards the frozen policy), centred over the candidates; the three estimates of its efficiency are those of scripts/estimators.py.
Writes results/x52_td/<run>[__<tag>].json, one entry per iteration.
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np  # noqa: E402
import torch  # noqa: E402
from estimators import FACTORS, correlations, sums  # noqa: E402

from reframe.generators.registry import load_generator  # noqa: E402
from reframe.luck import select as se  # noqa: E402
from reframe.luck.value import Networks, gae  # noqa: E402


class TD:
    """The bootstrapped critic.  It is trained further whenever new rollouts arrive."""

    def __init__(self, inputs, members=3, hidden=256, lr=3e-4, discount=0.99, rate=0.005, batch=256, seed=0):
        torch.manual_seed(seed)
        self.net = Networks(members, inputs, hidden)
        self.slow = copy.deepcopy(self.net).requires_grad_(False)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.discount, self.rate, self.batch, self.g = discount, rate, batch, np.random.default_rng(seed)

    def train(self, steps, S, a, reward, last, cand, weights):
        """S [N, .], a [N, .] what was done, cand [N, n, .] the candidates and their cumulative ``weights`` [N, n] under the current controller; the next decision of row i is row i + 1 unless ``last`` [N]."""
        S, a, cand = (torch.as_tensor(v) for v in (S, a, cand))
        r, go = torch.as_tensor(reward.astype(np.float32)), torch.as_tensor(~last)
        m, N = len(self.net.w[0]), len(S)
        for _ in range(steps):
            i = self.g.integers(N, size=(m, self.batch))
            j = np.minimum(i + 1, N - 1)
            k = np.minimum((weights[j] < self.g.random((m, self.batch, 1))).sum(-1), cand.shape[1] - 1)
            with torch.no_grad():
                nxt = self.slow(torch.cat([S[j], cand[j, k].float()], -1))[..., 0]
                y = r[i] + self.discount * nxt * go[i]
            loss = ((self.net(torch.cat([S[i], a[i]], -1))[..., 0] - y) ** 2).mean(1).sum()
            self.opt.zero_grad(); loss.backward(); self.opt.step()
            with torch.no_grad():
                for u, v in zip(self.slow.parameters(), self.net.parameters()):
                    u.lerp_(v, self.rate)

    @torch.no_grad()
    def score(self, S, cand, batch=1024):
        """[N, n]: average of the networks for every candidate."""
        n, out = cand.shape[1], []
        for i in range(0, len(S), batch):
            s, c = torch.as_tensor(S[i:i + batch]), torch.as_tensor(cand[i:i + batch]).float()
            out.append(self.net(torch.cat([s.repeat_interleave(n, 0), c.reshape(len(s) * n, -1)], -1))[..., 0].mean(0).view(len(s), n))
        return torch.cat(out).numpy()


def probabilities(logs):
    p = np.exp(logs - logs.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def judge(q, p, choice, row, n, A, y):
    """Efficiency of the scores q [m, n] of the candidates, centred with p."""
    D = q - (p * q).sum(1, keepdims=True)
    v = sums(D[np.arange(len(D)), choice], A, row, n)
    return correlations(v["z"], {k: v[k] for k in A}, np.full(n, np.sqrt((p * D ** 2).sum() / n)), y)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run"); ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--hidden", type=int, default=256); ap.add_argument("--discount", type=float, default=0.99)
    ap.add_argument("--iterations", type=int, default=99); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.set_num_threads(1)
    folder, t0 = ROOT / "artifacts/phase3" / a.run, time.time()
    s = json.loads((ROOT / "results" / f"{a.run}.json").read_text())
    c, gen, h = se.Settings(**s["learner"]), load_generator(folder.name.split("__")[0]), s["history"]
    out = ROOT / "results/x52_td" / f"{a.run.replace('/', '__')}{'__' + a.tag if a.tag else ''}.json"
    T, X, C, G, done, td = [], [], [], [], [], None
    for q in range(min(len(h) - 1, a.iterations)):
        now = torch.load(folder / f"controller_{q:02d}.pt", weights_only=False)
        now.gen = gen
        t = dict(np.load(folder / f"rollouts_{q:02d}.npz"))
        T.append(t)
        d = se.Rollouts(T, now, gen.spec.execute)
        i = np.flatnonzero(d.iteration == q)
        x = now.candidates(t["fresh"], d.S[i])[0]
        m, n = x.shape[:2]
        acts = np.concatenate([now.actions(np.repeat(d.obs[i[j:j + 512]], n, 0), x[j:j + 512].reshape(-1, x.shape[2])).reshape(-1, n, d.a.shape[1]) for j in range(0, m, 512)])
        mean = now.mean(d.S[i])
        X.append(x.astype(np.float16)); C.append(acts.astype(np.float16)); G.append(np.zeros((m, x.shape[2]), np.float32) if np.isscalar(mean) else mean)
        phi = np.zeros((m, n)) if now.nets is None else now.phi(now.nets, now.weights, d.S[i], acts, x, linear=False)
        p = probabilities(phi)
        choice = np.abs(x - d.x[i][:, None]).max(2).argmin(1)
        std = lambda v: ((v - now.a_mean) / now.a_std).astype(np.float32)  # noqa: E731
        if q and h[q]["id"]:
            old = np.flatnonzero(d.iteration < q)
            now_mean = now.mean(d.S[old])
            L = [] if now.nets is not None else [np.zeros(X[j].shape[:2]) for j in range(q)]
            for j in range(q if now.nets is not None else 0):                     # log-weights of the old candidates under the controller of iteration q
                k = d.iteration[old] == j
                dG = (0.0 if np.isscalar(now_mean) else now_mean[k]) - G[j]
                L.append(now.phi(now.nets, now.weights, d.S[old][k], C[j].astype(np.float32), X[j].astype(np.float32), linear=False) + np.einsum("md,mnd->mn", dG, X[j].astype(np.float32)))
            w = np.cumsum(probabilities(np.concatenate(L)), 1)
            if td is None:
                td = TD(d.S.shape[1] + d.a.shape[1], hidden=a.hidden, discount=a.discount, seed=s["seed"])
            td.train(a.steps, d.S[old], std(d.a[old]), d.reward[old], (d.end == np.arange(len(d.row)))[old], std(np.concatenate(C[:q]).astype(np.float32)), w)
            V = se.values(d, c, s["seed"] * 1000 + q)
            A = {k: gae(V, d.reward, d.end == np.arange(len(d.row)), f)[i] for k, f in FACTORS.items()}
            first = d.episodes - d.sizes[-1]
            y, row, N = d.score[first:] / d.unit, d.row[i] - first, int(d.sizes[-1])
            ours, k = now.newest(c.members), c.members
            e = dict(iteration=q, rollouts=N, score=h[q]["score"], ours=judge(now.phi(ours, np.full(k, 1 / k, np.float32), d.S[i], acts, x), p, choice, row, N, A, y), td=judge(td.score(d.S[i], std(acts)), p, choice, row, N, A, y))
            done.append(e)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(done, indent=1))
            f = lambda v: " ".join(f"{k} {r:.3f}±{u:.3f}" for k, (r, u) in v.items())  # noqa: E731
            print(f"{a.run} iteration {q}: ours {f(e['ours'])} | td {f(e['td'])}  [{(time.time() - t0) / 60:.0f} min]", flush=True)


if __name__ == "__main__":
    main()
