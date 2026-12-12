"""D-030 signal check on the FIT and VALIDATION states of the extension (never the test split).  Run from the repo root."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
from reframe.envs.rewards import Registry
from reframe.probes.advantage import load_source
root = Path("/ICONAS/users/rishabh/reframe/data/probes/ext_can_e5000_v1"); reg = Registry.load(); rng = np.random.default_rng(0)
tc = {"progress": reg.progress_cfg("can"), "extras": dict(reg._cfg["tasks"]["can"].get("extras", {}))}
ids = reg.ids("can", "validation"); D = {}
for s in ("fit", "validation"):
    d, W, _ = load_source(root, s, "validation", reg.gamma, tc, reg, ids); D[s] = (d.x[:, :256].reshape(len(d.x), 256, -1).astype(float), d.returns(W)[:, :256, 0, :], d.ep)
iu = np.triu_indices(28); dg = iu[0] == iu[1]
def h2(X):
    H = X[:, iu[0]] * X[:, iu[1]]; H[:, dg] = (H[:, dg] - 1) / 2 ** .5; return H
def coef(F, c):                                  # per-state coefficients m [p, Q] and the diagonal term needed for unbiased squares
    n = len(c); return F.T @ c / n, ((F ** 2).T @ c ** 2) / n ** 2
def stats(split, perm=False):
    L, P, V, g, gd, C, Cd = [], [], [], [], [], [], []
    for x, G in zip(*D[split][:2]):
        c = G - G.mean(0); n = len(c); c = c[rng.permutation(n)] if perm else c
        for F, E, K, KD in ((x, L, g, gd), (h2(x), P, C, Cd)):
            m, dd = coef(F, c); E.append(((m ** 2).sum(0) - dd.sum(0)) * n / (n - 1)); K.append(m); KD.append(dd)
        V.append((c ** 2).sum(0) / (n - 1))
    return tuple(map(np.array, (L, P, V, g, gd, C, Cd)))
def ci(e, v, B=4000):
    i = rng.integers(0, len(e), (B, len(e))); r = e[i].mean(1) / v[i].mean(1); return "%.4f [%.4f, %.4f]" % (e.mean() / v.mean(), *np.quantile(r, [.025, .975]))
def basis(m, dd, v, k=8):                        # top-k of the diagonal-corrected second-moment matrix over states and objectives
    w = 1 / v.mean(0); M = np.einsum("spq,srq,q->pr", m, m, w); M[np.diag_indices(len(M))] -= np.einsum("spq,q->p", dd, w); return np.linalg.eigh(M)[1][:, ::-1][:, :k]
def proj(F_of, U, split):
    out = []
    for x, G in zip(*D[split][:2]):
        c = G - G.mean(0); m, dd = coef(F_of(x) @ U, c); out.append(((m ** 2).sum(0) - dd.sum(0)) * len(c) / (len(c) - 1))
    return np.array(out)
S = {s: stats(s) for s in D}; tr = [i for i, q in enumerate(ids) if reg.get(q, "validation").split == "train"]
L, P, V = (np.concatenate([S[s][j] for s in D]) for j in range(3))
nl = {s: [stats(s, True)[:2] for _ in range(30)] for s in D}; N = [np.concatenate([nl[s][r][j] for s in D]).mean(0) / V.mean(0) for j in (0, 1) for r in range(30)]; N = np.array(N).reshape(2, 30, -1)
f = S["fit"]; U1, U2 = basis(f[3][..., tr], f[4][..., tr], f[2][:, tr]), basis(f[5][..., tr], f[6][..., tr], f[2][:, tr])
e1, e2, vv = proj(lambda x: x, U1, "validation"), proj(h2, U2, "validation"), S["validation"][2]
print("states", {s: len(D[s][0]) for s in D}, "zero-variance states", int((V[:, 0] < 1e-9).sum()), "registry", reg.digest()[:12])
for q, i in enumerate(ids):
    print(f"{i:18s} linear {ci(L[:, q], V[:, q])} null sd {N[0][:, q].std():.4f} | quadratic {ci(P[:, q], V[:, q])} null sd {N[1][:, q].std():.4f} | held-out: linear top 8 {ci(e1[:, q], vv[:, q])}, quadratic top 8 {ci(e2[:, q], vv[:, q])}")
