"""Why do two estimates of the reward-linear basis disagree?  FIT and VALIDATION states only.  Run from the repo root."""
import sys, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np, torch
from reframe.envs.rewards import Registry
from reframe.probes.advantage import load_source
from reframe.geometry.bases import reward_linear_basis
R = Path("/ICONAS/users/rishabh/reframe"); root = R / "data/probes/ext_can_e5000_v1"; reg = Registry.load(); rng = np.random.default_rng(0)
tc = {"progress": reg.progress_cfg("can"), "extras": dict(reg._cfg["tasks"]["can"].get("extras", {}))}
ids = reg.ids("can", "validation"); tr = [i for i, q in enumerate(ids) if reg.get(q, "validation").split == "train"]; D = {}
for s in ("fit", "validation"):
    cache = R / f"cache/ext_can_e5000_v1_{s}_{reg.digest()[:12]}.npz"      # fit / validation labels only, keyed by the registry hash
    if not cache.exists():
        d, W, _ = load_source(root, s, "validation", reg.gamma, tc, reg, ids); tmp = cache.with_suffix(".tmp.npz"); np.savez(tmp, x=d.x, G=d.returns(W)[:, :, 0, :], ep=d.ep, ids=ids); tmp.rename(cache)
    with np.load(cache) as z: X_, G = z["x"], z["G"]
    c = G[:, :256] - G[:, :256].mean(1, keepdims=True); D[s] = (X_[:, :256].reshape(len(X_), 256, -1).astype(float), c, G[:, :256].var(1, ddof=1), G[:, 256:].var(1, ddof=1)); print("loaded", s, flush=True)
def en(s, U):
    x, c = D[s][:2]; z = x if U is None else x @ U; m = np.einsum("snk,snq->skq", z, c); return ((m ** 2).sum(1) - np.einsum("snk,snq->sq", z ** 2, c ** 2)) / (256 * 255)
def M(s, w, idx=None):                             # diagonal-corrected second-moment matrix, weights w [S, Q]
    x, c = D[s][0], D[s][1][..., tr]; m = np.einsum("snk,snq->skq", x, c); A = np.einsum("skq,slq,sq->kl", m, m, w); h = np.einsum("snq,sq->sn", c ** 2, w); X = x.reshape(-1, x.shape[-1]); A = A - (X * h.reshape(-1, 1)).T @ X; return A / (256 * 255)
x, c, v, vi = D["fit"]; eps = .1 * np.median(vi[:, tr]); B = {}
B["all-pairs, pooled weights"] = np.linalg.eigh(M("fit", np.repeat(1 / v[:, tr].mean(0)[None], len(x), 0)))[1][:, ::-1][:, :8]
B["all-pairs, eq. 8 weights"] = np.linalg.eigh(M("fit", 1 / (vi[:, tr] + eps)))[1][:, ::-1][:, :8]
for sd in (1, 2, 3):
    p = np.stack([np.random.default_rng([sd, i]).permutation(256) for i in range(len(x))]); g = [np.einsum("snd,snq->sqd", np.take_along_axis(x, i[..., None], 1), np.take_along_axis(c[..., tr], i[..., None], 1)) / 128 for i in (p[:, :128], p[:, 128:])]
    B[f"one A/B split {sd}, eq. 8 weights"] = reward_linear_basis(*g, vi[:, tr], eps, 8).U.numpy()
for f in sorted(glob.glob(str(R / "runs/adapt/bases/can_e5000_v1/*.npy")) + glob.glob(str(R / "runs/adapt/bases/can_e5000_v1/*.pt"))):
    U = np.load(f) if f.endswith("npy") else torch.load(f, map_location="cpu", weights_only=True); U = U if hasattr(U, "shape") else next(a for a in U.values() if hasattr(a, "shape") and a.ndim == 2)
    if tuple(U.shape) == (28, 8): B["saved " + Path(f).stem] = np.asarray(U, float)
B["all 28"] = None; q = ids.index("can_train_a"); ev, vv, vvi = None, *D["validation"][2:]
i = rng.integers(0, 64, (4000, 64)); f3 = lambda a: "%.3f [%.3f, %.3f]" % a
print("fit top eigenvalues (pooled weights)", np.linalg.eigvalsh(M("fit", np.repeat(1 / v[:, tr].mean(0)[None], len(x), 0)))[::-1][:10].round(3))
w = 1 / (vvi[:, q] + eps); print("validation: share of the eq. 8 weight held by the 6 heaviest of 64 states %.2f; independent/own variance, min ratio %.2g" % (np.sort(w)[::-1][:6].sum() / w.sum(), (vvi[:, q] / np.maximum(vv[:, q], 1e-12)).min()))
for n, U in B.items():
    e = en("validation", U)[:, q]; a = e.mean() / vv[:, q].mean(); b = e[i].mean(1) / vv[:, q][i].mean(1); r = e * w; br = r[i].mean(1); ro = e / np.maximum(vv[:, q], 1e-4)
    print(f"{n:34s} pooled {f3((a, *np.quantile(b, [.025, .975])))} | eq. 8 {f3((r.mean(), *np.quantile(br, [.025, .975])))}, largest state share {np.abs(r).max() / np.abs(r).sum():.2f}")
