"""Independent audit of a go/no-go selection, and later of its result, with a separate numpy implementation.  Run from the repo root.
  python docs/design/checks/freeze_audit.py SELECTION_DIR VALIDATION_PREP.npz            (before the freeze)
  python docs/design/checks/freeze_audit.py SELECTION_DIR X.test_arrays.npz RESULT.json  (after the test stage; reads saved arrays only)"""
import sys, json, hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np, torch
from reframe.experiments.source_fit import make_map
d = Path(sys.argv[1]); sel = json.load(open(d / "selection.json")); sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
for k, f in (("U_file_sha256", "U.npy"), ("U_other_file_sha256", "U_other.npy"), ("map_file_sha256", "map.pt"), ("settings_file_sha256", "settings.json")): assert sel[k] == sha(d / f), f
U, Uo = np.load(d / "U.npy"), np.load(d / "U_other.npy"); ck = torch.load(d / "map.pt", weights_only=True); s, kind = ck["variant"].split("/", 1)
c = json.load(open(d / "settings.json"))["settings"][s]; T = make_map(kind, 28, seed=c.get("seed", 0), hidden=c["hidden"], shared=c["shared"], U=U); T.load_state_dict(ck["state"]); T.eval().double()
z = torch.randn(400000, 28, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
with torch.no_grad(): x = T(z); back = T.inverse(x)
C = np.cov(x.numpy().T); print("map", ck["variant"], "| inverse error %.1e, radius error %.1e, max |mean| %.4f, max |cov - I| %.4f (sampling level ~%.4f), moved rms %.3f" % ((back - z).abs().max(), (x.norm(dim=1) - z.norm(dim=1)).abs().max(), x.mean(0).abs().max(), np.abs(C - np.eye(28)).max(), 4 / 400000 ** .5, ((x - z) ** 2).mean() ** .5))
print("basis orthonormal", np.abs(U.T @ U - np.eye(8)).max() < 1e-10, "| overlap of the two bases (mean squared cosine)", round(((U.T @ Uo) ** 2).sum() / 8, 3))
D = np.load(sys.argv[2]); X, b, v, ep = D["x"].astype(np.float64), D["b"], D["v"], D["ep"]; S, n, _ = X.shape
with torch.no_grad(): Z = T.inverse(torch.as_tensor(X.reshape(-1, 28))).numpy().reshape(X.shape)
def en(Z, B):                                                       # all pairs i != j, per state and objective
    P = Z @ B; m = np.einsum("snk,snq->sqk", P, b); return ((m ** 2).sum(-1) - np.einsum("sn,snq->sq", (P ** 2).sum(-1), b ** 2)) / (n * (n - 1))
eL, eO, eM = en(X, U), en(X, Uo), en(Z, U); w = 1 / (v + sel["eps"]); L, O, M = ((e * w).mean(1) for e in (eL, eO, eM)); rng = np.random.default_rng(99); u = np.unique(ep); g = [np.flatnonzero(ep == e) for e in u]
I = [np.concatenate([g[i] for i in rng.integers(0, len(u), len(u))]) for _ in range(4000)]; q = lambda f: "%.4f [%.4f, %.4f]" % (f(np.arange(S)), *np.quantile([f(i) for i in I], [.025, .975]))
pool = lambda e, i: (e[i].mean(0) / v[i].mean(0)).mean()
print("states", S, "episodes", len(u), "| linear", q(lambda i: L[i].mean()), "| other basis", q(lambda i: O[i].mean()), "| map", q(lambda i: M[i].mean()))
print("gain over the selected basis", q(lambda i: M[i].mean() / L[i].mean() - 1), "| over the other", q(lambda i: M[i].mean() / O[i].mean() - 1), "| pooled", q(lambda i: pool(eM, i) / pool(eL, i) - 1))
if len(sys.argv) > 3:
    r = json.load(open(sys.argv[3])); print("result file: linear", r["linear_energy"], "gain", r["gain"], "pooled", r["pooled"]["gain"], "blocks", r["block_differences"], r["verdict"], r["reported_verdict"])
else: print("selection.json: linear %.4f, map %.4f" % (sel["linear_candidates_val_rho"][sel["linear_basis"]], sel["map_val_rho"]), "objectives", sel["objectives"])
