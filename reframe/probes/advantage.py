"""Source labels, baseline V_q(s), cross-fitted advantages and the independent normaliser (PDF p.8, p.16).

Isolation (PDF p.13): everything the fitting code touches comes from ``load_source`` which

  * takes a ROLE ('train' or 'validation' for map fitting / selection) and refuses split 'test' for them,
  * returns only benchmark-success channel returns (progress, success, effort, time, clearance, path, align), never raw poses, so a
    held-out criterion (tight placement, ...) cannot be computed from what it receives,
  * resolves reward IDs through ``Registry.get(id, role)`` (raises for IDs above the role's clearance).

Channel structure: G_q = sum_c w_qc G_c with c in (dprogress, success, effort, time) (signs applied in
``reward_matrix``), so a baseline is fitted per channel on separate baseline episodes and combined linearly per
reward, without ever seeing a reward ID.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..envs.rewards import Registry
from .common import array_hash

from ..envs.rewards import N_CH, SIGNS, source_channels as _source_channels

_SPLIT_ROLES = {"fit": ("train", "validation", "test", "feasibility"), "validation": ("train", "validation", "test", "feasibility"),
                "test": ("test", "feasibility"), "baseline": ("train", "validation", "test", "feasibility")}
_TRACE_STEP_KEYS = ("prog", "success", "effort", "clearance", "obj_pos", "obj_quat", "target_pos", "eef_pos")
_TRACE_KEYS = (*_TRACE_STEP_KEYS, "offs", "prog0", "obj_pos0", "eef_pos0")


def trace_from_flat(z, j) -> dict:
    sl = slice(z["offs"][j], z["offs"][j + 1])
    t = {k: z[k][sl] for k in _TRACE_STEP_KEYS}
    t.update(prog0=z["prog0"][j], obj_pos0=z["obj_pos0"][j], eef_pos0=z["eef_pos0"][j])
    return t


def discounted(ch: np.ndarray, gamma: float) -> np.ndarray:
    return (ch * (gamma ** np.arange(len(ch)))[:, None]).sum(0)


def check_freeze(root, reg: Registry):
    """The test split of a run may be read only after ``freeze.json`` exists in the run directory with non-empty hashes of the
    registry (must equal the current registry), of the selected bases and of the selected maps (D-023 item 3)."""
    f = Path(root) / "freeze.json"
    if not f.exists():
        raise PermissionError(f"test split of {root} is sealed: no freeze.json (registry, bases, maps hashes)")
    fr = json.loads(f.read_text())
    for k in ("registry_sha256", "bases_sha256", "maps_sha256"):
        v = fr.get(k)
        if not (isinstance(v, str) and len(v) == 64):
            raise PermissionError(f"freeze.json lacks a valid {k}")
    if fr["registry_sha256"] != reg.digest():
        raise PermissionError("freeze.json registry hash does not match the registry in use")


def resolve(reg: Registry, ids, role: str):
    """Role-guarded specs and the ordered list of distinct non-benchmark criteria they need."""
    specs = [reg.get(i, role) for i in ids]          # raises RewardAccessError for IDs above the role's clearance
    crit = []
    for sp in specs:
        if sp.criterion != ("benchmark", ()) and sp.criterion not in crit:
            crit.append(sp.criterion)
    return specs, crit


def reward_matrix(specs, criteria) -> np.ndarray:
    """W [Q, 7 + len(criteria)]: G_q = chan_returns @ W[q] (signs included).  The success weight of an objective sits on
    the column of ITS criterion (column 1 = benchmark).  An objective whose criterion has no column raises."""
    W = np.zeros((len(specs), N_CH + len(criteria)))
    for q, sp in enumerate(specs):
        W[q, :N_CH] = np.asarray(sp.weights) * SIGNS
        if sp.criterion != ("benchmark", ()):
            if sp.criterion not in criteria:
                raise KeyError(f"no success channel for criterion {sp.criterion} of {sp.id}")
            j = N_CH + list(criteria).index(sp.criterion)
            W[q, j], W[q, 1] = W[q, 1], 0.0
    return W


@dataclass
class SourceData:
    split: str
    x: np.ndarray            # [S, n_tot, D] first-chunk noise (n_tot = n_est + n_norm)
    chan: np.ndarray         # [S, n_tot, C, 7 + K] discounted channel returns (NaN where a continuation was not run)
    obs0: np.ndarray         # [S, ds]
    t0: np.ndarray           # [S] low-level step index of the state in its episode
    ep: np.ndarray           # [S] episode id (cluster)
    stage: np.ndarray        # [S]
    multi: np.ndarray        # [S] bool: two continuations available
    n_est: int
    n_norm: int
    steps: np.ndarray        # [S] exact low-level steps spent on the state (all branches)
    decoder_calls: np.ndarray
    criteria: tuple = ()
    hash: str = ""
    block: np.ndarray | None = None      # [n_tot] block index of each draw (-1 = normaliser draw); None for single-block runs

    def returns(self, W: np.ndarray) -> np.ndarray:
        """G [S, n_tot, C, Q] for reward matrix W [Q, 7 + K]."""
        return np.einsum("sncf,qf->sncq", self.chan, W)


def load_source(root, split: str, role: str, gamma: float, task_cfg: dict, reg: Registry, ids, he: int = 4):
    """Returns (SourceData, W [Q, F], specs).  Objectives are resolved through ``reg.get(id, role)`` HERE, so a fitting
    role cannot obtain the success criterion of a test objective; only the criteria of the requested IDs get a column."""
    if role not in _SPLIT_ROLES.get(split, ()):
        raise PermissionError(f"role {role!r} may not load probe split {split!r}")
    if split == "test":
        check_freeze(root, reg)
    specs, criteria = resolve(reg, ids, role)
    files = sorted((Path(root) / "states").glob(f"{split}_*.npz"))
    if not files:
        raise FileNotFoundError(f"no probe states for split {split} in {root}")
    F = N_CH + len(criteria)
    xs, chans, obs0, t0, eps, stage, multi, steps, calls = [], [], [], [], [], [], [], [], []
    for f in files:
        with np.load(f) as z:
            meta = json.loads(str(z["meta_json"]))
            n_est, n_norm, n_cont = int(z["n_est"]), int(z["n_norm"]), int(z["n_cont"])
            n_tot = n_est + n_norm
            ch = np.full((n_tot, n_cont, F), np.nan)
            tt0 = meta["chunk"] * he
            # NPZ arrays are decompressed on every access. All branches share these arrays.
            trace = {key: z[key] for key in _TRACE_KEYS}
            for j, (draw, cont) in enumerate(zip(z["br_draw"], z["br_cont"], strict=True)):
                c = _source_channels(trace_from_flat(trace, j), task_cfg, meta["consts"]["task"], criteria, meta["consts"], tt0)
                ch[draw, cont] = discounted(c, gamma)
            xs.append(z["x"]); chans.append(ch); obs0.append(z["obs0"])
            blocks = z["block"].copy() if "block" in z.files else None
        t0.append(tt0); eps.append(meta["ep"]); stage.append(meta["stage"])
        multi.append(meta["multi"]); steps.append(meta["steps"]); calls.append(meta["decoder_calls"])
    C = max(c.shape[1] for c in chans)
    chans = [np.concatenate([c, np.full((c.shape[0], C - c.shape[1], F), np.nan)], 1) for c in chans]
    d = SourceData(split, np.stack(xs), np.stack(chans), np.stack(obs0), np.array(t0), np.array(eps), np.array(stage),
                   np.array(multi), n_est, n_norm, np.array(steps), np.array(calls), tuple(criteria), block=blocks)
    d.hash = array_hash(d.x, np.nan_to_num(d.chan))
    return d, reward_matrix(specs, criteria), specs


# --------------------------------------------------------------------------- baseline V_q(s)
class BaselineModel:
    """V_c(s, t): channel-wise discounted return-to-go regression fitted ONLY on baseline episodes."""

    def __init__(self, hidden=64, wd=1e-3, epochs=400, lr=3e-3, seed=0):
        self.h, self.wd, self.epochs, self.lr, self.seed = hidden, wd, epochs, lr, seed

    def _feat(self, obs, t):
        z = (np.asarray(obs, dtype=np.float64) - self.mu) / self.sd
        return torch.as_tensor(np.concatenate([z, (np.asarray(t, dtype=np.float64)[:, None] / self.tmax)], 1), dtype=torch.float32)

    def fit(self, obs, t, y, ep, tmax):
        """obs [n, ds], t [n], y [n, 4], ep [n] episode ids (hold out 20% of episodes for early stopping)."""
        self.tmax = float(tmax)
        self.mu, self.sd = obs.mean(0), obs.std(0) + 1e-6
        rng = np.random.default_rng(self.seed)
        ue = np.unique(ep)
        hold = set(rng.choice(ue, max(1, len(ue) // 5), replace=False).tolist())
        m = np.array([e in hold for e in ep])
        self.ymu, self.ysd = y[~m].mean(0), y[~m].std(0) + 1e-9
        X, Y = self._feat(obs, t), torch.as_tensor((y - self.ymu) / self.ysd, dtype=torch.float32)
        torch.manual_seed(self.seed)
        self.net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], self.h), torch.nn.Tanh(), torch.nn.Linear(self.h, self.h),
                                       torch.nn.Tanh(), torch.nn.Linear(self.h, y.shape[1]))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        mt = torch.as_tensor(m)
        best, best_sd, bad = 1e30, None, 0
        for ep_i in range(self.epochs):
            opt.zero_grad()
            loss = ((self.net(X[~mt]) - Y[~mt]) ** 2).mean()
            loss.backward(); opt.step()
            with torch.no_grad():
                v = float(((self.net(X[mt]) - Y[mt]) ** 2).mean())
            if v < best - 1e-5:
                best, bad = v, 0
                best_sd = {k: t_.clone() for k, t_ in self.net.state_dict().items()}
            else:
                bad += 1
                if bad > 40:
                    break
        self.net.load_state_dict(best_sd)
        with torch.no_grad():
            pred = self.net(X[mt]).numpy()
        yh = Y[mt].numpy()
        self.holdout_r2 = (1 - ((pred - yh) ** 2).sum(0) / (((yh - yh.mean(0)) ** 2).sum(0) + 1e-12)).tolist()
        self.n_train, self.n_holdout_eps = int((~m).sum()), len(hold)
        return self

    def predict(self, obs, t) -> np.ndarray:
        with torch.no_grad():
            return self.net(self._feat(obs, t)).numpy().astype(np.float64) * self.ysd + self.ymu


def baseline_dataset(root, episode_ids, gamma, task_cfg, criteria=(), he=4):
    """(obs [n, ds], t [n], y [n, 4], ep [n]) from whole baseline episodes: every chunk boundary before termination."""
    O, T, Y, E = [], [], [], []
    for e in episode_ids:
        with np.load(Path(root) / "base" / f"ep_{e:05d}.npz") as z:
            consts = json.loads(str(z["consts_json"]))
            ch = _source_channels({k: z[k] for k in z.files if k not in ("obs_b", "x_b")}, task_cfg, str(consts["task"]), criteria, consts, 0)
            rtg = np.zeros_like(ch)
            acc = np.zeros(ch.shape[1])
            for t in range(len(ch) - 1, -1, -1):
                acc = ch[t] + gamma * acc
                rtg[t] = acc
            for c in range(len(z["x_b"])):
                O.append(z["obs_b"][c]); T.append(c * he); Y.append(rtg[c * he]); E.append(e)
    return np.asarray(O), np.asarray(T), np.asarray(Y), np.asarray(E)


def fit_baseline(root, baseline_eps, gamma, tmax, task_cfg, criteria=(), he=4, **kw):
    o, t, y, e = baseline_dataset(root, baseline_eps, gamma, task_cfg, criteria, he)
    return BaselineModel(**kw).fit(o, t, y, e, tmax)


# --------------------------------------------------------------------------- advantages
def advantages(d: SourceData, W: np.ndarray, baseline: BaselineModel) -> np.ndarray:
    """b [S, n_tot, C, Q] = G_q - V_q(s) with V_q = sum_c W_qc V_c(s) from the baseline model (baseline episodes only)."""
    V = baseline.predict(d.obs0, d.t0) @ W.T              # [S, Q]
    return d.returns(W) - V[:, None, None, :]


def ab_indices(S: int, n_est: int, seed: int):
    """Per-state random A/B split of the estimation draws: returns idx_a, idx_b of shape [S, n_est // 2]."""
    rng = np.random.default_rng(seed)
    perm = np.stack([rng.permutation(n_est) for _ in range(S)])
    h = n_est // 2
    return perm[:, :h], perm[:, h:2 * h]


def grads_ab(x: np.ndarray, b: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray):
    """Native-coordinate gradient estimates from disjoint halves: gA, gB [S, Q, D].  x [S, n, D], b [S, n, Q]."""
    def g(idx):
        xs = np.take_along_axis(x, idx[..., None], 1)
        bs = np.take_along_axis(b, idx[..., None], 1)
        return np.einsum("snd,snq->sqd", xs, bs) / idx.shape[1]
    return g(idx_a), g(idx_b)


def normalizer(b_norm: np.ndarray) -> np.ndarray:
    """v [S, Q] = mean b^2 over the independent normaliser draws (cont 0 only): b_norm [S, n_norm, Q]."""
    return (b_norm ** 2).mean(1)


# --------------------------------------------------------------------------- D-034: per-state baseline from the independent draws
ESTIMATOR_VERSION = "d034-normalizer-baseline-v1"


def normalizer_baseline(G: np.ndarray, n_est: int):
    """D-034.  G [S, n_est + n_norm, Q]: returns of one continuation (no fitted baseline).  b = G_est - mean over the state's independent
    normaliser draws, v = sample variance (ddof 1) of the same draws.  The normaliser draws do not enter the numerator, so the energy stays
    unbiased; a fitted baseline V(s) does not depend on the draw and would cancel exactly.  Returns b [S, n_est, Q], v [S, Q]."""
    G = np.asarray(G, dtype=np.float64)
    Gn = G[:, n_est:]
    if Gn.shape[1] < 2:
        raise ValueError("need at least two independent normaliser draws")
    return G[:, :n_est] - Gn.mean(1, keepdims=True), Gn.var(1, ddof=1)
