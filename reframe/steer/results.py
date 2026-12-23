"""Compact records of finished runs, and the statistics used in the paper."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

EPISODE = ("steps", "objective", "success", "length", "final_phase")        # kept for every training episode
EVAL = ("steps", "objective", "success", "length", "final_phase", "goal_dist", "path")   # kept for every evaluation episode


def _rows(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def collect(run_dir: Path) -> dict:
    """One finished run as a small dictionary."""
    cfg, done = json.loads((run_dir / "config.json").read_text()), json.loads((run_dir / "done.json").read_text())
    c = cfg["config"]
    ev = [r for r in _rows(run_dir / "eval.jsonl") if r["mode"] == "sample"]
    tr = _rows(run_dir / "train.jsonl")
    n = np.sum([r["phase"] for r in ev], 0) if ev else np.ones(1)
    kl = (np.sum([r.get("kl", [0]) for r in ev], 0) / np.maximum(n, 1)).round(3).tolist() if ev else []     # nats per decision, by phase
    num = lambda v: int(v) if isinstance(v, bool) or float(v).is_integer() else round(float(v), 4)
    return dict(ckpt=c["ckpt"], objective=c["objective"], method=run_dir.parent.name, seed=c["seed"], split=c["split"], budget=c["budget"],
                interface=cfg["interface"], agent=c["agent"], source_episodes=c["source_episodes"], source_steps=cfg["source_steps"],
                code=cfg["code"], updates=done["updates"], wall_s=round(done["wall_s"]), stats=done["stats"],
                train={k: [num(r[k]) for r in tr] for k in EPISODE}, train_phase=[r["phase"] for r in tr],
                eval={k: [num(r[k]) for r in ev] for k in EVAL}, eval_phase=[r["phase"] for r in ev], kl=kl, eval_seeds=[r["seed"] for r in ev])


def save(records: list, path: Path):
    """Deterministic compressed JSON lines, sorted by run."""
    records = sorted(records, key=lambda r: (r["ckpt"], r["objective"], r["method"], r["seed"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as f:
        for r in records:
            f.write((json.dumps(r, separators=(",", ":")) + "\n").encode())


def load(path) -> list:
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]


# ---------------------------------------------------------------------------------------------------- per-run numbers
def eval_rate(r: dict, steps=None, key="objective") -> float:
    """Success rate at an evaluation point (default: the last one)."""
    s, y = np.array(r["eval"]["steps"]), np.array(r["eval"][key], float)
    return float(y[s == (s.max() if steps is None else steps)].mean())


def train_mean(r: dict, key="objective") -> float:
    """Mean outcome over the training budget, weighted by steps: the area under the learning curve."""
    s, y = np.array(r["train"]["steps"]), np.array(r["train"][key], float)
    return float(np.average(y, weights=np.diff(np.concatenate([[0], s]))))


def curve(r: dict, grid, width, key="objective") -> np.ndarray:
    """Mean outcome of the training episodes that ended in (g - width, g] for every g in ``grid``."""
    s, y = np.array(r["train"]["steps"]), np.array(r["train"][key], float)
    return np.array([y[(s > g - width) & (s <= g)].mean() if ((s > g - width) & (s <= g)).any() else np.nan for g in grid])


# ---------------------------------------------------------------------------------------------------- across training seeds
def t_interval(x, level=0.95):
    """Mean and Student-t interval over independent training seeds."""
    from scipy.stats import t
    x = np.asarray(x, float)
    m = x.mean()
    if len(x) < 2:
        return m, np.nan, np.nan
    h = t.ppf((1 + level) / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, m - h, m + h


def sign_flip_p(d) -> float:
    """Two-sided exact sign-flip test for paired differences."""
    d = np.asarray(d, float)
    if len(d) > 16:
        raise ValueError("exact test is for few pairs")
    signs = 1 - 2 * ((np.arange(2 ** len(d))[:, None] >> np.arange(len(d))) & 1)
    m = np.abs((signs * d).mean(1))
    return float((m >= abs(d.mean()) - 1e-12).mean())
