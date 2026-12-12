"""Shared helpers for the probe pipeline: named random streams (D-011), hashing, manifest, atomic writes."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

import numpy as np

# named independent streams derived from one SeedSequence (D-011)
STREAMS = dict(env=0, base_noise=1, split=2, select=3, probe_noise=4, cont_noise=5, baseline=6, fit=7)
PROBE_ROOT = Path("/ICONAS/users/rishabh/reframe/data/probes")


def seed_seq(run_seed: int, stream: str, *idx: int) -> np.random.SeedSequence:
    return np.random.SeedSequence(run_seed, spawn_key=(STREAMS[stream], *[int(i) for i in idx]))


def np_rng(run_seed: int, stream: str, *idx) -> np.random.Generator:
    return np.random.default_rng(seed_seq(run_seed, stream, *idx))


def torch_gen(run_seed: int, stream: str, *idx):
    """Seeding version 1 (kept to reproduce existing runs).  PyTorch's CPU generator uses only the low 32 bits of this seed, which
    collide far above chance for our structured keys (D-029)."""
    import torch
    s = int(seed_seq(run_seed, stream, *idx).generate_state(1, dtype=np.uint64)[0] % (2 ** 62))
    return torch.Generator().manual_seed(s)


SEEDING_VERSION = 1      # process-wide; set by the probe driver from the run's config (new runs: 2; absent in old configs = 1)


def set_seeding_version(v: int):
    global SEEDING_VERSION
    if v not in (1, 2):
        raise ValueError(f"unknown seeding version {v}")
    SEEDING_VERSION = int(v)


class NoiseStream:
    """Standard-normal noise from a named stream.  Version 1: PyTorch generator seeded as before.  Version 2 (D-029): numpy
    ``default_rng`` on the FULL SeedSequence state (128 bit), converted to float32 torch tensors."""

    def __init__(self, run_seed: int, stream: str, *idx, version: int | None = None):
        self.version = SEEDING_VERSION if version is None else version
        if self.version == 1:
            self._g = torch_gen(run_seed, stream, *idx)
        else:
            self._rng = np_rng(run_seed, stream, *idx)

    def randn(self, *shape):
        import torch
        if self.version == 1:
            return torch.randn(*shape, generator=self._g)
        return torch.as_tensor(self._rng.standard_normal(shape), dtype=torch.float32)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def config_hash(cfg: dict) -> str:
    return sha256_bytes(json.dumps(cfg, sort_keys=True, default=str).encode())


def array_hash(*arrs) -> str:
    h = hashlib.sha256()
    for a in arrs:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def code_state(extra_paths=("scripts",)) -> dict:
    """Commit, dirty flag and hashes of the Python sources actually imported (captured at process start)."""
    root = repo_root()

    def git(*a):
        return subprocess.check_output(["git", "-C", str(root), *a], text=True)

    try:
        dirty = git("status", "--porcelain", "--", "reframe", "scripts", "configs", "pyproject.toml").splitlines()
        commit = git("rev-parse", "HEAD").strip()
    except Exception:
        dirty, commit = None, None
    files = sorted((root / "reframe").rglob("*.py")) + sorted((root / "configs").rglob("*.yaml"))
    for p in extra_paths:
        files += sorted((root / p).glob("*probe*.py")) + sorted((root / p).glob("fit_map.py"))
    h = {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in files}
    # Files that determine what the simulator workers record.  Label/analysis code (advantage, bases, fitting) and the
    # reward weights may change during a long run; only these hashes gate --resume.
    sim = ("reframe/envs/", "reframe/generators/", "reframe/probes/common.py", "reframe/probes/collect.py",
           "reframe/probes/branch.py", "reframe/probes/rollout.py", "scripts/run_probe.py")
    resume = {k: v for k, v in h.items() if k.startswith(sim) and k != "reframe/envs/rewards.py"}
    resume["reframe/envs/rewards.py#recorder"] = hashlib.sha256(_recorder_source().encode()).hexdigest()[:16]
    return dict(commit=commit, dirty=bool(dirty), dirty_files=dirty, source_sha256_16=h, resume_sha256_16=resume)


def _recorder_source() -> str:
    """Source of the parts of rewards.py that decide what is recorded (read_raw, progress, recorder), not the reward formulas."""
    import inspect
    from ..envs import rewards as r
    return "".join(inspect.getsource(o) for o in (r.read_raw, r.task_constants, r.progress, r.stage_progress, r.FeatureRecorder, r._tilt))


def versions() -> dict:
    import robosuite, mujoco, torch
    return dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                robosuite=robosuite.__version__, mujoco=mujoco.__version__, host=platform.node())


def atomic_savez(path: Path, **arrays):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)
