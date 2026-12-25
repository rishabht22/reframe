"""Compile ``fastsim.c`` against the MuJoCo library that ships with the Python package, once per source version."""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path

from reframe.paths import ROOT

SRC = Path(__file__).with_name("fastsim.c")
FLAGS = ["-O3", "-fPIC", "-shared", "-std=gnu11", "-Wall"]


def library() -> ctypes.CDLL:
    import mujoco

    root = Path(mujoco.__file__).parent
    so = next(root.glob("libmujoco.so*"))
    tag = hashlib.sha256(SRC.read_bytes() + mujoco.__version__.encode() + " ".join(FLAGS).encode()).hexdigest()[:16]
    out = ROOT / "fastsim" / f"fastsim_{tag}.so"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(["gcc", *FLAGS, f"-I{root / 'include'}", str(SRC), "-o", str(tmp), str(so), f"-Wl,-rpath,{root}", "-lm"], check=True)
        os.replace(tmp, out)
    return ctypes.CDLL(str(out))
