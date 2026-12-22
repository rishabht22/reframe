"""Compile a C++ source file of this package once per version and load it with ctypes."""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path


def build(src: Path, flags=(), tag: str = "") -> ctypes.CDLL:
    cpu = next((l for l in open("/proc/cpuinfo") if l.startswith("flags")), "") if "-march=native" in flags else ""
    key = hashlib.sha256(src.read_bytes() + " ".join(flags).encode() + tag.encode() + cpu.encode()).hexdigest()[:16]
    out = Path(os.environ.get("REFRAME_BUILD_DIR", Path.home() / ".cache" / "reframe")) / f"{src.stem}_{key}.so"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", "-std=c++17", str(src), *flags, "-o", str(tmp)], check=True)
        os.replace(tmp, out)
    return ctypes.CDLL(str(out))
