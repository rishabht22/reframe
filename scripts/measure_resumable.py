#!/usr/bin/env python3
"""scripts/measure.py with a memory, for policies whose measurement takes longer than one run may last.

    cd <checkout to use> && PYTHONPATH=. python <this file> CONFIG --policies POLICY --memory DIR

It imports measure.py of the current directory, unchanged, and only stores what the frozen network returned: one file per call, named by the hash of the exact input.  A second
call with the same input, in this run or after an interruption, reads the file instead of computing it again.  Everything else is computed as before, so the result is the same
to the last digit (checked on Lift e8000, see EXPERIMENTS.md, X15).
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "scripts")]
import numpy as np  # noqa: E402
import torch  # noqa: E402

import measure  # noqa: E402
from reframe.generators.diffusion_mlp import FrozenDiffusionGenerator as Generator  # noqa: E402

compute, count = Generator.decode_normalized, dict(read=0, computed=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("--policies", nargs="+", required=True); ap.add_argument("--memory", required=True)
    a = ap.parse_args()
    assert Path(measure.__file__).resolve().parents[1] == Path.cwd().resolve(), "run this from the checkout whose measure.py is meant"
    memory = Path(a.memory)
    memory.mkdir(parents=True, exist_ok=True)

    def remembered(self, s, x, *rest, **kw):
        assert not rest and not kw
        h = hashlib.sha256(self.checkpoint_sha256.encode())
        for v in (s, x):
            h.update(str((v.dtype, tuple(v.shape))).encode()); h.update(np.ascontiguousarray(v.detach().numpy()).tobytes())
        f = memory / f"{h.hexdigest()[:40]}.npy"
        if f.exists():
            count["read"] += 1
            return torch.from_numpy(np.load(f))
        out = compute(self, s, x)
        tmp = f.with_suffix(f".{os.getpid()}.tmp.npy")
        np.save(tmp, out.numpy()); os.replace(tmp, f)
        count["computed"] += 1
        if count["computed"] % 50 == 0:
            print(f"{count['computed']} calls computed, {count['read']} read", flush=True)
        return out

    Generator.decode_normalized = remembered
    cfg = json.loads(Path(a.config).read_text())
    for p in a.policies:
        print(measure.one((p, cfg)), count, flush=True)


if __name__ == "__main__":
    main()
