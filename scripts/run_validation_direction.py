"""Directional scan on saved validation advantages. Does not read any test split."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reframe.examples.discover import select_direction


def git_head():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
            cwd=Path(__file__).resolve().parents[1]).strip()
    except Exception:
        return "unknown"


def column_names(n):
    if n == 4:
        return ["validation_0", "validation_1", "source", "success"]
    return [f"column_{i}" for i in range(n)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to reuse {args.out}")
    if not torch.cuda.is_available():
        raise SystemExit("refusing to train on CPU; launch through scripts/run_gpu3.py")
    cfg = json.loads(args.config.read_text())
    for source in cfg["sources"]:
        name = Path(source["arrays"]).name
        if "test" in name:
            raise SystemExit(f"refusing a test-split file: {source['arrays']}")
    args.out.mkdir(parents=True)
    device = torch.device("cuda")
    torch.set_num_threads(1)
    rows = []
    for source in cfg["sources"]:
        arrays = np.load(source["arrays"])
        x = torch.as_tensor(arrays["x"], dtype=torch.float64, device=device)
        b = torch.as_tensor(arrays["b"], dtype=torch.float64, device=device)
        names = column_names(b.shape[-1])
        for index, name in enumerate(names):
            if name not in source["columns"]:
                continue
            selected = select_direction(
                x, b[..., index], n_random=cfg["n_random"], energy_margin=cfg["energy_margin"],
                val_fraction=cfg["val_fraction"], se_mult=cfg["se_mult"],
                refine_rounds=cfg["refine_rounds"], refine_scale=cfg["refine_scale"],
                refine_samples=cfg["refine_samples"], min_ratio=cfg["min_ratio"])
            row = {
                "policy": source["policy"], "column": name,
                "accepted": selected["direction"] is not None,
                "val_energy": selected["val_energy"],
                "identity_val_energy": selected["identity_val_energy"],
                "val_score": selected["val_score"],
            }
            rows.append(row)
            print(
                f"{source['policy']} {name} accepted={row['accepted']} "
                f"energy={row['val_energy']:.6f} id={row['identity_val_energy']:.6f}",
                flush=True)
    watched = [r for r in rows if r["column"] in ("source", "success")]
    accepted = sum(r["accepted"] for r in watched)
    check = {"id": "NONE", "pass": accepted == 0, "value": accepted}
    print(f"check NONE pass={check['pass']} value={accepted}", flush=True)
    payload = {
        "config": cfg,
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "git_head": git_head(),
        "rows": rows,
        "checks": [check],
        "n_pass": int(check["pass"]),
        "n_checks": 1,
        "device": torch.cuda.get_device_name(0),
        "test_arrays_read": False,
    }
    (args.out / "result.json").write_text(json.dumps(payload, indent=2))
    print(f"wrote {args.out / 'result.json'} {payload['n_pass']}/{payload['n_checks']}", flush=True)


if __name__ == "__main__":
    main()
