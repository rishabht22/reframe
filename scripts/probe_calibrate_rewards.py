#!/usr/bin/env python3
"""Choose the extra source-objective constants (h0, path/clearance/align weights, deadline) from source TRAINING
episodes only (the fit-split base episodes of a probe run; no validation, test or branch data).

    python scripts/probe_calibrate_rewards.py --run pilot_can_e5000_v1 --task can

Rules (declared before looking at the numbers):
  h0        = median clearance (object height above the floor) over carrying steps (object moves > 1 mm/step
              horizontally) of successful fit-split episodes;
  weight    = mean discounted success bonus (gamma^t_success over fit episodes, failures count 0) divided by the mean
              discounted sum of the penalty channel, so each term changes the mean return by about the success bonus;
  deadline  = median success time (low-level steps) of successful fit-split episodes, rounded.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from reframe.envs.rewards import CHANNELS, Registry, SIGNS, extra_channels, first_success_index, source_channels
from reframe.probes.common import PROBE_ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--task", required=True)
    ap.add_argument("--registry", default=str(REPO / "configs/rewards/registry.yaml"))
    a = ap.parse_args()
    reg = Registry.load(a.registry)
    root = PROBE_ROOT / a.run
    eps = json.loads((root / "splits.json").read_text())["splits"]["fit"]
    g = reg.gamma
    tcfg = {"progress": reg.progress_cfg(a.task), "extras": dict(reg._cfg["tasks"][a.task].get("extras", {}))}
    data = []
    for e in eps:
        with np.load(root / "base" / f"ep_{e:05d}.npz") as z:
            data.append({k: z[k] for k in z.files if k not in ("obs_b", "x_b")})
    carry, tsucc = [], []
    for d in data:
        i = first_success_index(d["success"])
        if i >= 0:
            tsucc.append(i + 1)
            obj = np.concatenate([d["obj_pos0"][None], d["obj_pos"]])
            sp = np.linalg.norm(np.diff(obj[:, :2], axis=0), axis=1)
            carry.append(d["clearance"][sp > 1e-3])
    carry = np.concatenate(carry) if carry else np.array([np.nan])
    out = dict(task=a.task, fit_episode_ids=eps, n_fit_episodes=len(data), n_success=len(tsucc), success_rate=len(tsucc) / len(data),
               median_success_steps=float(np.median(tsucc)) if tsucc else None,
               carry_clearance_quantiles={q: float(np.quantile(carry, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)})
    if a.task == "can":
        tcfg["extras"]["h0"] = float(np.median(carry))
    disc = lambda ch: (ch * (g ** np.arange(len(ch)))[:, None]).sum(0)
    chans = np.stack([disc(source_channels(d, tcfg, a.task)) for d in data])           # [E, 7]
    bonus = np.mean([g ** (first_success_index(d["success"])) if first_success_index(d["success"]) >= 0 else 0.0 for d in data])
    out["mean_discounted_success_bonus"] = float(bonus)
    out["mean_discounted_channel_returns"] = dict(zip(CHANNELS, chans.mean(0).tolist()))
    w = {}
    for c, name in ((4, "clearance"), (5, "path"), (6, "align")):
        m = chans[:, c].mean()
        w[name] = float(bonus / m) if m > 1e-9 else None
    out["suggested"] = dict(h0=tcfg["extras"].get("h0"), weights=w, deadline_steps=int(round(np.median(tsucc))) if tsucc else None)
    comp = {}
    for name, wt in (("p17 (1,1,0,0)", [1, 1, 0, 0, 0, 0, 0]), ("effort 0.1", [0, 0, 0.1, 0, 0, 0, 0]), ("time 0.01", [0, 0, 0, 0.01, 0, 0, 0]),
                     ("clearance", [0, 0, 0, 0, w["clearance"] or 0, 0, 0]), ("path", [0, 0, 0, 0, 0, w["path"] or 0, 0]),
                     ("align", [0, 0, 0, 0, 0, 0, w["align"] or 0])):
        comp[name] = dict(mean=float((chans @ (np.array(wt) * SIGNS)).mean()), sd=float((chans @ (np.array(wt) * SIGNS)).std()))
    out["return_components_mean_sd_(signed)"] = comp
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
