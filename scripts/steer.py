#!/usr/bin/env python3
"""Iterative noise steering with a bootstrapped critic (reframe/luck/td.py).

    python scripts/steer.py configs/phase3/<name>.json [--workers 1] [--settings ...] [--policies ...] [--seeds ...]

One iteration:
  1. Roll out the controller for ``steps`` simulator steps (the first iteration: at most ``rollouts`` rollouts and ``first_steps`` steps).
  2. If it scores lower than the best controller so far by more than two standard errors, go back to that one and collect again.
  3. Train the critic on the rollouts of the earlier iterations (in the first iteration: on half of the rollouts).
  4. Measure the efficiency of the direction D = Q - b L on the new rollouts, which the critic has not seen: Cov(y, Z) = E sum_t D_t A_t, where the advantage estimate A_t comes from a value function of its own.
  5. Train the critic on, now with the new rollouts.
  6. Take the step whose size follows from the efficiency (iterate.budget), and predict the next score.
The run ends when ``total`` simulator steps are used; one more iteration then scores the last controller.  Everything is saved after every iteration, so a stopped run goes on.
Results: results/<name>/<policy>__<setting>__s<seed>.json, as from scripts/iterate.py.
"""
import argparse
import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np  # noqa: E402
from estimators import correlations, sums  # noqa: E402
from iterate import block, budget, finished, rollouts, worse  # noqa: E402
from path import spread, table  # noqa: E402


def record(folder, q, now, S, noise):
    """Saves the proposals of iteration ``q``: their actions (standardised), their noise, G(s) . x, and which one was executed.  ``noise``: the executed noise, for a check."""
    f = np.load(folder / "candidates.npz")
    x, G = now.candidates(np.load(folder / f"rollouts_{q:02d}.npz")["fresh"], S)[0], now.mean(S)
    assert np.abs(x[np.arange(len(x)), f["choice"]] - noise).max() < 1e-4, "the candidates do not belong to these rollouts"
    np.savez(folder / f"proposals_{q:02d}.npz", a=((f["a"].astype(np.float32) - now.a_mean) / now.a_std).astype(np.float16), x=x.astype(np.float16), choice=f["choice"],
             base=np.zeros(x.shape[:2], np.float32) if np.isscalar(G) else np.einsum("md,mnd->mn", G, x).astype(np.float32))


def saved(a):
    """``block`` with its result kept in a file until the iteration is complete, so that a run which is stopped does not repeat these rollouts."""
    file, job = a
    if not file.exists():
        r = block(job)
        tmp = file.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(pickle.dumps(r)); os.replace(tmp, file)
        return r
    return pickle.loads(file.read_bytes())


def frozen_sd(hist):
    """Standard deviation of the outcome of the frozen policy: that of the first iteration.  If all of its rollouts ended the same way, no step followed (``defined``), so the next iteration shows the frozen policy as well; the first one with a
    variation counts.  1 as long as there is none, which has no effect because no step follows then either (D-076)."""
    return next((h["sd"] for h in hist if h["sd"] > 0), 1.0)


def defined(r, y):
    """The correlations ``r`` with the outcomes ``y``.  If all rollouts ended the same way, a correlation is not defined; it counts as zero with the standard error of a correlation without signal, so that no step follows (D-076)."""
    return r if y.std() > 0 else {k: (0.0, len(y) ** -0.5) for k in r}


def improve(a):
    """Steps 3 to 6 for iteration ``q``.  Returns what goes into the history."""
    import torch

    from reframe.generators.registry import load_generator
    from reframe.luck import select as se
    from reframe.luck import td
    from reframe.luck.law import predicted, predicted_score
    from reframe.luck.value import gae
    torch.set_num_threads(1)
    policy, folder, q, s, seed, hist = a
    folder, h, first_sd = Path(folder), hist[-1], frozen_sd(hist)
    c, gen = td.Settings(**s["learner"]), load_generator(policy)
    he, now = gen.spec.execute, torch.load(folder / f"controller_{q:02d}.pt", weights_only=False)
    now.gen = gen
    d = se.Rollouts([dict(np.load(folder / f"rollouts_{j:02d}.npz")) for j in range(q + 1)], now, he)
    part = lambda j: np.flatnonzero(d.iteration == j)  # noqa: E731
    record(folder, q, now, d.S[part(q)], d.x[part(q)])
    P = [np.load(folder / f"proposals_{j:02d}.npz") for j in range(q + 1)]
    cand, base, choice = (np.concatenate([p[k] for p in P]) for k in ("a", "base", "choice"))
    # L of the present controller for all recorded proposals
    known = folder / f"levels_{h['id']:02d}.npy"
    L = np.load(known) if known.exists() else np.zeros((0, cand.shape[1]), np.float32)
    w = None if now.nets is None else torch.as_tensor(now.weights)
    if len(L) < len(cand):
        n = len(L)
        L = np.concatenate([L, np.zeros((len(cand) - n, cand.shape[1]), np.float32) if w is None else td.evaluate(now.nets, w, d.S[n:], cand[n:])])
    np.save(known, L)
    p = td.probabilities(L - base)
    # the stored actions are rounded to half precision, so a few probabilities differ by some hundredths
    assert np.quantile(np.abs(p[part(q)] - np.load(folder / "candidates.npz")["p"]).max(1), 0.99) < 0.02, "the recorded probabilities are not those of the controller"
    # 3. the critic, before it sees the rollouts that measure it
    N, first = int(d.sizes[-1]), d.episodes - int(d.sizes[-1])
    last, a_std, cum = d.end == np.arange(len(d.row)), ((d.a - now.a_mean) / now.a_std).astype(np.float32), np.cumsum(p, 1)
    cut = first if q else N // 2
    old = d.row < cut
    file = folder / f"critic_{q - 1:02d}.pt"
    critic = torch.load(file, weights_only=False) if q else td.TD(d.S.shape[1] + d.a.shape[1], c, he, seed)
    train = lambda n, k: critic.train(n, d.S[k], a_std[k], d.reward[k], last[k], cand[k], cum[k])  # noqa: E731
    train(c.steps // 2, old)
    # 4. its efficiency
    b, binary = (first_sd if h["binary"] else 1.0) / (2 * s["per_r2"]) ** 0.5, h["binary"]
    b *= s.get("pull", True)                                       # ablation: without the pull towards the frozen policy
    new, V = np.flatnonzero(~old), se.values(d, c, seed)
    direction = lambda k: critic.score(d.S[k], cand[k]) - b * L[k]  # noqa: E731
    D = direction(new)
    D -= (p[new] * D).sum(1, keepdims=True)
    row, n = d.row[new] - cut, d.episodes - cut
    A = {k: gae(V, d.reward, last, v)[new] for k, v in dict(short=c.trace ** (he / 4), full=1.0).items()}
    v = sums(D[np.arange(len(new)), choice[new]], A, row, n)
    r = defined(correlations(v["z"], {k: v[k] for k in A}, np.full(n, np.sqrt((p[new] * D ** 2).sum() / n)), d.score[cut:] / d.unit), d.score[cut:])
    out = dict(r=[r["short"][0]], r_se=[r["short"][1]], r_full=r["full"], r_episode=r["episode"], measured_on=n)
    out["used"], out["noise"] = float(np.sign(out["r"][0]) * out["r"][0] ** 2), out["r_se"][0] ** 2
    law = float(budget(s, out["used"], N, (h["sd"] / first_sd) ** 2, out["noise"], h["score"] if binary else None))
    nats = out["budget"] = float(s.get("fixed", law))               # ``fixed``: ablation without the efficiency, the same KL cost in every iteration (a very large one gives the full step, lambda = 1 / b)
    told = max(out["used"] - out["noise"], 0.0)
    out["predicted"] = float(predicted(h["score"], told, nats) if binary else predicted_score(h["score"], h["sd"] ** 2, told, nats)) if nats > 0 else h["score"]
    # 5. the critic with all rollouts
    train(c.steps - c.steps // 2, np.ones(len(d.row), bool))
    tmp = folder / f"critic.{os.getpid()}.tmp"
    torch.save(critic, tmp); os.replace(tmp, folder / f"critic_{q:02d}.pt")
    # 6. the step
    target = folder / f"controller_{q + 1:02d}.pt"
    if nats <= 0:
        shutil.copy(folder / f"controller_{q:02d}.pt", target)
        return out | dict(next=h["id"], step=0.0, keep=1.0)
    D = direction(part(q))
    D -= (p[part(q)] * D).sum(1, keepdims=True)
    lam = min(se.step_size(D, p[part(q)], N, nats), 1 / b if b else np.inf)
    L = (1 - lam * b) * L + lam * critic.score(d.S, cand)
    np.save(folder / f"levels_{q + 1:02d}.npy", L.astype(np.float32))
    p = td.probabilities(L - base)
    aim = np.concatenate([np.einsum("mn,mnd->md", p[part(j)], P[j]["x"].astype(np.float32)) for j in range(q + 1)])
    now.step(critic.net, lam, 1 - lam * b, td.fit_mean(now.center, d.S, aim, c, seed) if s.get("shift", True) else None)      # ablation without ``shift``: candidates of the frozen policy
    now.spent, now.kept = 0.0, None
    tmp = folder / f"next.{os.getpid()}.tmp"
    torch.save(now, tmp); os.replace(tmp, target)
    return out | dict(next=q + 1, step=float(lam), keep=float(1 - lam * b), effective=float(1 / (p[part(q)] ** 2).sum(1).mean()))


def run(cfg, policy, setting, seed, workers):
    import torch

    from reframe.generators.registry import load_generator, max_episode_steps
    from reframe.luck.td import Controller, Settings
    s = {**cfg["common"], **cfg["settings"][setting]}
    name = f"{policy}__{setting}__s{seed}"
    out, folder = ROOT / "results" / cfg["name"] / f"{name}.json", ROOT / "artifacts/phase3" / cfg["name"] / name
    if out.exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    log, t0 = folder / "history.json", time.time()
    hist = json.loads(log.read_text()) if log.exists() else []
    if not hist:
        torch.save(Controller(max_episode_steps(policy), Settings(**s["learner"]).candidates), folder / "controller_00.pt")
    for q in range(len(hist), s["iterations"] + 1):
        if hist and finished(s, hist[:-1]):                         # the last iteration is saved already, only the result was not written
            break
        state, final = folder / f"controller_{q:02d}.pt", finished(s, hist)
        N = rollouts(s, policy, hist, max_episode_steps(policy))
        res = spread(saved, [(folder / f"part_{q:02d}_{i}.pkl", (policy, seed * 100 + q, e, str(state), not final)) for i, e in enumerate(np.array_split(np.arange(N), 4 * workers))], workers)
        rows = [r for part, _ in res for r in part]
        y = np.array([r["score"] for r in rows], float)
        h = dict(iteration=q, rollouts=N, score=float(y.mean()), sd=float(y.std()), se=float(y.std(ddof=1) / np.sqrt(N)), nats=sum(z for _, z in res) / N, steps=int(sum(r["length"] for r in rows)), binary=bool(np.isin(y, (0, 1)).all()))
        h["id"] = hist[-1]["next"] if hist else 0
        back = worse(hist, h) if s.get("undo", True) else None      # ablation: without undoing
        if back is not None:
            h |= dict(undone=True, next=back, budget=0.0)
        if final:
            hist.append(h)
            shutil.copy(state if back is None else folder / f"controller_{back:02d}.pt", folder / "controller_final.pt")
        else:
            d = table(rows) | {k: np.concatenate([r[k] for r in rows]).astype(np.float32) for k in ("noise", "fresh")}
            f = {k: np.concatenate([r[j] for r in rows]) for k, j in (("a", "candidates"), ("p", "p"), ("choice", "choice"))}
            d["action"] = f["a"][np.arange(len(f["a"])), f["choice"]]
            np.savez(folder / "candidates.npz", **f)
            np.savez(folder / f"rollouts_{q:02d}.npz", **d)
            if q == 0:
                st = torch.load(state, weights_only=False)
                st.gen = load_generator(policy)
                st.standardise(d["obs"], d["step"] * st.gen.spec.execute, d["action"].astype(np.float32))
                torch.save(st, state)
            h |= spread(improve, [(policy, str(folder), q, s, seed * 1000 + q, [*hist, h])], 1)[0] if back is None else dict(predicted=float(np.average([g["score"] for g in hist if g["id"] == back], weights=[g["rollouts"] for g in hist if g["id"] == back])))
            if back is not None:
                learn_nothing(policy, folder, q, back)
            hist.append(h)
        tmp = folder / f"history.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(hist, indent=1)); os.replace(tmp, log)
        for f in folder.glob("part_*.pkl"):
            f.unlink()
        print(f"{name} iteration {q}: score {h['score']:.3f} ± {h['se']:.3f}, {h['nats']:.1f} nats" + (f", r {h['r'][0]:.3f} ± {h['r_se'][0]:.3f} (full {h['r_full'][0]:.3f}, episode {h['r_episode'][0]:.3f})" if "r" in h else "")
              + (f", next change {h['budget']:.1f} nats, predicts {h['predicted']:.3f}" if "predicted" in h else "") + (" UNDONE" if h.get("undone") else "") + f"  [{(time.time() - t0) / 60:.0f} min]", flush=True)
        if final:
            break
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(policy=policy, setting=setting, seed=seed, **s, history=hist), indent=1))
    for f in [*folder.glob("proposals_*.npz"), *folder.glob("levels_*.npy"), *folder.glob("critic_*.pt")]:
        f.unlink()


def learn_nothing(policy, folder, q, back):
    """An undone iteration: the earlier controller returns, the critic waits, and the proposals of these rollouts are kept for the next training."""
    import torch

    from reframe.generators.registry import load_generator
    from reframe.luck.select import Rollouts
    now = torch.load(folder / f"controller_{q:02d}.pt", weights_only=False)
    now.gen = load_generator(policy)
    d = Rollouts([dict(np.load(folder / f"rollouts_{q:02d}.npz"))], now, now.gen.spec.execute)
    record(folder, q, now, d.S, d.x)
    shutil.copy(folder / f"critic_{q - 1:02d}.pt", folder / f"critic_{q:02d}.pt")
    shutil.copy(folder / f"controller_{back:02d}.pt", folder / f"controller_{q + 1:02d}.pt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--settings", nargs="*"); ap.add_argument("--policies", nargs="*"); ap.add_argument("--seeds", nargs="*", type=int)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    for seed in a.seeds or cfg["seeds"]:
        for p in a.policies or cfg["policies"]:
            for v in a.settings or cfg["settings"]:
                run(cfg, p, v, seed, a.workers)


if __name__ == "__main__":
    main()
