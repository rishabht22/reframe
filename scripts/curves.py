#!/usr/bin/env python3
"""Learning curves of several methods on one axis: score against simulator steps.

    python scripts/curves.py <spec>.json            # writes results/<name>.json and draws paper/figures/<name>.pdf

The specification: {"name", "budget": simulator steps, "columns": panels in a row (5), "policies": {id: title}, "methods": {title: {"kind", "color", "runs": path pattern with {policy} and {seed} (or a list of patterns; those that exist are used), "seeds": [...]}}}.
kind "iterations": scripts/iterate.py; the score of iteration k was measured with the rollouts of that iteration, so it belongs to the number of steps before them.
   With "limit": {policy: steps}, every rollout counts with the full time limit, also when the robot succeeded earlier.  This is how the steps of the published curves are counted.
kind "published": curves of another paper (results/published/dsrl.json, scripts/published_curves.py); "method" is the name there.
kind "evaluations": PPO and the DSRL-style baseline, which are evaluated on separate rollouts; those do not count as steps.
Everything after ``budget`` is left out.  The summary of a curve is its average over [0, budget] with straight lines between the points, and its last value.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/figures")]
import numpy as np  # noqa: E402


def curve(r, kind, limit=None):
    """(steps, score, standard error) of one run."""
    if kind == "published":
        return np.array(r["steps"], float), np.array(r["score"], float), None
    if kind == "iterations":
        h = r["history"] if isinstance(r, dict) else r
        x = np.r_[0, np.cumsum([q["rollouts"] * limit if limit else q["steps"] for q in h])[:-1]]
        return x, np.array([q["score"] for q in h]), np.array([q["se"] for q in h])
    e = r["evals"]
    y = [np.array([float(v) for v in q["outcomes"]]) for q in e]
    return np.array([q["steps"] for q in e]), np.array([q["score"] for q in e]), np.array([v.std(ddof=1) / len(v) ** 0.5 for v in y])


def cut(x, y, budget):
    """The curve up to ``budget``; its value there is interpolated.  A curve that ends earlier is continued with its last value, and the share of the budget that it covers is reported."""
    keep = x < budget
    return np.r_[x[keep], budget], np.r_[y[keep], np.interp(budget, x, y)], min(1.0, x[-1] / budget)


def summary(x, y, budget):
    x, y, share = cut(x, y, budget)
    return dict(average=float((np.diff(x) * (y[1:] + y[:-1])).sum() / 2 / budget), final=float(y[-1]), best=float(y.max()), covered=float(share))


def load(spec):
    """{policy: {method: [(steps, score, se) of every seed]}}"""
    out = {}
    for p in spec["policies"]:
        out[p] = {}
        for m, s in spec["methods"].items():
            if s["kind"] == "published":
                c = json.loads((ROOT / "results/published/dsrl.json").read_text())["curves"].get(p, {}).get(s["method"])
                if c:
                    out[p][m] = [curve(c, "published")]
                continue
            files = [ROOT / r.format(policy=p, seed=q) for r in ([s["runs"]] if isinstance(s["runs"], str) else s["runs"]) for q in s["seeds"]]
            runs = [curve(json.loads(f.read_text()), s["kind"], s.get("limit", {}).get(p)) for f in files if f.exists()]
            if runs:
                out[p][m] = runs
    return out


def draw(spec, C, out):
    from style import INK, MUTED, PAGE, plt
    cols = min(spec.get("columns", 5), len(C))
    lines = -(-len(C) // cols)
    H = 0.35 + 1.35 * lines                                          # inches
    fig, axes = plt.subplots(lines, cols, figsize=(spec.get("width", PAGE), H), squeeze=False)
    for n, (ax, (p, methods)) in enumerate(zip(axes.flat, C.items())):
        top = max(float(y.max()) for runs in methods.values() for _, y, _ in runs)
        unit = 1 if top > 1.5 else 100
        for m, runs in methods.items():
            color, B = spec["methods"][m]["color"], spec["budget"]
            grid = np.linspace(0, B, 201)
            Y = np.array([np.where(grid <= x[-1], np.interp(grid, x, y), np.nan) for x, y, _ in runs]) * unit
            for y in Y if len(Y) > 1 else []:
                ax.plot(grid / 1e6, y, color=color, linewidth=0.5, alpha=0.45)
            ax.plot(grid / 1e6, Y.mean(0), color=color, linewidth=1.5, label=m)
        first = next(iter(methods.values()))[0]
        ax.axhline(first[1][0] * unit, color=MUTED, linewidth=0.7, linestyle=(0, (4, 2)))
        ax.set_title(spec["policies"][p], loc="left"); ax.set_xlim(0, spec["budget"] / 1e6)
        if unit == 100:
            ax.set_ylim(0, 102); ax.set_yticks([0, 50, 100])
        else:
            ax.set_ylim(0, None)
        ax.set_ylabel(("Success (%)" if unit == 100 else "Return") if n % cols == 0 or unit == 1 else "")
        ax.set_xlabel("Simulator steps (M)" if n + cols >= len(C) else "")
    for ax in list(axes.flat)[len(C):]:
        ax.axis("off")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.2 / H), w_pad=0.7, h_pad=0.6)
    marks = [plt.Line2D([], [], color=s["color"], linewidth=1.5) for s in spec["methods"].values()] + [plt.Line2D([], [], color=MUTED, linewidth=0.7, linestyle=(0, (4, 2)))]
    fig.legend(marks, [*spec["methods"], "Frozen policy"], loc="upper center", ncol=len(marks), frameon=False, bbox_to_anchor=(0.5, 1.0), borderaxespad=0.1)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    if spec.get("png"):
        fig.savefig(ROOT / "artifacts/figures" / (out.stem + ".png"), dpi=200)


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    C = load(spec)
    res = {p: {m: [summary(x, y, spec["budget"]) for x, y, _ in runs] for m, runs in v.items()} for p, v in C.items()}
    (ROOT / "results" / f"{spec['name']}.json").write_text(json.dumps(dict(budget=spec["budget"], policies=res), indent=1))
    for p, v in res.items():
        print(f"{p:26s}", "  ".join(f"{m}: average {np.mean([r['average'] for r in q]):.3f}, last {np.mean([r['final'] for r in q]):.3f} ({len(q)} runs, {100 * min(r['covered'] for r in q):.0f}% of the budget)" for m, q in v.items()))
    draw(spec, C, ROOT / spec.get("out", "paper/figures") / f"{spec['name']}.pdf")


if __name__ == "__main__":
    main()
