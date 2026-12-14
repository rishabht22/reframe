"""Figure from the finished phase-2 bandit artifacts. Measured curves only."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAS = Path("/ICONAS/users/rishabh/reframe/runs/phase2")


def load(name):
    return json.loads((NAS / name / "result.json").read_text())


def rows(data, **kw):
    out = []
    for row in data["rows"]:
        if all(row.get(k) == v for k, v in kw.items()):
            out.append(row)
    return out


def mean_curve(group):
    cols = list(zip(*(r["J"] for r in group)))
    return [sum(c) / len(c) for c in cols]


def band(group):
    cols = list(zip(*(r["J"] for r in group)))
    return [min(c) for c in cols], [max(c) for c in cols]


def main():
    controlled = load("p2a_controlled_v1")
    ridge = load("p2a_ridge_v1")
    learned = load("p2b_learn_v2")
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.55), sharey=False)
    x = list(range(41))

    ax = axes[0]
    step = rows(controlled, reward="sign", interface="step_k1", protocol="analytic")[0]
    axis = rows(controlled, reward="sign", interface="identity_axis0", protocol="stochastic")
    ridge_s = rows(ridge, reward="sign", interface="identity_ridge", protocol="stochastic")
    learned_s = rows(learned, reward="sign", sigma=0.0)
    ax.plot(x, step["J"], color="#E45756", lw=1.6, label="Step map, one coordinate")
    ax.plot(x, mean_curve(ridge_s), color="#4C78A8", lw=1.6, label="Best linear axis")
    lo, hi = band(learned_s)
    ax.plot(x, mean_curve(learned_s), color="#F58518", lw=1.6, label="Learned map, 2000 steps")
    ax.fill_between(x, lo, hi, color="#F58518", alpha=0.2, lw=0)
    ax.plot(x, mean_curve(axis), color="#54A24B", lw=1.2, label="Identity, first coordinate")
    ax.set_title("Sign reward", fontsize=8)
    ax.set_xlabel("Update (latent KL 0.01 each)")
    ax.set_ylabel("Expected reward")
    ax.set_xlim(0, 40)
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1]
    step_p = rows(controlled, reward="product", interface="step_k1", protocol="analytic")[0]
    ridge_p = rows(ridge, reward="product", interface="identity_ridge", protocol="stochastic")
    ident_p = rows(controlled, reward="product", interface="identity_full", protocol="stochastic")
    ax.plot(x, mean_curve(ridge_p), color="#4C78A8", lw=1.6, label="Best linear axis")
    lo, hi = band(ident_p)
    ax.plot(x, mean_curve(ident_p), color="#54A24B", lw=1.6, label="Identity, full space")
    ax.fill_between(x, lo, hi, color="#54A24B", alpha=0.15, lw=0)
    ax.plot(x, step_p["J"], color="#E45756", lw=1.6, label="Step map, one coordinate")
    ax.set_title("Product reward", fontsize=8)
    ax.set_xlabel("Update (latent KL 0.01 each)")
    ax.set_xlim(0, 40)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    out = Path("paper/figures")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "phase2_bandit.pdf")
    nas_out = NAS / "figures"
    nas_out.mkdir(parents=True, exist_ok=True)
    fig.savefig(nas_out / "phase2_bandit.pdf")
    fig.savefig(nas_out / "phase2_bandit.png", dpi=200)
    plt.close(fig)
    plot_batch(out, nas_out)
    print("wrote", out / "phase2_bandit.pdf")


def plot_batch(out, nas_out):
    import matplotlib.pyplot as plt
    data = load("p2b_batch_v1")
    by = {}
    for row in data["rows"]:
        by.setdefault(row["batch"], []).append(row["J40"])
    batches = sorted(by)
    means = [sum(by[b]) / len(by[b]) for b in batches]
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    ax.axhline(3.9997, color="#4C78A8", lw=1.0, label="Best linear axis")
    ax.plot(batches, means, color="#F58518", lw=1.6, marker="o", label="Learned map")
    for b, vals in by.items():
        ax.scatter([b] * len(vals), vals, color="#F58518", s=12, alpha=0.7, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks(batches)
    ax.set_xticklabels([str(b) for b in batches])
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Return after 40 updates")
    ax.set_title("Sign reward, noise sd 4", fontsize=8)
    ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out / "phase2_batch.pdf")
    fig.savefig(nas_out / "phase2_batch.pdf")
    fig.savefig(nas_out / "phase2_batch.png", dpi=200)
    plt.close(fig)
    print("wrote", out / "phase2_batch.pdf")


if __name__ == "__main__":
    main()
