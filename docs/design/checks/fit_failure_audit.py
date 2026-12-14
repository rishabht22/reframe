"""Verify the registered fit-failure dataset inventory and regenerate its tables."""

import argparse
from collections import Counter, defaultdict
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import mean


ROOT = Path("/ICONAS/users/rishabh/reframe/runs/fit_failure")
CONFIG = Path(__file__).resolve().parents[3] / "configs/probes"


def load_results(root):
    cells = defaultdict(list)
    missing = []
    for folder, suffix, count in (("raw", "", 396), ("raw_a4", "_a4", 45)):
        jobs = json.loads((CONFIG / f"fitfail_jobs{suffix}.json").read_text())
        names = {f"{j['cell']}__{j['struct']}__{j['rep']}": j for j in jobs}
        assert len(names) == len(jobs) == count
        actual = {p.stem: p for p in (root / folder).glob("*.json")}
        assert actual.keys() <= names.keys(), actual.keys() - names.keys()
        missing.extend(f"{folder}/{name}" for name in sorted(names.keys() - actual.keys()))
        for name, path in sorted(actual.items()):
            row = json.loads(path.read_text())
            assert row["job"] == names[name], path
            job = row["job"]
            fitted = row.get("regressed_gain", row["gain"]["est"])
            if row.get("no_map_selected"):
                fitted = 0.0
            assert all(isfinite(v) for v in (row["ideal_gain"], fitted, row["wall"])), path
            row["fitted_gain"] = fitted
            cells[job["cell"], job["struct"]].append(row)
    return cells, missing


def table(cells):
    print("| Cell | Structure | n | Ideal gain | Fitted gain | Share of ideal | Verdicts | Mean update | Residual | Feature R² (identity) | Half-ideal count |")
    print("|" + "---|" * 11)
    for (cell, struct), rows in sorted(cells.items()):
        ideal = mean(r["ideal_gain"] for r in rows)
        fitted = mean(r["fitted_gain"] for r in rows)
        verdicts = ", ".join(f"{k} {v}" for k, v in sorted(Counter(r["verdict"] for r in rows).items()))
        updates = [r["best_update"] for r in rows if r.get("best_update") is not None]
        update = f"{mean(updates):.0f}" if updates else "—"
        residual = f"{mean(r['residual'] for r in rows):.3f}" if "residual" in rows[0] else "—"
        feature = (f"{mean(r['feature_r2'] for r in rows):.3f} ({mean(r['feature_r2_identity'] for r in rows):.3f})"
                   if "feature_r2" in rows[0] else "—")
        half_ideal = sum(r["ideal_gain"] > 0 and r["fitted_gain"] >= r["ideal_gain"] / 2 for r in rows)
        print(f"| {cell} | {struct} | {len(rows)} | {ideal:.3f} | {fitted:.3f} | "
              f"{fitted / ideal:.2f} | {verdicts} | {update} | {residual} | {feature} | {half_ideal}/{len(rows)} |")


def signals(cells):
    for kind in ("e1", "e2"):
        for basis in ("UR", "true"):
            winners = []
            for cell in sorted({cell for cell, _ in cells if cell.startswith(kind) and cell.endswith(basis)}):
                rows = [r for (name, _), group in cells.items() if name == cell for r in group]
                field = "pair_lin" if kind == "e1" else "gain"
                strength = rows[0]["job"][field]
                passed = sum(r["ideal_gain"] > 0 and r["fitted_gain"] >= r["ideal_gain"] / 2 for r in rows)
                if passed >= ceil(0.8 * len(rows)):
                    winners.append(strength)
                print(f"- {cell}, {passed}/{len(rows)} reached half the corresponding ideal gain")
            print(f"- {kind}, {basis}, smallest tested strength meeting the 80% condition "
                  f"{min(winners) if winners else 'none'}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    cells, missing = load_results(args.root)
    if missing:
        print("\n".join(missing))
        p.exit(1, f"{len(missing)} registered dataset outputs missing\n")
    rows = [r for group in cells.values() for r in group]
    assert len(rows) == 441
    table(cells)
    print("\nHalf-ideal criterion by registered signal strength\n")
    signals(cells)
    if args.json:
        with args.json.open("x") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
