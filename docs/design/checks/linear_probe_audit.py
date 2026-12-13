"""Recompute linear probe estimates and intervals from saved analysis arrays."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def validate(selection_dir, result_path=None):
    selection = json.loads((selection_dir / "selection.json").read_text())
    settings = json.loads((selection_dir / "settings.json").read_text())
    assert selection["mode"] == settings["mode"] == "linear-only"
    bases = {}
    for name, digest in selection["basis_files_sha256"].items():
        path = selection_dir / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
        basis = np.load(path)
        assert basis.shape == (28, selection["k"]), path
        np.testing.assert_allclose(basis.T @ basis, np.eye(selection["k"]), atol=1e-12)
        bases[path.stem] = basis
    assert set(bases) == {"U_R", "U_pss", *(f"U_rand_s{s}" for s in settings["rand_seeds"])}
    for seed in settings["rand_seeds"]:
        gaussian = np.random.default_rng(3000 + seed).normal(size=(28, 28))
        q, r = np.linalg.qr(gaussian)
        np.testing.assert_array_equal(bases[f"U_rand_s{seed}"], (q * np.sign(np.diag(r)))[:, :selection["k"]])
    np.testing.assert_array_equal(np.load(selection_dir / "U.npy"), bases[selection["comparator"]])
    if not selection["rehearsal"]:
        assert selection["n_states"] == {"fit": 128, "validation": 64}
        assert selection["k"] == 8
    bases["all_28"] = np.eye(28)
    bases.update({f"dir_{i}": np.eye(28)[:, i:i + 1] for i in range(28)})

    if result_path is None:
        arrays = selection_dir / "validation_arrays.npz"
        table = selection["validation_energies"]
        states = selection["n_states"]["validation"]
        n_boot = selection["n_boot"]
    else:
        result = json.loads(result_path.read_text())
        assert result["run"] == selection["run"]
        assert result["comparator"] == selection["comparator"]
        arrays = result_path.with_suffix(".test_arrays.npz")
        table = result["energies"]
        states = result["n_test_states"]
        n_boot = result["n_boot"]
        if not selection["rehearsal"]:
            assert states == 128
    with np.load(arrays) as data:
        x, b, v, ep = [data[key].astype(np.float64) for key in ("x", "b", "v", "ep")]
    assert x.shape[0] == b.shape[0] == v.shape[0] == ep.shape[0] == states
    assert x.shape[2] == 28 and (selection["rehearsal"] or x.shape[1] == 256)
    assert all(np.isfinite(a).all() for a in (x, b, v, ep))
    assert (v >= 0).all() and selection["eps"] > 0
    n_validation = len(selection["objectives"]["validation"])
    groups = {"validation_objectives": slice(0, n_validation),
              "source_objective": slice(n_validation, n_validation + 1),
              "success_original": slice(n_validation + 1, n_validation + 2)}
    assert b.shape[-1] == v.shape[-1] == n_validation + 2
    assert table.keys() == bases.keys()
    n = x.shape[1]
    episodes, cluster = np.unique(ep, return_inverse=True)
    samples = np.random.default_rng(0).integers(0, len(episodes), (n_boot, len(episodes)))
    bootstrap_weights = np.stack([np.bincount(row, minlength=len(episodes))[cluster] for row in samples])
    pooled_weights = bootstrap_weights[:max(n_boot // 4, 200)]
    boot_sizes = bootstrap_weights.sum(axis=1)
    for name, basis in bases.items():
        assert table[name].keys() == groups.keys()
        z = x @ basis
        g = np.einsum("snk,snq->sqk", z, b)
        diagonal = np.einsum("sn,snq->sq", (z ** 2).sum(-1), b ** 2)
        e = ((g ** 2).sum(-1) - diagonal) / (n * (n - 1))
        for group, cols in groups.items():
            energy, variance = e[:, cols], v[:, cols]
            primary = (energy / (variance + selection["eps"])).mean(axis=1)
            pooled = (energy.sum(0) / variance.sum(0)).mean()
            primary_boot = bootstrap_weights @ primary / boot_sizes
            pooled_boot = ((pooled_weights @ energy) / (pooled_weights @ variance)).mean(axis=1)
            row = table[name][group]
            for metric, estimate, boot in (("primary", primary.mean(), primary_boot),
                                           ("pooled", pooled, pooled_boot)):
                expected = [estimate, *np.quantile(boot, [0.025, 0.975])]
                np.testing.assert_allclose([row[metric][k] for k in ("est", "lo", "hi")], expected,
                                           atol=5e-7, err_msg=f"{name}, {group}, {metric}")

    scores = {key: selection["validation_energies"][key]["validation_objectives"]["primary"]["est"]
              for key in ("U_R", "U_pss")}
    np.testing.assert_allclose(list(scores.values()), [selection["linear_candidates_val_rho"][key]
                                                       for key in ("U_R", "PSS")], atol=5e-7)
    assert max(scores, key=scores.get) == selection["comparator"]
    print(f"{selection['run']}: {states} states across {len(episodes)} episodes")
    print(f"Validation scores {scores}. Comparator {selection['comparator']}.")
    print(f"Verified {len(bases)} bases or directions across {len(groups)} objective groups.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("--result", type=Path, help="use saved test arrays for the independent calculation")
    args = parser.parse_args()
    validate(args.selection, args.result)
