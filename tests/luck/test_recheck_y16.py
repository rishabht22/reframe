"""The second computation of the judgement of Y16 agrees with the first one on made-up runs, and notices a wrong value."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np  # noqa: E402
import recheck_y16 as second  # noqa: E402
from judge_y14 import NAMES, RULES, judge, outcomes, small  # noqa: E402

POLICIES = ("can_ph_h1", "can_mh_h1", "square_unet", "transport_mlp", "walker2d")


def made_up(folder):
    g = np.random.default_rng(3)
    (folder / "final").mkdir(); (folder / "runs").mkdir()
    for i, p in enumerate(POLICIES):
        binary = p != "walker2d"
        for m, q, seeds in (("frozen", 0.2 + 0.1 * i, [None]), ("ours", 0.5 + 0.1 * i, (450, 451, 452)), ("usual", 0.3, (430, 431)), ("large", 0.35, (430, 431)), ("ours_end", 0.9, (450,))):
            for s in seeds:
                v = (g.random(300) < q).astype(float) if binary else 1000 * q + 100 * g.normal(size=300)
                (folder / "final" / (f"{p}__{m}" + (f"__s{s}" if s else "") + ".json")).write_text(json.dumps(dict(outcomes="".join(str(int(u)) for u in v) if binary else v.tolist())))
        for s in (450, 451, 452):
            H = [dict(iteration=k, score=float(0.2 + 0.03 * k + 0.02 * g.normal()), sd=0.0 if k == 0 and i == 3 else 0.4, budget=float(max(0, 40 * g.normal())), predicted=float(0.25 + 0.03 * k), binary=binary) for k in range(12 + (s == 451))]
            (folder / "runs" / f"{p}__ours__s{s}.json").write_text(json.dumps(dict(policy=p, seed=s, history=H)))


def test_both_computations_agree(tmp_path):
    made_up(tmp_path)
    final = {p: {m: np.mean([outcomes(json.loads(f.read_text())) for f in sorted((tmp_path / "final").glob(f"{p}__{m}.json")) + sorted((tmp_path / "final").glob(f"{p}__{m}__s*.json"))], 0) for m in ("frozen", "ours", "usual", "large")} for p in POLICIES}
    runs = [json.loads(f.read_text()) for f in sorted((tmp_path / "runs").glob("*.json"))]
    r2 = {p: max(json.loads((ROOT / f"results/y2_law/{p}.json").read_text())["families"][k]["r2"] for k in ("action", "shift")) for p in POLICIES[:4]}
    J = judge(final, runs, r2, RULES["y16"])
    J["passed"] = {NAMES["y16"].get(k, k): v for k, v in J["passed"].items()}
    J["small_steps"] = small(J["steps"]); J["passed"]["H28"] = J["small_steps"]["passed"]
    A = second.compute(tmp_path / "final", tmp_path / "runs", POLICIES)
    assert second.disagree(A, J) == []
    J["law"]["slope"] += 0.01; J["passed"]["H23"] = not J["passed"]["H23"]
    assert second.disagree(A, J) == ["slope", "H23"]
