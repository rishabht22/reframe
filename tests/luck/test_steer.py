"""The end of a run of scripts/steer.py: the last iteration can be undone as well, and a run that stopped right after it only writes its result."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts")]


def test_last_iteration_undone_and_resumed(tmp_path, monkeypatch):
    import steer
    monkeypatch.setattr(steer, "ROOT", tmp_path)
    cfg = json.loads((ROOT / "configs/phase3/x59_ablations.json").read_text())
    name = "can_dppo_e5000__full__s351"
    folder, out = tmp_path / "artifacts/phase3/x59_ablations" / name, tmp_path / "results/x59_ablations" / f"{name}.json"
    folder.mkdir(parents=True)
    total = cfg["common"].get("total") or cfg["settings"]["full"]["total"]
    first = dict(rollouts=200, sd=0.3, se=0.02, nats=1.0, binary=True, steps=total // 2)
    (folder / "history.json").write_text(json.dumps([first | dict(iteration=0, id=0, next=1, score=0.5, budget=9.0, predicted=0.9), first | dict(iteration=1, id=1, next=2, score=0.95, budget=9.0, predicted=0.99, steps=total)]))
    for q in range(3):
        (folder / f"controller_{q:02d}.pt").write_text(f"controller {q}")
    calls = []

    def spread(f, jobs, workers):
        calls.append(len(jobs))
        return [([dict(score=float(i % 2), length=100) for i in range(j[1][2].size)], 1.0) for j in jobs]

    monkeypatch.setattr(steer, "spread", spread)
    steer.run(cfg, "can_dppo_e5000", "full", 351, 1)
    h = json.loads(out.read_text())["history"]
    assert len(h) == 3 and h[2]["undone"] and h[2]["next"] == 1 and h[2]["score"] < 0.6
    assert (folder / "controller_final.pt").read_text() == "controller 1"
    out.unlink()                                                     # as if the run had been stopped between the last iteration and its result
    steer.run(cfg, "can_dppo_e5000", "full", 351, 1)
    assert len(json.loads(out.read_text())["history"]) == 3 and len(calls) == 1
