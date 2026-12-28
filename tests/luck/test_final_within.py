"""The controller that is compared with the baselines was chosen with at most the given number of simulator steps."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from final import within


def test_controller_within_the_budget(tmp_path):
    H = [dict(steps=40, id=0, next=1), dict(steps=30, id=1, next=2), dict(steps=30, id=2, next=1), dict(steps=30, id=1, next=4), dict(steps=30, id=4)]
    (tmp_path / "history.json").write_text(json.dumps(H))
    name = lambda n: within(tmp_path, n).name  # noqa: E731
    assert [name(n) for n in (39, 40, 99, 100, 129, 130)] == ["controller_00.pt", "controller_01.pt", "controller_02.pt", "controller_01.pt", "controller_01.pt", "controller_04.pt"]


def test_only_finished_runs_and_no_rollout_twice(tmp_path, monkeypatch):
    import final

    from reframe.fastsim import rollout as ro
    done = []

    def run_episodes(gen, sim, seed, episodes, rule):
        done.extend(int(e) for e in episodes)
        return [dict(episode=e, score=int(e % 2), length=10) for e in episodes]
    monkeypatch.setattr(final, "ROOT", tmp_path)
    monkeypatch.setattr(final, "spread", lambda f, jobs, workers: [f(j) for j in jobs])
    monkeypatch.setattr(final, "load", lambda *a: None)
    monkeypatch.setattr(ro, "make", lambda p, n: (None, None))
    monkeypatch.setattr(ro, "run_episodes", run_episodes)
    S = dict(kind="steering", seeds=[1, 2])
    cfg = dict(name="t", reference=dict(seed=5, rollouts=40), policies=["can"], methods=dict(ours=S | dict(file="runs/{policy}__s{seed}", within=100), ours_end=S | dict(file="runs/{policy}__s{seed}/controller_final.pt", same="ours")))
    (tmp_path / "c.json").write_text(json.dumps(cfg))
    for seed, last in ((1, b"x"), (2, None)):
        f = tmp_path / f"runs/can__s{seed}"
        f.mkdir(parents=True)
        (f / "history.json").write_text(json.dumps([dict(steps=60, next=1), dict(steps=60, next=1)]))
        (f / "controller_01.pt").write_bytes(b"x")
        if last:
            (f / "controller_final.pt").write_bytes(last)
    monkeypatch.setattr(sys, "argv", ["final.py", str(tmp_path / "c.json"), "--workers", "1"])
    work = tmp_path / "artifacts/phase3/t"
    work.mkdir(parents=True)
    (work / "can__ours__s1__0_4.json").write_text(json.dumps([[e, e % 2, 10] for e in range(5)]))         # from an evaluation that was stopped
    final.main()
    out = {f.name: json.loads(f.read_text()) for f in (tmp_path / "results/t").iterdir()}
    assert set(out) == {"can__ours__s1.json", "can__ours_end__s1.json"} and sorted(done) == list(range(5, 40)) and not list(work.iterdir())
    assert out["can__ours__s1.json"]["outcomes"] == "01" * 20 == out["can__ours_end__s1.json"]["outcomes"] and out["can__ours_end__s1.json"]["copied_from"] == "can__ours__s1.json"
