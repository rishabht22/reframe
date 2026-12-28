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
