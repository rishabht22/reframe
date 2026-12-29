"""Every number macro of the paper stands in the claim manifest with the same value, and every source exists."""
import json
import re
import sys

import pytest

from reframe.paths import REPO

sys.path.insert(0, str(REPO / "scripts"))
from claims import register  # noqa: E402

FILES = [f for f in ("numbers.tex", "dev_numbers.tex", "heldout_numbers.tex", "camera_numbers.tex", "critic_numbers.tex", "cost_numbers.tex", "curve_numbers.tex") if (REPO / "paper" / f).exists()]


def macros(f):
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", (REPO / "paper" / f).read_text()))


@pytest.mark.parametrize("name", FILES)
def test_macros_are_in_the_manifest(name):
    claims = {c["id"]: c for c in json.loads((REPO / "claim_manifest.json").read_text())["claims"]}
    for k, v in macros(name).items():
        assert claims[k]["value"] == v, k
        for s in claims[k]["source"].split(", "):
            assert list(REPO.glob(s.rstrip("/"))), f"{k}: {s}"


def test_an_id_belongs_to_one_command(tmp_path):
    f = tmp_path / "m.json"
    register("a", [("X", "1", "text", "file"), ("Y", "2", "text", "file")], f)
    register("b", [("Z", "3", "text", "file")], f)
    register("a", [("X", "4", "text", "file")], f)
    assert {c["id"]: c["value"] for c in json.loads(f.read_text())["claims"]} == dict(X="4", Z="3")
    with pytest.raises(AssertionError):
        register("b", [("X", "5", "text", "file")], f)
