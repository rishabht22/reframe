"""Freeze coverage, code-state guard, rehearsal-only flag and the once-only guard, on a tiny synthetic run directory (no probe states)."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import probe_gonogo_real as real
import probe_write_freeze as pwf

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


class FakeReg:
    def digest(self): return "a" * 64


@pytest.fixture
def world(tmp_path, monkeypatch):
    root = tmp_path / "probes"; run = root / "REHEARSAL_t"; run.mkdir(parents=True)
    (run / "run_start.json").write_text(json.dumps(dict(rehearsal=True, config={})))
    sel = tmp_path / "sel"; sel.mkdir()
    np.save(sel / "U.npy", np.eye(4, 2)); np.save(sel / "U_other.npy", np.eye(4, 2)[::-1].copy())
    import torch
    torch.save(dict(state={}, variant="s/identity"), sel / "map.pt"); (sel / "settings.json").write_text('{"gate_passed": true, "settings": {"s": {}}}')
    (sel / "selection.json").write_text(json.dumps(dict(run="REHEARSAL_t", registry_sha256="a" * 64, U_file_sha256=sha(sel / "U.npy"), map_file_sha256=sha(sel / "map.pt"),
                                                         settings_file_sha256=sha(sel / "settings.json"), U_other_file_sha256=sha(sel / "U_other.npy"))))
    monkeypatch.setattr(real, "PROBE_ROOT", root); monkeypatch.setattr(pwf, "PROBE_ROOT", root)
    monkeypatch.setattr(real, "git_state", lambda: ("c" * 40, []))
    monkeypatch.setattr(real, "changed_since", lambda c: [])
    monkeypatch.setattr(pwf.Registry, "load", staticmethod(lambda p: FakeReg()))
    def check_freeze(r, reg):
        j = json.loads((Path(r) / "freeze.json").read_text())
        assert j["registry_sha256"] == reg.digest()
    monkeypatch.setattr(real, "check_freeze", check_freeze)
    return run, sel


def test_freeze_covers_selection_and_other_basis(world):
    run, sel = world
    pwf.write_freeze("REHEARSAL_t", sel, confirmed=True)
    fz = json.loads((run / "freeze.json").read_text())
    assert fz["selection_sha256"] == sha(sel / "selection.json") and fz["other_basis_sha256"] == sha(sel / "U_other.npy") and fz["git_commit"] == "c" * 40
    real.verify_freeze(run, FakeReg(), sel)
    for name in ("selection.json", "U_other.npy", "map.pt", "settings.json", "U.npy"):
        orig = (sel / name).read_bytes(); (sel / name).write_bytes(orig + b" ")
        with pytest.raises(SystemExit):
            real.verify_freeze(run, FakeReg(), sel)
        (sel / name).write_bytes(orig)
    (sel / "U_other.npy").unlink()
    with pytest.raises(SystemExit):
        real.verify_freeze(run, FakeReg(), sel)


def test_freeze_needs_confirmation_and_never_overwrites(world):
    run, sel = world
    with pytest.raises(SystemExit):
        pwf.write_freeze("REHEARSAL_t", sel, confirmed=False)
    pwf.write_freeze("REHEARSAL_t", sel, confirmed=True)
    with pytest.raises(SystemExit):
        pwf.write_freeze("REHEARSAL_t", sel, confirmed=True)


def test_dirty_code_blocks_freeze_and_test(world, monkeypatch):
    run, sel = world
    monkeypatch.setattr(real, "git_state", lambda: ("c" * 40, [" M reframe/x.py"]))
    with pytest.raises(SystemExit):
        pwf.write_freeze("REHEARSAL_t", sel, confirmed=True)
    monkeypatch.setattr(real, "git_state", lambda: ("c" * 40, []))
    pwf.write_freeze("REHEARSAL_t", sel, confirmed=True)
    monkeypatch.setattr(real, "git_state", lambda: ("c" * 40, [" M scripts/probe_gonogo_real.py"]))
    with pytest.raises(SystemExit):
        real.verify_freeze(run, FakeReg(), sel)
    monkeypatch.setattr(real, "git_state", lambda: ("c" * 40, []))
    monkeypatch.setattr(real, "changed_since", lambda c: ["reframe/geometry/bases.py"])      # committed after the freeze
    with pytest.raises(SystemExit):
        real.verify_freeze(run, FakeReg(), sel)


def test_rehearsal_flag_only_for_marked_rehearsal_runs(world, tmp_path):
    run, sel = world
    assert real.pss_dir_for("REHEARSAL_t", True) == run / "pss"
    with pytest.raises(SystemExit):
        real.pss_dir_for("ext_can_e5000_v1", True)               # real run with the flag
    with pytest.raises(SystemExit):
        real.pss_dir_for("REHEARSAL_t", False)                   # rehearsal without the flag
    assert real.pss_dir_for("ext_can_e5000_v1", False) == real.PSS_DIR
    (run / "run_start.json").write_text(json.dumps(dict(config={})))   # not marked
    with pytest.raises(SystemExit):
        real.pss_dir_for("REHEARSAL_t", True)


def test_test_stage_refuses_second_run_before_loading_anything(world, tmp_path, monkeypatch):
    run, sel = world
    pwf.write_freeze("REHEARSAL_t", sel, confirmed=True)
    monkeypatch.setattr(real, "setup", lambda r, **k: (run, FakeReg(), None, [], [], [], None))
    loaded = []
    monkeypatch.setattr(real, "make_map", lambda *a, **k: __import__("torch").nn.Identity())
    monkeypatch.setattr(real, "prepare", lambda *a, **k: loaded.append(a[1]) or (_ for _ in ()).throw(RuntimeError("stop after marker")))
    out = tmp_path / "res.json"
    args = ["test", "--run", "REHEARSAL_t", "--rehearsal", "--selection", str(sel), "--out", str(out)]
    sel_j = json.loads((sel / "selection.json").read_text()); sel_j["rehearsal"] = True
    (sel / "selection.json").write_text(json.dumps(sel_j))
    pwf.PROBE_ROOT  # noqa
    (run / "freeze.json").unlink()
    pwf.write_freeze("REHEARSAL_t", sel, confirmed=True)
    with pytest.raises(RuntimeError):                                     # first run passes every guard and reaches the loading
        real.main(args)
    assert (run / "test_opened.json").exists()
    with pytest.raises(SystemExit):                                       # second run is refused at the marker, before any load
        real.main(args)
    out.write_text("{}")
    with pytest.raises(SystemExit):
        real.main(args)
    assert loaded == [("fit", "validation")]


def test_lenient_code_check_only_for_marked_rehearsal(world, monkeypatch):
    run, sel = world
    monkeypatch.setenv("REFRAME_REHEARSAL_ALLOW_DIRTY", "1")
    assert real.lenient_code_check("REHEARSAL_t")
    assert not real.lenient_code_check("ext_can_e5000_v1")
    monkeypatch.delenv("REFRAME_REHEARSAL_ALLOW_DIRTY")
    assert not real.lenient_code_check("REHEARSAL_t")


def test_linear_only_freeze_covers_every_basis_file(world):
    run, sel = world
    (sel / "no_map.txt").write_text("no map\n"); (sel / "U_R.npy").write_bytes(b"1"); (sel / "U_pss.npy").write_bytes(b"2")
    sj = json.loads((sel / "selection.json").read_text())
    sj.update(mode="linear-only", map_file_name="no_map.txt", map_file_sha256=sha(sel / "no_map.txt"),
              basis_files_sha256={"U_R.npy": sha(sel / "U_R.npy"), "U_pss.npy": sha(sel / "U_pss.npy")})
    (sel / "selection.json").write_text(json.dumps(sj))
    pwf.write_freeze("REHEARSAL_t", sel, confirmed=True)
    fz = json.loads((run / "freeze.json").read_text())
    assert set(fz["basis_files_sha256"]) == {"U_R.npy", "U_pss.npy"} and fz["maps_sha256"] == sha(sel / "no_map.txt")
    real.verify_freeze(run, FakeReg(), sel)
    (sel / "U_pss.npy").write_bytes(b"3")                          # a basis file that is not the comparator changes
    with pytest.raises(SystemExit):
        real.verify_freeze(run, FakeReg(), sel)
