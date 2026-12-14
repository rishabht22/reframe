"""Admission rules for the GPU launcher. No device is touched."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "run_gpu3", Path(__file__).resolve().parents[2] / "scripts" / "run_gpu3.py")
gpu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpu)


def test_app_pids_ignore_blanks_and_headers():
    assert gpu.app_pids("") == []
    assert gpu.app_pids("pid\n") == []
    assert gpu.app_pids("2529139, python, 14662 MiB\n") == [2529139]


def test_admit_empty_slot():
    assert gpu.admit(0, held=[], occupied=False) == "ok"
    assert gpu.admit(1, held=[0], occupied=False) == "ok"


def test_admit_refuses_occupied_third_and_ours():
    assert gpu.admit(4, held=[], occupied=True) == "occupied"
    assert gpu.admit(5, held=[0, 1], occupied=False) == "third"
    assert gpu.admit(0, held=[0], occupied=False) == "ours"


def test_choose_lowest_empty_or_the_requested_one():
    assert gpu.choose([0, 1, 2, 4], held=[], occupied={4}, requested=None) == 0
    assert gpu.choose([0, 1, 2], held=[0], occupied=set(), requested=None) == 1
    assert gpu.choose([0, 1], held=[], occupied={0, 1}, requested=None) is None
    assert gpu.choose([0, 1, 4], held=[], occupied={4}, requested=4) == 4
