"""One place for the location of large files (checkpoints, runs, probe data).

Everything large lives under ``REFRAME_ROOT``.  The default is ``<repository>/artifacts``, which git ignores.  The
first research phase used a lab file server; its scripts keep their old absolute paths and are historical.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("REFRAME_ROOT", REPO / "artifacts"))
CKPT_ROOT = Path(os.environ.get("REFRAME_CKPT_ROOT", ROOT / "checkpoints"))
RUNS_ROOT = ROOT / "runs"
PROBE_ROOT = ROOT / "data" / "probes"
EXTERNAL_ROOT = ROOT / "external"
