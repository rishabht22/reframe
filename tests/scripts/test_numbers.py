"""The numbers in the paper and the claim manifest are the ones in the committed result files."""
import subprocess
import sys

from reframe.paths import REPO


def test_paper_numbers_are_up_to_date():
    r = subprocess.run([sys.executable, REPO / "scripts/make_numbers.py", "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
