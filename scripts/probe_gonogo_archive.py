"""Copies the synthetic gate study (scratch dir) to the NAS: runs/gonogo_gate/<stage>/ with results, job lists, calibration, settings, logs and the git commit.
  python scripts/probe_gonogo_archive.py STAGE [--src DIR]"""
import argparse, shutil, subprocess, time
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("stage")
ap.add_argument("--src", default="/tmp/claude-1025/s/364754874328/scratchpad/probes/gate")
a = ap.parse_args()
src, dst = Path(a.src), Path("/ICONAS/users/rishabh/reframe/runs/gonogo_gate") / a.stage
dst.mkdir(parents=True, exist_ok=True)
for p in sorted(src.iterdir()):
    if p.name.startswith("pid_"):
        continue
    if p.is_dir():
        shutil.copytree(p, dst / p.name, dirs_exist_ok=True)
    else:
        shutil.copy2(p, dst / p.name)
repo = Path(__file__).resolve().parents[1]
git = lambda *x: subprocess.run(["git", "-C", str(repo), *x], capture_output=True, text=True).stdout.strip()
(dst / "GIT_COMMIT.txt").write_text(f"{git('rev-parse', 'HEAD')}\narchived {time.strftime('%Y-%m-%d %H:%M:%S')}\n{git('status', '--porcelain', '--', 'scripts', 'reframe/probes', 'reframe/experiments/source_gonogo.py')}\n")
print("archived to", dst)
