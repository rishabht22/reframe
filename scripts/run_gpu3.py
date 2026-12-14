#!/usr/bin/env python3
"""Start a REFRAME GPU job on an empty device (D-044).

Up to two REFRAME GPU jobs may run at once, on two physical GPUs that have no
other user's compute process at launch. A third GPU is refused. An occupied GPU
is refused. There is no Slack gate and no device allow-list.

Usage: scripts/run_gpu3.py [--wait] <command> [args...]
  REFRAME_GPU=N selects a device. Without it, the lowest empty index is used.
  --wait  queue until a slot and an empty GPU exist, instead of refusing.
Exit codes: the job's own; 75 = refused to start.
"""
import fcntl
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

MAX_GPUS = 2
LOCK_DIR = Path(f"/tmp/reframe-gpus-{os.getuid()}")


def smi(*args):
    return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=60, check=True).stdout


def gpu_indexes(text):
    return [int(line) for line in text.splitlines() if line.strip().isdigit()]


def app_pids(text):
    """PIDs from `nvidia-smi --query-compute-apps=pid`. Blank and header lines are empty."""
    pids = []
    for line in text.splitlines():
        cell = line.split(",")[0].strip()
        if cell.isdigit():
            pids.append(int(cell))
    return pids


def admit(gpu, held, occupied, limit=MAX_GPUS):
    """Return 'ok', 'third', 'ours', or 'occupied'."""
    if gpu in held:
        return "ours"
    if len(held) >= limit:
        return "third"
    if occupied:
        return "occupied"
    return "ok"


def choose(gpus, held, occupied, requested):
    if requested is not None:
        return requested
    for gpu in gpus:
        if gpu not in held and gpu not in occupied:
            return gpu
    return None


def _locks():
    LOCK_DIR.mkdir(exist_ok=True)
    return LOCK_DIR / "admit.lock"


def held_gpus(indexes):
    """GPU indexes whose lock is already held. Caller must hold the admit lock."""
    held = []
    for gpu in indexes:
        path = LOCK_DIR / f"gpu{gpu}.lock"
        handle = open(path, "a+")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            held.append(gpu)
        else:
            fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()
    return held


def occupied_gpus(indexes):
    occupied = set()
    for gpu in indexes:
        text = smi("-i", str(gpu), "--query-compute-apps=pid", "--format=csv,noheader")
        if app_pids(text):
            occupied.add(gpu)
    return occupied


def main():
    cmd = sys.argv[1:]
    wait = cmd[:1] == ["--wait"]
    cmd = cmd[1:] if wait else cmd
    if not cmd:
        sys.exit(__doc__)
    requested = os.environ.get("REFRAME_GPU")
    requested = int(requested) if requested is not None else None
    log = lambda m: print(f"[gpu] {time.strftime('%F %T')} {m}", file=sys.stderr, flush=True)

    admit_lock = open(_locks(), "a+")
    gpu_lock = None
    try:
        while True:
            fcntl.flock(admit_lock, fcntl.LOCK_EX)
            indexes = gpu_indexes(smi("--query-gpu=index", "--format=csv,noheader"))
            if not indexes:
                fcntl.flock(admit_lock, fcntl.LOCK_UN)
                log("refused: nvidia-smi listed no GPUs")
                return 75
            held = held_gpus(indexes)
            occupied = occupied_gpus(indexes)
            gpu = choose(indexes, held, occupied, requested)
            if gpu is None:
                reason = "no empty GPU"
            else:
                reason = admit(gpu, held, gpu in occupied)
            if reason == "ok":
                gpu_lock = open(LOCK_DIR / f"gpu{gpu}.lock", "a+")
                fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                # Recheck under both locks, immediately before the process starts.
                if app_pids(smi("-i", str(gpu), "--query-compute-apps=pid", "--format=csv,noheader")):
                    fcntl.flock(gpu_lock, fcntl.LOCK_UN)
                    gpu_lock.close()
                    gpu_lock = None
                    reason = "occupied"
                else:
                    fcntl.flock(admit_lock, fcntl.LOCK_UN)
                    break
            fcntl.flock(admit_lock, fcntl.LOCK_UN)
            if not wait:
                log(f"refused: {reason} (held={held}, occupied={sorted(occupied)}, requested={requested})")
                return 75
            log(f"queued: {reason}")
            time.sleep(20)
    except Exception:
        if gpu_lock is not None:
            fcntl.flock(gpu_lock, fcntl.LOCK_UN)
        raise

    log(f"starting on GPU {gpu}, {len(held)} other REFRAME GPU job(s)")
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu))
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    job = subprocess.Popen(cmd, env=env)
    try:
        code = job.wait()
    except KeyboardInterrupt:
        job.send_signal(signal.SIGTERM)
        try:
            job.wait(30)
        except subprocess.TimeoutExpired:
            job.kill()
            job.wait()
        code = 143
    finally:
        fcntl.flock(gpu_lock, fcntl.LOCK_UN)
        gpu_lock.close()
    log(f"finished rc={code} gpu={gpu}")
    return code


if __name__ == "__main__":
    sys.exit(main() or 0)
