#!/usr/bin/env python3
"""The only permitted way to start a GPU job in this project (DECISIONS.md D-014, D-027).

GPU 3 by default, or GPU 2 with REFRAME_GPU=2; no other GPU, and one job at a time over both.
The GPUs are shared with other users whose work has priority. Alone on the GPU we run uncapped. When anyone else is on it, our compute share
is held near MAX_OURS by duty cycling (SIGSTOP/SIGCONT), we pause when the GPU gets busy and
resume when there is room, and we stop if memory gets tight. This limits our impact; it cannot
guarantee zero impact. By default we do not START while anyone else is on the GPU, even if their
job is idle; REFRAME_GPU_ALLOW_SHARED=1 lifts that (needs the owner's go-ahead, D-015). Environment overrides can only make the limits stricter.

Usage: scripts/run_gpu3.py [--wait] <command> [args...]
  --wait  queue behind our other job, or until the GPU has room, instead of refusing
Exit codes: the job's own; 75 = refused to start; 76 = stopped by the watchdog.
"""
import fcntl, os, signal, subprocess, sys, threading, time

GPU = os.environ.get("REFRAME_GPU", "3")
if GPU not in ("2", "3"):
    sys.exit("REFRAME_GPU must be 2 or 3 (DECISIONS.md D-027)")
env = lambda name, limit: min(float(os.environ.get(name, limit)), limit)
MAX_MB = env("REFRAME_GPU_MAX_MB", 4096)        # stop our job above this when the GPU is shared
MAX_TOTAL = env("REFRAME_GPU_MAX_UTIL", 85)     # pause when ours + others reaches this (%)
MAX_OURS = env("REFRAME_GPU_MAX_OURS", 25)      # our compute share when the GPU is shared (%)
MAX_OTHERS = env("REFRAME_GPU_MAX_OTHERS", 65)  # pause / do not start when others reach this (%)
RESUME_OTHERS = MAX_OTHERS - 10                 # resume below this (%)
MIN_FREE_MB, KEEP_FREE_MB = 10240, 6144         # free memory at launch / always left for others


def smi(*a):
    return subprocess.run(["nvidia-smi", *a], capture_output=True, text=True, timeout=60, check=True).stdout


def free_mb():
    return float(smi("-i", GPU, "--query-gpu=memory.free", "--format=csv,noheader,nounits"))


class Governor(threading.Thread):
    """Runs our process group for `duty` of every PERIOD seconds (0 = paused, 1 = full speed)."""
    PERIOD = 0.5

    def __init__(self, send):
        super().__init__(daemon=True)
        self.send, self.duty, self.done = send, 1.0, threading.Event()

    def run(self):
        while not self.done.is_set():
            d = self.duty
            if d > 0:
                self.send(signal.SIGCONT)
                self.done.wait(self.PERIOD * d)
            if d < 1 and not self.done.is_set():
                self.send(signal.SIGSTOP)
                self.done.wait(self.PERIOD * (1 - d))
        self.send(signal.SIGCONT)

    def finish(self):
        self.done.set()
        self.join()


def sample(pgid, n=4):
    """Over n seconds -> (our compute %, others' compute %, our MiB, is anyone else on the GPU)."""
    ours = others = mb = 0.0
    shared = False
    for line in smi("pmon", "-i", GPU, "-c", str(n), "-s", "um").splitlines():
        f = line.split()
        if line.startswith("#") or len(f) < 10 or not f[1].isdigit():
            continue
        num = lambda s: float(s) if s.replace(".", "").isdigit() else 0.0
        try:
            mine = pgid is not None and os.getpgid(int(f[1])) == pgid
        except ProcessLookupError:
            continue
        if mine:
            ours += num(f[3]) / n
            mb = max(mb, num(f[9]))
        else:
            others += num(f[3]) / n
            shared = True
    return ours, others, mb, shared


def main():
    cmd = sys.argv[1:]
    wait = cmd[:1] == ["--wait"]
    cmd = cmd[1:] if wait else cmd
    if not cmd:
        sys.exit(__doc__)
    log = lambda m: print(f"[gpu{GPU}] {time.strftime('%F %T')} {m}", file=sys.stderr, flush=True)
    lock = open(f"/tmp/reframe-gpu3-{os.getuid()}.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
    except BlockingIOError:
        log("refused: another REFRAME GPU job is running")
        return 75
    told = False
    while True:
        _, others, _, shared = sample(None, 10)
        shared = shared and "REFRAME_GPU_ALLOW_SHARED" not in os.environ
        free = free_mb()
        if free >= MIN_FREE_MB and others < MAX_OTHERS and not shared:
            break
        if not wait:
            who = "someone else is on the GPU, " if shared else ""
            log(f"refused: {who}others use {others:.0f}% compute, {free:.0f} MiB free")
            return 75
        if not told:
            log(f"queued: others use {others:.0f}% compute, {free:.0f} MiB free")
            told = True
        time.sleep(20)
    log(f"preflight: others use {others:.0f}% compute, {free:.0f} MiB free")

    e = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=GPU)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        e.setdefault(k, "4")
    job = subprocess.Popen(cmd, env=e, start_new_session=True, preexec_fn=lambda: os.nice(10))

    def send(sig):
        try:
            os.killpg(job.pid, sig)
        except ProcessLookupError:
            pass

    gov = Governor(send)
    gov.start()

    def stop():
        gov.finish()   # leaves the job running, so it can exit cleanly
        send(signal.SIGTERM)
        try:
            job.wait(30)
        except subprocess.TimeoutExpired:
            pass
        send(signal.SIGKILL); job.wait()

    def on_signal(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_signal)
    paused, paused_s, t0 = None, 0.0, time.time()
    try:
        while job.poll() is None:
            ours, others, mb, shared = sample(job.pid)
            shared = shared or "REFRAME_GPU_ASSUME_SHARED" in os.environ   # for testing the cap
            free = free_mb()
            if shared and (mb > MAX_MB or (mb > 0 and free < KEEP_FREE_MB)):
                log(f"stopping our job: it uses {mb:.0f} MiB, {free:.0f} MiB free")
                stop()
                return 76
            if paused is None:
                if shared and (others >= MAX_OTHERS or ours + others >= MAX_TOTAL):
                    gov.duty, paused = 0.0, time.time()
                    log(f"paused: ours {ours:.0f}%, others {others:.0f}%")
                elif shared and ours > 0:
                    gov.duty = min(1.0, max(0.05, gov.duty * MAX_OURS / ours))
                elif not shared:
                    gov.duty = 1.0
            elif time.time() - paused >= 15 and others < RESUME_OTHERS:
                paused_s += time.time() - paused
                gov.duty, paused = (0.25 if shared else 1.0), None
                log(f"resumed: others {others:.0f}%")
            if "REFRAME_GPU_VERBOSE" in os.environ:
                log(f"ours {ours:.0f}% others {others:.0f}% mem {mb:.0f} MiB duty {gov.duty:.2f}")
            try:
                job.wait(3)
            except subprocess.TimeoutExpired:
                pass
    except KeyboardInterrupt:
        log("interrupted, stopping our job"); stop()
        return 143
    except BaseException:
        stop()   # never leave an unsupervised job on a shared GPU
        raise
    gov.finish()
    log(f"finished rc={job.returncode} wall={time.time() - t0:.0f}s paused={paused_s:.0f}s")
    return job.returncode


if __name__ == "__main__":
    sys.exit(main())
