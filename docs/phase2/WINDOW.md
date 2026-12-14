# Extended research window

Start: 2026-12-14 02:48 PST. Minimum window: 8 hours, through 10:48 PST. The scientific work was unfinished at 14:06 PST, so the window continues. Elapsed at the Square audit: about 11 hours 18 minutes. This file is the clock. Do not treat a finished run as the end of the window.

## Done since the start

- P2-A through P2-D bandit measurements, including the missed product prediction, the 400-step miss, the 2000-step recovery, sibling transfer, the linear-reward failure, noise, batch size, the tanh readout, D=6 layout, and source-energy selection at batches 4096 and 256.
- Square probe freeze, one test read, and 12 matched-KL runs. D-043. Predictions 3 and 5 missed. Curves are flat.

## Backlog, in order

1. Tracker `p2seq_track_v1` finished 10/11. L40 missed. Recorded in `docs/results/p2seq_track.md`.
2. A high-dimensional noisy fit aimed at the failure mode in `docs/results/fit_failure_result.md`, on new data.
3. Experiment A, D = 28, shared angle networks, from its existing registration.
4. Reviewer pass after those measurements.

## Reviewer objections still open

- The positive geometry is a 3D bandit and a 16-step leaky tracker. Robot policies are open. The Can map remains at −9.7%. Square linear steering does not move success in 100,000 steps. On the tracker, full-space identity catches the step map by update 40.
- Five seeds and one pair-rotation architecture on the bandit.
- Accessible energy misses the update-40 product curve and does not order Can e8000 or Square learning curves.
- Positive transfer is the sibling reward, which the same step map linearizes. Transfer onto a linear reward failed.
- The 2000-step fit was registered after seeing that 400 steps were still climbing. It is a follow-up, not a replacement of the 400-step miss.

## Compute

At 14:06 PST no REFRAME heavy job was running. GPU 4 had another user's process (about 15 GB, 85%). Recheck `nvidia-smi` before a launch. One GPU until a `#server` notice exists. `scripts/run_gpu3.py` still accepts only GPU 2 or 3.
