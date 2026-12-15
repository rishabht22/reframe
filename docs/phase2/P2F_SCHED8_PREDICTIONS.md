# P2-F schedule on the D=8 fixed pool

Registered before the run. Config: `configs/phase2/p2f_sched8_v1.json`. It uses the second GPU while `p2f_d28_v1` holds the first.

The aligned layer on a fixed 128 by 256 pool with unit noise finishes at mean return 7.590. On fresh batches of 4096, the four-layer schedule is not told the coordinates, and the highest of five source energies finishes at 7.842. This run combines those two changes and nothing else: the schedule, the fixed pool, unit noise, D=8.

Seeds 55–59. S8 keeps the seed with the highest held-out source energy and requires its update-40 return to be at least 6.5. A miss is kept. The D=28 schedule is a separate run and is not used to set this bar.
