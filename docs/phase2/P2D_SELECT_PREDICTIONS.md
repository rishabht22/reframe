# Schedule selection, fixed before the run

Study `p2d_select_v1`. Same D=6 sign reward and four-layer schedule as `p2d_layout_v1`. New seeds 35–39.

In the finished run, seeds 30–32 reached update-40 returns 4.366, 5.217, and 4.918. Seeds 33 and 34 reached 0.834 and 1.795. The mean, 3.426, was below the linear axis at 4.0005. That split is unchanged.

This run trains five fresh schedules and keeps the one with the largest held-out source energy. S1 requires that selected map’s update-40 return to exceed 4.2. R0 again checks that the exact linear axis finishes between 3.9 and 4.1. The other four seeds are reported and are not required to pass.
