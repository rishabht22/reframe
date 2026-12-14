# Schedule selection at batch 256, fixed before the run

Study `p2d_select_b256_v1`. Same D=6 sign reward, four-layer schedule, and selection rule as `p2d_select_v1`. The batch is 256 instead of 4096. Seeds are 40–44.

At batch 4096 the selected map returned 5.141. At batch 256, on the aligned D=3 sign reward with noise standard deviation 4, the mean update-40 return was 3.909. This run has no added noise and a random schedule, so it is not the same cell. The pre-registered bar is lower: the selected map’s update-40 return must exceed 3.5. Beating the linear axis at 4.0005 is reported and is not required. R0 again checks the axis itself.
