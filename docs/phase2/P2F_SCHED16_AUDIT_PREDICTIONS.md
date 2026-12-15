# Displacement of the D=16 schedule

Registered before the rerun. The original `p2f_sched16_v1` result stores returns and source energy, not weights. This rerun uses the same config values and seeds 70–74, with displacement and the state dict saved. It is a measurement, not a new scientific bar.

The original selected seed, 70, has source energy 0.862 and update-5 return 0.898. The identity population energy fraction on this reward is 1/2, and its update-5 return is 0.707. The rerun's question is how far the retrained map sits from the identity. Agreement of seed 70's update-40 return with 5.6567, within 0.05, is a reproducibility check. A miss means the retraining did not repeat the original path. It is not a reason to change the original result file.
