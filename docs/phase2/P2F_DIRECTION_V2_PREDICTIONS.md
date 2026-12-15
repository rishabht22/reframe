# Longer local search after a partial rotated recovery

Registered after `p2f_direction_v1b` and before this run. That run missed R16 and R28. Its rotated validation scores averaged about 0.75 at D=16 and 0.61 at D=28. The population score is 1. The returns were above the identity and below the bar of 7.0. Those numbers stand.

This run keeps the same sample, noise, and acceptance rule. It lengthens the local search: 40 rounds, 64 tangent probes, step 0.35 and then 0.08. Seeds are 120–124, not the seeds already scored. Only the rotated mixed reward at D=16 and D=28 is run.

R16 and R28 require mean update-40 return at least 7.0. A miss means the longer search still does not finish the climb. It is not a reason to edit v1b.
