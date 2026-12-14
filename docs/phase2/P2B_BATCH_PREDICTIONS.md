# Batch-size sweep, fixed before the run

Study `p2b_batch_v1`. Advantage noise has standard deviation 4. Batches are 64, 256, 1024, and 4096. Seeds are 20–24. Steps stay at 2000.

At batch 4096 and this noise level, `p2b_noise_v1` finished at mean return 4.929. K4096 requires the new seeds to stay above 4.2. The smaller batches are a measurement. A smaller batch makes the cross-fitted energy noisier and also makes the identity stationary point easier to leave, so the final return is not ordered in advance.
