# Active goal

Set 2026-12-22 by the owner. Specification: `REFRAME_REDESIGN.md`. State and next action: `CONTINUE.md`.

## Objective

Produce an original, honest and reproducible experimental paper on this question:

> How can a pretrained diffusion policy for robot manipulation be adapted efficiently to a new objective without retraining it?

The paper makes one contribution, tested on Can and Square in simulation against strong baselines, and written so that the
owner can explain and defend all of it. The working question is whether a few steering directions should go to the gripper
or to the arm (`RESEARCH_PLAN.md`, section 2). It replaced phase-conditioned steering after experiment B1 (D-049). The learner gate (G2)
was passed and the literature check is finished.

## Fixed constraints

- All computation runs on the CPUs of the cloud container (owner, 2026-12-22: "all on cpu"). No paid compute.
- The first phase's results stay as they are, including the negative ones.
- A positive result is not required. A complete and honest investigation is.

## Done when

All 18 criteria of `REFRAME_REDESIGN.md`, section 21, hold. Status is tracked in `PROGRESS.md`.

## Phase three (set 2026-12-25 by the owner)

The owner asked for a more significant idea and for results, rigor and writing at the level of an ICML paper, with full control over the project (D-055). The rules above stay in force. The question is now:

> How much of a frozen policy's success can be changed through its noise, and can we tell from recordings, before any training, which controller will change it?

Done when the confirmatory protocol has been run and reported as registered, whatever it shows, and the paper is rewritten around it (`CONTINUE.md`).

