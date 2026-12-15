# Sign reward, product reward, and noise

Registered before the run. Config: `configs/phase2/p2f_family_v1.json`.

The directional scan has been scored on the mixed reward only, at unit noise. This run adds three cells.

- S8: aligned sign reward `sign(a2) a0` at D=8. Mean update-40 return at least 4.5. The exact step-map return is 5.657 and the best linear axis finishes at 3.9997.
- S8r: the same reward after a dense rotation. Mean return at least 4.0.
- N4: rotated mixed reward, noise standard deviation 4, D=8. Mean return at least 6.0.

The product reward `a0 a2` is recorded at D=8, including update 5 and update 40, and is not scored. A first-order gain there need not survive 40 steps. The D=16 noise-4 cell is recorded and not scored. Seeds 130–134.
