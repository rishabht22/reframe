# Validation-only direction scan on Can and Square

Registered before the run. Config: `configs/phase2/p2f_validation_direction_v1.json`.

The files are the saved validation arrays from the linear studies. No test split is read. The acceptance rule is a 15% gain in held-out plug-in energy, because the synthetic absolute margin of 0.25 is larger than the energies on these policies.

NONE: neither the source column nor the success column, on Can e8000 or on Square, accepts a direction. The prediction comes from the earlier finding that shared second-order energy was not established on the Can probe. A pass means this sign-reflection family finds nothing to keep. A miss means some column clears 15% inside the validation split, which is not by itself a robot learning result.
