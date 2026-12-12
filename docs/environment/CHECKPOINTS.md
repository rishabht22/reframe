# Released checkpoints and normalisation files

All files live outside the repository under `/ICONAS/users/rishabh/reframe/checkpoints/` (never committed).
Downloaded with `gdown` 6.5.2 on 2026-12-12; loaded with `torch.load(weights_only=True)` (this worked for every
file, no loosening was needed). Training epoch = the `epoch` entry stored in the checkpoint. Each file holds an
`ema` and a `model` state dict (both 12 keys for MLP-512, 16 for Square); the DSRL/DPPO-finetune loaders use the
EMA weights, the original DPPO `DiffusionEval` loads `model`. Our adapter defaults to `ema` and can load either.

Architecture / sampler per checkpoint (read from the DSRL configs `external/dsrl/cfg/robomimic/*.yaml` and DPPO eval
configs, and cross-checked against the tensor shapes in the files): `DiffusionMLP`, residual style, cond_steps=1,
horizon H=4, da=7 so D=28, denoised_clip_value 1.0, randn_clip_value 3 (irrelevant at eta=0), no final action clip.

| name (registry key) | task | source | epoch | training denoising steps | net | obs_dim | max low-level steps | size (bytes) | SHA-256 |
|---|---|---|---|---|---|---|---|---|---|
| `lift_dppo_e5000` | Lift | DSRL Drive `robomimic-pretrain/lift/lift_pre_diffusion_mlp_ta4_td20/2024-06-28_14-47-58/checkpoint/state_5000.pt` (id 1XlPpZML37vB6czsJnuGG-do_M8w44F09); byte-identical to DPPO `state_5000.pt` (id 1Ngr-DNxoB9XNCZ2O-NF5p60NzmYlzmWG) | 5000 | 20 | time 16, MLP 512x3, res | 19 | 300 | 4597035 | `019af475a958577d51fb59350598740606404832fabbc92745473e3dd414efd1` |
| `lift_dppo_e8000` | Lift | DPPO `.../lift_pre_diffusion_mlp_ta4_td20/2024-06-28_14-47-58/checkpoint/state_8000.pt` (id 1IyXa6CEXO16mmCCHgNfFTnmvAhA3PVxQ) | 8000 | 20 | same | 19 | 300 | 4597035 | `5feb20188cdbe58f1e033c65daea2a58a3a9a0b7a919d2518b661616173c0d39` |
| `can_dppo_e5000` | Can | DSRL Drive `.../can_pre_diffusion_mlp_ta4_td20/2024-06-28_13-29-54/checkpoint/state_5000.pt` (id 1nCeNC3SzJHoIx3Rt6Ui0kFuysA8b7ybm); byte-identical to DPPO `state_5000.pt` (id 1L1ZLD1u1Y1YJmRLGzScXbQ02wGS-_cWo) | 5000 | 20 | time 16, MLP 512x3, res | 23 | 300 | 4613419 | `61851045e6b516807826e3bda4270c9e4a086023f2dd85af00eadb59d9b98a1b` |
| `can_dppo_e8000` | Can | DPPO `.../can_pre_diffusion_mlp_ta4_td20/2024-06-28_13-29-54/checkpoint/state_8000.pt` (id 1_3-QcDrWCH6cPRPLuVnYQt25ymvBYHgn) | 8000 | 20 | same | 23 | 300 | 4613419 | `f2960563eb8260d4432bae2d276bf60d2dd01978975408b5b1fb7c24e187c37b` |
| `square_dppo_td20_e8000` | Square | DPPO `.../square_pre_diffusion_mlp_ta4_td20/2024-07-10_01-46-16/checkpoint/state_8000.pt` (id 1lP9mNe2AxMigfOywcaHOOR7FxQ-KR_Ee) | 8000 | **20** | time 32, MLP 1024x3, cond_mlp [512, 64], res | 23 | 400 | 18454123 | `368ce587294896b224eb549ba5f3a41cde3ebd249a1f6625eadd6926695c14b1` |
| `square_dsrl_td100_e3000` | Square | DSRL Drive `.../square_pre_diffusion_mlp_ta4_td100_ddim-100steps/2025-04-11_19-13-26_44/checkpoint/state_3000.pt` (id 1ELIyYgqlXabq5Mx3qAHT0PSnsVx_xjTk) | 3000 | **100** | same as above | 23 | 400 | 18454562 | `e4b391aedc33e8a94bb5cbe25fc737159b64963f51bec22c5e3e104dc1e32373` |

Differences from the expected setup (checked against the files, not assumed):
* Square episodes are limited to **400** low-level steps (Lift and Can: 300).
* The DSRL Square checkpoint was trained with **100** denoising steps (`td100`), the DPPO Square one with 20. Both
  Lift/Can use 20. The DDIM sub-schedule is `t = arange(8) * (T // 8)` reversed, so for T=20 the *highest* timestep
  used is 14 (`ratio=2`), and for T=100 it is 84 (`ratio=12`); this quirk of the released code is reproduced.
* DPPO eval configs sample with 10 DDIM steps, the DSRL configs with 8. The adapter takes `ddim_steps`; 8 is the default
  and results at 10 are reported in `runs/base_eval/*_ddim10`.
* Lift obs_dim is 19 (cube pos/quat only), Can/Square 23.
* Released DSRL has no second Can/Lift epoch; DPPO supplies epoch 8000 for Lift and Can and only epoch 8000 for Square.
  The DSRL-folder Can/Lift 5000 files are byte-identical to the DPPO ones and were evaluated once.

## Normalisation files (`obs_min/obs_max/action_min/action_max`)

| task | file | source | size | SHA-256 |
|---|---|---|---|---|
| Lift | `dsrl_drive/robomimic/lift/normalization.npz` = `dppo_drive/norm_lift/normalization.npz` | DSRL id 1aHe9JH4U1TMoWypCOsffV4pSbqiSZBy5 / DPPO id 1d3WjwRds-7I5bBFpZuY27OT9ycb8r_QM | 1434 | `efb4f8faf17849b24ffc6a9e375370a7429346d92fc28494680623e77298984c` |
| Can | `dsrl_drive/robomimic/can/normalization.npz` = `dppo_drive/norm_can/normalization.npz` | DSRL id 1JTlUVNEBbQZRYsgP0oudMNcpT_hRf-sz / DPPO id 14FxHk9zQ-5ulAO26a6xrdvc-gRkL36FR | 1498 | `a4bb04c498625bfad0ee6faae21674c0a06879cd9f9614bbd2da41a7d0dc1c1a` |
| Square | `dsrl_drive/robomimic/square/normalization.npz` = `dppo_drive/norm_square/normalization.npz` | DSRL id 11FU3rRlXotAzNiFy_jWltHS6ZSDm2JMr / DPPO id 1FFMqWVv0145OJjbA_iglkWywmdK22Za- | 1498 | `68ec0abfd989d5f0121f0e9a1dd074b49f859c167ff941c70d2eff8006074ff3` |

DSRL folder: https://drive.google.com/drive/folders/1kzC49RRFOE7aTnJh_7OvJ1K5XaDmtuh1 (also contains Gym and Transport
files and `train.npz` offline data, downloaded but unused). DPPO files: individual links in
`external/dppo/script/download_url.py`. Transport/gym checkpoints in the DSRL folder are not used by REFRAME.
Offline datasets `train.npz` hashes (not used): can c999e8d1..., lift a20420eb..., square 443665cd....
