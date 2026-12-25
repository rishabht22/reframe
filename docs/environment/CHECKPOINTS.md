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

## Added on 25 December 2026 for phase three

Downloaded with `python scripts/fetch_checkpoints.py --all`, which checks size and SHA-256. All come from the public DPPO release and are used with their EMA weights and 8 DDIM steps, like the policies above.
The locomotion policies use ReLU in their residual blocks, the manipulation policies Mish (read from the release configs; with Mish the locomotion policies fall over at once).

| name | task | epoch | observation, action, chunk | network | max steps | Drive id | size | SHA-256 |
|---|---|---|---|---|---|---|---|---|
| `can_mh_h1` | can | 8000 | 23, 7, 1 | MLP 512x3 | 300 | 1pEs1cK1x5obAtJA9pFSN1CWG79gNhH24 | 4441698 | `71ae98667f9681a2b48b27dace9c55973fac4acb01785d8f839bc8fff16ea3b6` |
| `can_ph_h1` | can | 5000 | 23, 7, 1 | MLP 512x3 | 300 | 1Ze86hw2E0jJinn3Vx683JQ10Gq5FIJad | 4441698 | `1bb0372265658d2d2d2c463636cab87130db03c591db5502583481e8858439a0` |
| `square_mh_h1` | square | 8000 | 23, 7, 1 | MLP 1024x3 | 400 | 1ks1PnUBvFVWPnpGnYL8_eIfLNeGZbv1p | 18110370 | `aa6c0500f65a7d37007c26a6d698fcca3367b07f85dbfa00333eeb4d645c3d80` |
| `square_ph_h1` | square | 5000 | 23, 7, 1 | MLP 1024x3 | 400 | 1_Jnz14ySxqbtZa9IIEWkXqy5_-EwJLBw | 18110370 | `31a2cf7626cd8cc92c0b48d7ffc66926f39cbadef4717b74a7be2e8d4202babc` |
| `transport_mlp` | transport | 8000 | 59, 14, 8 | MLP 1024x3 | 800 | 1240FmcDPg_VyXReEtePjBN4MML-OT21C | 19425707 | `141e0178b2b31d4c0fce505f0e62ab3e59efe7e924ff3d492a9f59ea2afb7485` |
| `lift_unet` | lift | 8000 | 19, 7, 4 | U-Net 40 | 300 | 1T-NGgBmT-UmcVWADygXj873IyWLewvsU | 5300623 | `8cd052c3c98553ec227bc2156be3af0cdb6144bd75ae60a93d79591441a360c0` |
| `can_unet` | can | 8000 | 23, 7, 4 | U-Net 40 | 300 | 1s346KCe2aar_tXX7u8rzjRF3kpwVpH5c | 5331343 | `365b3d84a27e841f27b50d2ae304b234514ae31970e056f777d668f27f7de4df` |
| `square_unet` | square | 8000 | 23, 7, 4 | U-Net 64 | 400 | 11IEgQe0LFI23hn1Cwf6Z_YfJdDilVc0z | 13100111 | `ae2f31de0f5be4fee92690eb4a4020a86041b9dd7f5dced5fe3e48f9f59944d3` |
| `transport_unet` | transport | 8000 | 59, 14, 16 (8 executed) | U-Net 64 | 800 | 1MNGT8j9x1uudugGUcia-xwP_7f7xVY4K | 13567567 | `4637f59a86ecf8c8c647107700e09a283b226f560ecf41ad379d5cd15937d966` |
| `hopper` | hopper | 3000 | 11, 3, 4 | MLP 512x3 | 1000 | 1uV3beg2YuBRh11t7jnRsyd_M9bsFGOkA | 4442859 | `9a5839d3d172d1e24b5bed0831d49bb3116a7e62fafa223c57c322f4bc7e9121` |
| `walker2d` | walker2d | 3000 | 17, 6, 4 | MLP 512x3 | 1000 | 1StopetttozWba4l9u0VT_JW1rYe6kJx2 | 4565995 | `1a650d5d882c78cfef1d753c532c0bdbced054738b0076efe6ce29d088681fa0` |
| `halfcheetah` | halfcheetah | 3000 | 17, 6, 4 | MLP 512x3 | 1000 | 1o9ryyeZQAsaB4ffUTCJkIaGCi0frL3G4 | 4565995 | `ec1169d29e2d0e006f0c2477ee8bc976b2f9b04b2c209df5bce9f36dd42596b8` |

| normalisation file | Drive id | size | SHA-256 |
|---|---|---|---|
| `dppo_drive/norm_transport/normalization.npz` | 1EmC80gIgLoqQ8kRPH5r0mDVqX6NqHO3p | 2186 | `f6b893bdee28ab798c1d4293d7de565db61680c57d8909d5c046771a027e5296` |
| `dppo_drive/norm_can_ph/normalization.npz` | 1y04FAEXgK6UlZuDiQzTumS9lz-Ufn47B | 1133 | `fb81411e83124a3072efaba223d23428f8c692a8f4f2699f2156aef8d8605473` |
| `dppo_drive/norm_square_ph/normalization.npz` | 1_75UM0frCZVtcROgfWsdJ0FstToZd1b5 | 1136 | `b6a2bedc7cd4bc40129c51e531eec12f948339472b4f04e1d00fedf34bf2f4a3` |
| `dppo_drive/gym/hopper.npz` | 1HHZ2X6r5io6hjG-MHVFFoPMJV2fJ3lis | 1130 | `d05b2943bc39772f7f770dfc0a4df2a9f205cb1e05ae74b585cd0dd382a0742e` |
| `dppo_drive/gym/walker2d.npz` | 1NSX7t3DFKaBj5HNpv91Oo5h6oXTk0zoo | 1202 | `7d103b793b591081947fca807ae13c2752bd6964621374101f5a89a19346ae16` |
| `dppo_drive/gym/halfcheetah.npz` | 1LlwCMfy1b5e8jSx99CV3lWhcrQWrI2Jm | 1202 | `1bc71a75b5cde71bb699cdbb4d169de9309a714b87c08bf88bd9c6c10a963e2a` |
