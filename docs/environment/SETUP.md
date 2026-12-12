# Environment setup (conda env `reframe`, Python 3.11.18)

Python 3.11 works; no `reframe-sim` env was needed. Everything runs CPU-only for simulation and inference (a small
GPU decode benchmark is optional and only goes through `scripts/run_gpu3.py`). Caches/downloads live under
`/ICONAS/users/rishabh/reframe/{cache,checkpoints,data,logs,runs}`.

## Pinned stack (full list: `environment/requirements.lock.txt`)
| package | version | evidence |
|---|---|---|
| torch | 2.4.0 (cu121 wheel, CUDA-capable, runs on CPU) | `torch==2.4.0` in `dppo-dsrl/pyproject.toml` |
| numpy | 1.26.4 | last 1.x; robosuite 1.4.1 / numba 0.60 / torch 2.4 all accept it. opencv/numba installs tried to pull numpy 2.0.2, which was undone |
| robosuite | 1.4.1 (PyPI wheel, `--no-deps`) | DPPO pins `robosuite@v1.4.1`; released `env_meta/*.json` say `env_version: 1.4.1` |
| mujoco | 3.1.6 (primary) | `mujoco==3.1.6` is the version pinned by DPPO's kitchen extra; robosuite 1.4.1 only requires `>=2.3.0`. A sensitivity run with mujoco 2.3.7 is reported in `runs/base_eval/can_dppo_e5000_ddim8_mj237` |
| robomimic | 0.5.0 from `external/robomimic` (d309eae), `--no-deps` | the DSRL pin `robomimic==0.3.0` imports `mujoco_py` at module level, which does not exist for Python 3.11 / mujoco bindings. 0.5.0 works with robosuite 1.4.1. **reframe itself does not import robomimic**; it is used only by a parity test (`tests/envs/test_env.py::test_matches_robomimic_wrapper`) |
| scipy 1.13.1, matplotlib 3.11.2, pytest, pyyaml, gdown 6.5.2, einops, hydra-core/omegaconf (only so the reference DPPO classes load in the parity test), numba 0.60, opencv-python-headless 4.10.0.84 | see lock file | |

`pip check` still lists robosuite's `opencv-python`, `pynput` and robomimic's `egl-probe`, `imageio-ffmpeg`,
`torchvision` as missing: they are for rendering/devices/image policies and are intentionally absent
(`opencv-python-headless` and `pynput` provide what robosuite imports).

## Install order used
```
export PIP_CACHE_DIR=/ICONAS/users/rishabh/reframe/cache/pip TMPDIR=/ICONAS/users/rishabh/reframe/cache/tmp
pip install numpy==1.26.4 "scipy<1.14" matplotlib pytest pyyaml torch==2.4.0
pip install --no-deps robosuite==1.4.1 mujoco==3.1.6
pip install --no-deps /ICONAS/users/rishabh/reframe/external/robomimic
pip install "numba<0.61" Pillow opencv-python-headless==4.10.0.84 termcolor h5py psutil tqdm imageio \
            tensorboard tensorboardX einops omegaconf==2.3.0 hydra-core==1.3.2 gdown pyopengl etils glfw pynput
pip install -e /home/rishabh/reframe --no-deps
```
Run with `OMP_NUM_THREADS<=8 MKL_NUM_THREADS<=8`, `CUDA_VISIBLE_DEVICES=""`. Do **not** export `MUJOCO_GL=egl`
(not needed, pulls in OpenGL). robosuite prints a harmless "No private macro file" warning.

## Reference sources
`external/dppo` (original DPPO), `external/dppo-dsrl` (clone of https://github.com/ajwagen/dppo-dsrl @ 86ce518, the
DSRL fork the `dsrl` repo uses as submodule), `external/stable-baselines3-dsrl` (clone, not needed so far).
`reframe` has no runtime dependency on any of them; the generator parity tests import them only for comparison.

## Facts that matter for later stages
* Generator: see `reframe/generators/diffusion_mlp.py` docstring. The initial noise `x` is used exactly as given;
  `randn_clip_value` (3) clips only the per-step DDIM noise term, which is multiplied by sigma=0 at eta=0, so
  **the N(0, I) prior is never clipped or rescaled** in the released eval/DSRL path. (DSRL's learned-noise actor is
  separately bounded by `action_magnitude` 1.5 in its own wrapper; that is not part of the native-noise path.)
* Environment determinism: robosuite draws placement randomness (and, for Lift only, the cube size at construction)
  from the *global* numpy RNG. `RobomimicLowdimEnv.reset(seed)` seeds numpy/python RNGs; `model_seed` fixes the Lift
  cube size. Can/Square have no construction-time random model parameters (verified by comparing all float model arrays
  for three global seeds). One process should own one env (global RNG).
* Snapshot restore is bit-exact vs the live continuation (tests/envs/test_snapshot*.py), also when restored into a different env instance of the same task/model_seed and after pickling. What is
  captured: MjData array fields incl. derived buffers and `qacc_warmstart`, controller + gripper Python state,
  observable caches, env/wrapper counters, numpy and `random` RNG. Not restorable through the Python API: `ncon`,
  `contact`, `efc_*` and island arrays, which MuJoCo regenerates in the next `forward`; do not read contacts between
  `restore_snapshot` and the next step.
* Success protocol: released DPPO eval never terminates on success and counts a success when some chunk has reward at
  all 4 steps; our env can terminate on success (`terminate_on_success=True`), `scripts/eval_base.py` reproduces the
  released protocol (no early termination) and reports both `success_any` and `success_dppo`.
