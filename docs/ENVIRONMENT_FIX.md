# Environment fixes

What was changed to make the inherited CaliPrior release run on this machine,
and why. Written during the takeover on 2026-11-11 (repo commit `4b141eb`,
branch `audit/baseline`). The how-to is in `docs/SETUP.md`; findings and their
classification are in `docs/AUDIT.md`; things that were actually run, including
the GPU-memory limits found, are in `docs/EXPERIMENT_LOG.md`.

The document has two parts. **Part A** is about the project's own environment and
applies to anyone reproducing it. **Part B** is specific to this machine and is kept
separate on purpose.

Evidence level (CLAUDE.md section 4): everything below marked **verified** was
checked by running code on this machine. Anything else says so.

**Machine:** Ubuntu 22.04, kernel 5.15, RTX 3070 (8 GB, sm_86), driver 560.35
(CUDA 12.6), system nvcc 11.8, gcc 11.4, Python 3.11 in both environments.

No research code, `setup.sh`, `configs/` or HI-SLAM2 source was modified.

---

## Part A. Project environment

### A1. Summary

| # | change | where | reason |
|---|---|---|---|
| 1 | `lietorch` Python package copied into `hislam2` | `~/miniconda3/envs/hislam2/.../site-packages/lietorch/` | docs only said to copy the `.so` files; `from hi2 import Hi2` failed without it |
| 2 | Omnidata checkpoints placed in `HI-SLAM2/pretrained_models/` | HI-SLAM2 checkout (gitignored `*.ckpt`) | `motion_filter.py` loads them at the first frame; never mentioned in this repo's docs |
| 3 | `.venv` extended with torch, MapAnything, transformers, DA3 | `.venv` | `build_ma_cache.py` needs torch + CUDA + MapAnything; `.venv` had none |

### A2. Two environments, not one

`.venv` is not CPU-only: the cache builders run the depth models on the GPU. It uses
torch 2.5.1 (cu118) with numpy 2, whereas `hislam2` uses torch 2.1.2 with numpy 1.26.
They cannot be merged: MapAnything's dependencies need numpy 2, which torch 2.1.2 does
not support, and `hislam2`'s compiled extensions (`droid_backends`,
`lietorch_backends`) are tied to torch 2.1.2.

`.venv` was created from the conda `hislam2` interpreter (`pyvenv.cfg`) but is an
isolated environment with its own `site-packages`.

### A3. Version decisions for `.venv`

All verified by installing and importing in this environment.

#### torch 2.5.1+cu118, not 2.1.2

- MapAnything requires `rerun-sdk~=0.24.1`, which requires numpy >= 2.
- A real `pip install torch==2.1.2 numpy==1.26.4 <mapanything>` fails with
  `ResolutionImpossible`. A `pip install --dry-run` of the same set *succeeded* and
  resolved numpy 2.4.6, which would have been broken at runtime. Dry runs are not
  evidence here.
- torch 2.5.1 supports numpy 2, has cu118 wheels (matches the system nvcc 11.8), and
  runs on the driver's CUDA 12.6.

#### numpy 2.4.6

Resolved by pip and verified with `torch.from_numpy(...).cuda()` and the MapAnything
model load.

#### torchaudio 2.5.1+cu118

`uniception` declares `torchaudio`; nothing imports it. pip resolved
`torchaudio 2.11.0`, which cannot load against torch 2.5.1
(`undefined symbol: aoti_torch_abi_version`). Pinned to the matching build.

#### transformers 4.57.6 (below 5), huggingface_hub 0.36.2

`transformers 5.22.2` printed "PyTorch >= 2.6 is required but found 2.5.1" and
disabled its torch backend, so DA-V2 would not have loaded even though `pip check`
passed. 4.x supports torch 2.5.1. This pins `huggingface_hub` below 1.0. MapAnything
loaded after the downgrade (re-tested in `.venv`).

#### opencv-python-headless 4.10.0.84 only

- MapAnything pins `opencv-python-headless==4.10.0.84`.
- The Depth-Anything-3 fork declares plain `opencv-python`; when installed, it
  overwrites `cv2` with 5.0.0.
- Fix: after installing the requirements, uninstall both OpenCV packages and install
  only the pinned headless build (two lines in `docs/SETUP.md` section 2).
- Consequence: `pip check` reports "depth-anything-3 requires opencv-python, which is
  not installed". Expected and harmless: the headless build provides `cv2`.
- A `pip install --dry-run -r requirements-analysis.txt` against the working `.venv`
  reports exactly one thing to install, `opencv-python 5.0.0.93`. A requirements file
  cannot mark one package as `--no-deps`, so the cleanup cannot be folded into it.

#### mapanything @ `3d10cf7` (v1.1.4)

Not on PyPI. Pinned to the upstream HEAD of 2026-08-07, the version verified here.
**UNKNOWN:** which MapAnything version the previous project used. The inherited docs
give only the model id `facebook/map-anything-apache`. Caches built here may differ
from the inherited ones for that reason alone.

#### depth-anything-3 @ `b9db148` (Nik-V9 fork) + addict

- The official ByteDance repo requires `numpy<2`, which conflicts with MapAnything.
  The fork is the one MapAnything's own `depth-anything-3` extra points at.
- The fork imports `addict` without declaring it, so `pip check` is clean but
  `import depth_anything_3` fails. `addict==2.4.0` added.
- **Only the import was verified.** Loading `DA3METRIC-LARGE` weights was not tested.
- **UNKNOWN:** which DA3 build the previous project used.
- DA3 also installs `open3d`, `e3nn`, `moviepy` and others transitively; it warns that
  `gsplat` is needed for 3DGS rendering only, which the project does not use.

#### Verified result

With `.venv` as specified, `torch.__version__` is `2.5.1+cu118`,
`torch.cuda.is_available()` is `True`, `cv2.__version__` is `4.10.0`, and
`mapanything`, `depth_anything_3` and the `transformers` DA-V2 classes import. The
MapAnything weights load on the GPU (4.96 GB allocated).

### A4. Other observations

- `build_ma_cache.py --only X` still touches every EuRoC, TUM and KITTI sequence
  before filtering (`code/build_ma_cache.py:212-221`), so "minimal" runs need all
  datasets. Left as is by decision.
- The inherited docs call `.venv` "CPU-only" and the pipeline's `PY_CPU`; in fact the
  cache builders need CUDA.
- MapAnything downloads DINOv2 code from the GitHub `main` zipball into
  `~/.cache/torch/hub` at model-load time: an **unpinned runtime dependency**.
- The GPU-memory limits (8 GB is not enough for the cache build at the protocol chunk
  size, nor for HI-SLAM2's loop-closure step) are recorded in
  `docs/EXPERIMENT_LOG.md`.

---

## Part B. Machine-specific fixes

These apply only to this workstation. They are not part of the project's setup
instructions.

### B1. Summary

| # | change | where | reason |
|---|---|---|---|
| 4 | ROS 2 `setup.bash` no longer sourced globally | `~/.bashrc` (backup `~/.bashrc.bak-2026-11-11`) | it exports a python3.10 `PYTHONPATH` that leaks into every python 3.11 process |
| 5 | NTFS partition `D` mounted read-write, permanently | `/etc/fstab` (backup `/etc/fstab.bak-2026-11-11`) | datasets live on it |
| 6 | `~/GR_Hi_SLAM2_extension/datasets` symlink | home tree | convenient path to `/media/gao/D/Hi-SLAM2/datasets` |
| 7 | `outputs/` is a symlink to `D` | repo root (excluded in `.git/info/exclude`) | root disk was at 99%; caches are GBs |

### B2. ROS 2 leakage (MACHINE_SPECIFIC)

- `~/.bashrc` sourced `/opt/ros/humble/setup.bash`, exporting
  `PYTHONPATH=/opt/ros/humble/lib/python3.10/site-packages:...` and
  `AMENT_PREFIX_PATH`.
- `PYTHONPATH` entries precede an environment's own `site-packages` regardless of
  which interpreter runs, so ROS python 3.10 packages were visible to the python 3.11
  `.venv` and `hislam2` (verified by printing `sys.path`; `python -I` removed them).
  `.venv` itself contained no ROS packages (`pip list` with `PYTHONPATH` unset).
- Fix: the line in `~/.bashrc` is now a function `ros_humble() { ...; }`. In a fresh
  shell `PYTHONPATH` and `AMENT_PREFIX_PATH` are empty (verified).
- Terminals opened before the change still carry the old variables; open a new one or
  prefix commands with `env -u PYTHONPATH`.
- `LD_LIBRARY_PATH` now ends with an empty entry (`/usr/local/cuda-11.8/lib64:`),
  harmless.

### B3. Dataset drive `D`

- NTFS partition `/dev/nvme1n1p2`, label `D`, UUID `D2DA92B9DA9298F5`, was not
  mounted. `ntfsfix -n` reported no problems before mounting.
- fstab line (user and group id are 1001 on this machine, not 1000):
  `UUID=D2DA92B9DA9298F5  /media/gao/D  ntfs-3g  rw,uid=1001,gid=1001,umask=022,nofail,x-gvfs-show  0  0`
- `ntfs-3g` was chosen over `ntfs3` as the more conservative read-write driver.
  `nofail` keeps a missing or dirty disk from blocking boot.
- Layout verified against `docs/DATASETS.md`: 11 EuRoC sequences, 5 TUM sequences,
  KITTI-00 colour (4541 frames) and grey.
- `setup.sh` default `DATA_ROOT=/media/gao/D/Hi-SLAM2/datasets` works unchanged.

### B4. `outputs/` on `D`

- Root disk went from 33 GB to 2.8 GB free during the setup work (test venv 8.1 GB,
  pip cache 6.1 GB, `.venv` 8.1 GB, HF weights 4.6 GB). The test venv and pip cache
  were deleted; root has 17 GB free.
- `outputs/` is now a symlink to `/media/gao/D/Hi-SLAM2/datasets/caliprior_outputs`.
  Scripts resolve `--out` to an absolute path before any `chdir`, so this is safe.
- The repo `.gitignore` entry `outputs/` matches directories only, so the symlink
  shows as untracked. It is excluded locally in `.git/info/exclude`, not in the
  tracked `.gitignore`.

### B5. Network

Zenodo returned `403 unusual traffic` for this machine's network, so the Omnidata
checkpoints were downloaded by the user through another route. Their hashes are in
`docs/UPSTREAM.md`.

---

## Rollback

- `.venv` before: python 3.11, numpy 2.4.6, opencv-python 5.0.0.93, matplotlib 3.11.2,
  PyYAML 6.0.3 and nothing else.
- `hislam2` was not modified except for the added `site-packages/lietorch/` directory
  (remove it to undo).
- `~/.bashrc` backup: `~/.bashrc.bak-2026-11-11`. `/etc/fstab` backup:
  `/etc/fstab.bak-2026-11-11`.
