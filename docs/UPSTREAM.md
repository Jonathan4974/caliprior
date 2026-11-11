# Upstream dependencies

Exact versions / identifiers behind the release.

## HI-SLAM2 (SLAM backend)

| item | value |
|---|---|
| repository | https://github.com/Willyzw/HI-SLAM2 |
| pinned commit | `76c833c` |
| license | BSD 3-Clause (Princeton Vision & Learning Lab) |
| imported modules | `hi2`, `depth_video`, `lietorch`, `droid_backends`, `geom.ba`, `geom.chol` |

Build notes: see `docs/SETUP.md` and `configs/env_setup.sh`.

### HI-SLAM2 checkpoints (`$HISLAM2_ROOT/pretrained_models/`)

| file | source | size (bytes) | sha256 |
|---|---|---|---|
| `omnidata_dpt_depth_v2.ckpt` | <https://zenodo.org/records/10447888> | 1947430832 | `a0fab23fee64aa9e4bbe0b520b18b196ea7594a7f719c1d8c10cf11dcb6e4a1e` |
| `omnidata_dpt_normal_v2.ckpt` | <https://zenodo.org/records/10447888> | 1947430960 | `38db3f7d952f48f900f0b32d6cce6749e41641045ebc5713cf29618f54aff3bb` |
| `droid.pth` | HI-SLAM2 checkout | 16061701 | `46476ef64cde45a97504910d6f3de2eef7b398ec1c6e4e668815c29076024526` |

The Omnidata checkpoints are loaded at the first frame of every SLAM run.

## Foundation-model depth priors

| model | package / hub id | version | used by |
|---|---|---|---|
| MapAnything | `mapanything`; `facebook/map-anything-apache` | git `3d10cf7` (v1.1.4) | `code/build_ma_cache.py` |
| Depth Anything V2 | `transformers.AutoModelForDepthEstimation`; `depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf` | transformers 4.57.6 | `code/build_dav2_cache.py` |
| Depth Anything 3 | `depth_anything_3`; `depth-anything/DA3METRIC-LARGE` | git `b9db148` (Nik-V9 fork) | `code/build_da3m_cache.py` |

The cache builders call `from_pretrained(...)`; weights download into `$HF_HOME`
on first use and are not redistributed. MapAnything additionally loads the DINOv2
code from GitHub (`facebookresearch/dinov2`) through `torch.hub` at model-load time.

## Python / CUDA

- `hislam2` environment: PyTorch 2.1.2, CUDA 11.8, numpy 1.26.4
  (`requirements/environment-hislam2.yaml`).
- `torch-scatter`, `simple-knn`, `diff-gaussian-rasterization`,
  `evaluate_3d_reconstruction_lib` (`requirements/requirements-hislam2.txt`).
- `.venv` (cache building / analysis): Python 3.11, PyTorch 2.5.1 (cu118), numpy 2.4.6,
  opencv-python-headless 4.10.0.84, and the packages above
  (`requirements/requirements-analysis.txt`).

## Reproducibility caveats

The paper reports three corrections found during the work: a confidence-tile
keying misalignment (fixed before the reported numbers), a withdrawn
"local lever is live" claim, and a per-regime sigma result reported as fragile
after its pre-registered sensitivity check failed. See `docs/REPRO_INDEX.md`.
