# Current Experiment Log

This document records experiments performed during the current
RA-L upgrade work.

Each important experiment should record:

- date
- git commit
- git branch
- configuration
- command
- dataset
- result
- observations
- deviations from the intended protocol

## 2026-11-10 — Baseline smoke test

### 1. Repository state

CaliPrior:

    Takeover commit: 01e3b7c
    Experiment commit: 4b141eb
    Git Branch: audit/baseline

### 2. Environment

.venv (caliprior/requirements/requirements-analysis.txt @ git 01e3b7c)

### 4. Intended command

```bash
bash scripts/smoke_test.sh
```

### 5. Attempt 1

Status: `PASS`

## 2026-11-10 — MH_01_easy baseline

### 1. Repository state

CaliPrior

    Takeover commit: 01e3b7c
    Experiment commit: 4b141eb
    Git Branch: audit/baseline

HI-SLAM2

    Takeover commit: 76c833c
    Experiment commit: 76c833c
    Git Branch: caliprior

### 2. Environment

- .venv (caliprior/requirements/requirements-analysis.txt @ git 01e3b7c)

- conda env "hislam2" (caliprior/requirements/environment-hislam2.yaml @ git 01e3b7c)

### 3. Dataset

- Sequence: `MH_01_easy`
- Dataset root: `/media/gao/D/Hi-SLAM2/datasets`

### 4. Intended command

```bash
bash scripts/run_pipeline.sh MH_01_easy
```

### 5. Attempt 1

Status: `FAILED`

Error:

```text
/home/gao/miniconda3/envs/hislam2/etc/conda/activate.d/libblas_mkl_activate.sh: line 1:
MKL_INTERFACE_LAYER: unbound variable
```

### 6. Environment fix

Modified:

```text
/home/gao/miniconda3/envs/hislam2/etc/conda/activate.d/libblas_mkl_activate.sh
```

Change:

```diff
-export CONDA_MKL_INTERFACE_LAYER_BACKUP=${MKL_INTERFACE_LAYER}
+export CONDA_MKL_INTERFACE_LAYER_BACKUP=${MKL_INTERFACE_LAYER:-}
```

Reason:
Prevent activation from failing when `MKL_INTERFACE_LAYER` is unset.

Note:
This is an environment-level workaround, not a CaliPrior or HI-SLAM2 source-code change.

### 7. Attempt 2

Command:

```bash
bash scripts/run_pipeline.sh MH_01_easy
```

Status: `FAIL`

Reason:
The requirements of .venv described in README.md and docs/SETUP.md is incompelete. Pytorch is required by code/build_ma_cache.py

### 8. Environment fix



### 9. Reproducibility notes

The baseline run required the above environment workaround because
the original `hislam2` environment activation failed with an unset
`MKL_INTERFACE_LAYER`.

This workaround is external to the Git-tracked CaliPrior/HI-SLAM2
source tree and should be reproduced/documented separately.
```

## 2026-11-11 — MH_01_easy baseline (continued): GPU memory limits

Environment changes made before these runs are listed in `docs/ENVIRONMENT_FIX.md`.

### 1. Repository state

CaliPrior

    Commit: 4b141eb (working tree: docs and requirements/requirements-analysis.txt edited, outputs/ is a symlink to D)
    Git Branch: audit/baseline

HI-SLAM2

    Commit: 76c833c (unchanged)

### 2. Environment

- `.venv`: torch 2.5.1+cu118, numpy 2.4.6, mapanything `3d10cf7`, opencv-python-headless 4.10.0.84
  (`requirements/requirements-analysis.txt`)
- conda env `hislam2`: torch 2.1.2+cu118, plus the `lietorch` package copied into `site-packages`
- GPU: RTX 3070, 8 GB (7.68 GiB usable), driver 560.35
- Datasets: `/media/gao/D/Hi-SLAM2/datasets` (all EuRoC, TUM and KITTI-00 sequences present)

### 3. Smoke test

```bash
bash scripts/smoke_test.sh
```

Status: `PASS`. This checks path resolution, that `code/*.py` compile and that recorded
files exist. It does not import the environments or use the GPU.

### 4. Attempt 3: full pipeline

Command (start 2026-11-11 17:54):

```bash
bash scripts/run_pipeline.sh MH_01_easy
```

Status: `FAILED` at step 1 (`build_ma_cache.py`, default `--chunk 150`).

```text
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 846.00 MiB. GPU 0 has a total
capacity of 7.68 GiB of which 793.19 MiB is free. Including non-PyTorch memory, this process
has 6.65 GiB memory in use.
```

Log: `outputs/run_pipeline_MH_01_easy.log`.

### 5. Chunk-size probe (step 1)

Command, run until the first chunk finished or failed (scratch output directory):

```bash
.venv/bin/python code/build_ma_cache.py --out <scratch> --only MH_01_easy --chunk N
```

| `--chunk` | result | failed allocation |
|---|---|---|
| 150 (default) | CUDA OOM | 846 MiB |
| 100 | CUDA OOM | 846 MiB |
| 75 | CUDA OOM | 564 MiB |
| 50 | CUDA OOM | 376 MiB |
| 25 | CUDA OOM | 188 MiB |
| 15 | CUDA OOM | 114 MiB |
| 10 | CUDA OOM | 92 MiB |
| 5 | first chunk completes | n/a |

At chunk 10 the failure is in the DPT head (`uniception/.../dpt.py:304`), with 6.92 GiB
allocated by PyTorch and only 278 MiB reserved but unallocated, so this is not
fragmentation. The model itself takes about 5 GB. Chunk 2 was not evaluated. The largest
fitting chunk is between 5 and 9 (6-9 not tried).

Why this matters: the cache stores one metric scaling factor per chunk (`msf`), so the
chunk size is part of the protocol.

### 6. Attempt 4: functional check at chunk 5

Purpose: show that the environment, paths and SLAM steps work end to end.
**Not a reproduction and not comparable to inherited numbers.**

Commands (steps 1-4 of `scripts/run_pipeline.sh` by hand, outputs under
`outputs/functional_chunk5/`):

```bash
code/build_ma_cache.py --out outputs/functional_chunk5/ma_cache --only MH_01_easy --chunk 5
code/run_stock.py --seq MH_01_easy --out outputs/functional_chunk5/stock_MH_01_easy
```

- Step 1: `PASS`. 3682 frames, 737 chunks, 18:33:37 to 18:50:57 (about 17 minutes);
  cache `MH_01_easy.npz` is 1,187,315,865 bytes.
- Step 2 (stock SLAM, full sequence): `FAILED`.

```text
torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.44 GiB. GPU 0 has a total
capacty of 7.68 GiB of which 1.76 GiB is free. Including non-PyTorch memory, this process has
5.48 GiB memory in use.
  HI-SLAM2/hislam2/pgo_buffer.py:130  graph.add_factors(ii, jj)
  HI-SLAM2/hislam2/factor_graph.py:104  corr = CorrBlock(fmap1, fmap2)
  HI-SLAM2/hislam2/modules/corr.py:70  corr = torch.matmul(fmap1.transpose(1,2), fmap2)
```

- After the exception the main thread died but the process stayed alive (the spawned
  Gaussian-mapper child kept it running) for 14 minutes, holding 5.6 GB of GPU memory,
  until killed manually (exit 143).
- Steps 3-4 were not run for the full sequence.

### 7. Attempt 5: truncated SLAM run

Command (start 19:07:41, first 600 frames, chunk-5 cache):

```bash
code/run_stock.py --seq MH_01_easy --length 600 --out outputs/functional_chunk5/stock_MH_01_easy_n600
```

Status: `FAILED`, identical error and location: 2.44 GiB requested, 1.68 GiB free,
5.56 GiB in use, `corr.py:70`. The process hung again and was killed after about 11
minutes. Steps 3-4 (`run_wired.py ... --limit 600`) were not run.

### 8. Observations

- `_pgba` builds an all-pairs correlation volume for all loop-closure and frontend edges
  at once (`corr_impl="volume"`, `pgo_buffer.py:127-130`). Its size depends on the
  number of edges, not on the sequence length, which is why the 600-frame run failed
  on the same 2.44 GiB allocation as the full run: the first loop closure happens early.
- On this 8 GB GPU the cache build only fits at chunk 5 (protocol: 150), and HI-SLAM2
  does not fit even on a short run. The memory that would be enough has not been
  measured; roughly 12 GB or more is an inference.
- Steps 5-6 (`gate_ood.py`, figure scripts) were not run: the gate needs the 16-sequence
  caches, and the figure scripts write into the tracked `figures/` directory.
- Not tried, because each changes results or code: smaller `--buffer`, smaller
  `pgba_thresh` or frontend window, lower working resolution, half-precision Omnidata
  models, `--no-gs` (the OOM is in the pose-graph step, not the Gaussian backend).

### 9. Deviations from the intended protocol

- Chunk size 5 instead of 150 (functional check only).
- Sequence truncated to 600 frames in attempt 5.

### 10. Status

`bash scripts/run_pipeline.sh MH_01_easy` has **not** been reproduced on this machine.
Environment, paths, datasets and weights work; the run is blocked by GPU memory.
Inherited results remain "reported by the previous project" and are not verified.
