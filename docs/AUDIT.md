# Current Codebase Audit

This document records the current codebase audit performed during the RA-L project takeover.

It is maintained by the current researcher and should not be interpreted as part of the previous student's release narrative.

## Audit metadata

- Initial audit date: 2026-11-10
- Initial audit commit:
    - CaliPrior: `01e3b7c` (branch: `audit/baseline`)
    - Hi-SLAM2: `76c833c` (branch: `caliprior`)

- Last updated: 2026-11-11 (sections 2, 3, 12, 14: environment and reproducibility)
- Last updated at commit:
    - CaliPrior: `4b141eb` (branch: `audit/baseline`)
    - Hi-SLAM2: `76c833c` (branch: `caliprior`)
- Audit performed by: Yangjie Gao, with Claude Code assistance

---

## Audit conventions

### 1. Status labels

Use the following status labels for important findings:

- `VERIFIED`: Confirmed by direct source-code inspection or tracing.
- `REPRODUCED`: Confirmed through an actual execution or experiment.
- `INFERRED`: Inferred from code, configuration, comments, or documentation, but not directly verified.
- `UNVERIFIED`: Insufficient evidence to establish the current status.
- `DISCREPANCY`: Conflicting evidence exists between code, documentation, configuration, or experimental results.

Do not use `REPRODUCED` when a conclusion is based only on static code inspection.

### 2. Evidence requirements

For each important finding, provide evidence whenever practical.

Evidence may include:

- File paths and line numbers.
- Relevant functions, classes, or configuration entries.
- Execution commands and their outcomes.
- Relevant log output or result files.
- Git commit identifiers.

Prefer precise references, for example:

`HI-SLAM2/src/track_frontend.py:120-145`

Avoid unsupported statements such as "the metric-depth factor is already integrated."

### 3. Distinguish implementation from runtime behavior

When inspecting a feature, distinguish between:

1. Present in source code.
2. Exposed through configuration.
3. Enabled by the current configuration.
4. Actually executed at runtime.
5. Confirmed to affect the intended optimization or output.

Do not treat these states as equivalent.

In particular, the existence of a depth residual does not by itself establish that it contributes to the SLAM optimization.

### 4. Handling incomplete or conflicting evidence

If a finding cannot be verified, mark it as `UNVERIFIED` and state what evidence is missing.

If documentation, source code, configuration, and runtime behavior disagree, mark the finding as `DISCREPANCY` and describe the disagreement.

Do not silently resolve contradictions by assuming that inherited documentation is correct.

### 5. Finding format

For important findings, use this format where applicable:

- **Finding:**
- **Status:**
- **Evidence:**
- **Interpretation:**
- **Remaining uncertainty:**

Not every minor observation needs a separate entry. Apply this format to findings that affect implementation status, research claims, reproducibility, or E1/E2/E3 readiness.

### 6. Audit updates

Do not rewrite the entire audit unnecessarily.

When new evidence changes an existing finding:

- Update the relevant section.
- Preserve the previous conclusion when it is important for understanding the change.
- Record the date and reason for the update.
- Record the relevant git commit.

Keep this document focused on the current verified understanding of the codebase.

### Example

```markdown
    ## 4. Title

    ### Finding 1: Name

    - Status: VERIFIED
    - Evidence:
    - `scripts/run_pipeline.sh:...`
    - `caliprior/...:...`
    - Interpretation:
    - ...
    - Remaining uncertainty:
    - ...
```

---

## 1. Repository structure

## 2. Runtime / environment

What was changed and why: `docs/ENVIRONMENT_FIX.md`. Runs: `docs/EXPERIMENT_LOG.md`.

### Finding 1: `.venv` is not CPU-only and its requirements were incomplete

- Status: DISCREPANCY, REPRODUCED
- Evidence:
    - `requirements/requirements-analysis.txt` (original) listed only numpy, opencv-python, matplotlib, pyyaml and was labelled "CPU, no CUDA needed".
    - `code/build_ma_cache.py:27,207-208` imports `torch`, loads `MapAnything` and moves it to `cuda`.
    - `.venv` had no torch, mapanything, transformers or depth_anything_3 (`ModuleNotFoundError`).
- Interpretation: the inherited setup could not run step 1 of `run_pipeline.sh`. The requirements file has been completed with pinned versions.
- Remaining uncertainty: which torch, MapAnything and DA3 versions the previous project used is not recorded anywhere (UNVERIFIED).

### Finding 2: the inherited torch 2.1.2 cannot host MapAnything

- Status: REPRODUCED
- Evidence: a real `pip install torch==2.1.2 numpy==1.26.4 <mapanything>` fails with `ResolutionImpossible` (`rerun-sdk 0.24.1` requires numpy >= 2); `pip install --dry-run` of the same set wrongly succeeded. `.venv` therefore uses torch 2.5.1+cu118 and stays separate from `hislam2`.
- Interpretation: the previous cache builds were made with a different dependency set than anything installable today. Caches rebuilt here may differ from the inherited ones for that reason alone.
- Remaining uncertainty: the previous MapAnything version (UNVERIFIED).

### Finding 3: the `lietorch` Python package was not installed

- Status: DISCREPANCY, REPRODUCED
- Evidence: `docs/SETUP.md` (original) said to copy only the `.so` files; `from hi2 import Hi2` then fails with `No module named 'lietorch'` (`HI-SLAM2/hislam2/hi2.py:4`; `code/run_stock.py:24`, `code/run_wired.py:33`). Fixed by copying `build/lib.*/lietorch/` into `site-packages`; the import and an `SE3` GPU operation then succeed.

### Finding 4: Omnidata checkpoints are required but undocumented here

- Status: VERIFIED (source inspection); not exercised without them
- Evidence: `HI-SLAM2/hislam2/motion_filter.py:65-66` loads `pretrained_models/omnidata_dpt_{depth,normal}_v2.ckpt`, called from `hi2.py:143` (first frame). `code/run_stock.py:60` changes into `HISLAM2_ROOT` for this reason. Only `droid.pth` was present. Not mentioned in this repo's docs; now added to `docs/SETUP.md` and `docs/UPSTREAM.md` with hashes.

### Finding 5: dependency pins that `pip check` does not catch

- Status: REPRODUCED
- Evidence:
    - `transformers 5.x` disables itself on torch 2.5.1 (needs torch >= 2.6); pinned to 4.57.6.
    - `torchaudio` resolved to 2.11.0 and fails to load against torch 2.5.1; pinned to 2.5.1.
    - `depth_anything_3` (Nik-V9 fork) imports `addict` without declaring it.
    - `depth_anything_3` declares `opencv-python`, which overwrites MapAnything's pinned `opencv-python-headless==4.10.0.84`; a two-line cleanup step is needed after install.
- Remaining uncertainty: only the imports of DA-V2 and DA3 were verified, not loading their weights.

### Finding 6: unpinned runtime downloads

- Status: VERIFIED
- Evidence: MapAnything loads DINOv2 code from the GitHub `main` zipball through `torch.hub` at model-load time (`~/.cache/torch/hub/facebookresearch_dinov2_main`); `from_pretrained('facebook/map-anything-apache')` is not pinned to a revision (`code/build_ma_cache.py:208`).
- Interpretation: the cache builder's behaviour can change without any change in this repository.

## 3. Dataset configuration

### Finding 1: `--only` does not avoid reading the other datasets

- Status: VERIFIED (source), DISCREPANCY with the README
- Evidence: `code/build_ma_cache.py:212-221` calls `euroc_frames()` for all 11 EuRoC sequences, `tum_frames()` for 5 TUM sequences and `kitti_frames()` before the `--only` filter at line 224; these open `sensor.yaml`, `rgb.txt` and `calib.txt`. The README called `run_pipeline.sh MH_01_easy` "minimal".
- Interpretation: even the single-sequence run needs all datasets. Left unchanged by decision; README wording corrected.

### Finding 2: all required data is present

- Status: VERIFIED
- Evidence: under `/media/gao/D/Hi-SLAM2/datasets`: EuRoC 11/11 sequences (`sensor.yaml`, ground truth, `cam0/data`), TUM 5/5 sequences, KITTI-00 colour (4541 frames) and grey. Layout matches `docs/DATASETS.md`.

## 4. Existing experimental pipeline

## 5. Teacher-depth data flow

## 6. Scale normalization

## 7. HI-SLAM2 integration

## 8. Optimization path

## 9. Existing trust gate

## 10. Existing trajectory anchor

## 11. Existing sigma / uncertainty

## 12. Reproducibility status

Updated 2026-11-11, CaliPrior `4b141eb`, HI-SLAM2 `76c833c`. Runs and exact errors: `docs/EXPERIMENT_LOG.md`.

| item | status |
|---|---|
| imports, CUDA, paths, datasets, weights | working (REPRODUCED) |
| `scripts/smoke_test.sh` | passes, but it is a static check only (no imports, no GPU) |
| step 1, cache build at protocol chunk 150 | fails on the 8 GB GPU (REPRODUCED); only chunk 5 fits |
| steps 2-4, SLAM runs | fail on the 8 GB GPU (REPRODUCED), even on 600 frames |
| steps 5-6, gate and figures | not run |
| inherited headline numbers | reported by the previous project; not reproduced |

`bash scripts/run_pipeline.sh MH_01_easy` has not been reproduced. A chunk-5 cache for `MH_01_easy` was built (functional check only, not comparable to the protocol).

## 13. E1 readiness

## 14. Open blockers

### Blocker 1: GPU memory for the cache build

- Status: REPRODUCED
- Evidence: `build_ma_cache.py` fails with CUDA OOM at chunk 150, 100, 75, 50, 25, 15 and 10 on an 8 GB GPU; chunk 5 works. The cache stores one metric scaling factor per chunk, so chunk size is part of the protocol.
- Remaining uncertainty: the memory that is sufficient (about 12 GB or more is an inference).

### Blocker 2: GPU memory for HI-SLAM2

- Status: REPRODUCED
- Evidence: `run_stock.py` fails in the pose-graph step (`pgo_buffer.py:130` -> `factor_graph.py:104` -> `corr.py:70`) allocating 2.44 GiB with 5.5 GiB held, on the full sequence and on the first 600 frames alike. `_pgba` builds the all-pairs correlation volume for all edges at once, so the demand does not scale with sequence length.

### Blocker 3: failed runs do not exit

- Status: REPRODUCED
- Evidence: after the OOM the main thread dies but the spawned Gaussian-mapper process keeps the interpreter alive (two runs, 14 and 11 minutes before being killed manually). Not a research-code defect, but runs on small GPUs must be watched or wrapped in `timeout`.

### Blocker 4: unrecorded dependency versions

- Status: UNVERIFIED
- Evidence: the MapAnything and Depth-Anything-3 versions used for the inherited caches are not recorded; see section 2, findings 1 and 2.

## 15. Files requiring modification