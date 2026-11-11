# Project Context and Research Rules

## 1. Project role

This repository is the primary research workspace for the RA-L extension of the CaliPrior project.

The research upgrade plan is:

`./project_plan/ral_upgrade_plan.md`

The plan defines the research questions, required experiments, kill gates, and intended RA-L upgrade. It is the working research specification, but experimental evidence may falsify, narrow, or modify the intended claims.

The existing CaliPrior repository was inherited from a previous student. Its code, documentation, results, figures, and paper sources are inherited project artifacts.

---

## 2. Upstream SLAM repository

The sibling HI-SLAM2 repository is the upstream SLAM backend:

`../HI-SLAM2`

Do not treat HI-SLAM2 as the primary project root.

Do not modify HI-SLAM2 unless the current task explicitly requires backend changes.

When HI-SLAM2 is modified, clearly identify:

- the upstream commit on which the modification is based;
- which files/functions were changed;
- why the backend change is required by the current experiment.

Do not silently mix upstream changes with CaliPrior experiment changes.

---

## 3. Dataset location

Datasets are stored outside this repository:

`/media/gao/D/Hi-SLAM2/datasets`

Do not copy datasets into the repository.

Use the existing project configuration/environment mechanism for dataset paths whenever possible.

---

## 4. Status of inherited claims

Existing README claims, reported numbers, scripts, comments, figures, paper text, and previous conclusions are historical project artifacts, not automatically verified facts.

Do not assume that something is implemented or correct merely because it appears in:

- README.md;
- docs/;
- comments;
- result JSONs;
- figures;
- the previous paper;
- or previous analysis notes.

When evaluating an important research claim, distinguish between:

1. verified by current code/data;
2. independently reproduced from the released pipeline;
3. reported by the previous project;
4. inferred from code or documentation;
5. currently unverified.

Prefer direct evidence from current code execution and data over inherited descriptions.

Do not silently rewrite previous results merely because they conflict with the current audit. Record discrepancies and investigate them.

---

## 5. Documentation roles

### Inherited project documentation

The following documents were produced by the previous project and should initially be treated as inherited documentation:

- `docs/ANALYSIS_NOTES.md`
- `docs/DATASETS.md`
- `docs/E1_METRIC_FACTOR.md`
- `docs/E2_SIGMA_REGIME.md`
- `docs/REPRO_INDEX.md`
- `docs/RUNS.md`
- `docs/SETUP.md`
- `docs/UPSTREAM.md`

These documents are useful evidence and historical context, but their claims must be verified when they matter to the current RA-L work.

### Current takeover documentation

The following documents are maintained during the current research takeover:

- `docs/AUDIT.md`
- `docs/EXPERIMENT_LOG.md`

`docs/AUDIT.md` records the current codebase audit, verified data flows, implementation status, discrepancies, blockers, and E1/E2/E3 readiness.

`docs/EXPERIMENT_LOG.md` records experiments performed during the current work, including commit, configuration, command, dataset, result, and notable observations.

`docs/ENVIRONMENT_FIX.md` records what was changed to make the inherited project run on this machine (package versions chosen and why, machine-specific fixes, hardware limits).

Do not overwrite inherited documentation merely to make it agree with the current audit.

If an inherited document becomes factually obsolete, record the discrepancy in `docs/AUDIT.md` or the appropriate current documentation before deciding whether the inherited document itself should be revised.

---

## 6. Research-plan verification rules

Do not skip verification because the research plan or README says that a feature already exists.

For anything marked as MISSING, EXISTS, PARTIALLY IMPLEMENTED, or requiring a framing fix in `ral_upgrade_plan.md`:

1. inspect the actual code;
2. trace the relevant data/control flow;
3. run a minimal test when practical;
4. distinguish actual implementation from configuration, preprocessing, post-processing, or dead/unused code.

In particular, do not claim that a metric-depth factor is wired into SLAM optimization merely because metric depth is computed or passed through a script.

For E1, verify the full path:

teacher metric depth
→ normalization/scaling
→ residual construction
→ residual weighting
→ Jacobian / optimization system
→ DBA / pose-map update.

---

## 7. E1/E2/E3 development discipline

Until the plan §2 gating questions are answered, do not implement or substantially modify E1/E2/E3.

Read-only inspection, code tracing, smoke tests, reproducibility checks, and minimal diagnostic instrumentation are allowed when necessary to answer the gating questions.

Implement E1 before depending on it for E2.

Do not implement E2 or E3 merely because they are planned; first establish the required prerequisites and current implementation state.

Preserve the existing Stock baseline when adding experimental arms.

Experimental changes must be configuration-controlled and reproducible.

---

## 8. Change discipline

Before modifying files:

- inspect `git status`;
- understand the relevant code path;
- identify the smallest set of files that need modification.

After modifying files:

- inspect `git diff`;
- explain why each changed file is necessary;
- run the narrowest relevant test;
- avoid unrelated refactoring.

Do not make broad cleanup or architectural changes unless explicitly required by the current task.

Prefer small, logically isolated commits.

For experiments, record the relevant git commit in `docs/EXPERIMENT_LOG.md`.

---

## 9. Audit and experiment provenance

Important conclusions should be traceable to:

`code/data → command/config → git commit → result → interpretation`

When a result cannot currently be reproduced or verified, state that explicitly rather than presenting it as established fact.

Do not optimize experiments merely to reproduce an expected headline number. First determine whether the implementation and experimental protocol are correct.

When evidence contradicts an intended research claim, report the contradiction and help narrow or revise the claim rather than modifying the implementation solely to force the expected outcome.

## 10. Context discipline

Do not read the entire repository or all documentation by default.

For each task:

1. read CLAUDE.md;
2. read the relevant section of `project_plan/ral_upgrade_plan.md`;
3. read `docs/AUDIT.md` when the task depends on current audit findings;
4. read only the inherited documents directly relevant to the task;
5. inspect source files required to verify the claim.

Prefer targeted inspection over broad repository dumping.
