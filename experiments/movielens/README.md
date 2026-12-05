# MovieLens experiments (public research tree)

Public copies of the MovieLens 1M experimental research program migrated from the private `docs/local/` archive (Stage 4d).

Scientific reports: [`../../docs/research/README.md`](../../docs/research/README.md) · Reproducibility: [`../../docs/reproducibility.md`](../../docs/reproducibility.md) · Project overview: [`../../README.md`](../../README.md)

Public availability of these scripts and aggregates is **not** verified end-to-end reproduction. Experimental research remains closed: no new training, scoring, tuning, or model selection is authorized here.

## Research progression

Dependency order:

**m5_1 (pilot)** → **feedback_design** → **feedback_benchmark** → **personalization_shrinkage** → **final_evaluation**

Cross-domain reads: Electronics `m2a_1` (`diag_lib`) and selected Electronics aggregate JSONs for cross-dataset comparison plots.

## Namespaces

| Namespace | Role |
|---|---|
| `m5_1` | MovieLens pilot: temporal audit, baselines, Stage-B ALS train/eval/diagnostics, gate/declaration, comparison plots |
| `movielens_feedback_design` | Feedback / representation diagnostics (binary vs signed ALS semantics, preference tasks) |
| `movielens_feedback_benchmark` | Frozen Binary vs Signed Implicit ALS-WR Validation benchmark (three-task framework) |
| `movielens_personalization_shrinkage` | Inference-time personalization shrinkage grid on Signed ALS (γ ∈ {0, 0.25, 0.5, 0.75, 1}); Validation selection |
| `movielens_final_evaluation` | History-only final fit + nested Test (full + matched 28-day); model-selection handoff |

Frozen selected ranking model (Validation): **Signed Implicit ALS with inference-time personalization shrinkage, γ=0.25 (`S1-G025`)**.

Historical headline NDCG@10 (not re-run here):

| Evaluation | RP90 | S1-G025 |
|---|---:|---:|
| Validation | 0.134063 | ≈ 0.1504 |
| Primary full Test | ≈ 0.2118 | ≈ 0.2379 |
| Secondary matched 28-day Test | ≈ 0.1102 | ≈ 0.1212 |

This Validation-selected experimental ranking model is **not** a production serving policy.

Three-task framework (preserved):

- **Task A** — full-catalog recommendation ranking
- **Task B** — conditional preference discrimination among observed rated items
- **Task C** — numerical rating prediction

## Public scientific assets

Tracked under each namespace (see `STAGE4D_COPY_MANIFEST.json`):

- Experimental runners and shared helpers (`lib.py`, `lib_bench.py`, `lib_ps.py`, `lib_fe.py`)
- Configurations / declarations (byte-identical where unpublished paths were already relative)
- Aggregate results / tables
- Model-selection and artifact-freeze records
- Scientific figures (PNG)

Repo-root regression tests (not under this tree):

- `tests/test_movielens_pilot.py`
- `tests/test_feedback_als_semantics.py`
- `tests/test_shrinkage.py`
- `tests/test_final_evaluation_guards.py`

## Intentionally excluded

Not copied into the public tree:

- `preference_*cohort*.json` and equivalent user-level cohort membership
- User-level predictions / metrics / rated-item pairs
- `*.npz` / `*.parquet` derived arrays
- Trained factors, residual matrices, raw/processed MovieLens data
- Runtime logs, caches, `__pycache__`, `.DS_Store`
- Internal prompts / coordination records

MovieLens redistribution restrictions remain applicable.

## Path adaptation

Executable copies under `experiments/movielens/` resolve to:

- This public MovieLens tree (not `docs/local/…` for namespace outputs)
- Electronics public helpers: `experiments/electronics/m2a_1` (`diag_lib`)
- Electronics aggregates: `experiments/electronics/m2a_1`, `m2a_2`, `m2b`, `electronics_final_experimental_closure` where historically compared

No silent fallbacks to private `docs/local/` script paths.

**Documented private historical report dependency (read-only):**

- `docs/local/m5_1_movielens_pilot_report.md` — referenced by `movielens_feedback_benchmark/scripts/00_preservation.py` as a historical report path. The Markdown scientific reports themselves are published separately under `docs/research/` (not in this stage).

Frozen JSON may still cite historical `docs/local/…` relative paths and artifact IDs; those strings are part of the scientific record, not live rewrite targets.

## Private generated-artifact dependencies

Not published; required for historical replay / fresh runs:

| Artifact class | Typical location | Producer | Consumers |
|---|---|---|---|
| Processed ML1M protocol | `data/processed/movielens_1m/` | data prep | all namespaces |
| Feedback-benchmark factors | `artifacts/movielens_1m/feedback_benchmark/factors/…` | feedback_benchmark train | shrinkage, final |
| Shrinkage top-k / score arrays | `artifacts/movielens_1m/personalization_shrinkage/…` | shrinkage eval | diagnostics / handoff |
| Final-history factors | `artifacts/movielens_1m/…` (final snapshot dirs) | final train (`allow_final`) | final evaluate |
| Preference cohorts (user-level) | private `docs/local/…/preference_*cohort*.json` | feedback / final eval | shrinkage / final preference tasks |
| Bias / residual / design NPZ | namespace `results/*.npz` (private) | feedback_design | design diagnostics |
| Electronics diag helpers | already public under `experiments/electronics/m2a_1` | Stage 4b | m5_1 / feedback_design |

Historical replay needs retained private artifacts + archive. Fresh regeneration of the full chain is **not** wired for public overwrite-safe runs.

## Publication sanitization

Most copied assets are **byte-identical** to private originals.

Where JSON contained personal absolute filesystem paths:

- Private originals remain under `docs/local/` (historical digests)
- Public files are **sanitized derivatives** with sibling `*.sanitization.json` provenance
- Derivatives must **not** be cited as having the original file digest

See `STAGE4D_COPY_MANIFEST.json` → `publication_sanitization`.

Migrated script hashes are **not** historical execution identities.

## Output protection (actual behavior)

| Class | Meaning | Status |
|---|---|---|
| **A. New output roots** | Alternate output directory for fresh runs | **Not implemented** |
| **B. Fail-closed on frozen paths** | Refuse overwrite of existing evidence | **Implemented** (`_refuse_overwrite`, exclusive create, early checks on key entrypoints) |
| **C. Fresh reproduction incomplete** | Needs output-root wiring and/or private inputs | Most runners |

Mentions of `artifacts/experiment_runtime/movielens/<namespace>/<run_id>/` are **guidance only**, not implemented redirection.

MovieLens workflows must not write into Electronics `protocol_v1` paths. Final-history training retains explicit `allow_final` authorization and integrity checks.

## Historical replay vs fresh reproduction

1. **Static migration verification** — inventory, hashes, AST, guards, unit tests (this stage).
2. **Historical replay** — pinned run IDs + local `artifacts/` + `data/processed/movielens_1m/` + private cohort/NPZ originals; use private `docs/local/` for historical file digests.
3. **Fresh reproduction** — not fully wired; scripts fail closed rather than overwrite frozen public evidence.

Do not claim verified end-to-end reproduction from this tree alone.

## Appropriate test commands

Core suite (repo root):

```bash
pytest -q
```

MovieLens-focused (safe; does not run historical experimental runners):

```bash
pytest -q tests/test_movielens_pilot.py tests/test_feedback_als_semantics.py tests/test_shrinkage.py tests/test_final_evaluation_guards.py
```

Do not import or execute historical runners as a substitute for these tests.

## Scientific reports awaiting publication

Corresponding Markdown reports remain private under `docs/local/` and are intended for a later `docs/research/` publication stage (not rewritten here), including at least:

- `m5_1_movielens_pilot_report.md`
- `movielens_feedback_representation_*` / feedback design & benchmark reports
- Personalization shrinkage report
- Final evaluation / model-selection report

## Provenance

Copy/provenance manifest: `STAGE4D_COPY_MANIFEST.json`.

Original archive under `docs/local/` is unchanged by this migration (copy, not move).
