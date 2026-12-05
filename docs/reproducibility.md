# Reproducibility

This document states what a public clone of the repository can support today, and what remains dependent on separately obtained datasets or retained private/generated artifacts.

It does **not** claim verified end-to-end regeneration of every historical experiment.

Related navigation: [research reports](research/README.md) · [Electronics experiments](../experiments/electronics/README.md) · [MovieLens experiments](../experiments/movielens/README.md) · [datasets](../data/README.md)

---

## Capability levels

| Level | What it means | Status in this clone |
|---|---|---|
| **1. Inspect** | Read source, reports, declarations, aggregate JSON, and figures | Supported |
| **2. Verify aggregates** | Check published metrics/hashes against frozen public artifacts | Supported for published files |
| **3. Load historical artifacts** | Score or analyze using retained factors/predictions under `artifacts/` | Requires local retained artifacts (gitignored) |
| **4. Regenerate from data** | Re-run preparation → fit → score → figures from obtained raw datasets | **Not verified** end-to-end; many runners fail closed on frozen outputs |

---

## Environment and setup

**Verified by inspection and local execution of the listed commands (Stage 6):**

| Item | Detail |
|---|---|
| Python | 3.11 (`.python-version`); project requires `>=3.11,<3.13` |
| Install | `uv sync` (lockfile: `uv.lock`) |
| Console script | `amazon-recommender` → `src.pipeline:main` |
| Spark | `pyspark` dependency; needs Java 17/21 (`JAVA_HOME`) or Docker |
| Docker | `docker compose` / `Makefile` `run` target available for containerized Spark work |

```bash
uv sync
uv run python src/pipeline.py --help
uv run amazon-recommender --help
```

`prepare-data` and `build-snapshots` help text were verified with `uv run python src/pipeline.py <cmd> --help`. Historical experimental runners under `experiments/` were **not** executed in Stage 6.

---

## Datasets

See [`data/README.md`](../data/README.md) for acquisition, placement, citations, and redistribution qualifications.

Expected processed locations after preparation (gitignored):

| Dataset | Protocol directory |
|---|---|
| Electronics | `data/processed/protocol_v1/` |
| MovieLens 1M | `data/processed/movielens_1m/` |

---

## Implemented preparation commands

Protocol CLI (current research path):

```bash
# Electronics (split g1)
uv run python src/pipeline.py prepare-data --split g1
uv run python src/pipeline.py build-snapshots --split g1

# MovieLens 1M (split ml1m_g1) — requires MovieLens raw inputs as documented in data/README.md
uv run python src/pipeline.py prepare-data --split ml1m_g1 --dataset-id movielens_1m
uv run python src/pipeline.py build-snapshots --split ml1m_g1
```

Optional flags (`--input`, `--output-dir` / `--protocol-dir`, `--force`, snapshot selection) are described by `--help`.

Legacy `etl` / `train_als` commands remain in the CLI for earlier portfolio scaffolding; they are **not** the Protocol v1 research path described in the closures.

---

## Software tests

### Core suite (default; independent of optional experiment artifacts)

`pytest` without a path collects **`tests/` only** (see `pyproject.toml` / default layout). This suite does **not** require `item_categories_dev.parquet` or other gitignored experiment derivatives.

```bash
uv run pytest -q
# or: make test
```

Prior baseline: **174 passed, 31 skipped, 3 warnings** (environment-dependent skips may vary).

### MovieLens-focused unit tests (safe; do not run historical experiment runners)

```bash
uv run pytest -q \
  tests/test_movielens_pilot.py \
  tests/test_feedback_als_semantics.py \
  tests/test_shrinkage.py \
  tests/test_final_evaluation_guards.py
```

### Experiment-namespace tests (optional; run per namespace)

Some Electronics namespaces include `test_*.py` scripts. Run them **one namespace at a time** to avoid `lib.py` / helper import collisions:

```bash
uv run pytest -q experiments/electronics/electronics_reformulation/scripts/test_diagnostics.py
uv run pytest -q experiments/electronics/electronics_demand_aware_personalization/scripts/test_ranker.py
uv run pytest -q experiments/electronics/electronics_category_to_item_headroom/scripts/test_allocation.py
uv run pytest -q experiments/electronics/electronics_contextual_feasibility/scripts/test_integrity.py
uv run pytest -q experiments/electronics/m2a_1/test_m2a1_diagnostics.py
```

**Integration vs unit:** toy/synthetic tests run without private artifacts. Integration tests that load `item_categories_dev.parquet` (gitignored derived category table) and/or local `dev_train_to_val` history now **skip explicitly** when those optional prerequisites are absent. They still **assert** when the artifacts are present.

Do **not** execute historical training/scoring runners as a substitute for these tests.

---

## Historical experiment dependency order

### Electronics

`m0_1` → `m1_2` → `m2a` → (`m2a_1` diagnostics ∥ `m2a_2`–`m2a_4`) → `m2b` → `electronics_reformulation` → `electronics_demand_aware_personalization` → (`electronics_category_to_item_headroom` ∥ `electronics_contextual_feasibility`) → `electronics_final_experimental_closure`

### MovieLens

`m5_1` → `movielens_feedback_design` → `movielens_feedback_benchmark` → `movielens_personalization_shrinkage` → `movielens_final_evaluation`

Cross-domain: MovieLens pilot/diagnostics read Electronics public aggregates / `m2a_1` helpers where historically compared.

---

## Published evidence vs private artifacts

**Typically available in a public clone**

- `src/`, `tests/`
- `experiments/**` scripts, declarations, aggregate JSON/CSV, figures (subject to `.gitignore` exclusions such as `*.npz`, `*.parquet`, `snapshots/`)
- `docs/research/**` scientific reports

**Required for many historical replays (not published)**

| Class | Typical location |
|---|---|
| Raw / processed datasets | `data/raw/`, `data/processed/` |
| Trained factors, residuals, run dumps | `artifacts/` |
| User-level cohorts / predictions | private originals under ignored trees |
| Category tables / demand score arrays | ignored parquet/NPZ under experiment results |
| MLflow run DB | `mlruns/` |

Migration manifests record what was copied vs skipped:

- `experiments/electronics/STAGE4B_COPY_MANIFEST.json`
- `experiments/electronics/STAGE4C_COPY_MANIFEST.json`
- `experiments/movielens/STAGE4D_COPY_MANIFEST.json`
- `docs/research/STAGE5_PUBLICATION_MANIFEST.json`

---

## Overwrite protection and runtime outputs

Migrated experimental writers generally **fail closed** if a frozen published path already exists (`FileExistsError` / exclusive-create patterns).

Mentions of:

```text
artifacts/experiment_runtime/<domain>/<namespace>/<run_id>/
```

are a **proposed future convention** for new runs. They are **not** implemented as automatic alternate output-root redirection in the migrated runners.

Implications:

- Re-running a historical script against an already-populated public results path should refuse rather than silently overwrite.
- Fresh reproduction therefore needs either retained private working copies, new output wiring (not provided), or deliberate non-public destinations—none of which were verified here.

---

## Spark nondeterminism and provenance

- Spark ALS factor fits are **not** bit-deterministic across environments even with fixed seeds; exported factors used in historical evaluations are pinned under `artifacts/` when retained locally.
- Some declarations embed **code-file SHA-256** checks (`src/**`). Editing library code can fail historical `verify_code` gates; that is expected provenance behavior, not a license to disable checks.
- Nested JSON fields named `declaration_sha256` are typically **canonical-content fingerprints** (hash of declaration content excluding the hash field itself), **not** necessarily the raw SHA-256 of the on-disk file.
- Public JSON files with sibling `*.sanitization.json` are **sanitized derivatives** (e.g. absolute paths removed). Do not treat their digests as identical to private originals.

---

## What Stage 6 verified

| Claim / command | Verification level |
|---|---|
| `uv run python src/pipeline.py --help` | **Executed** |
| `prepare-data` / `build-snapshots` `--help` | **Executed** |
| Headline metrics in README vs public aggregates | **Inspected** against published JSON |
| Figure paths linked from README | **Inspected** (files exist) |
| Core `pytest` suite | **Previously executed** in migration stages; not re-run as a research experiment here |
| Historical experiment runners | **Not executed** |
| Full fresh regeneration from raw data | **Not verified** |

---

## Practical guidance

1. Prefer reading [`docs/research/`](research/README.md) and the frozen aggregates for scientific claims.
2. Use `tests/` to validate library behavior after environment setup.
3. Treat `experiments/` scripts as the historical research record with fail-closed outputs—not as a one-click reproduction pipeline.
4. Keep raw data, factors, and user-level artifacts out of Git.
