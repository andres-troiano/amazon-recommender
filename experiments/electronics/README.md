# Electronics experiments (public research tree)

Stage 4b migration of the foundation and collaborative-filtering chain from the private `docs/local/` archive.

Public availability of these scripts and aggregates is **not** verified end-to-end reproduction.

## Namespaces

| Namespace | Role |
|---|---|
| `m0_1` | Data characterization and split feasibility |
| `m1_1b` | Scoring/metrics smoke check (synthetic factors) |
| `m1_2` | Protocol baseline benchmark analysis |
| `m2a` | ALS Validation grid analysis |
| `m2a_1` | Personalization diagnostics (`diag_lib`) |
| `m2a_2` | Informed ALS follow-up |
| `m2a_3` | ItemKNN |
| `m2a_4` | Hybrid reranking |
| `m2b` | Frozen Final / Test evaluation |

Later Electronics reformulation studies and MovieLens are **not** in this tree yet.

## Publication sanitization

Most copied assets are **byte-identical** to the private originals.

A small number of JSON files contained personal absolute filesystem paths. For those files:

- The **private original** remains unchanged under `docs/local/` (historical digest).
- The **public file** at the corresponding `experiments/electronics/...` path is a **sanitized derivative**.
- Each derivative has a sibling `*.sanitization.json` recording original SHA-256, derivative SHA-256, and the nature of the edits.
- Sanitized derivatives must **not** be cited as having the original file digest.
- Scientific metrics, experiment IDs, and relative historical commands were preserved; only personal absolute path prefixes were rewritten to repository-relative paths.

See `STAGE4B_COPY_MANIFEST.json` → `publication_sanitization`.

## Output protection (actual behavior)

| Class | Meaning | Stage 4b status |
|---|---|---|
| **A. New output roots** | Script accepts an alternate output directory for fresh runs | **Not implemented** (0 scripts) |
| **B. Fail-closed on frozen paths** | Refuses to overwrite existing declarations/results/plots/tables | **Implemented** via `_refuse_overwrite` and/or exclusive `open(..., "x")` / `write_json_once` |
| **C. Needs more work for fresh reproduction** | Would require output-root wiring and/or private inputs | Most runners |

README text and error-message mentions of `artifacts/experiment_runtime/...` are **guidance only**, not implemented redirection.

Several expensive entrypoints also refuse early when frozen outputs already exist (for example `m2a_1/run_diagnostics.py`, `m2a_1/make_plots.py`, `m2b/analyze_m2b.py`, and existing M2b Stage C guards).

## Historical replay vs fresh reproduction

1. **Historical replay** — reuse pinned run IDs and retained local `artifacts/` + `data/processed/` trees; use **private** `docs/local/` originals when verifying historical declaration/file digests.
2. **Fresh reproduction** — not fully wired; scripts fail closed rather than overwrite frozen public evidence.

### Historical fingerprint scripts

Frozen fingerprint JSON under `m2b/results/` (and related) records the **original execution layout** (`docs/local/...` paths and original script bytes).

The adapted public `fingerprint_originals.py` copies hash **migrated** trees under `experiments/electronics/` for *new* fingerprint writes. Those new writes are migration-era verification aids, **not** substitutes for the original fingerprint records. Do not reinterpret historical fingerprint hashes as hashes of the migrated public files.

## Private dependencies (still required for replay)

- `data/processed/protocol_v1/` snapshots
- `artifacts/protocol_v1/` factors, graphs, runs, final models
- Private reports under `docs/local/*_completion_report.md`, `evaluation_protocol.md`
- Some plot regeneration inputs (for example `plot_cache.npz`) intentionally omitted from the public tree

## Conventions

- Original private copies remain under `docs/local/` (unchanged historical archive).
- Public copies under `experiments/` are the maintained publication tree after Stage 4b.
- Do not train/score through these scripts as part of ordinary documentation work without an explicit reproduction plan.
