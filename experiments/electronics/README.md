# Electronics experiments (public research tree)

Public copies of Electronics research assets migrated from the private `docs/local/` archive (Stages 4b–4c).

Scientific reports: [`../../docs/research/README.md`](../../docs/research/README.md) · Reproducibility: [`../../docs/reproducibility.md`](../../docs/reproducibility.md) · Project overview: [`../../README.md`](../../README.md)

Public availability of these scripts and aggregates is **not** verified end-to-end reproduction.

## Namespaces

### Foundation and collaborative filtering (Stage 4b)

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

### Reformulation through experimental closure (Stage 4c)

Dependency order: **reformulation → demand-aware → (headroom ∥ contextual) → final closure**.

| Namespace | Role |
|---|---|
| `electronics_reformulation` | Category / temporal / demand signal discovery |
| `electronics_demand_aware_personalization` | Temporal demand rankers vs category affinity |
| `electronics_category_to_item_headroom` | Structural category→item retrieval limits |
| `electronics_contextual_feasibility` | Short-horizon contextual association feasibility |
| `electronics_final_experimental_closure` | Subsequent-round Final Test of selected Recent Popularity 30d |

Selected Electronics ranking policy (frozen): **`recent_30d_pos`**. Subsequent-round Test Rule B NDCG@10 ≈ **0.021113** vs RP90 ≈ **0.020475** (historical evidence; not re-run here).

MovieLens experiments live under [`../movielens/`](../movielens/).

## Publication sanitization

Most copied assets are **byte-identical** to private originals.

Where JSON contained personal absolute filesystem paths:

- Private originals remain under `docs/local/` (historical digests).
- Public files are **sanitized derivatives** with sibling `*.sanitization.json` provenance.
- Derivatives must **not** be cited as having the original file digest.

See `STAGE4B_COPY_MANIFEST.json` and `STAGE4C_COPY_MANIFEST.json`.

## Output protection (actual behavior)

| Class | Meaning | Status |
|---|---|---|
| **A. New output roots** | Alternate output directory for fresh runs | **Not implemented** |
| **B. Fail-closed on frozen paths** | Refuse overwrite of existing evidence | **Implemented** (`_refuse_overwrite`, exclusive create, early checks on key entrypoints) |
| **C. Fresh reproduction incomplete** | Needs output-root wiring and/or private inputs | Most runners |

Mentions of `artifacts/experiment_runtime/...` are **guidance only**, not implemented redirection.

## Historical replay vs fresh reproduction

1. **Historical replay** — pinned run IDs + local `artifacts/` + `data/processed/`; use **private** `docs/local/` originals for historical file digests; regenerate or restore omitted NPZ/Parquet/snapshots as needed.
2. **Fresh reproduction** — not fully wired; scripts fail closed rather than overwrite frozen public evidence.

## Private generated dependencies (Stage 4c)

These were **not** copied into the public tree:

| Artifact class | Typical producer | Consumers | Notes |
|---|---|---|---|
| `item_categories_dev.parquet` / category tables | reformulation | demand, headroom, contextual | Derived; ignored via `*.parquet` |
| Demand `snapshots/` (~81MB) | demand-aware historical robustness | demand plots/robustness | Ignored via `snapshots/` |
| Demand/score/rec NPZ arrays | demand / headroom / final | headroom, final | Ignored via `*.npz` |
| ItemKNN graph under `artifacts/protocol_v1/itemknn/...` | m2a_3 / m2b | contextual | Remains under ignored `artifacts/` |
| M2b final-eval per-user arrays | m2b | final closure | Remains under ignored `artifacts/` |
| Protocol snapshots | `prepare-data` / `build-snapshots` | all | Ignored `data/processed/` |

Historical replay therefore still requires the private archive and/or local generated artifacts. Silent fallbacks to `docs/local/` were not added.

## Private reports (later `docs/research/` publication)

- `electronics_reformulation_signal_discovery_report.md`
- `electronics_demand_aware_personalization_report.md`
- `electronics_category_to_item_headroom_report.md`
- `electronics_contextual_feasibility_report.md`
- `electronics_final_experimental_closure.md`
- plus earlier CF completion reports / `evaluation_protocol.md`

## Conventions

- `docs/local/` remains the frozen private historical archive.
- `experiments/electronics/` is the maintained public research tree.
- Do not train/score through these scripts as routine documentation work without an explicit reproduction plan.
