# Research documentation

Public scientific documentation for the Amazon Electronics and MovieLens 1M research programs.

Project overview: [`../../README.md`](../../README.md) · Reproducibility: [`../reproducibility.md`](../reproducibility.md) · Datasets: [`../../data/README.md`](../../data/README.md)

Experimental assets live under [`experiments/electronics/`](../../experiments/electronics/) and [`experiments/movielens/`](../../experiments/movielens/). This directory holds **reports and navigation**, not duplicated figure or result trees.

**Recommended detailed starting points**

- [Electronics final closure](electronics_final_closure.md) — Validation-selected **Recent Popularity 30d**; subsequent-round Test reuse caveats.
- [MovieLens final closure](movielens_final_closure.md) — Validation-selected **S1-G025** (Signed Implicit ALS + γ=0.25); primary and nested 28-day Test.

Protocols: [evaluation protocol](evaluation_protocol.md) · [MovieLens 1M protocol addendum](movielens_1m_protocol_addendum.md)

---

## Electronics (chronological)

1. **Dataset characterization and evaluation protocol** — [M0.1 data audit](electronics/m0_1_data_audit_report.md) · [evaluation protocol](evaluation_protocol.md) · experiments: [`m0_1`](../../experiments/electronics/m0_1/)
2. **Initial collaborative-filtering benchmark** — [M1.2 baselines](electronics/m1_2_completion_report.md) · [M2a ALS grid](electronics/m2a_completion_report.md) · [M2a.2](electronics/m2a_2_completion_report.md) · [M2a.3 ItemKNN](electronics/m2a_3_completion_report.md) · [M2a.4 hybrid](electronics/m2a_4_completion_report.md) · [M2b Final/Test](electronics/m2b_completion_report.md)
3. **Personalization diagnostics** — [M2a.1](electronics/m2a_1_completion_report.md) · experiments: [`m2a_1`](../../experiments/electronics/m2a_1/)
4. **Category-interest reformulation** — [signal discovery](electronics/electronics_reformulation_signal_discovery_report.md) · [`electronics_reformulation`](../../experiments/electronics/electronics_reformulation/)
5. **Demand-aware personalization** — [report](electronics/electronics_demand_aware_personalization_report.md) · [`electronics_demand_aware_personalization`](../../experiments/electronics/electronics_demand_aware_personalization/)
6. **Category-to-item structural headroom** — [report](electronics/electronics_category_to_item_headroom_report.md) · [`electronics_category_to_item_headroom`](../../experiments/electronics/electronics_category_to_item_headroom/)
7. **Contextual feasibility** — [report](electronics/electronics_contextual_feasibility_report.md) · [`electronics_contextual_feasibility`](../../experiments/electronics/electronics_contextual_feasibility/)
8. **Final experimental closure** — [Electronics final closure](electronics_final_closure.md) · experiments: [`electronics_final_experimental_closure`](../../experiments/electronics/electronics_final_experimental_closure/)

Historical (superseded selection context): [earlier Electronics closure (90d era)](electronics/amazon_electronics_experimental_closure.md)

---

## MovieLens 1M (chronological)

1. **Complementary-domain pilot** — [pilot report](movielens/m5_1_movielens_pilot_report.md) · [`m5_1`](../../experiments/movielens/m5_1/) · [protocol addendum](movielens_1m_protocol_addendum.md)
2. **Feedback representation design** — [design report](movielens/movielens_feedback_representation_design_report.md) · [`movielens_feedback_design`](../../experiments/movielens/movielens_feedback_design/)
3. **Three-task feedback benchmark** — [benchmark report](movielens/movielens_feedback_representation_benchmark_report.md) · [`movielens_feedback_benchmark`](../../experiments/movielens/movielens_feedback_benchmark/)
4. **Personalization shrinkage** — [shrinkage report](movielens/movielens_personalization_shrinkage_report.md) · [`movielens_personalization_shrinkage`](../../experiments/movielens/movielens_personalization_shrinkage/)
5. **Frozen final evaluation** — [MovieLens final closure](movielens_final_closure.md) · [`movielens_final_evaluation`](../../experiments/movielens/movielens_final_evaluation/)

---

## Notes

- Private originals remain under `docs/local/` (ignored archive). Public copies may differ where paths were rewritten or known errata corrected.
- Nested `declaration_sha256` values in JSON are **canonical-content fingerprints**, not necessarily raw file SHA-256 digests of the on-disk JSON.
- Sanitized experiment JSON derivatives under `experiments/` have sibling `*.sanitization.json` provenance; do not treat them as byte-identical to private originals.
- Generated factors, cohorts, NPZ/Parquet arrays, and dataset files remain private / ignored.
- Publication provenance: [`STAGE5_PUBLICATION_MANIFEST.json`](STAGE5_PUBLICATION_MANIFEST.json)
