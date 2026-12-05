# Preservation inventory — Electronics final experimental closure

Recorded before subsequent-round Final scoring. Git checkpoint: `99a2a3d76ec2019217b29ca8d6720c3e04090b9c` on `main` (clean).

## Protected prior records (do not overwrite)

| Class | Paths |
|---|---|
| Protocol | `docs/local/evaluation_protocol.md`; `data/processed/protocol_v1/**` |
| Original M2b Test | `docs/local/m2b/**`; `docs/local/m2b_completion_report.md`; `artifacts/protocol_v1/runs/final_trainval_to_test/**`; `artifacts/protocol_v1/final_eval/final_trainval_to_test/M2B_20261204T061340Z_f00e2aba/**` |
| Pre-reformulation closure | `docs/local/amazon_electronics_experimental_closure.md` |
| Reformulation | `docs/local/electronics_reformulation/**`; `*_report.md` |
| Demand-aware personalization | `docs/local/electronics_demand_aware_personalization/**`; `*_report.md` |
| Category→item headroom | `docs/local/electronics_category_to_item_headroom/**`; `*_report.md` |
| Contextual feasibility | `docs/local/electronics_contextual_feasibility/**`; `*_report.md` |
| MovieLens (untouched) | `docs/local/m5_1/**`; `docs/local/m5_1_movielens_pilot_report.md`; `docs/local/movielens_1m_protocol_addendum.md`; `data/processed/movielens_1m/**`; `artifacts/movielens_1m/**` |
| Tracked code | `src/**`; `tests/**` |

## Subsequent-round namespace (new writes only)

`docs/local/electronics_final_experimental_closure/`

Machine-readable baseline: `results/preservation_baseline.json` (618 files).  
Post-eval verification: `results/preservation_verification.json` (`all_preserved: true`).

## Authorized data access for this round

- Allowed: Electronics `final_trainval_to_test` snapshot and corresponding Train+Val history for demand scores; preserved M2b Rule B per-user arrays for paired comparison.
- Blocked: MovieLens paths (read guard).
- Write policy: results only under this namespace; no writes into `artifacts/protocol_v1/runs` or `final_eval`.
