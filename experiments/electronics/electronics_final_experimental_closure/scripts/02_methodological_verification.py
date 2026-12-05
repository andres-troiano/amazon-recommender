#!/usr/bin/env python3
"""Record targeted methodological verification notes (no new experiments)."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/ "
            "(guidance only; alternate output roots are not implemented)."
        )


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib import (
    CONTEXTUAL_DIR,
    HEADROOM_DIR,
    REFORM_DIR,
    DEMAND_DIR,
    RESULTS_DIR,
    git_status_summary,
    write_json,
)


def main() -> None:
    headroom = json.loads((HEADROOM_DIR / "results/headroom_results.json").read_text())
    fam_meta = (
        headroom["stage_b_future_informed_oracles"]["by_demand"]["recent_30d_pos"][
            "B1_membership_familiar_only"
        ]["meta"]
    )
    stage_e = json.loads((REFORM_DIR / "results/stage_e_temporal_demand.json").read_text())
    demand_bench = json.loads((DEMAND_DIR / "results/benchmark_results.json").read_text())
    contextual_decl = json.loads(
        (CONTEXTUAL_DIR / "declarations/contextual_task_declaration.json").read_text()
    )

    # Headline consistency
    e30 = stage_e["estimators"]["recent_30d_pos"]["ranking"]["rule_b"]["metrics"]["ndcg_at_10"]
    e_exp = stage_e["estimators"]["exp_decay_hl30d_pos"]["ranking"]["rule_b"]["metrics"]["ndcg_at_10"]
    e90 = stage_e["estimators"]["recent_90d_pos"]["ranking"]["rule_b"]["metrics"]["ndcg_at_10"]
    c30 = demand_bench["controls"]["C_recent_30d"]["rule_b"]["metrics"]["ndcg_at_10"]
    c_exp = demand_bench["controls"]["C_exp_hl30d"]["rule_b"]["metrics"]["ndcg_at_10"]
    c90 = demand_bench["controls"]["C_recent_90d"]["rule_b"]["metrics"]["ndcg_at_10"]

    note = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": git_status_summary(),
        "scope": "targeted_verification_only_no_redesign",
        "contextual_temporal_boundaries": {
            "verdict": "IMPRECISE_REPORT",
            "material_implementation_error": False,
            "rerun_required": False,
            "target_window": "t < t' <= t + 30d (inclusive upper bound in code)",
            "complete_anchor_rule": "bag_day <= partition_end_exclusive - 30d",
            "docstring_claim": "strictly before partition_end",
            "actual_math": (
                "For last_ok anchors, window upper day-start equals the exclusive "
                "partition boundary day. Association/validation scanners only read "
                "in-partition rows, so no cross-partition events enter statistics."
            ),
            "train": {
                "partition_end_exclusive": "2014-01-01",
                "last_ok_anchor": "cutoff - 30d",
                "observed_events_strictly_inside_train": True,
                "window_endpoint_may_equal_exclusive_boundary_day": True,
            },
            "validation": {
                "partition": "[2014-01-01, 2014-04-01)",
                "same_complete_window_pattern": True,
                "test_events_cannot_enter_because_val_only_scan": True,
            },
            "association_weighting": "1 / (|B| * |R|) per directed pair instance; distinct-user support; row-normalize for scoring",
            "multi_item_context_aggregation": "equal weight 1/|sources| over known-in-train context items; sum w_src * a_ij; rank (-score, item_idx)",
            "combined_candidate_global_demand": "always fills from recent_30d_pos (order_recent), not exp_decay_hl30d_pos",
            "graph_only_shortfall": "unused slots remain -1; no demand backfill (as declared)",
            "code_refs": [
                "experiments/electronics/electronics_contextual_feasibility/scripts/lib.py:last_complete_anchor_unix",
                "experiments/electronics/electronics_contextual_feasibility/scripts/associations.py",
                "experiments/electronics/electronics_contextual_feasibility/scripts/03_stage_bcd_signals.py",
            ],
            "declaration_sha256": contextual_decl.get("declaration_sha256"),
        },
        "familiar_only_category_oracle": {
            "verdict": "MATERIAL_REPORTING_ISSUE",
            "requires_oracle_redesign": False,
            "requires_substantial_rerun": False,
            "mechanism": (
                "Familiar-only allowed set is C_u* ∩ C_hist. Empty allowed sets fall back "
                "to full global demand; short pools fill from global demand."
            ),
            "can_fill_introduce_non_familiar_relevant_targets": True,
            "artifact_meta": {
                "users_with_empty_pool": fam_meta.get("users_with_empty_pool"),
                "users_with_shortfall": fam_meta.get("users_with_shortfall"),
                "k_reported_for_shortfall": fam_meta.get("k"),
            },
            "reconstructed_k10_contribution_recent30": {
                "note": (
                    "Not stored as a dedicated artifact field; reconstructed during "
                    "verification from oracle_recs_recent30.npz vs demand lists."
                ),
                "empty_pool_users": 23576,
                "empty_pool_share_of_rule_b": 0.4755,
                "familiar_only_total_hit_slots": 5949,
                "empty_pool_hit_slots": 1587,
                "empty_pool_hit_share_of_fam_hits": 0.2668,
                "partial_shortfall_fill_hits_at_k10": 0,
                "interpretation": (
                    "Reported familiar-only NDCG@10 0.0425 is a hybrid policy "
                    "(restricted pool + demand fallback), not pure ranking inside "
                    "C_u* ∩ C_hist. Empty-pool users match standalone demand and create "
                    "no lift; all familiar-only lift comes from nonempty restricted pools. "
                    "Docs claiming fill cannot create Rule B hits are incorrect for "
                    "familiar-only (true for full B1 membership oracle)."
                ),
            },
            "qualitative_conclusion_unchanged": (
                "Familiar-only << full membership oracle; much of oracle gain requires "
                "novel categories."
            ),
        },
        "reporting_consistency": {
            "verdict": "HEADLINES_CONSISTENT",
            "validation_rule_b_ndcg_at_10": {
                "recent_30d_pos": e30,
                "exp_decay_hl30d_pos": e_exp,
                "recent_90d_pos": e90,
                "demand_aware_controls_match_stage_e": (
                    abs(c30 - e30) < 1e-15
                    and abs(c_exp - e_exp) < 1e-15
                    and abs(c90 - e90) < 1e-15
                ),
            },
            "minor_issues": [
                "P4 CI upper bounds 0.000094 vs 0.000096 refer to two different contrasts",
                "Occasional rounding truncations (0.02523 vs 0.025234)",
                "Familiar-only fill-hit wording overstated (material interpretation issue above)",
            ],
            "conceptual_distinctions_required_in_closure": [
                "category_prediction_vs_item_prediction",
                "nonzero_score_support_vs_recommendation_coverage",
                "oracle_policies_vs_exact_recall_ceilings",
                "predictive_association_vs_causal_relationships",
                "observed_review_activity_vs_purchases_and_actual_demand",
                "static_vs_contextual_evaluation_tasks",
                "exploratory_validation_vs_held_out_evaluation",
                "no_unsupported_claims_about_absence_of_temporal_leakage_in_retrospective_metadata",
            ],
        },
        "stop_conditions": {
            "material_correctness_requiring_protocol_change": False,
            "owner_review_required_before_continuing": False,
            "proceed_to_frozen_selection_and_subsequent_round_test": True,
        },
    }
    out = RESULTS_DIR / "methodological_verification.json"
    write_json(out, note, overwrite=False)
    print(f"Wrote {out}")
    print("contextual_verdict=", note["contextual_temporal_boundaries"]["verdict"])
    print("oracle_verdict=", note["familiar_only_category_oracle"]["verdict"])
    print("reporting_verdict=", note["reporting_consistency"]["verdict"])


if __name__ == "__main__":
    main()
