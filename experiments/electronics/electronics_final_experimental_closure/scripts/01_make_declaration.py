#!/usr/bin/env python3
"""Freeze subsequent-round model selection BEFORE opening Final Test evaluation."""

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
    DECL_DIR,
    FINAL_SNAPSHOT_DIR,
    M2B_BENCHMARK_ID,
    M2B_PER_USER_RULE_B,
    M2B_RECENT90_METRICS,
    REF_TEST_RECENT_90D_NDCG10,
    REF_VAL_EXP_HL30_NDCG10,
    REF_VAL_RECENT_30D_NDCG10,
    REF_VAL_RECENT_90D_NDCG10,
    BOOTSTRAP_N,
    BOOTSTRAP_SEED,
    canonical_json_hash,
    git_status_summary,
    sha256_file,
    write_json,
)


def main() -> None:
    snap_manifest = json.loads((FINAL_SNAPSHOT_DIR / "snapshot_manifest.json").read_text())
    recent90_metrics = json.loads(M2B_RECENT90_METRICS.read_text())
    observed_test_ndcg = float(recent90_metrics["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"])
    if abs(observed_test_ndcg - REF_TEST_RECENT_90D_NDCG10) > 1e-12:
        raise RuntimeError(
            f"Preserved M2b recent_90d Test NDCG mismatch: {observed_test_ndcg} vs {REF_TEST_RECENT_90D_NDCG10}"
        )

    decl = {
        "schema_version": "1.0",
        "study": "Amazon Electronics — Final Experimental Closure (Subsequent-Round Test)",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen_before_final_scoring": True,
        "owner_decision": {
            "exploratory_modeling_phase_closed": True,
            "movielens_authorized_in_this_milestone": False,
            "no_new_models": True,
            "no_post_hoc_selection_on_test": True,
        },
        "snapshot_id": "final_trainval_to_test",
        "cutoff_utc": snap_manifest["cutoff_utc"],
        "cutoff_unix": snap_manifest["cutoff_unix"],
        "mapping_version": snap_manifest["mapping_version"],
        "git_at_declaration": git_status_summary(),
        "protocol": {
            "name": "Protocol v1",
            "invariants": [
                "global_temporal_cutoff",
                "historical_candidate_catalog",
                "all_rating_seen_item_masking",
                "positive_relevance_rating_ge_4",
                "rule_a_rule_b_cohort_semantics",
                "cold_user_cohort",
                "exact_full_catalog_ranking",
                "existing_ranking_metric_definitions",
                "macro_binary_ndcg_at_10_rule_b_primary",
                "deterministic_tie_breaking",
            ],
            "positive_target_definition": "rating >= 4",
            "seen_item_masking": "all historical ratings (1-5)",
            "candidate_universe": "I_H excluding S_u",
        },
        "holdout_status": {
            "label": "subsequent_round_on_previously_used_test_split",
            "description": (
                "This evaluation uses the same final_trainval_to_test split previously "
                "scored in M2b. It is NOT a previously unseen independent holdout for the "
                "overall Electronics research program. The two new demand estimators were "
                "developed and selected using Train+Validation only."
            ),
        },
        "immutable_m2b_record": {
            "benchmark_id": M2B_BENCHMARK_ID,
            "selected_ranking_model": "recent_90d_pos / Recent Popularity 90d",
            "selected_rating_model": "user_item_bias_lambda_5",
            "test_rule_b_ndcg_at_10": REF_TEST_RECENT_90D_NDCG10,
            "ranking_metrics_path": str(M2B_RECENT90_METRICS),
            "ranking_metrics_sha256": sha256_file(M2B_RECENT90_METRICS),
            "per_user_rule_b_path": str(M2B_PER_USER_RULE_B),
            "per_user_rule_b_sha256": sha256_file(M2B_PER_USER_RULE_B),
            "must_remain_unchanged": True,
        },
        "subsequent_round_selection": {
            "primary_item_ranking_model": {
                "id": "recent_30d_pos",
                "definition": "positive review counts in [cutoff-30d, cutoff)",
                "selection_basis": "best_global_rule_b_validation_ndcg_at_10_among_temporal_demand_estimators",
                "validation_rule_b_ndcg_at_10": REF_VAL_RECENT_30D_NDCG10,
                "validation_relative_lift_vs_recent_90d": (
                    REF_VAL_RECENT_30D_NDCG10 / REF_VAL_RECENT_90D_NDCG10 - 1.0
                ),
            },
            "secondary_temporal_demand_alternative": {
                "id": "exp_decay_hl30d_pos",
                "definition": "sum over history positives of 2^(-(cutoff-t_days)/30)",
                "selection_basis": [
                    "second_best_rule_b_validation_ndcg_at_10",
                    "stronger_aggregate_future_review_volume_association",
                    "broader_nonzero_score_support",
                    "historical_robustness_july_2013",
                    "incrementally_maintainable_demand_score",
                ],
                "validation_rule_b_ndcg_at_10": REF_VAL_EXP_HL30_NDCG10,
                "validation_relative_lift_vs_recent_90d": (
                    REF_VAL_EXP_HL30_NDCG10 / REF_VAL_RECENT_90D_NDCG10 - 1.0
                ),
            },
            "historical_reference": {
                "id": "recent_90d_pos",
                "role": "original_m2b_selected_ranking_model",
                "validation_rule_b_ndcg_at_10": REF_VAL_RECENT_90D_NDCG10,
                "test_rule_b_ndcg_at_10_preserved": REF_TEST_RECENT_90D_NDCG10,
            },
            "explicitly_not_selected_for_final_scoring": [
                "P4_damped_category_affinity",
                "other_category_conditioned_models",
                "contextual_associations",
                "als_explicit",
                "als_implicit",
                "itemknn",
                "hybrid",
            ],
            "no_retuning_on_test": True,
            "selection_frozen_before_test_access_for_new_estimators": True,
        },
        "score_construction": {
            "history_source": "Train + Validation interactions preceding Final cutoff",
            "recent_30d_window": "[cutoff_unix - 30*86400, cutoff_unix)",
            "exp_decay_half_life_days": 30.0,
            "positive_only_counts": True,
            "tie_break": "(-D_i, -hist_pos_count[i], item_idx[i])",
        },
        "evaluation": {
            "cohorts": ["rule_a", "rule_b", "cold_users"],
            "primary_cohort": "rule_b",
            "primary_metric": "macro_binary_ndcg_at_10",
            "k_values": [5, 10, 20],
            "report": [
                "precision_recall_ndcg_at_5_10_20",
                "catalog_coverage_at_10",
                "user_activity_segments",
                "target_recall_by_item_popularity_tier",
                "recommendation_slot_allocation_by_item_popularity_tier",
            ],
            "paired_comparisons": [
                "recent_30d_pos vs preserved recent_90d_pos (M2b per-user Rule B)",
                "exp_decay_hl30d_pos vs preserved recent_90d_pos (M2b per-user Rule B)",
                "recent_30d_pos vs exp_decay_hl30d_pos (newly computed per-user)",
            ],
            "bootstrap": {
                "n_replicates": BOOTSTRAP_N,
                "seed": BOOTSTRAP_SEED,
                "interval_label": "exploratory_individual_unadjusted",
            },
            "rating_prediction": {
                "rerun": False,
                "preserved_selected_model": "user_item_bias_lambda_5",
                "preserved_test_rmse": 1.0926,
            },
        },
        "write_policy": {
            "results_namespace": "experiments/electronics/electronics_final_experimental_closure/",
            "do_not_overwrite_m2b_artifacts": True,
            "do_not_modify_movielens": True,
            "do_not_modify_protocol_v1_runs": True,
        },
    }
    decl["declaration_sha256"] = canonical_json_hash(decl)
    out = DECL_DIR / "subsequent_round_evaluation_declaration.json"
    write_json(out, decl, overwrite=False)
    print(f"Frozen declaration -> {out}")
    print(f"declaration_sha256={decl['declaration_sha256']}")
    print(
        "Primary:",
        decl["subsequent_round_selection"]["primary_item_ranking_model"]["id"],
        "| Secondary:",
        decl["subsequent_round_selection"]["secondary_temporal_demand_alternative"]["id"],
    )


if __name__ == "__main__":
    main()
