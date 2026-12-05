#!/usr/bin/env python3
"""Freeze the contextual task definition before observing predictive results."""

from __future__ import annotations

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
    CANDIDATE_BUDGETS,
    CATEGORY_KAPPA,
    CATEGORY_TOP_K,
    DAY_SECONDS,
    DECL_DIR,
    DECISION_ABS_RECALL100_PP,
    DEV_SNAPSHOT_DIR,
    HORIZON_COMPARISON_DAYS,
    ITEMKNN_GRAPH_DIR,
    ITEM_CATEGORIES_PARQUET,
    N_CATS_L2,
    OPTIONAL_ITEMKNN_CONFIG,
    PRIMARY_HORIZON_DAYS,
    PRIMARY_RECALL_K,
    REFORM_RESULTS,
    SHUFFLE_SEEDS,
    TRAIN_CUTOFF_UNIX,
    VAL_END_UNIX,
    canonical_json_hash,
    git_status_summary,
    sha256_file,
    write_json,
)


def main() -> None:
    cat_sha = sha256_file(ITEM_CATEGORIES_PARQUET)
    itemknn_available = (ITEMKNN_GRAPH_DIR / "neighbor_graph.npz").exists()

    decl = {
        "schema_version": "1.0",
        "study": "Amazon Electronics — Contextual Recommendation Feasibility Study",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen_before_predictive_results": True,
        "nature": "bounded_feasibility_diagnostics_not_production_recommender",
        "snapshot_id": "dev_train_to_val",
        "cutoff_utc": "2014-01-01T00:00:00Z",
        "cutoff_unix": TRAIN_CUTOFF_UNIX,
        "validation_end_exclusive_utc": "2014-04-01T00:00:00Z",
        "validation_end_exclusive_unix": VAL_END_UNIX,
        "snapshot_dir": str(DEV_SNAPSHOT_DIR),
        "git_at_declaration": git_status_summary(),
        "metrics_comparability": {
            "not_directly_comparable_to_static_benchmark": True,
            "reason": (
                "New prediction unit (user, active-date) with short-horizon future positives "
                "conditional on eligible targets; distinct from Protocol v1 global-window Rule B."
            ),
        },
        "task_definition": {
            "prediction_unit": "(user u, active date t)",
            "context_bag": "All reviews by u on date t (unordered; positive and non-positive)",
            "same_day_policy": [
                "no within-day order",
                "no same-day source-to-target prediction",
                "mask every reviewed product regardless of rating",
                "future targets strictly on subsequent dates",
            ],
            "timestamp_semantics": "review-submission dates; not purchase/browse/consumption times",
            "candidate_catalog": "I_train fixed; no new-item cold-start models",
            "eligible_targets": (
                "j in I_train, not in H_u(t), positive review (rating >= 4) with t < t' <= t+H"
            ),
            "primary_horizon_days": PRIMARY_HORIZON_DAYS,
            "horizon_characterization_days": list(HORIZON_COMPARISON_DAYS),
            "conditional_ranking": (
                "Evaluate item ranking conditional on >=1 eligible positive target in horizon; "
                "construct contexts before checking targets; retain inventory of all valid contexts"
            ),
            "prediction_time": "end of date t",
        },
        "temporal_protocol": {
            "association_estimation": {
                "source": "Train only",
                "complete_window_required": True,
                "no_truncated_windows_near_train_boundary": True,
                "frozen_before_validation": True,
                "products_not_yet_globally_observed_at_historical_anchor": (
                    "Associations only count destination items already in the eventual I_train "
                    "catalog indices; no event outside Train may enter association statistics. "
                    "Items whose first Train review is after an historical anchor day are still "
                    "in I_train retrospectively for candidate membership, but association events "
                    "only accumulate from observed Train reviews within the complete window."
                ),
            },
            "validation_context_selection": {
                "rule": (
                    "For each user, first active date in Validation whose complete H-day future "
                    "window lies inside Validation"
                ),
                "depends_only_on": [
                    "user_identity",
                    "observed_active_dates",
                    "partition_boundaries",
                    "declared_horizon",
                ],
                "must_not_depend_on": [
                    "subsequent_return",
                    "future_ratings",
                    "future_target_eligibility",
                    "historical_association_support",
                ],
                "max_contexts_per_user": 1,
                "retain_unsupported_contexts": True,
                "distinguish_known_vs_new_users": True,
            },
            "prediction_time_state": {
                "user_history_through_anchor_date": True,
                "seen_mask_through_anchor_date": True,
                "demand_updated_through_anchor_date": True,
                "item_and_category_associations_frozen_from_train": True,
                "no_future_interactions_in_features": True,
            },
        },
        "taxonomy": {
            "partition": "L2_pooled",
            "num_categories": N_CATS_L2,
            "item_categories_parquet": str(ITEM_CATEGORIES_PARQUET),
            "item_categories_parquet_sha256": cat_sha,
            "pooling_policy": "existing Train-only L2_pooled from reformulation study",
            "kappa_static_reference": CATEGORY_KAPPA,
        },
        "stage_b_category_associations": {
            "source": "category distribution of context bag (equal item weight; all ratings)",
            "destination": "category distribution of eligible future positive targets",
            "multiplicity_policy": (
                "Each complete-window Train context contributes total mass 1 via the outer product "
                "of the bag category distribution and the destination positive-target category "
                "distribution (equal weight per target)."
            ),
            "regularization": {
                "kappa": CATEGORY_KAPPA,
                "rationale": (
                    "Reuse κ=50 from prior static category-profile studies: moderate shrinkage "
                    "that avoided overconfident sparse profiles without hyperparameter search."
                ),
                "prior": (
                    "Train complete-window destination-category marginal induced by association events"
                ),
            },
            "no_hyperparameter_optimization": True,
            "category_eval_ks": [CATEGORY_TOP_K],
            "predictors": [
                "recent_global_pos_category_30d_at_anchor",
                "static_user_all_interactions_kappa50_through_anchor",
                "context_bag_only_regularized_kappa50",
                "contextual_category_association_predictor",
            ],
        },
        "stage_c_item_associations": {
            "direction": "i in context bag -> j eligible future positive target within H days",
            "exclude_self_associations": True,
            "exclude_same_day": True,
            "event_weight": "1 / (|B| * |R|) per (i,j) from each complete-window Train context",
            "primary_support_statistic": "distinct_supporting_users",
            "secondary_statistics": ["raw_event_mass", "source_item_support", "destination_marginal"],
            "normalized_score": "a_ij = n_users_ij / sum_k n_users_ik",
            "multi_source_aggregation": "equal source weights; sum then renormalize not required for ranking",
            "support_thresholds_descriptive_only": [1, 2, 5, 10],
            "variable_budget_retrieval_label": "variable-budget graph-neighbor retrieval (not Recall@K)",
        },
        "stage_d_candidate_retrieval": {
            "budgets_K": list(CANDIDATE_BUDGETS),
            "primary_diagnostic": f"Recall@{PRIMARY_RECALL_K}",
            "global_demand_references": ["recent_popularity_30d", "exp_decay_hl30d"],
            "demand_as_of": "positives through end of anchor date; cache by active date",
            "tie_break": "(-score, -hist_pos_count, item_idx)",
            "seen_mask": "all reviewed items through anchor date",
            "association_heuristic": "normalized distinct-user support a_ij; equal source aggregation",
            "graph_only_allows_shortfall": True,
            "combined_allocation": {
                "graph_slots": "floor(K/2)",
                "remainder_from_global_demand": True,
                "fill_shortfall_from_demand": True,
                "deduplicate": True,
                "single_predeclared_ratio": True,
            },
            "no_reranker": True,
            "no_allocation_search": True,
            "bootstrap": {
                "paired_user_level": True,
                "n_replicates": 2000,
                "seed": 20261204,
                "label": "exploratory_individual_unadjusted",
            },
        },
        "stage_e_controls": {
            "run_if": "contextual retrieval produces useful incremental results",
            "E1_shuffled_context": {
                "seeds": list(SHUFFLE_SEEDS),
                "strata": "bag_size_bin x anchor_day_bin",
                "preserve": [
                    "recipient_user",
                    "prediction_date",
                    "true_seen_mask",
                    "candidate_universe",
                    "true_targets",
                    "global_demand",
                    "candidate_budget",
                ],
                "preserve_bag_size_exactly_where_feasible": True,
            },
            "E2_earlier_context": {
                "replace_with": "immediately preceding historical active-date bag for same user",
                "paired_subpopulation_only": True,
            },
        },
        "optional_itemknn_comparison": {
            "enabled_if_available": itemknn_available,
            "artifact": str(ITEMKNN_GRAPH_DIR) if itemknn_available else None,
            "config_id": OPTIONAL_ITEMKNN_CONFIG if itemknn_available else None,
            "policy": (
                "Reuse existing Train-only neighbor graph without retraining; score candidates "
                "from current context bags under the same fixed budgets. If unavailable or "
                "adaptation is substantial, state that temporal specificity is not isolated."
            ),
            "do_not_retrain": True,
        },
        "decision_framework": {
            "A_proceed_minimal_contextual_recommender": {
                "requires": [
                    "sufficient_evaluation_cohort",
                    "useful_association_coverage",
                    "incremental_candidate_recall_over_updated_global_demand",
                    "aligned_context_beats_shuffled",
                    "non_negligible_targets_missed_by_global_demand_recovered",
                ],
                "operational_reference_abs_macro_recall100_improvement": DECISION_ABS_RECALL100_PP,
                "note": "Portfolio convention, not a validated business threshold; assess effect sizes and coverage.",
            },
            "B_limited_category_contextual_direction": {
                "when": [
                    "item_associations_too_sparse",
                    "category_associations_materially_beat_static_and_direct_recurrence",
                    "improvements_include_novel_categories",
                ],
                "note": "Category improvement alone does not authorize another item-ranking experiment.",
            },
            "C_retain_as_diagnostic_finding": {
                "when": [
                    "genuine_user_alignment",
                    "gains_too_small_concentrated_or_unstable",
                    "fixed_budget_combinations_fail_to_improve_demand_materially",
                ]
            },
            "D_close_contextual_direction": {
                "when": [
                    "insufficient_cohort",
                    "association_support_too_sparse",
                    "poor_coverage_or_recoverability",
                    "no_useful_incremental_retrieval",
                    "disproportionate_implementation_burden",
                ]
            },
            "at_most_one_subsequent_modeling_direction": True,
            "do_not_auto_expand_to_embeddings_neural_new_datasets": True,
        },
        "exclusions": [
            "no_electronics_test_access",
            "no_movielens_access_or_modification",
            "no_canonical_protocol_modification",
            "no_overwrite_prior_experimental_results",
            "no_static_category_affinity_retuning",
            "no_als_or_itemknn_retraining",
            "no_sequential_neural",
            "no_content_embeddings",
            "no_llm_or_vector_db",
            "no_also_bought_also_viewed_salesrank_price",
            "no_learning_to_rank",
            "no_final_contextual_model",
            "no_reranker",
            "no_validation_tuned_horizon_or_thresholds",
            "no_automatic_commit",
            "no_automatic_next_milestone",
        ],
        "integrity_checks_required": [
            "train_association_windows_never_enter_validation",
            "validation_windows_never_enter_test",
            "anchor_selection_independent_of_future_targets",
            "same_day_not_ordered_transitions",
            "targets_strictly_after_prediction_date",
            "demand_uses_no_later_interactions",
            "candidate_catalog_fixed_to_train",
            "all_reviewed_items_masked",
            "identical_evaluation_populations",
            "fixed_budget_deduplicated",
            "unsupported_contexts_retained",
            "consistent_denominators",
            "canonical_artifacts_unchanged",
        ],
        "prior_artifacts_reused_read_only": {
            "item_categories": str(ITEM_CATEGORIES_PARQUET),
            "reformulation_results": str(REFORM_RESULTS),
            "protocol_dev_snapshot": str(DEV_SNAPSHOT_DIR),
        },
    }
    decl["declaration_sha256"] = canonical_json_hash(decl)
    out = DECL_DIR / "contextual_task_declaration.json"
    write_json(out, decl, overwrite=False)
    print(f"Wrote {out}")
    print(f"declaration_sha256={decl['declaration_sha256']}")
    print(f"git={decl['git_at_declaration']}")


if __name__ == "__main__":
    main()
