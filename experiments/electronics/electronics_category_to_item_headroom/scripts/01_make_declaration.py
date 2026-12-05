#!/usr/bin/env python3
"""Freeze diagnostic definitions before running oracle / ceiling analyses."""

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
    CATEGORY_PARTITIONS_SUMMARY,
    DECL_DIR,
    DEMAND_DIR,
    DEMAND_NAMES,
    DEV_SNAPSHOT_DIR,
    ITEM_CATEGORIES_PARQUET,
    K_EVAL,
    K_RANK,
    PRIMARY_DEMAND,
    PRIMARY_K,
    REF_EXP_HL30_NDCG10,
    REF_L2_POOLED_CATS,
    REF_P4_NDCG10,
    REF_RECENT_30D_NDCG10,
    REF_RULE_B_TARGETS,
    REF_RULE_B_USERS,
    REFORM_DIR,
    SECONDARY_K,
    canonical_json_hash,
    git_status_summary,
    sha256_file,
    write_json,
)


def main() -> None:
    git = git_status_summary()
    decl = {
        "schema_version": "1.0",
        "study": "Amazon Electronics — Category-to-Item Predictive Headroom Analysis",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen_before_diagnostics": True,
        "nature": "oracle_and_diagnostic_analysis_not_model_development",
        "snapshot_id": "dev_train_to_val",
        "cutoff_utc": "2014-01-01T00:00:00Z",
        "cutoff_unix": 1388534400,
        "snapshot_dir": str(DEV_SNAPSHOT_DIR),
        "git_at_declaration": git,
        "primary_population": {
            "cohort": "rule_b",
            "expected_users": REF_RULE_B_USERS,
            "expected_targets": REF_RULE_B_TARGETS,
            "relevance": "rating >= 4, unseen, in historical catalog",
        },
        "taxonomy": {
            "partition": "L2_pooled",
            "num_categories": REF_L2_POOLED_CATS,
            "item_categories_parquet": str(ITEM_CATEGORIES_PARQUET),
            "item_categories_parquet_sha256": sha256_file(ITEM_CATEGORIES_PARQUET),
            "partitions_summary": str(CATEGORY_PARTITIONS_SUMMARY),
        },
        "demand_estimators": {
            "authorized": list(DEMAND_NAMES),
            "primary": PRIMARY_DEMAND,
            "no_additional_estimators": True,
            "reference_rule_b_ndcg_at_10": {
                "recent_30d_pos": REF_RECENT_30D_NDCG10,
                "exp_decay_hl30d_pos": REF_EXP_HL30_NDCG10,
                "P4": REF_P4_NDCG10,
            },
        },
        "p4_reference": {
            "id": "P4",
            "demand": "recent_30d_pos",
            "profile": "all_interactions",
            "kappa": 50.0,
            "beta": 0.25,
            "source_namespace": str(DEMAND_DIR),
            "note": "Comparison baseline only; not re-tuned in this milestone",
        },
        "protocol_invariants": [
            "global_temporal_cutoff",
            "historical_candidate_catalog",
            "all_rating_seen_item_masking",
            "positive_relevance_rating_ge_4",
            "rule_a_rule_b_cohort_semantics",
            "existing_metric_definitions",
            "deterministic_item_ranking_and_tie_breaking",
            "no_electronics_test_access",
            "no_movielens_access",
        ],
        "stages": {
            "A_target_rank_decomposition": {
                "ranks": ["r_global", "r_within_category"],
                "one_based_after_seen_mask": True,
                "within_category_equiv_to_filtered_global": True,
                "K_values": list(K_RANK),
                "feasibility_groups_at": [PRIMARY_K, SECONDARY_K],
            },
            "B_future_informed_oracles": {
                "warning": "Deliberately future-informed; not deployable models",
                "B1_perfect_category_membership": {
                    "policy": "Restrict to C_u*; rank by global temporal demand order",
                },
                "B2_perfect_category_frequency": {
                    "score": "s_ui = q_u*(c_i) * D_i / D_c",
                    "candidate_pool": "oracle-relevant categories only",
                    "no_epsilon_demand": True,
                },
                "optional_familiar_membership": {
                    "policy": "Restrict to C_u* intersect historically observed categories",
                    "demand": PRIMARY_DEMAND,
                },
                "eval_K": list(K_EVAL),
            },
            "C_optimal_category_allocation_ceiling": {
                "objective": "maximize hit count (Recall), not NDCG",
                "method": "exact dynamic programming over category hit curves",
                "K_values": list(K_RANK),
                "ndcg_relaxation": "optimistic placement of H*(K) hits in first positions",
            },
            "D_bottleneck_characterization": {
                "between_category": True,
                "within_category": True,
            },
        },
        "exclusions": [
            "no_new_model_training",
            "no_tuning_of_damped_category_affinity",
            "no_additional_category_granularities",
            "no_content_features_or_embeddings",
            "no_learning_to_rank",
            "no_contextual_or_sequential_benchmark",
            "no_additional_historical_snapshots",
            "no_electronics_test",
            "no_movielens",
            "no_modification_of_prior_canonical_artifacts",
        ],
        "prior_namespaces_read_only": {
            "reformulation": str(REFORM_DIR),
            "demand_aware_personalization": str(DEMAND_DIR),
        },
    }
    decl["declaration_sha256"] = canonical_json_hash(decl)
    path = DECL_DIR / "diagnostic_declaration.json"
    write_json(path, decl, overwrite=False)
    print(f"Wrote declaration {path}")
    print(f"sha256={decl['declaration_sha256']}")
    print(f"git={git}")


if __name__ == "__main__":
    main()
