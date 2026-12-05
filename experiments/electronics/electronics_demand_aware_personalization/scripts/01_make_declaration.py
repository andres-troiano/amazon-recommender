#!/usr/bin/env python3
"""Freeze the experimental declaration BEFORE any new Validation ranking scores."""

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
    CATEGORY_PARTITIONS_SUMMARY,
    DECL_DIR,
    DECISION_THRESHOLD_REL,
    DEV_SNAPSHOT_DIR,
    ITEM_CATEGORIES_PARQUET,
    REF_EXP_HL30_NDCG10,
    REF_RECENT_30D_NDCG10,
    REF_RECENT_90D_NDCG10,
    REFORM_DIR,
    canonical_json_hash,
    git_status_summary,
    sha256_file,
    write_json,
)


def main() -> None:
    cat_summary = json.loads(CATEGORY_PARTITIONS_SUMMARY.read_text())
    cat_sha = sha256_file(ITEM_CATEGORIES_PARQUET)
    if cat_sha != cat_summary["item_categories_parquet_sha256"]:
        raise RuntimeError("item_categories_dev.parquet SHA mismatch vs category_partitions_summary")

    snap_manifest = json.loads((DEV_SNAPSHOT_DIR / "snapshot_manifest.json").read_text())

    configurations = [
        {"id": "P1", "demand": "recent_30d_pos", "profile": "pos_only", "kappa": 50.0, "beta": 0.10},
        {"id": "P2", "demand": "recent_30d_pos", "profile": "pos_only", "kappa": 50.0, "beta": 0.25},
        {"id": "P3", "demand": "recent_30d_pos", "profile": "all_interactions", "kappa": 50.0, "beta": 0.10},
        {"id": "P4", "demand": "recent_30d_pos", "profile": "all_interactions", "kappa": 50.0, "beta": 0.25},
        {"id": "P5", "demand": "exp_decay_hl30d_pos", "profile": "pos_only", "kappa": 50.0, "beta": 0.10},
        {"id": "P6", "demand": "exp_decay_hl30d_pos", "profile": "pos_only", "kappa": 50.0, "beta": 0.25},
        {"id": "P7", "demand": "exp_decay_hl30d_pos", "profile": "all_interactions", "kappa": 50.0, "beta": 0.10},
        {"id": "P8", "demand": "exp_decay_hl30d_pos", "profile": "all_interactions", "kappa": 50.0, "beta": 0.25},
    ]

    controls = [
        {"id": "C_recent_30d", "demand": "recent_30d_pos", "personalized": False},
        {"id": "C_exp_hl30d", "demand": "exp_decay_hl30d_pos", "personalized": False},
        {"id": "C_recent_90d", "demand": "recent_90d_pos", "personalized": False},
    ]

    decl = {
        "schema_version": "1.0",
        "study": "Amazon Electronics — Demand-Aware Personalization Benchmark",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen_before_scoring": True,
        "snapshot_id": "dev_train_to_val",
        "cutoff_utc": "2014-01-01T00:00:00Z",
        "cutoff_unix": 1388534400,
        "mapping_version": snap_manifest["mapping_version"],
        "git_at_declaration": git_status_summary(),
        "reuse": {
            "item_categories_parquet": str(ITEM_CATEGORIES_PARQUET),
            "item_categories_parquet_sha256": cat_sha,
            "category_partition": "L2_pooled",
            "num_categories": 67,
            "category_partition_rule": cat_summary["pooling_thresholds_train_only"],
            "prior_reformulation_namespace": str(REFORM_DIR),
            "protocol_invariants": [
                "global_temporal_cutoff",
                "historical_candidate_catalog",
                "all_rating_seen_item_masking",
                "positive_relevance_rating_ge_4",
                "rule_a_rule_b_cohort_semantics",
                "exact_full_catalog_ranking",
                "existing_ranking_metric_definitions",
                "macro_binary_ndcg_at_10_rule_b_primary",
            ],
        },
        "formulation": {
            "score": "s_ui = D_i * A_uc^beta",
            "affinity": "A_uc = P_hat(c|u) / p0^(D)(c)",
            "shrinkage": "P_hat(c|u) = (n_uc + kappa * p0(c)) / (n_u + kappa)",
            "prior": "p0(c) = D_c / sum_i D_i constructed from the same demand estimator as D_i",
            "kappa": 50.0,
            "edge_cases": {
                "zero_category_demand": "If D_c == 0, all items in c have D_i == 0; set s_ui = 0 without evaluating A",
                "no_epsilon_demand": True,
                "beta_zero": "Reproduces standalone demand estimator including secondary tie-break",
                "empty_profile": "Recovers standalone demand ranking",
                "tie_break": "(-s_ui, -hist_pos_count[i], item_idx[i])",
                "seen_masking": "All historical ratings excluded regardless of rating value",
            },
            "stage_c_equivalence_note": (
                "beta=1 with matching demand/prior has the same ranking as Stage C up to the "
                "global constant D; beta=1 with recent_30d/exp_hl30d does NOT reproduce Stage C numerics."
            ),
        },
        "configurations": configurations,
        "controls": controls,
        "selection_rule": {
            "primary_metric": "rule_b_macro_binary_ndcg_at_10",
            "tie_break": ["smaller_beta", "deterministic_config_id_ascending"],
            "no_grid_expansion_after_results": True,
            "no_kappa_tuning": True,
            "no_additional_beta": True,
            "no_category_granularity_optimization": True,
            "no_affinity_clipping": True,
            "no_temporal_user_profile_decay": True,
            "no_category_transitions": True,
            "no_demand_window_retuning": True,
        },
        "ablation": {
            "n_shuffled_realizations": 3,
            "seeds": [101, 202, 303],
            "stratify_by": "activity_bin",
            "profile_construction": "n'_uc = n_u * q_v(c) using donor empirical distribution within stratum",
            "preserve": [
                "recipient_users",
                "true_seen_masks",
                "candidate_universes",
                "ground_truth_targets",
                "global_demand_scores",
                "category_partition",
                "kappa_beta",
                "recipient_n_u_dependent_shrinkage",
            ],
        },
        "bootstrap": {
            "n_replicates": 2000,
            "seed": 20261210,
            "interval_label": "exploratory_individual_unadjusted",
        },
        "reference_validation_rule_b_ndcg10": {
            "recent_30d_pos": REF_RECENT_30D_NDCG10,
            "exp_decay_hl30d_pos": REF_EXP_HL30_NDCG10,
            "recent_90d_pos": REF_RECENT_90D_NDCG10,
            "strongest_global_baseline": "recent_30d_pos",
            "decision_threshold_relative": DECISION_THRESHOLD_REL,
            "decision_threshold_absolute_approx": REF_RECENT_30D_NDCG10 * (1.0 + DECISION_THRESHOLD_REL),
        },
        "historical_robustness": {
            "status": "predeclared_before_scoring",
            "suggested_cutoffs": [
                {
                    "id": "h_2013_07_01",
                    "cutoff_utc": "2013-07-01T00:00:00Z",
                    "cutoff_unix": 1372636800,
                    "eval_horizon_days": 90,
                    "feasibility_note": (
                        "Train-internal: H=1,057,480 rows, E90=129,149 rows, posH=840,709, posE=105,540 "
                        "(predeclared from Train volume inspection only; not based on model performance)."
                    ),
                },
                {
                    "id": "h_2013_10_01",
                    "cutoff_utc": "2013-10-01T00:00:00Z",
                    "cutoff_unix": 1380585600,
                    "eval_horizon_days": 90,
                    "feasibility_note": (
                        "Train-internal: H=1,188,608 rows, E90=153,569 rows, posH=947,836, posE=124,241 "
                        "(predeclared from Train volume inspection only; not based on model performance)."
                    ),
                },
            ],
            "configs_evaluated": [
                "recent_90d_pos",
                "recent_30d_pos",
                "exp_decay_hl30d_pos",
                "selected_personalized_frozen_from_canonical_validation",
            ],
            "category_pooling": "Rebuild L2_pooled using only history before each cutoff with same thresholds",
            "caveat": "Retrospective catalog metadata remains a limitation even when interaction stats are isolated",
            "stop_if": "Substantial new infrastructure would be required",
        },
        "exclusions": [
            "no_electronics_test_access",
            "no_movielens_modification",
            "no_grid_expansion",
            "no_als_itemknn_retrain",
            "no_ltr_embeddings",
            "no_serving_refactor",
            "no_automatic_commits",
            "no_automatic_next_milestone",
        ],
    }
    decl["declaration_sha256"] = canonical_json_hash(decl)
    out = DECL_DIR / "experimental_declaration.json"
    write_json(out, decl, overwrite=False)
    print(f"Froze declaration -> {out}")
    print(f"declaration_sha256={decl['declaration_sha256']}")
    print(f"git={decl['git_at_declaration']}")


if __name__ == "__main__":
    main()
