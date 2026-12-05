#!/usr/bin/env python3
"""Create and hash the predeclared configuration specification for Stages B, C, D, and E
BEFORE any Validation evaluation targets or metrics are loaded or computed.
"""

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
    RESULTS_DIR,
    canonical_json_hash,
    git_status_summary,
    sha256_file,
    write_json,
)


def main() -> None:
    cat_parquet = RESULTS_DIR / "item_categories_dev.parquet"
    cat_summary = json.loads((RESULTS_DIR / "category_partitions_summary.json").read_text())

    decl = {
        "schema_version": "1.0",
        "study": "Amazon Electronics — Problem Reformulation & Predictive Signal Discovery",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "snapshot_id": "dev_train_to_val",
        "cutoff_utc": "2014-01-01T00:00:00Z",
        "cutoff_unix": 1388534400,
        "mapping_version": cat_summary["mapping_version"],
        "item_categories_parquet_sha256": sha256_file(cat_parquet),
        "git_at_declaration": git_status_summary(),
        "category_granularities": {
            "L1": {
                "num_categories": cat_summary["l1_summary"]["num_categories"],
                "rule": "First Electronics-rooted path depth-1 node; exhaustive & mutually exclusive over I_H.",
            },
            "L2_pooled": {
                "num_categories": cat_summary["l2_pooled_summary"]["num_categories"],
                "rule": "First Electronics-rooted path depth-2 node with Train-only pooling (>=50 items, >=200 Train interactions, >=10 recent 90d positives).",
            },
        },
        "stage_b": {
            "cohorts": ["rule_b", "rule_a"],
            "prior_distribution": "recent_90d_pos",
            "prior_strengths_kappa": [2.0, 10.0, 50.0],
            "prior_rationale": "Geometric x5 grid spanning light (kappa=2, ~0.4x median history), moderate (kappa=10, ~2x median history), and strong (kappa=50, ~10x median history / matched per-category prior mass at C=67) Dirichlet-Multinomial shrinkage.",
            "profile_types": ["pos_only", "all_interactions"],
            "permutation_control": {
                "stratify_by": "activity_bin",
                "derangement_zero_fixed_points": True,
                "seeds": [101, 202, 303],
            },
            "smoothing_eps": 1e-12,
            "category_ranking_ks": {"L1": [1, 3], "L2_pooled": [1, 3, 5]},
            "bootstrap": {"n_replicates": 2000, "seed": 20261210},
        },
        "stage_c": {
            "formula_algebraic": "s_ui = (D_i / (n_u + kappa)) * (n_{uc_i} / D_{c_i} + kappa / D), with 0/0 -> 0.0 when D_{c_i} == 0",
            "tie_break_sort_key": "(-s_ui, -hist_pos_count[i], item_idx[i])",
            "configurations": [
                {"id": "c1_l2_pos_k10", "granularity": "L2_pooled", "profile": "pos_only", "kappa": 10.0},
                {"id": "c2_l2_pos_k50", "granularity": "L2_pooled", "profile": "pos_only", "kappa": 50.0},
                {"id": "c3_l2_all_k10", "granularity": "L2_pooled", "profile": "all_interactions", "kappa": 10.0},
                {"id": "c4_l2_all_k50", "granularity": "L2_pooled", "profile": "all_interactions", "kappa": 50.0},
                {"id": "c5_l1_pos_k10", "granularity": "L1", "profile": "pos_only", "kappa": 10.0},
                {"id": "c6_l1_all_k10", "granularity": "L1", "profile": "all_interactions", "kappa": 10.0},
            ],
            "controls": {
                "disabled_personalization_must_match": "recent_popularity (stored run 20261203T222721Z_9a6a3f32)",
                "shuffled_best_seed": 42,
                "shuffled_stratify_by": "activity_bin",
            },
            "bootstrap": {"n_replicates": 2000, "seed": 20261210},
        },
        "stage_d": {
            "timestamp_rule": "Strictly distinct UTC calendar dates (t_next > t_prev, dt >= 1 day); same-day interactions analyzed separately as undirected co-occurrence.",
            "granularities_descriptive_train": ["L1", "L2_pooled"],
            "recency_comparison_profile": {
                "granularity": "L1",
                "half_life_days": 180.0,
                "kappa": 10.0,
                "profile": "all_interactions",
            },
            "transition_diagnostic_estimator": {
                "granularity": "L1",
                "source_profile": "all_interactions (most recent active Train date d_last)",
                "destination_targets": "positive interactions on strictly subsequent date",
                "step_weighting": "fractional day-step normalization 1/(|day_k| * |day_{k+1}|)",
                "row_smoothing_alpha": 50.0,
                "static_blend_weight_trans": 0.25,
                "static_kappa": 10.0,
            },
        },
        "stage_e": {
            "baseline_reference": "recent_90d_pos",
            "candidate_estimators": [
                {
                    "id": "recent_30d_pos",
                    "definition": "Count of positive Train reviews (rating >= 4) in [cutoff - 30*86400, cutoff)",
                    "tie_break": "(-score_i, -hist_pos_count[i], item_idx[i])",
                },
                {
                    "id": "exp_decay_hl30d_pos",
                    "definition": "Sum over Train positive reviews of 2^(-(cutoff - t) / (30 * 86400))",
                    "half_life_days": 30.0,
                    "justification": "Analytical mean decay age 30/ln(2)=43.3d matches the 45d midpoint of the 90d boxcar window, and achieved peak Train-internal Q3->Q4 linear volume correlation (0.8852) without touching Validation.",
                    "tie_break": "(-score_i, -hist_pos_count[i], item_idx[i])",
                },
            ],
            "bootstrap": {"n_replicates": 2000, "seed": 20261210},
        },
    }
    decl["declaration_sha256"] = canonical_json_hash(decl)
    out = DECL_DIR / "stages_bcde_declaration.json"
    write_json(out, decl, overwrite=False)
    print(f"Declaration written -> {out}\ndeclaration_sha256 = {decl['declaration_sha256']}")


if __name__ == "__main__":
    main()
