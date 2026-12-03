"""Offline evaluation protocol v1: snapshots (M1.1a), scoring and metrics (M1.1b)."""

from src.evaluation.metrics import (
    EvaluationInputError,
    evaluate_ranking,
    evaluate_rating_predictions,
)
from src.evaluation.scoring import (
    FactorArtifacts,
    ModelValidationError,
    Recommendations,
    ValidatedFactors,
    extract_topk,
    rank_static_order,
    rank_users,
    recommend_cohort,
    recommend_static_cohort,
    score_pairs,
    select_cohort,
    validate_factors,
)
from src.evaluation.snapshots import (
    CohortTargets,
    EvaluationSnapshot,
    HistoryArtifacts,
    SnapshotBuildResult,
    build_snapshot,
    build_snapshots_from_split,
    load_evaluation_snapshot,
    load_history_artifacts,
)

__all__ = [
    "CohortTargets",
    "EvaluationInputError",
    "EvaluationSnapshot",
    "FactorArtifacts",
    "HistoryArtifacts",
    "ModelValidationError",
    "Recommendations",
    "SnapshotBuildResult",
    "ValidatedFactors",
    "build_snapshot",
    "build_snapshots_from_split",
    "evaluate_ranking",
    "evaluate_rating_predictions",
    "extract_topk",
    "load_evaluation_snapshot",
    "load_history_artifacts",
    "rank_static_order",
    "rank_users",
    "recommend_cohort",
    "recommend_static_cohort",
    "score_pairs",
    "select_cohort",
    "validate_factors",
]
