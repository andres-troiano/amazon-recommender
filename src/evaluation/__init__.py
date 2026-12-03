"""Protocol v1 offline evaluation infrastructure.

M1.1a provides leak-free evaluation snapshot construction and loading
(`snapshots.py`). Subsequent M1.1 stages will add scoring, metrics, and reporting.
"""

from src.evaluation.snapshots import (
    ACTIVITY_BINS,
    POP_TIER_ORDER,
    SNAPSHOT_SPECS,
    CohortTargets,
    EvaluationSnapshot,
    HistoryArtifacts,
    SnapshotBuildResult,
    build_evaluation_artifacts,
    build_history_artifacts,
    build_snapshot,
    build_snapshots_from_split,
    compute_mapping_fingerprint,
    load_evaluation_snapshot,
    load_history_artifacts,
)

__all__ = [
    "ACTIVITY_BINS",
    "POP_TIER_ORDER",
    "SNAPSHOT_SPECS",
    "CohortTargets",
    "EvaluationSnapshot",
    "HistoryArtifacts",
    "SnapshotBuildResult",
    "build_evaluation_artifacts",
    "build_history_artifacts",
    "build_snapshot",
    "build_snapshots_from_split",
    "compute_mapping_fingerprint",
    "load_evaluation_snapshot",
    "load_history_artifacts",
]
