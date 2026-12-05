"""Shared helpers for the M2a.3 driver/analysis scripts (Validation only; nothing here touches Final/Test)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/."
        )


from typing import Any, Dict, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
for p in (str(REPO), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.evaluation.als_benchmark import load_baseline_references  # noqa: E402
from src.evaluation.baseline_benchmark import DEV_SNAPSHOT_ID  # noqa: E402
from src.evaluation.metrics import K_VALUES, _per_user_metrics, _validate_recommendations  # noqa: E402
from src.evaluation.reporting import load_benchmark_runs  # noqa: E402
from src.evaluation.snapshots import EvaluationSnapshot, load_evaluation_snapshot  # noqa: E402

DEV_SNAPSHOT_DIR = REPO / "data/processed/protocol_v1/snapshots" / DEV_SNAPSHOT_ID
RUNS_ROOT = REPO / "artifacts/protocol_v1/runs"
GRAPH_ROOT = REPO / "artifacts/protocol_v1/itemknn" / DEV_SNAPSHOT_ID
DECLARATION = HERE / "design_declaration.json"
ANCHOR_FILE = HERE / "stage_b_anchor.json"
RESULTS = HERE / "results"
CANONICAL_M2A_BENCHMARK_ID = "M2A_20261203T224805Z_6b8e6b22"
PREFERRED_ALS_CONFIG = "als_implicit_r64_reg0.05_a40"
# values stated in the M2a.3 task (12 decimals); the full-precision values come from the stored runs
USER_STATED_REFERENCES = {
    "recent_popularity": 0.023814912791,
    "historical_popularity": 0.014682804477,
    "preferred_implicit_als": 0.012813747025,
}


def load_snapshot() -> EvaluationSnapshot:
    return load_evaluation_snapshot(DEV_SNAPSHOT_DIR)


def load_refs() -> Dict[str, Any]:
    """Full-precision canonical references: Random, Historical/Recent Popularity and the preferred Implicit ALS."""
    refs = load_baseline_references(RUNS_ROOT)
    base = RUNS_ROOT / DEV_SNAPSHOT_ID
    extra = json.loads((base / "baseline_benchmark" / refs["baseline_summary_run_id"] / "extra.json").read_text())
    rnd = extra["child_runs"]["random"]
    refs["random"] = json.loads((base / "random" / rnd["run_id"] / "ranking_metrics.json").read_text())
    refs["run_ids"]["random"] = rnd["run_id"]
    als_runs = [
        m
        for m in load_benchmark_runs(RUNS_ROOT, DEV_SNAPSHOT_ID)
        if m["benchmark_id"] == CANONICAL_M2A_BENCHMARK_ID and m["model_config"].get("config_id") == PREFERRED_ALS_CONFIG
    ]
    if len(als_runs) != 1:
        raise RuntimeError(f"Expected exactly one canonical run of {PREFERRED_ALS_CONFIG}, found {len(als_runs)}")
    refs["run_ids"]["preferred_implicit_als"] = als_runs[0]["run_id"]
    refs["preferred_implicit_als"] = json.loads((Path(als_runs[0]["run_dir"]) / "ranking_metrics.json").read_text())
    got = {k: round(refs[k]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"], 12) for k in USER_STATED_REFERENCES}
    if got != USER_STATED_REFERENCES:
        raise ValueError(f"Stored references differ from the values stated in the task: {got}")
    return refs


def reference_ndcg10(refs: Dict[str, Any]) -> Dict[str, float]:
    return {
        "random": refs["random"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"],
        "historical_popularity": refs["historical_popularity"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"],
        "recent_popularity": refs["recent_popularity"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"],
        "preferred_implicit_als": refs["preferred_implicit_als"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"],
    }


def per_user_metrics(snapshot: EvaluationSnapshot, recs: Any) -> Dict[str, Any]:
    """Per-user metrics and the first-20 hit matrix for a validated recommendation set."""
    cohort, hits = _validate_recommendations(snapshot, recs, K_VALUES)
    rel = np.diff(cohort.target_indptr).astype(np.int64)
    return {"per_user": _per_user_metrics(hits, rel, K_VALUES), "hits": hits, "rel": rel}


def declaration_hash(d: Dict[str, Any]) -> str:
    d = {k: v for k, v in d.items() if k != "declaration_sha256"}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def load_declaration() -> Dict[str, Any]:
    d = json.loads(DECLARATION.read_text())
    if declaration_hash(d) != d["declaration_sha256"]:
        raise SystemExit("design_declaration.json was modified after declaration")
    return d


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()
