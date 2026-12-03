"""Lightweight run reporting, provenance and MLflow logging for Protocol v1 (M1.1c).

Reuses `evaluate_ranking` / `evaluate_rating_predictions` outputs and `Recommendations.stats`.
Writes JSON under `artifacts/protocol_v1/runs/<snapshot_id>/<model_family>/<run_id>/` with
exclusive-create semantics (an existing run directory or file is never overwritten).

Every run is labelled `run_type`:
  - "benchmark":  real dataset (dataset fingerprint resolved from the protocol dataset manifest)
  - "smoke_test": synthetic or integration-test output; run ids are prefixed `SMOKE_` and
                  `load_benchmark_runs` never returns them.
"""

from __future__ import annotations

import json
import platform
import sys
import uuid
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.evaluation.metrics import EvaluationInputError, evaluate_ranking, evaluate_rating_predictions
from src.evaluation.scoring import Recommendations, select_cohort
from src.evaluation.snapshots import EvaluationSnapshot, _collect_git_provenance

SCHEMA_VERSION = "1.0"
RUN_BENCHMARK = "benchmark"
RUN_SMOKE = "smoke_test"
DEFAULT_RUNS_ROOT = Path("artifacts/protocol_v1/runs")
MLFLOW_EXPERIMENT = "protocol_v1_benchmark"
PRIMARY_COHORT = "rule_b"
PRIMARY_METRIC = "ndcg_at_10"


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def write_json_once(path: Path, obj: Any) -> Path:
    """Write JSON with exclusive creation (raises FileExistsError instead of overwriting)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, default=_json_default, allow_nan=False)  # NaN/Inf are errors
    with open(path, "x", encoding="utf-8") as fh:
        fh.write(text + "\n")
    return path


def software_versions() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {"python": platform.python_version()}
    for pkg in ("numpy", "pandas", "pyarrow", "mlflow"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    out["platform"] = f"{platform.system()} {platform.machine()}"
    return out


def read_dataset_fingerprint(snapshot_dir: Path) -> Optional[str]:
    """SHA-256 dataset fingerprint from `<protocol_dir>/dataset_manifest.json` (None if absent)."""
    manifest = Path(snapshot_dir).parents[1] / "dataset_manifest.json"
    if not manifest.exists():
        return None
    return json.loads(manifest.read_text()).get("dataset_fingerprint_sha256")


def new_run_id(run_type: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    prefix = "SMOKE_" if run_type == RUN_SMOKE else ""
    return f"{prefix}{stamp}_{uuid.uuid4().hex[:8]}"


def create_run_dir(runs_root: Path, snapshot_id: str, model_family: str, run_id: str) -> Path:
    """Create `<runs_root>/<snapshot_id>/<model_family>/<run_id>`; fails if it already exists."""
    path = Path(runs_root) / snapshot_id / model_family / run_id
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir(parents=False, exist_ok=False)
    return path


def build_provenance(
    snapshot: EvaluationSnapshot,
    *,
    run_type: str,
    run_id: str,
    benchmark_id: str,
    model_family: str,
    model_config: Dict[str, Any],
    seeds: Dict[str, Any],
    timings_sec: Dict[str, float],
    fp_warnings_observed: Optional[int],
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    if run_type not in (RUN_BENCHMARK, RUN_SMOKE):
        raise ValueError(f"run_type must be {RUN_BENCHMARK!r} or {RUN_SMOKE!r}")
    fingerprint = read_dataset_fingerprint(snapshot.snapshot_dir)
    if run_type == RUN_BENCHMARK and fingerprint is None:
        raise ValueError(
            "A benchmark run requires a real dataset fingerprint (protocol dataset_manifest.json); "
            "label synthetic output as run_type='smoke_test'"
        )
    m = snapshot.manifest
    return {
        "schema_version": SCHEMA_VERSION,
        "run_type": run_type,
        "synthetic": run_type == RUN_SMOKE,
        "run_id": run_id,
        "benchmark_id": benchmark_id,
        "protocol_version": m.get("protocol_version"),
        "dataset_id": m.get("dataset_id"),
        "dataset_fingerprint": fingerprint,
        "split_id": m.get("split_id"),
        "snapshot_id": snapshot.snapshot_id,
        "mapping_version": snapshot.history.mapping_version,
        "model_family": model_family,
        "model_config": model_config,
        "seeds": seeds,
        **_collect_git_provenance(repo_root),
        "software_versions": software_versions(),
        "timings_sec": {k: round(float(v), 4) for k, v in timings_sec.items()},
        "fp_warnings_observed": fp_warnings_observed,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": " ".join(sys.argv),
    }


# --------------------------------------------------------------------------------------
# Evaluation integration
# --------------------------------------------------------------------------------------
def evaluate_ranking_cohorts(
    snapshot: EvaluationSnapshot,
    recs_rule_a: Recommendations,
    recs_cold: Recommendations,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Recommendations]]:
    """Evaluate Rule A, Rule B (derived from Rule A via `select_cohort`) and cold users.

    Rule A recommendations are generated once by the caller; Rule B users receive exactly the
    same lists. Cold users are evaluated separately.
    """
    if recs_rule_a.cohort_name != "rule_a" or recs_cold.cohort_name != "cold_users":
        raise EvaluationInputError("Expected recommendations for cohorts 'rule_a' and 'cold_users'")
    recs_b = select_cohort(recs_rule_a, snapshot.cohorts["rule_b"])
    recs = {"rule_b": recs_b, "rule_a": recs_rule_a, "cold_users": recs_cold}
    results = {name: evaluate_ranking(snapshot, r) for name, r in recs.items()}
    return results, recs


def evaluate_rating_boundary(
    snapshot: EvaluationSnapshot,
    y_pred: np.ndarray,
    user_indices: Optional[np.ndarray],
    item_indices: Optional[np.ndarray],
    **kwargs: Any,
) -> Dict[str, Any]:
    """Rating evaluation at the benchmark boundary: explicit pair indices are mandatory."""
    if user_indices is None or item_indices is None:
        raise EvaluationInputError("Rating evaluation requires explicit user_indices and item_indices")
    result = evaluate_rating_predictions(snapshot, y_pred, user_indices, item_indices, **kwargs)
    result["num_unique_users"] = int(np.unique(snapshot.warm_rating_user_idx).size)
    result["num_unique_items"] = int(np.unique(snapshot.warm_rating_item_idx).size)
    result["missing_predictions_count"] = 0  # any missing/non-finite prediction raises above
    return result


def ndcg10_lift(result: Dict[str, Any], reference: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """Absolute and relative NDCG@10 difference versus a reference baseline (same cohort)."""
    if result["cohort_name"] != reference["cohort_name"] or result["snapshot_id"] != reference["snapshot_id"]:
        raise EvaluationInputError("Lift requires the same snapshot and cohort")
    a, b = result["metrics"][PRIMARY_METRIC], reference["metrics"][PRIMARY_METRIC]
    return {
        "reference_model": reference["model_name"],
        "ndcg_at_10_abs_diff": float(a - b),
        "ndcg_at_10_rel_lift": float((a - b) / b) if b else None,
    }


def fp_warning_total(*stats: Dict[str, Any]) -> Optional[int]:
    counts = [s["fp_warning_count"] for s in stats if s and "fp_warning_count" in s]
    return int(sum(counts)) if counts else None


# --------------------------------------------------------------------------------------
# Run writing and MLflow
# --------------------------------------------------------------------------------------
def write_run(
    runs_root: Path,
    snapshot: EvaluationSnapshot,
    *,
    run_type: str,
    benchmark_id: str,
    model_family: str,
    model_config: Dict[str, Any],
    seeds: Dict[str, Any],
    timings_sec: Dict[str, float],
    ranking: Optional[Dict[str, Any]] = None,
    rating: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
    fp_warnings_observed: Optional[int] = None,
    repo_root: Optional[Path] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Create a fresh run directory and write run_manifest.json plus any metric files."""
    run_id = new_run_id(run_type)
    manifest = build_provenance(
        snapshot,
        run_type=run_type,
        run_id=run_id,
        benchmark_id=benchmark_id,
        model_family=model_family,
        model_config=model_config,
        seeds=seeds,
        timings_sec=timings_sec,
        fp_warnings_observed=fp_warnings_observed,
        repo_root=repo_root,
    )
    run_dir = create_run_dir(runs_root, snapshot.snapshot_id, model_family, run_id)
    files = []
    if ranking is not None:
        files.append(write_json_once(run_dir / "ranking_metrics.json", {"run_id": run_id, "run_type": run_type, **ranking}).name)
    if rating is not None:
        files.append(write_json_once(run_dir / "rating_metrics.json", {"run_id": run_id, "run_type": run_type, **rating}).name)
    if extra is not None:
        files.append(write_json_once(run_dir / "extra.json", {"run_id": run_id, "run_type": run_type, **extra}).name)
    manifest["files"] = ["run_manifest.json"] + files
    write_json_once(run_dir / "run_manifest.json", manifest)
    return run_dir, manifest


def flatten_scalar_metrics(
    ranking: Optional[Dict[str, Any]] = None, rating: Optional[Dict[str, Any]] = None
) -> Dict[str, float]:
    """Scalar metrics for MLflow: `<cohort>.<metric>` for ranking, plain names for rating."""
    out: Dict[str, float] = {}
    if ranking:
        for cohort, res in ranking["cohorts"].items():
            for name, v in res["metrics"].items():
                if v is not None:
                    out[f"{cohort}.{name}"] = float(v)
            out[f"{cohort}.num_users"] = float(res["support"]["num_users"])
    if rating:
        m = rating["metrics"]
        for name in ("rmse", "mae", "clipped_prediction_fraction", "rmse_unclipped", "mae_unclipped"):
            if m.get(name) is not None:
                out[name] = float(m[name])
        out["num_pairs"] = float(m["num_pairs"])
        for name in ("train_seconds", "iterations"):
            if rating.get(name) is not None:
                out[name] = float(rating[name])
    return out


def log_run_to_mlflow(
    run_dir: Path,
    manifest: Dict[str, Any],
    scalar_metrics: Dict[str, float],
    experiment_name: str = MLFLOW_EXPERIMENT,
    tracking_uri: Optional[str] = None,
) -> Optional[str]:
    """Log one run (params, scalar metrics, tags, JSON artifacts) via the existing `log_mlflow`.

    Returns the MLflow run id or None on failure; a failure never affects the JSON outputs.
    """
    from src.models.utils import log_mlflow  # reuse legacy helper; no historical run is touched

    params: Dict[str, Any] = {"model_family": manifest["model_family"], "snapshot_id": manifest["snapshot_id"]}
    for k, v in manifest["model_config"].items():
        params[f"config.{k}"] = str(v)[:240]
    for k, v in manifest["seeds"].items():
        params[f"seed.{k}"] = str(v)
    tags = {
        "run_type": manifest["run_type"],
        "synthetic": str(manifest["synthetic"]).lower(),
        "run_id": manifest["run_id"],
        "benchmark_id": manifest["benchmark_id"],
        "protocol_version": str(manifest["protocol_version"]),
        "snapshot_id": manifest["snapshot_id"],
        "mapping_version": str(manifest["mapping_version"]),
        "dataset_fingerprint": str(manifest["dataset_fingerprint"]),
        "git_revision": str(manifest["git_revision"]),
        "git_dirty": str(manifest["git_dirty"]).lower(),
    }
    artifacts = [run_dir / f for f in manifest["files"]]
    return log_mlflow(
        params=params,
        metrics=scalar_metrics,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        artifact_paths=artifacts,
        run_name=f"{manifest['model_family']}/{manifest['run_id']}",
        tags=tags,
    )


def load_benchmark_runs(runs_root: Path, snapshot_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """All run manifests with run_type == 'benchmark' (smoke/synthetic runs are excluded)."""
    out = []
    for path in sorted(Path(runs_root).glob("*/*/*/run_manifest.json")):
        manifest = json.loads(path.read_text())
        if manifest.get("run_type") != RUN_BENCHMARK or manifest.get("synthetic"):
            continue
        if snapshot_id and manifest.get("snapshot_id") != snapshot_id:
            continue
        manifest["run_dir"] = str(path.parent)
        out.append(manifest)
    return out


__all__ = [
    "DEFAULT_RUNS_ROOT",
    "MLFLOW_EXPERIMENT",
    "PRIMARY_COHORT",
    "PRIMARY_METRIC",
    "RUN_BENCHMARK",
    "RUN_SMOKE",
    "build_provenance",
    "create_run_dir",
    "evaluate_ranking_cohorts",
    "evaluate_rating_boundary",
    "flatten_scalar_metrics",
    "fp_warning_total",
    "load_benchmark_runs",
    "log_run_to_mlflow",
    "ndcg10_lift",
    "new_run_id",
    "read_dataset_fingerprint",
    "software_versions",
    "write_json_once",
    "write_run",
]
