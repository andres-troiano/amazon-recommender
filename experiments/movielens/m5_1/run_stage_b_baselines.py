"""Stage B Step 1: Run MovieLens 1M Validation ranking baselines (`ml1m_dev_train_to_val`)."""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/movielens/<namespace>/<run_id>/ "
            "(guidance only; alternate output roots are not implemented)."
        )


from src.evaluation.baseline_benchmark import run_ranking_baselines
from src.evaluation.snapshots import load_evaluation_snapshot
from src.utils.config import get_config

M5_1_DIR = Path("experiments/movielens/m5_1")


def peak_rss_bytes() -> int:
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return rss if sys.platform == "darwin" else rss * 1024


def main() -> None:
    decl = json.loads((M5_1_DIR / "pilot_declaration.json").read_text(encoding="utf-8"))
    ns = decl["namespaces"]
    snap_dir = Path(ns["protocol_dir"]) / "snapshots" / decl["snapshot_id"]
    snap = load_evaluation_snapshot(snap_dir)
    cfg = get_config()

    expected_pop = {
        "rule_a": 509,
        "rule_b": 509,
        "cold_users": 623,
        "warm_rating_pairs": 25718,
        "catalog_size": 3662,
    }
    t0 = time.perf_counter()
    res = run_ranking_baselines(
        snap,
        runs_root=Path(ns["runs_root"]),
        seed=decl["global_seed"],
        k=20,
        smoke=False,
        log_to_mlflow=True,
        mlflow_experiment=ns["mlflow_experiment"],
        tracking_uri=cfg.mlflow_tracking_uri,
        repo_root=Path("."),
        expected_populations=expected_pop,
    )
    elapsed = time.perf_counter() - t0
    out = {
        "pilot_id": decl["pilot_id"],
        "declaration_sha256": decl["declaration_sha256"],
        "snapshot_id": decl["snapshot_id"],
        "summary_dir": res["summary_dir"],
        "summary_run_id": res["summary_run_id"],
        "summary_mlflow_run_id": res["summary_mlflow_run_id"],
        "benchmark_id": res["benchmark_id"],
        "selection": res["selection"],
        "models": {
            name: {
                "run_id": r["run_id"],
                "run_dir": r["run_dir"],
                "mlflow_run_id": r["mlflow_run_id"],
                "rule_b": r["ranking"]["cohorts"]["rule_b"]["metrics"],
                "rule_a": r["ranking"]["cohorts"]["rule_a"]["metrics"],
                "cold_users": r["ranking"]["cohorts"]["cold_users"]["metrics"],
                "rule_b_coverage_at_10": r["ranking"]["cohorts"]["rule_b"]["catalog_coverage_at_10"],
                "rule_a_coverage_at_10": r["ranking"]["cohorts"]["rule_a"]["catalog_coverage_at_10"],
                "cold_coverage_at_10": r["ranking"]["cohorts"]["cold_users"]["catalog_coverage_at_10"],
            }
            for name, r in res["ranking_runs"].items()
        },
        "wall_sec": round(elapsed, 4),
        "peak_rss_bytes": peak_rss_bytes(),
    }
    _refuse_overwrite((M5_1_DIR / "baseline_results.json"), kind="file")
    (M5_1_DIR / "baseline_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "summary_run_id": res["summary_run_id"],
        "strongest": res["selection"]["ranking_reference_baseline"],
        "wall_sec": out["wall_sec"],
    }, indent=2))


if __name__ == "__main__":
    main()
