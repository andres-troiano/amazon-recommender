"""Summarize already-executed MovieLens Validation ranking baselines into baseline_results.json."""

from __future__ import annotations

import json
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


M5_1_DIR = Path("experiments/movielens/m5_1")
SUMMARY_DIR = Path(
    "artifacts/movielens_1m/runs/ml1m_dev_train_to_val/baseline_benchmark/20261204T210809Z_8436bd9b"
)


def main() -> None:
    decl = json.loads((M5_1_DIR / "pilot_declaration.json").read_text(encoding="utf-8"))
    man = json.loads((SUMMARY_DIR / "run_manifest.json").read_text(encoding="utf-8"))
    extra = json.loads((SUMMARY_DIR / "extra.json").read_text(encoding="utf-8"))
    ml_sum = json.loads((SUMMARY_DIR / "mlflow_run.json").read_text(encoding="utf-8"))

    models = {}
    for name, ref in extra["child_runs"].items():
        rdir = Path(ref["run_dir"])
        rk = json.loads((rdir / "ranking_metrics.json").read_text(encoding="utf-8"))
        rman = json.loads((rdir / "run_manifest.json").read_text(encoding="utf-8"))
        models[name] = {
            "run_id": ref["run_id"],
            "run_dir": ref["run_dir"],
            "mlflow_run_id": ref["mlflow_run_id"],
            "timings_sec": rman["timings_sec"],
            "cohorts": rk["cohorts"],
        }

    out = {
        "pilot_id": decl["pilot_id"],
        "declaration_sha256": decl["declaration_sha256"],
        "snapshot_id": decl["snapshot_id"],
        "summary_dir": str(SUMMARY_DIR),
        "summary_run_id": man["run_id"],
        "summary_mlflow_run_id": ml_sum["mlflow_run_id"],
        "benchmark_id": man["benchmark_id"],
        "timings_sec": man["timings_sec"],
        "selection": extra["selection"],
        "population_check": extra["population_check"],
        "frozen_popularity_verification": extra["frozen_popularity_verification"],
        "models": models,
    }
    _refuse_overwrite((M5_1_DIR / "baseline_results.json"), kind="file")
    (M5_1_DIR / "baseline_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "summary_run_id": out["summary_run_id"],
        "strongest": out["selection"]["ranking_reference_baseline"],
        "rule_b_ndcg10": {k: v["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"] for k, v in models.items()},
        "cold_ndcg10": {k: v["cohorts"]["cold_users"]["metrics"]["ndcg_at_10"] for k, v in models.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
