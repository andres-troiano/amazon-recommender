"""M2b Stage B1 (run inside the Docker/Spark image): refit the frozen ALS configurations on the FINAL history only.

  docker run --rm -v "$PWD":/app -w /app -e PYTHONDONTWRITEBYTECODE=1 -e JAVA_HOME=... amazon-recommender:dev \
      python experiments/electronics/m2b/fit_final_als.py

Uses the existing `run_training` (one Spark session per configuration, failures recorded, non-overwriting artifacts) with the
explicit `allow_final=True` opt-in. Reads only `final_trainval_to_test/history/`; the isolation guard blocks the `evaluation/`
directory and every Development artifact. Verifies the declaration (hash + code state) before anything starts.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/."
        )



HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import m2b_lib as L  # noqa: E402


def main() -> int:
    decl = L.load_declaration()
    bid = decl["benchmark_id"]
    wanted = [m["config_id"] for m in decl["frozen_model_set"]["als_fits"]]
    L.install_guard([L.FINAL_EVAL_DIR, L.DEV_DIR, L.FACTORS_ROOT / L.DEV_ID, L.KNN_ROOT / L.DEV_ID])
    from src.models.als_protocol import FINAL_SNAPSHOT_ID, config_by_id, run_training

    assert FINAL_SNAPSHOT_ID == L.FINAL_ID
    declared = {m["config_id"]: m["config"] for m in decl["frozen_model_set"]["als_fits"]}
    for cid in wanted:  # frozen-config propagation: the trainer config must equal the declared one, field by field
        c = config_by_id(cid).to_dict()
        for k, v in declared[cid].items():
            if c[k] != v:
                raise SystemExit(f"{cid}: trainer config {k}={c[k]!r} != declared {v!r}")
    out_dir = L.FACTORS_ROOT / L.FINAL_ID / bid
    if out_dir.exists():
        raise SystemExit(f"{out_dir} already exists; refusing to overwrite (a correctness rerun needs an explicit new attempt id)")
    print("benchmark_id", bid, "configs", wanted, flush=True)
    t0 = time.perf_counter()
    results = run_training(L.PROTOCOL_DIR, L.FACTORS_ROOT, bid, config_ids=wanted, snapshot_id=L.FINAL_ID, repo_root=L.REPO, allow_final=True)
    total = time.perf_counter() - t0
    rep = L.guard_report()
    L.disarm_guard()
    ledger = {"benchmark_id": bid, "stage": "B1_final_als_training", "total_wall_seconds": total, "isolation": rep,
              "results": [{"config_id": r["config"]["config_id"], "status": r["status"], "timings_sec": r.get("timings_sec"), "failure": r.get("failure")} for r in results]}
    L.write_json_exclusive(L.RESULTS / "stage_b1_als_training_ledger.json", ledger)
    for r in ledger["results"]:
        print(r["config_id"], r["status"], (r["timings_sec"] or {}).get("fit"), r["failure"], flush=True)
    print(json.dumps({k: rep[k] for k in ("blocked_attempts", "opened_under_dev_snapshot_or_dev_artifacts", "opened_under_final_evaluation")}))
    ok = all(r["status"] == "ok" for r in results) and not rep["blocked_attempts"] and not rep["opened_under_final_evaluation"] and not rep["opened_under_dev_snapshot_or_dev_artifacts"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
