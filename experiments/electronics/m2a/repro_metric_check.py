"""Diagnostic: metric sensitivity to the ~1e-7 non-bitwise reproducibility of Spark ALS (not a benchmark run)."""
import json
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/."
        )

import numpy as np
from src.evaluation.metrics import evaluate_ranking
from src.evaluation.scoring import recommend_cohort, select_cohort, validate_factors
from src.evaluation.snapshots import load_evaluation_snapshot
from src.models.als_protocol import load_factors

root = Path("artifacts/protocol_v1/factors/dev_train_to_val")
snap = load_evaluation_snapshot(Path("data/processed/protocol_v1/snapshots/dev_train_to_val"))
out = {}
for c in ("als_explicit_r32_reg0.2", "als_implicit_r32_reg0.2_a10"):
    res = {}
    for bid in ("M2A_20261203T224805Z_6b8e6b22", "DIAG_REPRO_M2A_20261203"):
        v = validate_factors(load_factors(root / bid / c / "factors.npz"), snap.history, snap.snapshot_id)
        ra = recommend_cohort(snap.history, snap.snapshot_id, snap.cohorts["rule_a"], v, c)
        rb = select_cohort(ra, snap.cohorts["rule_b"])
        res[bid] = (evaluate_ranking(snap, rb)["metrics"], rb.items)
    (ma, ia), (mb, ib) = res.values()
    out[c] = {"ndcg_at_10_original": ma["ndcg_at_10"], "ndcg_at_10_repeat": mb["ndcg_at_10"],
              "abs_diff_ndcg_at_10": abs(ma["ndcg_at_10"] - mb["ndcg_at_10"]),
              "users_with_different_top20_list": int((ia != ib).any(axis=1).sum()), "rule_b_users": int(ia.shape[0]),
              "users_with_different_top10_set": int(sum(set(x[:10]) != set(y[:10]) for x, y in zip(ia.tolist(), ib.tolist())))}
_refuse_overwrite(Path("experiments/electronics/m2a/repro_metric_check.json"), kind="file")
Path("experiments/electronics/m2a/repro_metric_check.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
