"""Independent numerical check of the bias fit on the real Train history (no BLAS dot products)."""
import json
import warnings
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

from src.evaluation.baselines import fit_global_mean, fit_user_item_bias, load_history_ratings
from src.evaluation.snapshots import load_evaluation_snapshot

s = load_evaluation_snapshot(Path("data/processed/protocol_v1/snapshots/dev_train_to_val"))
h = s.history
u, i, r = load_history_ratings(h)
mu = fit_global_mean(r)
out = {}
for lam in (1.0, 5.0, 20.0, 50.0):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = fit_user_item_bias(u, i, r, h.num_users, h.num_items, mu, lam, 500, 1e-6)
    resid = r - mu - m.user_bias[u] - m.item_bias[i]
    obj = float(np.sum(resid * resid) + lam * (np.sum(m.user_bias**2) + np.sum(m.item_bias**2)))
    # stationarity of the ridge normal equations (should be of tolerance size)
    gu = np.bincount(u, weights=resid, minlength=h.num_users) - lam * m.user_bias
    gi = np.bincount(i, weights=resid, minlength=h.num_items) - lam * m.item_bias
    out[str(lam)] = {
        "objective_reported": m.diagnostics["objective_final"],
        "objective_independent_np_sum": obj,
        "abs_diff": abs(obj - m.diagnostics["objective_final"]),
        "max_abs_gradient_user": float(np.abs(gu).max()),
        "max_abs_gradient_item": float(np.abs(gi).max()),
        "all_finite": bool(np.isfinite(m.user_bias).all() and np.isfinite(m.item_bias).all()),
        "n_warnings": len(w),
        "warning_kinds": sorted({str(x.message) for x in w}),
    }
_refuse_overwrite(Path(__file__).with_name("bias_numerics_check.json"), kind="file")
Path(__file__).with_name("bias_numerics_check.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
