"""Shared helpers for MovieLens feedback-representation design diagnostics.

Validation-only. Never opens Test snapshot paths or Electronics protocol_v1 artifacts.
"""

from __future__ import annotations

import json
import sys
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

from typing import Any, Dict, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq

_ROOT = Path(__file__).resolve().parents[4]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
_DIAG_DIR = _ROOT / "experiments" / "electronics" / "m2a_1"
if str(_DIAG_DIR) not in sys.path:
    sys.path.insert(0, str(_DIAG_DIR))

import diag_lib  # noqa: E402
from src.evaluation.scoring import FactorArtifacts, Recommendations, SOURCE_MODEL, SOURCE_PAD  # noqa: E402
from src.evaluation.snapshots import load_evaluation_snapshot  # noqa: E402
from src.models.als_protocol import FACTORS_FILE, factor_row_lookup, load_factors  # noqa: E402

ROOT = _ROOT
OUT_DIR = ROOT / "experiments" / "movielens" / "movielens_feedback_design"
RESULTS_DIR = OUT_DIR / "results"
PLOTS_DIR = OUT_DIR / "plots"

SNAPSHOT_ID = "ml1m_dev_train_to_val"
SNAPSHOT_PATH = ROOT / "data" / "processed" / "movielens_1m" / "snapshots" / SNAPSHOT_ID
SPLIT_DIR = ROOT / "data" / "processed" / "movielens_1m" / "splits" / "ml1m_g1"
BENCH_ID = "ML1M_20261204T210717Z_a6c8e73e"
SELECTED_ALS = "als_implicit_r32_reg0.05_a10"
FACTORS_PATH = (
    ROOT
    / "artifacts"
    / "movielens_1m"
    / "factors"
    / SNAPSHOT_ID
    / BENCH_ID
    / SELECTED_ALS
    / FACTORS_FILE
)

T1 = 975715200  # 2000-12-02 UTC
T2 = 978134400  # 2000-12-30 UTC

FORBIDDEN_SUBSTRINGS = (
    "ml1m_final_trainval_to_test",
    "splits/ml1m_g1/test",
    "data/processed/protocol_v1",
    "artifacts/protocol_v1",
)


def install_isolation_hook() -> Dict[str, Any]:
    state: Dict[str, Any] = {"blocked_attempts": []}

    def hook(event: str, args: Any) -> None:
        if event not in ("open", "os.mkdir", "os.makedirs", "os.rename", "os.replace", "os.remove"):
            return
        for a in args:
            if not isinstance(a, (str, bytes, Path)):
                continue
            s = a.decode("utf-8", errors="ignore") if isinstance(a, bytes) else str(a)
            norm = s.replace("\\", "/")
            if any(f in norm for f in FORBIDDEN_SUBSTRINGS):
                state["blocked_attempts"].append({"event": event, "path": norm})
                raise PermissionError(f"feedback_design isolation blocked: {norm}")

    sys.addaudithook(hook)
    return state


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _refuse_overwrite(path, kind="file")
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def quantiles(
    x: np.ndarray,
    qs: Sequence[float] = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0),
) -> Dict[str, float]:
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return {("min" if q == 0.0 else "max" if q == 1.0 else f"p{int(q * 100)}"): float("nan") for q in qs}
    out: Dict[str, float] = {}
    for q in qs:
        key = "min" if q == 0.0 else ("max" if q == 1.0 else f"p{int(q * 100)}")
        out[key] = float(np.quantile(arr, q))
    out["mean"] = float(arr.mean())
    out["n"] = int(arr.size)
    return out


def load_snap():
    return load_evaluation_snapshot(SNAPSHOT_PATH)


def load_selected_factors() -> FactorArtifacts:
    return load_factors(FACTORS_PATH)


def preference_auc_user(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    return diag_lib.roc_auc_from_scores(pos_scores, neg_scores)


def paired_bootstrap_mean_diff(
    a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> Dict[str, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = diff.size
    if n == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = diff[idx].mean()
    return {
        "mean": float(diff.mean()),
        "ci_low": float(np.quantile(boots, 0.025)),
        "ci_high": float(np.quantile(boots, 0.975)),
        "n": int(n),
    }


def fine_activity_strata(hist_pos: np.ndarray, user_indices: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    vals = hist_pos[user_indices]
    labels = ["1-19", "20-49", "50-99", "100-199", "200+"]
    strata = np.empty(user_indices.size, dtype=object)
    sizes: Dict[str, int] = {}
    masks = [
        (vals >= 1) & (vals < 20),
        (vals >= 20) & (vals < 50),
        (vals >= 50) & (vals < 100),
        (vals >= 100) & (vals < 200),
        vals >= 200,
    ]
    for lab, m in zip(labels, masks):
        strata[m] = lab
        sizes[lab] = int(m.sum())
    unset = np.array([x is None for x in strata])
    if unset.any():
        strata[unset] = "other"
        sizes["other"] = int(unset.sum())
    return strata, {"labels": labels, "sizes": sizes, "basis": "historical_positive_count"}


def permute_user_factors_custom_strata(
    factors: FactorArtifacts,
    user_indices: np.ndarray,
    strata: np.ndarray,
    seed: int,
    num_users_catalog: int,
) -> Tuple[FactorArtifacts, Dict[str, Any]]:
    urow = factor_row_lookup(factors.user_indices, num_users_catalog)
    cu = np.asarray(user_indices, dtype=np.int64)
    if (urow[cu] < 0).any():
        raise ValueError("All users must have factors")
    new_u = np.array(factors.user_factors, dtype=np.float32, copy=True)
    stats: Dict[str, Any] = {"seed": int(seed), "strata": {}}
    uniq = sorted(set(strata.tolist()))
    root = np.random.SeedSequence(int(seed))
    children = root.spawn(len(uniq))
    changed = np.zeros(cu.size, dtype=bool)
    for lab, child in zip(uniq, children):
        rng = np.random.default_rng(child)
        mask = strata == lab
        bin_users = cu[mask]
        m = int(bin_users.size)
        if m < 2:
            stats["strata"][str(lab)] = {"num_users": m, "derangement": False, "reason": "too_small"}
            continue
        perm = diag_lib.deterministic_derangement(m, rng)
        src = urow[bin_users[perm]]
        dst = urow[bin_users]
        new_u[dst] = factors.user_factors[src]
        local_changed = src != dst
        changed[mask] = local_changed
        stats["strata"][str(lab)] = {
            "num_users": m,
            "derangement_verified": bool(np.all(local_changed)),
            "frac_changed": float(local_changed.mean()),
        }
    stats["frac_users_factor_changed"] = float(changed.mean())
    out = FactorArtifacts(
        snapshot_id=factors.snapshot_id,
        mapping_version=factors.mapping_version,
        user_indices=factors.user_indices.copy(),
        user_factors=new_u,
        item_indices=factors.item_indices.copy(),
        item_factors=factors.item_factors.copy(),
    )
    return out, stats


def item_mean_als_scores(factors: FactorArtifacts, history) -> Tuple[np.ndarray, Dict[str, Any]]:
    xbar = factors.user_factors.mean(axis=0).astype(np.float64)
    scores = np.full(history.num_items, np.nan, dtype=np.float64)
    icol = factor_row_lookup(factors.item_indices, history.num_items)
    for i in range(history.num_items):
        c = int(icol[i])
        if c >= 0:
            scores[i] = float(xbar @ factors.item_factors[c].astype(np.float64))
    meta = {
        "n_factor_users": int(factors.user_indices.size),
        "n_factor_items": int(factors.item_indices.size),
        "xbar_norm": float(np.linalg.norm(xbar)),
    }
    return scores, meta


def recommend_from_global_item_scores(
    history,
    cohort,
    item_scores: np.ndarray,
    label: str,
    k: int = 20,
) -> Recommendations:
    n = len(cohort.user_indices)
    items = np.full((n, k), -1, dtype=np.int32)
    sources = np.full((n, k), SOURCE_PAD, dtype=np.int8)
    finite = np.isfinite(item_scores)
    finite_idx = np.where(finite)[0]
    order_finite = finite_idx[np.argsort(-item_scores[finite_idx], kind="mergesort")]
    for r, u in enumerate(np.asarray(cohort.user_indices, dtype=np.int64)):
        seen = set()
        if u >= 0:
            seen = set(
                int(x)
                for x in history.seen_indices[history.seen_indptr[u] : history.seen_indptr[u + 1]].tolist()
            )
        picked = []
        for i in order_finite:
            ii = int(i)
            if ii in seen:
                continue
            picked.append(ii)
            if len(picked) >= k:
                break
        if len(picked) < k:
            for i in history.hist_pop_order:
                ii = int(i)
                if ii in seen or ii in picked:
                    continue
                if finite[ii]:
                    continue
                picked.append(ii)
                if len(picked) >= k:
                    break
        m = len(picked)
        items[r, :m] = np.asarray(picked, dtype=np.int32)
        sources[r, :m] = SOURCE_MODEL
    return Recommendations(
        snapshot_id=SNAPSHOT_ID,
        mapping_version=history.mapping_version,
        cohort_name=cohort.cohort_name,
        model_name=label,
        k=k,
        eval_user_ids=cohort.eval_user_ids,
        user_indices=cohort.user_indices,
        items=items,
        sources=sources,
        stats={"n_users": n},
    )


def load_split(name: str) -> Dict[str, np.ndarray]:
    assert name in ("train", "val")
    table = pq.read_table(SPLIT_DIR / f"{name}.parquet")
    df = table.to_pandas()
    return {
        "user_id": df["user_id"].astype(str).to_numpy(),
        "item_id": df["item_id"].astype(str).to_numpy(),
        "rating": df["rating"].astype(np.float64).to_numpy(),
        "unix_timestamp": df["unix_timestamp"].astype(np.int64).to_numpy(),
    }
