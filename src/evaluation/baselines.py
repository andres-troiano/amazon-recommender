"""Required non-personalized baselines for Protocol v1 (M1.2).

Ranking baselines (all consume only frozen history artifacts, never evaluation data):
  - Random: per-user deterministic uniform sample without replacement from unseen items.
  - Historical / Recent Popularity: the frozen global orders stored in `HistoryArtifacts`
    (`hist_pop_order`, `recent_pop_order`), via `scoring.recommend_static_cohort`.

Rating baselines (fit on all historical ratings, including ratings below 4):
  - Global Mean:   r_hat = mu_H
  - User + Item Bias: r_hat = mu_H + b_u + b_i with
        J(b) = sum (r - mu_H - b_u - b_i)^2 + lambda * (sum b_u^2 + sum b_i^2)
    minimized by alternating exact closed-form block updates (each block update is the
    exact minimizer of J over that block, so J never increases).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import pyarrow.parquet as pq

from src.evaluation.scoring import (
    DEFAULT_TOP_K,
    SOURCE_MODEL,
    SOURCE_PAD,
    Recommendations,
    recommend_static_cohort,
)
from src.evaluation.snapshots import CohortTargets, HistoryArtifacts

GLOBAL_SEED = 42  # Protocol Section 6


# --------------------------------------------------------------------------------------
# Ranking baselines
# --------------------------------------------------------------------------------------
def user_seed(global_seed: int, user_id: str) -> int:
    """Stable 64-bit per-user seed from the canonical user ID (independent of order/hash())."""
    digest = hashlib.sha256(f"{int(global_seed)}\x1f{user_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def random_rank_users(
    history: HistoryArtifacts,
    user_ids: np.ndarray,
    user_indices: np.ndarray,
    seed: int = GLOBAL_SEED,
    k: int = DEFAULT_TOP_K,
) -> np.ndarray:
    """Ordered uniform sample (without replacement) of up to k unseen items per user.

    Each user has an independent stream seeded from (seed, canonical user id), so lists do
    not depend on iteration order or cohort membership. Candidate ranks are sampled and
    mapped to item indices through the user's sorted seen list; the full user-item matrix
    is never materialized and no relevance information is used.
    """
    n_items = history.num_items
    out = np.full((len(user_ids), k), -1, dtype=np.int32)
    for r, (uid, u) in enumerate(zip(user_ids.tolist(), np.asarray(user_indices).tolist())):
        if u >= 0:
            seen = history.seen_indices[history.seen_indptr[u] : history.seen_indptr[u + 1]].astype(np.int64)
        else:
            seen = np.empty(0, dtype=np.int64)
        n_cand = n_items - seen.size
        m = min(k, n_cand)
        if m <= 0:
            continue
        rng = np.random.default_rng(user_seed(seed, uid))
        pos = rng.choice(n_cand, size=m, replace=False)  # uniformly ordered sample of ranks
        # rank p among unseen items -> item index: p + #{seen items before it}
        offset = seen - np.arange(seen.size)
        out[r, :m] = pos + np.searchsorted(offset, pos, side="right")
    return out


def recommend_random_cohort(
    history: HistoryArtifacts,
    snapshot_id: str,
    cohort: CohortTargets,
    seed: int = GLOBAL_SEED,
    k: int = DEFAULT_TOP_K,
) -> Recommendations:
    items = random_rank_users(history, cohort.eval_user_ids, cohort.user_indices, seed, k)
    sources = np.where(items >= 0, SOURCE_MODEL, SOURCE_PAD).astype(np.int8)
    return Recommendations(
        snapshot_id=snapshot_id,
        mapping_version=history.mapping_version,
        cohort_name=cohort.cohort_name,
        model_name="random",
        k=k,
        eval_user_ids=cohort.eval_user_ids.copy(),
        user_indices=cohort.user_indices.copy(),
        items=items,
        sources=sources,
    )


def recommend_popularity_cohort(
    history: HistoryArtifacts,
    snapshot_id: str,
    cohort: CohortTargets,
    kind: str,
    k: int = DEFAULT_TOP_K,
) -> Recommendations:
    """Historical or Recent Popularity from the frozen history orders (slots are model slots)."""
    orders = {
        "historical_popularity": history.hist_pop_order,
        "recent_popularity": history.recent_pop_order,
    }
    if kind not in orders:
        raise ValueError(f"Unknown popularity baseline {kind!r}")
    return recommend_static_cohort(history, snapshot_id, cohort, orders[kind], kind, k)


def random_hit_sanity(
    cohort: CohortTargets, precision_at_k: float, k: int, num_users: int
) -> Dict[str, Any]:
    """Compare observed Random hits with the exact hypergeometric expectation and variance.

    Per user, hits ~ Hypergeometric(population |C_u|, successes |R_u|, draws min(k, |C_u|)).
    Observed total hits = macro Precision@K * K * N (exact identity). z uses the summed variance
    (users are independent); with very few expected hits this is only a rough sanity check.
    """
    rel = np.diff(cohort.target_indptr).astype(np.float64)
    cand = cohort.num_unseen_candidates.astype(np.float64)
    draws = np.minimum(k, cand)
    p = rel / cand
    expected = float((draws * p).sum())
    var = (draws * p * (1.0 - p) * np.where(cand > 1, (cand - draws) / np.maximum(cand - 1, 1), 0.0)).sum()
    observed = float(round(precision_at_k * k * num_users))
    sd = float(np.sqrt(var))
    return {
        "k": int(k),
        "observed_hits": observed,
        "expected_hits": expected,
        "sd_hits": sd,
        "z_score": float((observed - expected) / sd) if sd > 0 else None,
        "expected_hits_95_interval": [max(0.0, expected - 1.96 * sd), expected + 1.96 * sd],
        "observed_within_95_interval": bool(abs(observed - expected) <= 1.96 * sd),
    }


# --------------------------------------------------------------------------------------
# Rating baselines
# --------------------------------------------------------------------------------------
def load_history_ratings(history: HistoryArtifacts) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All historical ratings (1-5, including < 4) as (user_idx, item_idx, rating). History only."""
    table = pq.read_table(history.history_interactions_path, columns=["user_idx", "item_idx", "rating"])
    return (
        table.column("user_idx").to_numpy().astype(np.int64),
        table.column("item_idx").to_numpy().astype(np.int64),
        table.column("rating").to_numpy().astype(np.float64),
    )


def fit_global_mean(ratings: np.ndarray) -> float:
    r = np.asarray(ratings, dtype=np.float64)
    if r.size == 0 or not np.isfinite(r).all():
        raise ValueError("Global mean requires a non-empty, finite rating array")
    return float(r.mean())


@dataclass(frozen=True)
class BiasModel:
    mu: float
    lam: float
    user_bias: np.ndarray  # float64 (|U_H|,)
    item_bias: np.ndarray  # float64 (|I_H|,)
    diagnostics: Dict[str, Any]


def _summary(x: np.ndarray) -> Dict[str, float]:
    q = np.quantile(x, [0.01, 0.5, 0.99])
    return {
        "count": int(x.size),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "min": float(x.min()),
        "p01": float(q[0]),
        "median": float(q[1]),
        "p99": float(q[2]),
        "max": float(x.max()),
    }


def fit_user_item_bias(
    user_idx: np.ndarray,
    item_idx: np.ndarray,
    ratings: np.ndarray,
    num_users: int,
    num_items: int,
    mu: float,
    lam: float,
    max_iter: int = 500,
    tol: float = 1e-6,
) -> BiasModel:
    """Regularized User + Item Bias by alternating exact closed-form updates.

        b_u = sum_{i in I_u} (r - mu - b_i) / (lam + |I_u|)
        b_i = sum_{u in U_i} (r - mu - b_u) / (lam + |U_i|)

    Biases start at zero. One iteration = one user update followed by one item update.
    Convergence: max absolute change of any bias parameter during an iteration < `tol`
    (or `max_iter` reached; non-convergence is reported, never hidden). The objective J is
    recorded after every iteration and checked to be non-increasing.
    """
    u = np.asarray(user_idx, dtype=np.int64)
    i = np.asarray(item_idx, dtype=np.int64)
    r = np.asarray(ratings, dtype=np.float64)
    if not (u.shape == i.shape == r.shape) or u.ndim != 1 or u.size == 0:
        raise ValueError("user_idx, item_idx and ratings must be equal-length non-empty 1-D arrays")
    if lam < 0 or not np.isfinite(lam):
        raise ValueError("lam must be finite and >= 0")
    if u.min() < 0 or u.max() >= num_users or i.min() < 0 or i.max() >= num_items:
        raise ValueError("Index out of range for the given user/item counts")
    cnt_u = np.bincount(u, minlength=num_users).astype(np.float64)
    cnt_i = np.bincount(i, minlength=num_items).astype(np.float64)
    if lam == 0 and (cnt_u.min() == 0 or cnt_i.min() == 0):
        raise ValueError("lam=0 requires every user and item to have at least one rating")

    b_u = np.zeros(num_users)
    b_i = np.zeros(num_items)
    centered = r - mu

    def objective() -> float:
        resid = centered - b_u[u] - b_i[i]
        return float(resid @ resid + lam * (b_u @ b_u + b_i @ b_i))

    history = [objective()]
    converged, change, n_iter = False, float("inf"), 0
    for n_iter in range(1, max_iter + 1):
        new_u = np.bincount(u, weights=centered - b_i[i], minlength=num_users) / (lam + cnt_u)
        new_i = np.bincount(i, weights=centered - new_u[u], minlength=num_items) / (lam + cnt_i)
        change = float(max(np.abs(new_u - b_u).max(), np.abs(new_i - b_i).max()))
        b_u, b_i = new_u, new_i
        history.append(objective())
        if change < tol:
            converged = True
            break

    obj = np.asarray(history)
    slack = 1e-9 * max(abs(obj[0]), 1.0)
    diagnostics = {
        "algorithm": "alternating_closed_form_ridge",
        "convergence_rule": "max_abs_bias_change_per_iteration < tol",
        "tol": float(tol),
        "max_iter": int(max_iter),
        "iterations": int(n_iter),
        "converged": bool(converged),
        "final_max_abs_change": change,
        "objective_initial": float(obj[0]),
        "objective_final": float(obj[-1]),
        "objective_history": [float(x) for x in obj],
        "objective_monotone_nonincreasing": bool((np.diff(obj) <= slack).all()),
        "final_relative_objective_change": float(abs(obj[-1] - obj[-2]) / max(abs(obj[-2]), 1e-300)),
        "num_ratings": int(r.size),
        "user_bias_summary": _summary(b_u),
        "item_bias_summary": _summary(b_i),
        "train_rmse_unclipped": float(np.sqrt(np.mean((centered - b_u[u] - b_i[i]) ** 2))),
    }
    return BiasModel(mu=float(mu), lam=float(lam), user_bias=b_u, item_bias=b_i, diagnostics=diagnostics)


def predict_bias(model: BiasModel, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
    """mu + b_u + b_i for explicit pairs; unknown indices raise (never silently default)."""
    u = np.asarray(user_idx, dtype=np.int64)
    i = np.asarray(item_idx, dtype=np.int64)
    if u.shape != i.shape or u.ndim != 1:
        raise ValueError("user_idx and item_idx must be equal-length 1-D arrays")
    if u.size and (u.min() < 0 or u.max() >= model.user_bias.size or i.min() < 0 or i.max() >= model.item_bias.size):
        raise ValueError("Prediction pair index outside the fitted user/item range")
    return model.mu + model.user_bias[u] + model.item_bias[i]


def predict_global_mean(mu: float, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
    u = np.asarray(user_idx)
    if u.shape != np.asarray(item_idx).shape or u.ndim != 1:
        raise ValueError("user_idx and item_idx must be equal-length 1-D arrays")
    return np.full(u.shape, float(mu), dtype=np.float64)


__all__ = [
    "GLOBAL_SEED",
    "BiasModel",
    "fit_global_mean",
    "fit_user_item_bias",
    "load_history_ratings",
    "predict_bias",
    "predict_global_mean",
    "random_hit_sanity",
    "random_rank_users",
    "recommend_popularity_cohort",
    "recommend_random_cohort",
    "user_seed",
]
