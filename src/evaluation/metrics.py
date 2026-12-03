"""Ranking and rating-prediction metrics for Protocol v1 evaluation snapshots.

Aggregation semantics (Protocol Section 8):
  - Precision@K, Recall@K and binary NDCG@K are computed per user and macro-averaged over
    the cohort. Precision keeps denominator K even when fewer than K candidates exist.
  - Recall / NDCG use the complete model-independent relevant set R_u (rating >= 4, unseen,
    in the historical catalog), including relevant items a model has no factor for.
  - Catalog Coverage@10 is cohort-level: distinct items in the cohort's Top-10 lists divided
    by the full historical catalog size |I_H|.
  - Oracle Precision@K and expected Random Precision@K come from the single shared
    definition `snapshots.analytical_precision_references`.
  - Empty diagnostic segments report support 0 and null metrics (never a misleading 0.0).
  - Target-level item-tier recall (pooled over targets) is kept separate from macro Recall@K.

Evaluation inputs are validated strictly; nothing is silently dropped or altered.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from src.evaluation.scoring import (
    SOURCE_ITEM_FALLBACK,
    SOURCE_MODEL,
    SOURCE_PAD,
    SOURCE_USER_FALLBACK,
    ModelValidationError,
    Recommendations,
)
from src.evaluation.snapshots import (
    ACTIVITY_BINS,
    EVAL_K_VALUES,
    POP_TIER_ORDER,
    CohortTargets,
    EvaluationSnapshot,
    analytical_precision_references,
    compute_seen_overlap_mask,
)

K_VALUES = tuple(EVAL_K_VALUES)  # (5, 10, 20)
COVERAGE_K = 10
ITEM_TIER_K = 10
RATING_CLIP = (1.0, 5.0)
_VALID_SOURCES = (SOURCE_PAD, SOURCE_MODEL, SOURCE_USER_FALLBACK, SOURCE_ITEM_FALLBACK)


class EvaluationInputError(ValueError):
    """Recommendations (or predictions) do not match the snapshot's evaluation population."""


# --------------------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------------------
def _validate_recommendations(
    snapshot: EvaluationSnapshot, recs: Recommendations, k_values: Sequence[int]
) -> Tuple[CohortTargets, np.ndarray]:
    """Validate recs against the snapshot; returns (cohort, hit matrix over first max-K slots)."""
    history = snapshot.history
    if recs.snapshot_id != snapshot.snapshot_id:
        raise EvaluationInputError(
            f"Recommendations are for snapshot {recs.snapshot_id!r}, expected {snapshot.snapshot_id!r}"
        )
    if recs.mapping_version != history.mapping_version:
        raise EvaluationInputError("Recommendations mapping_version does not match the snapshot")
    if recs.cohort_name not in snapshot.cohorts:
        raise EvaluationInputError(f"Unknown cohort {recs.cohort_name!r}")
    cohort = snapshot.cohorts[recs.cohort_name]
    n_users = cohort.eval_user_ids.size
    n_items = history.num_items

    # Exact user identity and row ordering (cold users share user_idx == -1: ids decide).
    if recs.eval_user_ids.shape != cohort.eval_user_ids.shape or not np.array_equal(
        recs.eval_user_ids, cohort.eval_user_ids
    ):
        raise EvaluationInputError("Recommendation users are missing, duplicated, or misordered vs. cohort")
    if not np.array_equal(recs.user_indices, cohort.user_indices):
        raise EvaluationInputError("Recommendation user_indices do not match the cohort")

    items = np.asarray(recs.items)
    sources = np.asarray(recs.sources)
    width = items.shape[1] if items.ndim == 2 else -1
    if items.ndim != 2 or items.shape[0] != n_users or width < max(max(k_values), COVERAGE_K):
        raise EvaluationInputError(
            f"items must have shape ({n_users}, >= {max(max(k_values), COVERAGE_K)}), got {items.shape}"
        )
    if items.dtype.kind not in "iu":
        raise EvaluationInputError("items must be an integer array")
    if sources.shape != items.shape:
        raise EvaluationInputError("sources must have the same shape as items")
    if n_users and (items.min() < -1 or items.max() >= n_items):
        raise EvaluationInputError("Recommended item indices outside [-1, |I_H|)")
    if sources.size and not np.isin(sources, _VALID_SOURCES).all():
        raise EvaluationInputError("Unknown recommendation source code")

    valid = items >= 0
    if not np.array_equal(valid, sources != SOURCE_PAD):
        raise EvaluationInputError("Padding (-1) and SOURCE_PAD slots are inconsistent")
    if n_users and (~valid[:, :-1] & valid[:, 1:]).any():
        raise EvaluationInputError("Padding must be trailing (valid slot after a -1)")
    expected_valid = np.minimum(width, cohort.num_unseen_candidates.astype(np.int64))
    n_valid = valid.sum(axis=1)
    if not np.array_equal(n_valid, expected_valid):
        bad = int((n_valid != expected_valid).sum())
        raise EvaluationInputError(
            f"{bad} users have an unexpected number of recommendations "
            f"(must be min({width}, |C_u|)); invalid padding or recommendation shortfall"
        )

    # Duplicates within a list (pads replaced by unique negatives so they never collide).
    probe = np.where(valid, items.astype(np.int64), -1 - np.arange(width, dtype=np.int64)[None, :])
    probe.sort(axis=1)
    if n_users and (np.diff(probe, axis=1) == 0).any():
        raise EvaluationInputError("Duplicate recommendations within a user's list")

    # Seen items (all ratings) must never be recommended.
    rec_u = np.repeat(cohort.user_indices.astype(np.int64), width)
    rec_i = items.reshape(-1).astype(np.int64)
    overlap = compute_seen_overlap_mask(rec_u, rec_i, history.seen_indptr, history.seen_indices, n_items)
    if overlap.any():
        raise EvaluationInputError(f"{int(overlap.sum())} recommended slots are previously seen items")

    # Cohort targets: every user needs >= 1 eligible relevant item; indices sorted/unique per user.
    rel_counts = np.diff(cohort.target_indptr)
    if n_users and rel_counts.min() < 1:
        raise EvaluationInputError("Cohort contains users without eligible relevant targets")
    tgt = cohort.target_item_indices.astype(np.int64)
    if tgt.size and (tgt.min() < 0 or tgt.max() >= n_items):
        raise EvaluationInputError("Cohort target item indices out of range")
    tgt_keys = np.repeat(np.arange(n_users, dtype=np.int64), rel_counts) * n_items + tgt
    if tgt_keys.size > 1 and (np.diff(tgt_keys) <= 0).any():
        raise EvaluationInputError("Cohort target items must be strictly increasing per user")
    warm = cohort.user_indices >= 0
    seen_counts = np.diff(history.seen_indptr)[np.maximum(cohort.user_indices, 0)]
    expect_cand = np.where(warm, n_items - seen_counts, n_items)
    if not np.array_equal(expect_cand, cohort.num_unseen_candidates):
        raise EvaluationInputError("Cohort candidate counts inconsistent with history seen sets")

    # Optional factor-coverage fields.
    if (recs.user_has_factor is None) != (recs.item_has_factor is None):
        raise EvaluationInputError("user_has_factor and item_has_factor must be provided together")
    if recs.user_has_factor is not None:
        if recs.user_has_factor.shape != (n_users,) or recs.item_has_factor.shape != (n_items,):
            raise EvaluationInputError("Factor-coverage arrays have the wrong shape")

    # Hit matrix over the first max(K) slots via sorted composite keys.
    k_max = max(k_values)
    top = items[:, :k_max]
    top_valid = top >= 0
    hits = np.zeros(top.shape, dtype=bool)
    if tgt_keys.size:
        keys = np.arange(n_users, dtype=np.int64)[:, None] * n_items + top.astype(np.int64)
        pos = np.minimum(np.searchsorted(tgt_keys, keys), tgt_keys.size - 1)
        hits = top_valid & (tgt_keys[pos] == keys)
    return cohort, hits


# --------------------------------------------------------------------------------------
# Per-user metrics and aggregation
# --------------------------------------------------------------------------------------
def _per_user_metrics(hits: np.ndarray, rel_counts: np.ndarray, k_values: Sequence[int]) -> Dict[str, np.ndarray]:
    k_max = max(k_values)
    discount = 1.0 / np.log2(np.arange(2, k_max + 2, dtype=np.float64))
    ideal_cum = np.cumsum(discount)
    out: Dict[str, np.ndarray] = {}
    for k in k_values:
        h = hits[:, :k]
        n_hit = h.sum(axis=1).astype(np.float64)
        dcg = (h * discount[:k]).sum(axis=1)
        idcg = ideal_cum[np.minimum(k, rel_counts) - 1]
        out[f"precision_at_{k}"] = n_hit / float(k)  # denominator K is retained
        out[f"recall_at_{k}"] = n_hit / rel_counts
        out[f"ndcg_at_{k}"] = dcg / idcg
    return out


def _metric_block(
    per_user: Dict[str, np.ndarray],
    mask: np.ndarray,
    rel: np.ndarray,
    cand: np.ndarray,
    k_values: Sequence[int],
    n_total: int,
) -> Dict[str, Any]:
    n = int(mask.sum())
    if n == 0:
        refs = {f"oracle_precision_at_{k}": None for k in k_values}
        refs.update({f"expected_random_precision_at_{k}": None for k in k_values})
        return {
            "num_users": 0,
            "user_share": 0.0,
            "total_relevant_targets": 0,
            "metrics": {name: None for name in per_user},
            "references": refs,
        }
    return {
        "num_users": n,
        "user_share": float(n / n_total),
        "total_relevant_targets": int(rel[mask].sum()),
        "metrics": {name: float(arr[mask].mean()) for name, arr in per_user.items()},
        "references": analytical_precision_references(rel[mask], cand[mask], k_values),
    }


def _fallback_diagnostics(recs: Recommendations, k_values: Sequence[int]) -> Dict[str, Any]:
    n_users = recs.sources.shape[0]
    out: Dict[str, Any] = {
        "users_without_factor": None
        if recs.user_has_factor is None
        else int((~recs.user_has_factor).sum()),
        "user_fallback_rate": None
        if recs.user_has_factor is None or n_users == 0
        else float((~recs.user_has_factor).mean()),
        "per_k": {},
    }
    for k in k_values:
        s = recs.sources[:, :k]
        user_fb = int((s == SOURCE_USER_FALLBACK).sum())
        item_fb = int((s == SOURCE_ITEM_FALLBACK).sum())
        out["per_k"][str(k)] = {
            "total_slots": int(s.size),
            "model_slots": int((s == SOURCE_MODEL).sum()),
            "user_fallback_slots": user_fb,
            "item_fallback_slots": item_fb,
            "popularity_filled_slots": user_fb + item_fb,
            "padding_slots": int((s == SOURCE_PAD).sum()),
            "users_with_user_fallback": int((s == SOURCE_USER_FALLBACK).any(axis=1).sum()),
            "users_with_item_fallback": int((s == SOURCE_ITEM_FALLBACK).any(axis=1).sum()),
        }
    return out


def _factor_coverage(recs: Recommendations, cohort: CohortTargets) -> Optional[Dict[str, Any]]:
    if recs.user_has_factor is None:
        return None
    n_users = cohort.eval_user_ids.size
    n_items = recs.item_has_factor.size
    tgt_has = recs.item_has_factor[cohort.target_item_indices]
    return {
        "users_with_factor": int(recs.user_has_factor.sum()),
        "num_users": int(n_users),
        "user_factor_coverage": float(recs.user_has_factor.mean()) if n_users else None,
        "catalog_items_with_factor": int(recs.item_has_factor.sum()),
        "catalog_size": int(n_items),
        "item_factor_coverage": float(recs.item_has_factor.mean()) if n_items else None,
        "relevant_targets_with_factor": int(tgt_has.sum()),
        "relevant_targets_total": int(tgt_has.size),
        "relevant_target_factor_coverage": float(tgt_has.mean()) if tgt_has.size else None,
    }


def _item_tier_diagnostics(
    snapshot: EvaluationSnapshot, cohort: CohortTargets, items: np.ndarray, hits: np.ndarray
) -> Dict[str, Any]:
    """Target-level recall and slot shares by item popularity tier at K=ITEM_TIER_K."""
    tier_ids = snapshot.history.item_pop_tier_ids.astype(np.int64)
    n_tiers = len(POP_TIER_ORDER)
    top = items[:, :ITEM_TIER_K]
    valid = top >= 0
    tier_of_slot = np.where(valid, tier_ids[np.maximum(top, 0)], -1)
    hit_k = hits[:, :ITEM_TIER_K]
    rel_by_tier = np.bincount(tier_ids[cohort.target_item_indices], minlength=n_tiers)
    ret_by_tier = np.bincount(tier_of_slot[hit_k], minlength=n_tiers)
    slots_by_tier = np.bincount(tier_of_slot[valid], minlength=n_tiers)
    catalog_by_tier = np.bincount(tier_ids, minlength=n_tiers)
    total_slots = int(valid.sum())
    out: Dict[str, Any] = {"k": ITEM_TIER_K, "tiers": {}}
    for t, name in enumerate(POP_TIER_ORDER):
        rel_t = int(rel_by_tier[t])
        out["tiers"][name] = {
            "catalog_items": int(catalog_by_tier[t]),
            "relevant_targets": rel_t,
            "retrieved_targets": int(ret_by_tier[t]),
            "target_level_recall": float(ret_by_tier[t] / rel_t) if rel_t else None,
            "recommended_slots": int(slots_by_tier[t]),
            "recommended_slot_share": float(slots_by_tier[t] / total_slots) if total_slots else None,
        }
    return out


def evaluate_ranking(
    snapshot: EvaluationSnapshot,
    recs: Recommendations,
    k_values: Sequence[int] = K_VALUES,
) -> Dict[str, Any]:
    """Validate recommendations against the snapshot cohort and compute ranking metrics.

    Returns a JSON-serializable dict (support, headline metrics, analytical references,
    factor coverage, fallback diagnostics, user-activity / zero-positive segments, and item
    popularity tiers for warm cohorts). Raises EvaluationInputError on any inconsistency.
    """
    k_values = tuple(sorted({int(k) for k in k_values}))
    cohort, hits = _validate_recommendations(snapshot, recs, k_values)
    items = np.asarray(recs.items)
    n_users = cohort.eval_user_ids.size
    rel = np.diff(cohort.target_indptr).astype(np.int64)
    cand = cohort.num_unseen_candidates.astype(np.int64)

    per_user = _per_user_metrics(hits, rel, k_values) if n_users else {
        f"{m}_at_{k}": np.empty(0) for k in k_values for m in ("precision", "recall", "ndcg")
    }
    everyone = np.ones(n_users, dtype=bool)
    overall = _metric_block(per_user, everyone, rel, cand, k_values, max(n_users, 1))

    metrics = dict(overall["metrics"])
    top_cov = items[:, :COVERAGE_K]
    n_catalog = snapshot.history.num_items
    metrics[f"catalog_coverage_at_{COVERAGE_K}"] = (
        float(np.unique(top_cov[top_cov >= 0]).size / n_catalog) if n_users else None
    )

    result: Dict[str, Any] = {
        "snapshot_id": snapshot.snapshot_id,
        "mapping_version": snapshot.history.mapping_version,
        "cohort_name": cohort.cohort_name,
        "model_name": recs.model_name,
        "k_values": list(k_values),
        "support": {
            "num_users": int(n_users),
            "total_relevant_targets": int(rel.sum()),
            "catalog_size": int(n_catalog),
        },
        "metrics": metrics,
        "references": overall["references"],
        "factor_coverage": _factor_coverage(recs, cohort),
        "fallback": _fallback_diagnostics(recs, k_values),
        "user_activity_segments": None,
        "zero_positive_history_segment": None,
        "item_popularity_tiers": None,
    }

    if cohort.cohort_name in ("rule_a", "rule_b"):
        bins = cohort.activity_bins
        result["user_activity_segments"] = {
            b: _metric_block(per_user, bins == b, rel, cand, k_values, max(n_users, 1))
            for b in ACTIVITY_BINS
        }
        zero_pos = cohort.hist_pos_counts == 0
        result["zero_positive_history_segment"] = _metric_block(
            per_user, zero_pos, rel, cand, k_values, max(n_users, 1)
        )
        result["item_popularity_tiers"] = _item_tier_diagnostics(snapshot, cohort, items, hits)
    return result


# --------------------------------------------------------------------------------------
# Rating prediction metrics (common warm-pair population)
# --------------------------------------------------------------------------------------
def evaluate_rating_predictions(
    snapshot: EvaluationSnapshot,
    y_pred: np.ndarray,
    user_indices: Optional[np.ndarray] = None,
    item_indices: Optional[np.ndarray] = None,
    clip: Tuple[float, float] = RATING_CLIP,
    include_unclipped: bool = True,
) -> Dict[str, Any]:
    """RMSE / MAE on the exact warm-pair population (predictions clipped to [1, 5]).

    `y_pred` must be aligned with `snapshot.warm_rating_*`. If `user_indices` /
    `item_indices` are given they must equal the snapshot's pair arrays exactly. Missing,
    NaN or infinite predictions are rejected, never dropped.
    """
    y_true = snapshot.warm_rating_true
    pred = np.asarray(y_pred)
    if pred.dtype.kind not in "iuf":
        raise EvaluationInputError(f"Predictions must be numeric, got dtype {pred.dtype}")
    if pred.shape != y_true.shape:
        raise EvaluationInputError(
            f"Prediction count {pred.shape} does not match the warm-pair population {y_true.shape}"
        )
    for name, got, want in (
        ("user_indices", user_indices, snapshot.warm_rating_user_idx),
        ("item_indices", item_indices, snapshot.warm_rating_item_idx),
    ):
        if got is not None and not np.array_equal(np.asarray(got), want):
            raise EvaluationInputError(f"{name} are not aligned with the snapshot warm pairs")
    pred = pred.astype(np.float64)
    bad = ~np.isfinite(pred)
    if bad.any():
        raise EvaluationInputError(f"{int(bad.sum())} missing or non-finite rating predictions")
    if y_true.size == 0:
        raise EvaluationInputError("Warm-pair population is empty")

    lo, hi = clip
    clipped = np.clip(pred, lo, hi)
    err = clipped - y_true
    result: Dict[str, Any] = {
        "snapshot_id": snapshot.snapshot_id,
        "num_pairs": int(y_true.size),
        "clip_range": [float(lo), float(hi)],
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "clipped_prediction_fraction": float(np.mean((pred < lo) | (pred > hi))),
    }
    if include_unclipped:
        raw_err = pred - y_true
        result["rmse_unclipped"] = float(np.sqrt(np.mean(raw_err**2)))
        result["mae_unclipped"] = float(np.mean(np.abs(raw_err)))
    return result


__all__ = [
    "COVERAGE_K",
    "ITEM_TIER_K",
    "K_VALUES",
    "RATING_CLIP",
    "EvaluationInputError",
    "ModelValidationError",
    "evaluate_ranking",
    "evaluate_rating_predictions",
]
