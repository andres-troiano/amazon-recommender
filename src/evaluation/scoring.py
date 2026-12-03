"""Shared exact full-catalog scoring, Top-K extraction and missing-factor fallback (Protocol v1).

Design:
  - `validate_factors` turns snapshot-aligned user/item factor artifacts into a
    `ValidatedFactors` bundle (item columns sorted by canonical `item_idx`, so a column
    index ordering IS the canonical tie-break ordering).
  - `extract_topk` is the single deterministic Top-K kernel: descending score, ascending
    column index, exact handling of ties at the Kth-score boundary and of shortfalls.
  - `rank_users` ranks arbitrary users (a batch of 1 for serving, thousands for evaluation):
    batched float32 scoring, all-rating seen masking, factorless-item and missing-user
    fallbacks to Historical Popularity. It never looks at evaluation targets.
  - `recommend_cohort` wraps `rank_users` with the identity information needed to verify
    snapshot / mapping / cohort / user alignment downstream.

Slot sources (per recommended slot) allow fallback counts to be reconstructed at any K:
  SOURCE_PAD (-1)           empty slot (fewer than K total candidates)
  SOURCE_MODEL (0)          ranked by model score (or by a baseline's own ordering)
  SOURCE_USER_FALLBACK (1)  user has no factor -> Historical Popularity
  SOURCE_ITEM_FALLBACK (2)  factorless item appended after the factor-scored items
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.evaluation.snapshots import CohortTargets, HistoryArtifacts

SOURCE_PAD = -1
SOURCE_MODEL = 0
SOURCE_USER_FALLBACK = 1
SOURCE_ITEM_FALLBACK = 2

DEFAULT_BATCH_SIZE = 512
DEFAULT_TOP_K = 20

_EMPTY_INT32 = np.empty(0, dtype=np.int32)


class ModelValidationError(ValueError):
    """Corrupt factors, incompatible artifacts, or non-finite/invalid model outputs."""


# --------------------------------------------------------------------------------------
# Factor artifacts
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FactorArtifacts:
    """Snapshot-aligned factors as exported by a model (any row order is accepted).

    `user_indices[r]` / `item_indices[r]` are snapshot `user_idx` / `item_idx` values for
    row r. Users/items absent from these arrays have *no factor*; a present row of zeros
    is a valid zero-valued factor.
    """

    snapshot_id: str
    mapping_version: str
    user_indices: np.ndarray
    user_factors: np.ndarray
    item_indices: np.ndarray
    item_factors: np.ndarray


@dataclass(frozen=True)
class ValidatedFactors:
    snapshot_id: str
    mapping_version: str
    dim: int
    user_factors: np.ndarray  # float32 (Nu, d), rows as supplied
    user_factor_row: np.ndarray  # int32 (|U_H|,), -1 = no factor
    item_cols: np.ndarray  # int32 (n_fb,), factor-backed item_idx ascending
    item_to_col: np.ndarray  # int32 (|I_H|,), -1 = no factor
    item_factors: np.ndarray  # float32 (n_fb, d), ordered like item_cols
    item_factors_t: np.ndarray  # float32 (d, n_fb), C-contiguous, for batched matmul

    @property
    def item_has_factor(self) -> np.ndarray:
        return self.item_to_col >= 0

    @property
    def user_has_factor(self) -> np.ndarray:
        return self.user_factor_row >= 0


def _check_indices(name: str, idx: Any, upper: int) -> np.ndarray:
    arr = np.asarray(idx)
    if arr.ndim != 1:
        raise ModelValidationError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.dtype.kind not in "iu":
        raise ModelValidationError(f"{name} must be an integer array, got dtype {arr.dtype}")
    if arr.size:
        if int(arr.min()) < 0 or int(arr.max()) >= upper:
            raise ModelValidationError(
                f"{name} out of range [0, {upper}): min={int(arr.min())}, max={int(arr.max())}"
            )
        if np.unique(arr).size != arr.size:
            raise ModelValidationError(f"{name} contains duplicate indices")
    return arr.astype(np.int64)


def _check_matrix(name: str, mat: Any, n_rows: int) -> np.ndarray:
    arr = np.asarray(mat)
    if arr.ndim != 2:
        raise ModelValidationError(f"{name} must be 2-D, got shape {arr.shape}")
    if arr.dtype.kind != "f":
        raise ModelValidationError(f"{name} must be a floating-point array, got dtype {arr.dtype}")
    if arr.shape[0] != n_rows:
        raise ModelValidationError(
            f"{name} has {arr.shape[0]} rows but its index array has {n_rows} entries"
        )
    # Cast first so float64 values that overflow float32 are caught as non-finite.
    with np.errstate(over="ignore"):
        arr32 = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.isfinite(arr32).all():
        raise ModelValidationError(f"{name} contains non-finite values (NaN/Inf, or overflow in float32)")
    return arr32


def validate_factors(
    factors: FactorArtifacts, history: HistoryArtifacts, snapshot_id: str
) -> ValidatedFactors:
    """Validate factor artifacts against a snapshot and build dense lookup structures."""
    if factors.snapshot_id != snapshot_id:
        raise ModelValidationError(
            f"Factor snapshot_id {factors.snapshot_id!r} != expected {snapshot_id!r}"
        )
    if factors.mapping_version != history.mapping_version:
        raise ModelValidationError("Factor mapping_version does not match the snapshot mapping")

    u_idx = _check_indices("user_indices", factors.user_indices, history.num_users)
    i_idx = _check_indices("item_indices", factors.item_indices, history.num_items)
    u_mat = _check_matrix("user_factors", factors.user_factors, u_idx.size)
    i_mat = _check_matrix("item_factors", factors.item_factors, i_idx.size)
    if u_mat.shape[1] != i_mat.shape[1]:
        raise ModelValidationError(
            f"Latent dimension mismatch: users {u_mat.shape[1]} vs items {i_mat.shape[1]}"
        )
    if u_mat.shape[1] < 1:
        raise ModelValidationError("Latent dimension must be >= 1")

    user_factor_row = np.full(history.num_users, -1, dtype=np.int32)
    user_factor_row[u_idx] = np.arange(u_idx.size, dtype=np.int32)

    order = np.argsort(i_idx, kind="stable")  # arbitrary artifact order -> canonical order
    item_cols = i_idx[order].astype(np.int32)
    item_factors = np.ascontiguousarray(i_mat[order])
    item_to_col = np.full(history.num_items, -1, dtype=np.int32)
    item_to_col[item_cols] = np.arange(item_cols.size, dtype=np.int32)

    return ValidatedFactors(
        snapshot_id=snapshot_id,
        mapping_version=history.mapping_version,
        dim=int(u_mat.shape[1]),
        user_factors=u_mat,
        user_factor_row=user_factor_row,
        item_cols=item_cols,
        item_to_col=item_to_col,
        item_factors=item_factors,
        item_factors_t=np.ascontiguousarray(item_factors.T),
    )


# --------------------------------------------------------------------------------------
# Deterministic Top-K kernel
# --------------------------------------------------------------------------------------
def extract_topk(scores: np.ndarray, k: int) -> np.ndarray:
    """Exact Top-K column indices per row: descending score, ascending column on ties.

    `scores` is (B, M) floating point; `-inf` marks ineligible (masked) columns and is the
    only non-finite value allowed (NaN / +inf raise). Returns int32 (B, k) padded with -1
    when a row has fewer than k eligible columns (this includes M < k and fully masked rows).

    Cost is one `np.argpartition` per batch. Ties spilling across the Kth-score boundary
    are resolved exactly for the affected rows (all strictly-better columns plus the
    lowest-index tied columns).
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    scores = np.asarray(scores)
    if scores.ndim != 2:
        raise ValueError(f"scores must be 2-D, got shape {scores.shape}")
    if scores.dtype.kind != "f":
        raise ValueError(f"scores must be floating point, got {scores.dtype}")
    n_rows, n_cols = scores.shape
    out = np.full((n_rows, k), -1, dtype=np.int32)
    if n_rows == 0 or n_cols == 0:
        return out
    if np.isnan(scores).any() or np.isposinf(scores).any():
        raise ModelValidationError("scores contain NaN or +inf (only -inf masking is allowed)")

    k_eff = min(k, n_cols)
    if n_cols <= k:
        sel = np.broadcast_to(np.arange(n_cols, dtype=np.int64), (n_rows, n_cols))
    else:
        sel = np.argpartition(scores, n_cols - k, axis=1)[:, n_cols - k :]
        kth = np.take_along_axis(scores, sel, axis=1).min(axis=1)
        n_eligible = np.count_nonzero(scores > -np.inf, axis=1)
        n_ge_kth = np.count_nonzero(scores >= kth[:, None], axis=1)
        # A tie spills over the boundary only when >= k eligible columns exist and more than
        # k columns score >= the Kth score. Rows with < k eligible columns need no tie fix:
        # the selected -inf entries are exactly the shortfall (converted to -1 below).
        for r in np.flatnonzero((n_eligible >= k) & (n_ge_kth > k)):
            row = scores[r]
            above = np.flatnonzero(row > kth[r])
            ties = np.flatnonzero(row == kth[r])[: k - above.size]
            sel[r] = np.concatenate([above, ties])

    sel_sorted = np.sort(sel, axis=1)  # ascending column => stable sort keeps canonical ties
    sel_scores = np.take_along_axis(scores, sel_sorted, axis=1)
    order = np.argsort(-sel_scores, axis=1, kind="stable")
    cols = np.take_along_axis(sel_sorted, order, axis=1).astype(np.int32)
    cols[np.take_along_axis(sel_scores, order, axis=1) == -np.inf] = -1
    out[:, :k_eff] = cols
    return out


# --------------------------------------------------------------------------------------
# Static ordering helpers (popularity-style rankings and fallbacks)
# --------------------------------------------------------------------------------------
def _first_unseen(order: np.ndarray, seen: np.ndarray, k: int, scratch: np.ndarray) -> np.ndarray:
    """First k items of `order` not in `seen` (scratch: all-False bool array over items)."""
    if k <= 0:
        return _EMPTY_INT32
    head = order[: k + seen.size]
    if seen.size:
        scratch[seen] = True
        head = head[~scratch[head]]
        scratch[seen] = False
    return head[:k]


def _user_seen(history: HistoryArtifacts, user_idx: int) -> np.ndarray:
    if user_idx < 0:
        return _EMPTY_INT32
    return history.seen_indices[history.seen_indptr[user_idx] : history.seen_indptr[user_idx + 1]]


def check_item_order(item_order: np.ndarray, num_items: int) -> np.ndarray:
    """Validate that `item_order` is a permutation of 0..num_items-1."""
    order = np.asarray(item_order)
    if order.ndim != 1 or order.size != num_items or order.dtype.kind not in "iu":
        raise ValueError(f"item_order must be an integer permutation of length {num_items}")
    if order.size and (order.min() < 0 or order.max() >= num_items):
        raise ValueError("item_order contains out-of-range item indices")
    if np.bincount(order.astype(np.int64), minlength=num_items).max(initial=0) != 1:
        raise ValueError("item_order is not a permutation (duplicate or missing items)")
    return order.astype(np.int32)


def rank_static_order(
    history: HistoryArtifacts, item_order: np.ndarray, user_indices: np.ndarray, k: int
) -> np.ndarray:
    """First k *unseen* items of a deterministic global item order, per user.

    `user_indices` may contain -1 (cold user: nothing seen). Returns int32 (N, k), padded
    with -1 only when fewer than k unseen items exist. Serves popularity-style baselines
    and the missing-factor fallback.
    """
    order = check_item_order(item_order, history.num_items)
    users = np.asarray(user_indices, dtype=np.int64)
    out = np.full((users.size, k), -1, dtype=np.int32)
    scratch = np.zeros(history.num_items, dtype=bool)
    for i, u in enumerate(users):
        row = _first_unseen(order, _user_seen(history, int(u)), k, scratch)
        out[i, : row.size] = row
    return out


# --------------------------------------------------------------------------------------
# Batched exact scoring
# --------------------------------------------------------------------------------------
def rank_users(
    history: HistoryArtifacts,
    user_indices: np.ndarray,
    factors: ValidatedFactors,
    k: int = DEFAULT_TOP_K,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Top-k recommendations for each user (index -1 = cold user), full catalog, exact.

    Returns (items int32 (N,k), sources int8 (N,k), user_has_factor bool (N,), stats).
    Users are ranked independently of one another, so a user's list does not depend on
    which cohort they are scored in (up to float32 BLAS rounding across batch shapes).

    Policy (Protocol Section 5):
      - user without factor -> all unseen items by Historical Popularity (SOURCE_USER_FALLBACK)
      - user with factor    -> unseen factor-backed items by score (SOURCE_MODEL), then, only
                               if fewer than k, unseen factorless items by Historical
                               Popularity (SOURCE_ITEM_FALLBACK), then -1 padding
    No evaluation target or rating is read here.
    """
    if k < 1 or batch_size < 1:
        raise ValueError("k and batch_size must be >= 1")
    users = np.asarray(user_indices)
    if users.ndim != 1 or (users.size and users.dtype.kind not in "iu"):
        raise ValueError("user_indices must be a 1-D integer array")
    users = users.astype(np.int64)
    if users.size and (users.min() < -1 or users.max() >= history.num_users):
        raise ValueError("user_indices out of range [-1, |U_H|)")
    if factors.mapping_version != history.mapping_version:
        raise ModelValidationError("Factor mapping_version does not match the snapshot mapping")

    n = users.size
    items = np.full((n, k), -1, dtype=np.int32)
    sources = np.full((n, k), SOURCE_PAD, dtype=np.int8)
    factor_rows = np.where(users >= 0, factors.user_factor_row[np.maximum(users, 0)], -1)
    has_factor = factor_rows >= 0
    scratch = np.zeros(history.num_items, dtype=bool)
    factorless_order = history.hist_pop_order[~factors.item_has_factor[history.hist_pop_order]]
    n_backed = factors.item_cols.size

    t_matmul = t_mask = t_topk = t_fill = 0.0
    fp_messages: List[str] = []
    fp_count = 0
    n_batches = 0

    # Users without a factor: Historical Popularity over the whole eligible catalog.
    t0 = time.perf_counter()
    for i in np.flatnonzero(~has_factor):
        row = _first_unseen(history.hist_pop_order, _user_seen(history, int(users[i])), k, scratch)
        items[i, : row.size] = row
        sources[i, : row.size] = SOURCE_USER_FALLBACK
    t_fill += time.perf_counter() - t0

    factor_users = np.flatnonzero(has_factor)
    for start in range(0, factor_users.size, batch_size):
        n_batches += 1
        b = factor_users[start : start + batch_size]
        bu = users[b]
        u_batch = factors.user_factors[factor_rows[b]]

        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            scores = u_batch @ factors.item_factors_t  # float32 (nb, n_backed)
        t_matmul += time.perf_counter() - t0
        for w in caught:  # reported, never silently dropped
            fp_count += 1
            msg = f"{w.category.__name__}: {w.message}"
            if msg not in fp_messages:
                fp_messages.append(msg)

        # Finiteness is verified BEFORE intentional -inf masking.
        if not np.isfinite(scores).all():
            n_bad = int((~np.isfinite(scores)).sum())
            raise ModelValidationError(f"{n_bad} non-finite learned scores in batch starting at {start}")

        t0 = time.perf_counter()
        starts = history.seen_indptr[bu]
        lens = history.seen_indptr[bu + 1] - starts
        total = int(lens.sum())
        if total and n_backed:
            rows = np.repeat(np.arange(b.size), lens)
            offs = np.arange(total) - np.repeat(np.cumsum(lens) - lens, lens)
            seen_items = history.seen_indices[np.repeat(starts, lens) + offs]
            cols = factors.item_to_col[seen_items]
            keep = cols >= 0
            scores[rows[keep], cols[keep]] = -np.inf
        t_mask += time.perf_counter() - t0

        t0 = time.perf_counter()
        top_cols = extract_topk(scores, k)
        t_topk += time.perf_counter() - t0

        valid = top_cols >= 0
        if n_backed:
            items_b = np.where(valid, factors.item_cols[np.maximum(top_cols, 0)], -1).astype(np.int32)
        else:
            items_b = np.full((b.size, k), -1, dtype=np.int32)
        sources_b = np.where(valid, SOURCE_MODEL, SOURCE_PAD).astype(np.int8)

        t0 = time.perf_counter()
        n_model = valid.sum(axis=1)
        for j in np.flatnonzero(n_model < k):
            lo = int(n_model[j])
            fill = _first_unseen(factorless_order, _user_seen(history, int(bu[j])), k - lo, scratch)
            items_b[j, lo : lo + fill.size] = fill
            sources_b[j, lo : lo + fill.size] = SOURCE_ITEM_FALLBACK
        t_fill += time.perf_counter() - t0

        items[b] = items_b
        sources[b] = sources_b

    stats: Dict[str, Any] = {
        "k": int(k),
        "batch_size": int(batch_size),
        "num_users": int(n),
        "num_factor_users": int(factor_users.size),
        "num_fallback_users": int(n - factor_users.size),
        "num_batches": int(n_batches),
        "num_factor_backed_items": int(n_backed),
        "matmul_seconds": round(t_matmul, 4),
        "mask_seconds": round(t_mask, 4),
        "topk_seconds": round(t_topk, 4),
        "fallback_fill_seconds": round(t_fill, 4),
        "fp_warning_count": int(fp_count),
        "fp_warning_messages": fp_messages,
        "scores_checked_finite_before_masking": True,
    }
    return items, sources, has_factor, stats


# --------------------------------------------------------------------------------------
# Recommendation output contract
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Recommendations:
    """Top-k lists with the identity needed to verify alignment with a snapshot cohort.

    Row i is the user `eval_user_ids[i]` (canonical identity; `user_indices` is -1 for
    cold users and is NOT an identity). `sources` records, per slot, how it was produced.
    `user_has_factor` / `item_has_factor` are None for models without factors.
    """

    snapshot_id: str
    mapping_version: str
    cohort_name: str
    model_name: str
    k: int
    eval_user_ids: np.ndarray  # str (N,)
    user_indices: np.ndarray  # int32 (N,)
    items: np.ndarray  # int32 (N, k), -1 padding
    sources: np.ndarray  # int8 (N, k)
    user_has_factor: Optional[np.ndarray] = None  # bool (N,)
    item_has_factor: Optional[np.ndarray] = None  # bool (|I_H|,)
    stats: Dict[str, Any] = field(default_factory=dict)


def _check_cohort_alignment(history: HistoryArtifacts, cohort: CohortTargets) -> None:
    warm = cohort.user_indices >= 0
    if not np.array_equal(history.user_ids[cohort.user_indices[warm]], cohort.eval_user_ids[warm]):
        raise ValueError(f"Cohort {cohort.cohort_name!r} user_indices do not match the history mapping")


def recommend_cohort(
    history: HistoryArtifacts,
    snapshot_id: str,
    cohort: CohortTargets,
    factors: ValidatedFactors,
    model_name: str,
    k: int = DEFAULT_TOP_K,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Recommendations:
    """Score a cohort's users with a factor model (one Top-k list per user, k=20 by default)."""
    if factors.snapshot_id != snapshot_id:
        raise ModelValidationError(f"Factors belong to {factors.snapshot_id!r}, not {snapshot_id!r}")
    _check_cohort_alignment(history, cohort)
    items, sources, has_factor, stats = rank_users(history, cohort.user_indices, factors, k, batch_size)
    return Recommendations(
        snapshot_id=snapshot_id,
        mapping_version=history.mapping_version,
        cohort_name=cohort.cohort_name,
        model_name=model_name,
        k=k,
        eval_user_ids=cohort.eval_user_ids.copy(),
        user_indices=cohort.user_indices.copy(),
        items=items,
        sources=sources,
        user_has_factor=has_factor,
        item_has_factor=factors.item_has_factor.copy(),
        stats=stats,
    )


def recommend_static_cohort(
    history: HistoryArtifacts,
    snapshot_id: str,
    cohort: CohortTargets,
    item_order: np.ndarray,
    model_name: str,
    k: int = DEFAULT_TOP_K,
) -> Recommendations:
    """Recommendations from a global item order (all slots are the model's own ranking)."""
    _check_cohort_alignment(history, cohort)
    items = rank_static_order(history, item_order, cohort.user_indices, k)
    sources = np.where(items >= 0, SOURCE_MODEL, SOURCE_PAD).astype(np.int8)
    return Recommendations(
        snapshot_id=snapshot_id,
        mapping_version=history.mapping_version,
        cohort_name=cohort.cohort_name,
        model_name=model_name,
        k=k,
        eval_user_ids=cohort.eval_user_ids.copy(),
        user_indices=cohort.user_indices.copy(),
        items=items,
        sources=sources,
    )


def select_cohort(recs: Recommendations, cohort: CohortTargets) -> Recommendations:
    """Restrict recommendations to a sub-cohort (e.g. Rule B from Rule A) without re-scoring.

    Guarantees identical lists for shared users. Every cohort user must be present.
    """
    row_of = {uid: i for i, uid in enumerate(recs.eval_user_ids.tolist())}
    try:
        rows = np.array([row_of[uid] for uid in cohort.eval_user_ids.tolist()], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"User {exc.args[0]!r} of cohort {cohort.cohort_name!r} not in recommendations")
    if not np.array_equal(recs.user_indices[rows], cohort.user_indices):
        raise ValueError("user_indices of the selected users do not match the cohort")
    return Recommendations(
        snapshot_id=recs.snapshot_id,
        mapping_version=recs.mapping_version,
        cohort_name=cohort.cohort_name,
        model_name=recs.model_name,
        k=recs.k,
        eval_user_ids=cohort.eval_user_ids.copy(),
        user_indices=cohort.user_indices.copy(),
        items=recs.items[rows],
        sources=recs.sources[rows],
        user_has_factor=None if recs.user_has_factor is None else recs.user_has_factor[rows],
        item_has_factor=recs.item_has_factor,
        stats=dict(recs.stats),
    )


# --------------------------------------------------------------------------------------
# Pairwise scores (rating prediction)
# --------------------------------------------------------------------------------------
def score_pairs(
    factors: ValidatedFactors,
    user_indices: np.ndarray,
    item_indices: np.ndarray,
    chunk: int = 200_000,
) -> np.ndarray:
    """Pairwise dot products (float64 accumulation); NaN where the user or item has no factor."""
    u = np.asarray(user_indices, dtype=np.int64)
    i = np.asarray(item_indices, dtype=np.int64)
    if u.shape != i.shape or u.ndim != 1:
        raise ValueError("user_indices and item_indices must be 1-D arrays of equal length")
    if u.size and (u.min() < 0 or u.max() >= factors.user_factor_row.size):
        raise ValueError("user_indices out of range")
    if i.size and (i.min() < 0 or i.max() >= factors.item_to_col.size):
        raise ValueError("item_indices out of range")
    out = np.full(u.size, np.nan, dtype=np.float64)
    for s in range(0, u.size, chunk):
        ur = factors.user_factor_row[u[s : s + chunk]]
        ic = factors.item_to_col[i[s : s + chunk]]
        ok = (ur >= 0) & (ic >= 0)
        if ok.any():
            uf = factors.user_factors[ur[ok]].astype(np.float64)
            vf = factors.item_factors[ic[ok]].astype(np.float64)
            tmp = np.full(ur.size, np.nan, dtype=np.float64)
            tmp[ok] = np.einsum("ij,ij->i", uf, vf)
            out[s : s + chunk] = tmp
    return out


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_TOP_K",
    "SOURCE_ITEM_FALLBACK",
    "SOURCE_MODEL",
    "SOURCE_PAD",
    "SOURCE_USER_FALLBACK",
    "FactorArtifacts",
    "ModelValidationError",
    "Recommendations",
    "ValidatedFactors",
    "check_item_order",
    "extract_topk",
    "rank_static_order",
    "rank_users",
    "recommend_cohort",
    "recommend_static_cohort",
    "score_pairs",
    "select_cohort",
    "validate_factors",
]
