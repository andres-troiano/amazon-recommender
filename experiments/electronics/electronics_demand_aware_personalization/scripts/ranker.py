#!/usr/bin/env python3
"""Damped demand-aware category-affinity ranking.

Primary score (historical catalog only; seen items masked):

    p0(c) = D_c / D
    P_hat(c|u) = (n_uc + kappa * p0(c)) / (n_u + kappa)
    A_uc = P_hat(c|u) / p0(c)
    s_ui = D_i * A_{u,c_i}^beta

Edge cases (declared before scoring):
  - If D_c == 0, every item in c has D_i == 0; assign s_ui = 0 without evaluating A.
  - No artificial epsilon demand is introduced.
  - beta == 0 reproduces the standalone demand estimator (including secondary tie-break).
  - Empty applicable profiles (n_u == 0) or cold users recover the standalone ranking.
  - Tie-break across ALL items: (-s_ui, -hist_pos_count[i], item_idx[i]).

Note: beta == 1 has the same functional form as Stage C up to the global constant D
(which does not affect ranking), but numerical results differ when D_i is not recent_90d.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from src.evaluation.scoring import (
    DEFAULT_TOP_K,
    SOURCE_MODEL,
    SOURCE_PAD,
    Recommendations,
    _check_cohort_alignment,
    _first_unseen,
    _user_seen,
    extract_topk,
)
from src.evaluation.snapshots import CohortTargets, HistoryArtifacts


def category_demand_prior(
    item_demand: np.ndarray,
    item_cat: np.ndarray,
    num_categories: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return (D_c, p0, D_total) from item demand and mutually exclusive categories."""
    D_i = np.asarray(item_demand, dtype=np.float64)
    cat_i = np.asarray(item_cat, dtype=np.int32)
    D_c = np.bincount(cat_i, weights=D_i, minlength=num_categories).astype(np.float64)
    D_total = float(D_i.sum())
    if D_total > 0.0:
        p0 = D_c / D_total
    else:
        p0 = np.zeros(num_categories, dtype=np.float64)
    return D_c, p0, D_total


def category_affinity(
    n_uc: np.ndarray,
    p0: np.ndarray,
    kappa: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (P_hat, A) for one user or a batch.

    n_uc: (..., C), p0: (C,)
    For categories with p0 == 0, A is set to NaN (caller must not use these ratios).
    """
    n_uc = np.asarray(n_uc, dtype=np.float64)
    p0 = np.asarray(p0, dtype=np.float64)
    n_u = n_uc.sum(axis=-1, keepdims=True)
    p_hat = (n_uc + float(kappa) * p0) / (n_u + float(kappa))
    with np.errstate(divide="ignore", invalid="ignore"):
        A = np.where(p0 > 0.0, p_hat / p0, np.nan)
    return p_hat, A


def damped_multipliers(A: np.ndarray, beta: float) -> np.ndarray:
    """M = A^beta for finite positive A; preserve NaN for undefined affinities."""
    A = np.asarray(A, dtype=np.float64)
    if beta == 0.0:
        return np.where(np.isfinite(A) & (A > 0.0), 1.0, A)
    # A is always > 0 when defined (kappa>0, p0>0 => P_hat >= kappa*p0/(n_u+kappa) > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(A) & (A > 0.0), np.power(A, float(beta)), A)


def demand_item_order(
    item_demand: np.ndarray,
    hist_pos_count: np.ndarray,
) -> np.ndarray:
    """Standalone demand ranking order: (-D_i, -hist_pos, item_idx)."""
    D_i = np.asarray(item_demand, dtype=np.float64)
    hist_pos = np.asarray(hist_pos_count, dtype=np.int64)
    item_idx = np.arange(D_i.size, dtype=np.int32)
    return np.lexsort((item_idx, -hist_pos, -D_i)).astype(np.int32)


def rank_damped_category_affinity(
    history: HistoryArtifacts,
    snapshot_id: str,
    cohort: CohortTargets,
    model_name: str,
    item_demand: np.ndarray,
    item_cat: np.ndarray,
    num_categories: int,
    user_cat_counts: np.ndarray,
    kappa: float,
    beta: float,
    k: int = DEFAULT_TOP_K,
    batch_size: int = 512,
    hist_pos_count: Optional[np.ndarray] = None,
) -> Recommendations:
    """Exact full-catalog Top-K under s_ui = D_i * A_{u,c_i}^beta with declared edge cases."""
    if kappa <= 0 or not np.isfinite(kappa):
        raise ValueError(f"kappa must be finite and > 0, got {kappa}")
    if beta < 0 or not np.isfinite(beta):
        raise ValueError(f"beta must be finite and >= 0, got {beta}")
    _check_cohort_alignment(history, cohort)

    n_items = history.num_items
    D_i = np.asarray(item_demand, dtype=np.float64)
    if D_i.shape != (n_items,) or (D_i < 0).any() or not np.isfinite(D_i).all():
        raise ValueError("item_demand must be finite and non-negative of length |I_H|")
    cat_i = np.asarray(item_cat, dtype=np.int32)
    if cat_i.shape != (n_items,) or (cat_i < 0).any() or (cat_i >= num_categories).any():
        raise ValueError("item_cat out of range [0, C)")
    n_uc_all = np.asarray(user_cat_counts, dtype=np.float64)
    if n_uc_all.shape != (history.num_users, num_categories):
        raise ValueError("user_cat_counts shape mismatch")
    if (n_uc_all < 0).any() or not np.isfinite(n_uc_all).all():
        raise ValueError("user_cat_counts must be finite and non-negative")

    if hist_pos_count is None:
        # Reconstruct from hist_pop_order secondary key via item popularity is preferred by callers;
        # fall back to inverting hist_pop_order ranks is incorrect. Require caller or load below.
        raise ValueError("hist_pos_count is required for deterministic secondary tie-breaking")
    hist_pos = np.asarray(hist_pos_count, dtype=np.int64)
    if hist_pos.shape != (n_items,):
        raise ValueError("hist_pos_count shape mismatch")

    D_c, p0, D_total = category_demand_prior(D_i, cat_i, num_categories)

    # Degenerate catalog: everything ties at 0 -> hist_pop_order
    if D_total <= 0.0:
        from src.evaluation.scoring import recommend_static_cohort

        return recommend_static_cohort(
            history, snapshot_id, cohort, history.hist_pop_order, model_name, k
        )

    # Partition by whether affinity is defined and demand is positive.
    # D_c == 0 => all items in category have D_i == 0 => score 0 without evaluating A.
    hist_order = history.hist_pop_order
    is_scorable = (D_i[hist_order] > 0.0) & (D_c[cat_i[hist_order]] > 0.0)
    nz_order = hist_order[is_scorable]
    zero_order = hist_order[~is_scorable]
    n_nz = int(nz_order.size)

    nz_D = D_i[nz_order]
    nz_cat = cat_i[nz_order]
    nz_col_of_item = np.full(n_items, -1, dtype=np.int32)
    nz_col_of_item[nz_order] = np.arange(n_nz, dtype=np.int32)

    # Standalone / empty-profile / beta==0 global order: (-D_i, -hist_pos, item_idx)
    global_order = demand_item_order(D_i, hist_pos)

    users = cohort.user_indices.astype(np.int64)
    n_eval = users.size
    out_items = np.full((n_eval, k), -1, dtype=np.int32)
    scratch = np.zeros(n_items, dtype=bool)
    n_u_all = n_uc_all.sum(axis=1)

    # Precompute category multipliers only depend on user profile when beta != 0
    for start in range(0, n_eval, batch_size):
        end = min(start + batch_size, n_eval)
        bu = users[start:end]
        nb = bu.size

        is_personalized = bu >= 0
        if is_personalized.any():
            pers_mask = is_personalized & (n_u_all[np.maximum(bu, 0)] > 0.0) & (beta != 0.0)
        else:
            pers_mask = np.zeros(nb, dtype=bool)

        # Static standalone demand ranking for cold / empty / beta==0
        for r in np.flatnonzero(~pers_mask):
            row = _first_unseen(global_order, _user_seen(history, int(bu[r])), k, scratch)
            out_items[start + r, : row.size] = row

        pers_rows = np.flatnonzero(pers_mask)
        if pers_rows.size == 0 or n_nz == 0:
            if n_nz == 0:
                for r in pers_rows:
                    row = _first_unseen(zero_order, _user_seen(history, int(bu[r])), k, scratch)
                    out_items[start + r, : row.size] = row
            continue

        pbu = bu[pers_rows]
        n_uc_b = n_uc_all[pbu]  # (npb, C)
        _, A = category_affinity(n_uc_b, p0, kappa)
        # Undefined affinities (p0==0) must not be used; those categories have no scorable items.
        M = damped_multipliers(A, beta)
        if not np.isfinite(M[:, nz_cat]).all():
            bad = ~np.isfinite(M[:, nz_cat])
            raise RuntimeError(
                f"Non-finite multipliers for scorable items: count={int(bad.sum())}"
            )
        scores = nz_D[None, :] * M[:, nz_cat]
        if not np.isfinite(scores).all():
            raise RuntimeError("Non-finite scores produced during ranking")

        # Mask seen items (all historical ratings)
        starts = history.seen_indptr[pbu]
        lens = history.seen_indptr[pbu + 1] - starts
        total_seen = int(lens.sum())
        if total_seen:
            rows = np.repeat(np.arange(pbu.size), lens)
            offs = np.arange(total_seen) - np.repeat(np.cumsum(lens) - lens, lens)
            seen_items = history.seen_indices[np.repeat(starts, lens) + offs]
            cols = nz_col_of_item[seen_items]
            keep = cols >= 0
            scores[rows[keep], cols[keep]] = -np.inf

        top_cols = extract_topk(scores, k)
        valid = top_cols >= 0
        items_b = np.where(valid, nz_order[np.maximum(top_cols, 0)], -1).astype(np.int32)

        n_got = valid.sum(axis=1)
        for j in np.flatnonzero(n_got < k):
            lo = int(n_got[j])
            fill = _first_unseen(zero_order, _user_seen(history, int(pbu[j])), k - lo, scratch)
            items_b[j, lo : lo + fill.size] = fill

        out_items[start + pers_rows] = items_b

    sources = np.where(out_items >= 0, SOURCE_MODEL, SOURCE_PAD).astype(np.int8)
    return Recommendations(
        snapshot_id=snapshot_id,
        mapping_version=history.mapping_version,
        cohort_name=cohort.cohort_name,
        model_name=model_name,
        k=k,
        eval_user_ids=cohort.eval_user_ids.copy(),
        user_indices=cohort.user_indices.copy(),
        items=out_items,
        sources=sources,
    )


def score_user_items_bruteforce(
    D_i: np.ndarray,
    item_cat: np.ndarray,
    D_c: np.ndarray,
    D_total: float,
    n_uc: np.ndarray,
    kappa: float,
    beta: float,
    hist_pos: np.ndarray,
    seen: set,
) -> np.ndarray:
    """Independent brute-force scores for one user; returns item order by tie-break key."""
    n_items = D_i.size
    n_u = float(n_uc.sum())
    p0 = D_c / D_total if D_total > 0 else np.zeros_like(D_c)
    cands = []
    for i in range(n_items):
        if i in seen:
            continue
        ci = int(item_cat[i])
        if D_i[i] == 0.0 or D_c[ci] == 0.0:
            s = 0.0
        elif beta == 0.0 or n_u == 0.0:
            s = float(D_i[i])
        else:
            p_hat = (float(n_uc[ci]) + kappa * float(p0[ci])) / (n_u + kappa)
            A = p_hat / float(p0[ci])
            s = float(D_i[i]) * (A ** beta)
        cands.append((i, s, int(hist_pos[i])))
    cands.sort(key=lambda t: (-t[1], -t[2], t[0]))
    return np.array([t[0] for t in cands], dtype=np.int32)
