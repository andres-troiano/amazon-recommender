#!/usr/bin/env python3
"""Exact Protocol-v1-compliant ranking utilities for Stage C and Stage E diagnostics."""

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


def rank_category_conditioned_popularity(
    history: HistoryArtifacts,
    snapshot_id: str,
    cohort: CohortTargets,
    model_name: str,
    item_recent_pos: np.ndarray,  # float64/int64 shape (|I_H|,) = D_i
    item_cat: np.ndarray,  # int32 shape (|I_H|,) in [0, C)
    num_categories: int,
    user_cat_counts: np.ndarray,  # float64 shape (|U_H|, C) = n_{uc}
    kappa: float,
    k: int = DEFAULT_TOP_K,
    batch_size: int = 512,
) -> Recommendations:
    """Exact full-catalog Top-K ranking under:

        s_{ui} = (D_i / (n_u + kappa)) * (n_{uc_i} / D_{c_i} + kappa / D)

    with exact 0/0 -> 0.0 when D_{c_i} == 0 or D == 0, and deterministic tie-breaking
    `(-s_{ui}, -hist_pos_count[i], item_idx[i])` across ALL items (including D_i == 0).

    Because `hist_pop_order` is already ordered by `(-hist_pos_count[i], item_idx[i])`,
    partitioning `hist_pop_order` into:
      - `nz_order`: items with D_i > 0, in `hist_pop_order` order
      - `zero_order`: items with D_i == 0, in `hist_pop_order` order
    guarantees:
      1. Any unseen item with D_i > 0 (and D_{c_i} > 0, D > 0) has s_{ui} > 0 and
         strictly outranks every D_i == 0 item (s_{ui} == 0).
      2. Within D_i > 0, `extract_topk` on float64 scores ordered by `nz_order` breaks
         all score ties by ascending column index == `(-hist_pos_count[i], item_idx[i])`.
      3. When `user_cat_counts` is identically 0 (disabled personalization) or `n_u == 0`,
         the category multiplier `w_{uc}` is constant across categories, so s_{ui} is
         strictly monotonic in D_i and reproduces `recent_popularity` bit-for-bit.
    """
    if kappa <= 0 or not np.isfinite(kappa):
        raise ValueError(f"kappa must be finite and > 0, got {kappa}")
    _check_cohort_alignment(history, cohort)

    n_items = history.num_items
    D_i = np.asarray(item_recent_pos, dtype=np.float64)
    if D_i.shape != (n_items,) or (D_i < 0).any() or not np.isfinite(D_i).all():
        raise ValueError("item_recent_pos must be finite and non-negative of length |I_H|")
    cat_i = np.asarray(item_cat, dtype=np.int32)
    if cat_i.shape != (n_items,) or (cat_i < 0).any() or (cat_i >= num_categories).any():
        raise ValueError("item_cat out of range [0, C)")
    n_uc_all = np.asarray(user_cat_counts, dtype=np.float64)
    if n_uc_all.shape != (history.num_users, num_categories):
        raise ValueError("user_cat_counts shape mismatch")

    D_c = np.bincount(cat_i, weights=D_i, minlength=num_categories).astype(np.float64)
    D_total = float(D_i.sum())

    # If D_total == 0 everywhere, everything ties at 0 -> purely hist_pop_order
    if D_total <= 0.0:
        from src.evaluation.scoring import recommend_static_cohort

        return recommend_static_cohort(history, snapshot_id, cohort, history.hist_pop_order, model_name, k)

    hist_order = history.hist_pop_order
    is_pos_item = (D_i[hist_order] > 0.0) & (D_c[cat_i[hist_order]] > 0.0)
    nz_order = hist_order[is_pos_item]
    zero_order = hist_order[~is_pos_item]
    n_nz = int(nz_order.size)

    nz_D = D_i[nz_order]  # (n_nz,)
    nz_cat = cat_i[nz_order]  # (n_nz,)
    nz_col_of_item = np.full(n_items, -1, dtype=np.int32)
    nz_col_of_item[nz_order] = np.arange(n_nz, dtype=np.int32)

    # Precompute inverse D_c safely (nz_cat always has D_c > 0)
    inv_D_c = np.where(D_c > 0.0, 1.0 / np.where(D_c > 0.0, D_c, 1.0), 0.0)
    prior_const = float(kappa) / D_total

    users = cohort.user_indices.astype(np.int64)
    n_eval = users.size
    out_items = np.full((n_eval, k), -1, dtype=np.int32)
    scratch = np.zeros(n_items, dtype=bool)

    # Precompute static global order when n_u == 0 (for cold/zero-history users)
    # Exact tie-break (-D_i, -hist_pos_count, item_idx):
    # Note: nz_order is in (-hist_pos_count, item_idx); stable sort by -D_i gives (-D_i, -hist_pos_count, item_idx)
    global_order_nz = nz_order[np.argsort(-nz_D, kind="mergesort")]
    global_order = np.concatenate([global_order_nz, zero_order]).astype(np.int32)

    n_u_all = n_uc_all.sum(axis=1)

    for start in range(0, n_eval, batch_size):
        end = min(start + batch_size, n_eval)
        bu = users[start:end]
        nb = bu.size

        # Split batch into n_u == 0 (or cold u == -1) vs n_u > 0
        is_personalized = (bu >= 0)
        if is_personalized.any():
            pers_mask = is_personalized & (n_u_all[np.maximum(bu, 0)] > 0.0)
        else:
            pers_mask = np.zeros(nb, dtype=bool)

        # Static fallback for users with n_u == 0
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
        n_u_b = n_u_all[pbu]  # (npb,)
        # w_{uc} = (n_{uc} / D_c + kappa / D) / (n_u + kappa)
        w_uc = (n_uc_b * inv_D_c[None, :] + prior_const) / (n_u_b[:, None] + float(kappa))
        scores = w_uc[:, nz_cat] * nz_D[None, :]  # float64 (npb, n_nz)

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
