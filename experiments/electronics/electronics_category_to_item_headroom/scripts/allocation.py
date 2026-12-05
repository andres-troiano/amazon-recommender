"""Exact optimal category-allocation Recall@K ceiling.

Given within-category demand ordering, allocating k_c slots to category c retrieves
the first k_c eligible items from that category. For relevant targets with
within-category ranks r_c(u,i), the hit contribution of category c at budget k is:

    h_uc(k) = sum_i 1[r_c(u,i) <= k]

The maximum attainable hit count at total budget K is:

    H_u*(K) = max_{k_c} sum_c h_uc(k_c)
    s.t. sum_c k_c <= K, 0 <= k_c <= |C_uc|, k_c integer.

Solved exactly by dynamic programming over useful category prefixes.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def category_hit_curve(within_cat_ranks: Sequence[int], cat_eligible_size: int, k_max: int) -> np.ndarray:
    """Return h[0..k_max] where h[k] = #targets with r_c <= k (k slots allocated).

    h[0] = 0. Ranks are one-based. Allocation cannot exceed eligible category size.
    """
    h = np.zeros(k_max + 1, dtype=np.int32)
    if cat_eligible_size <= 0 or not within_cat_ranks:
        return h
    ranks = np.asarray(within_cat_ranks, dtype=np.int32)
    ranks = ranks[(ranks >= 1) & (ranks <= cat_eligible_size)]
    for k in range(1, k_max + 1):
        cap = min(k, cat_eligible_size)
        h[k] = int(np.sum(ranks <= cap))
    return h


def optimal_allocation_hits(
    category_curves: Sequence[np.ndarray],
    K: int,
) -> int:
    """Maximize sum_c h_c[k_c] subject to sum k_c <= K via exact DP.

    Each curve is length >= K+1 with h[0]=0 and non-decreasing integer values.
    Categories with no positive contribution are skipped.
    """
    if K < 0:
        raise ValueError("K must be non-negative")
    if K == 0:
        return 0

    useful: List[np.ndarray] = []
    for h in category_curves:
        h = np.asarray(h, dtype=np.int32)
        if h.size < K + 1:
            raise ValueError("category curve shorter than K+1")
        if int(h[K]) <= 0 and int(h.max()) <= 0:
            continue
        # Truncate useless tail: if h plateaus before K, still OK for DP
        if int(h[min(K, h.size - 1)]) > 0 or int(h.max()) > 0:
            useful.append(h)

    if not useful:
        return 0

    # dp[b] = max hits using budget exactly/at most b
    dp = np.zeros(K + 1, dtype=np.int32)
    for h in useful:
        new_dp = dp.copy()
        # max k that can help: first k where h plateaus at its max within 1..K
        max_k = K
        for k in range(1, K + 1):
            gain = int(h[k])
            if gain <= 0:
                continue
            # for each prior budget b, try adding k slots (total b+k <= K)
            # iterate b descending conceptually via new array
            for b in range(0, K - k + 1):
                cand = int(dp[b]) + gain
                if cand > new_dp[b + k]:
                    new_dp[b + k] = cand
        # Also allow not using this category (already in new_dp from copy)
        # Enforce at-most semantics: new_dp[b] = max(new_dp[0..b])
        dp = new_dp
        for b in range(1, K + 1):
            if dp[b - 1] > dp[b]:
                dp[b] = dp[b - 1]
    return int(dp[K])


def optimal_allocation_hits_from_ranks(
    ranks_by_category: Dict[int, Sequence[int]],
    eligible_size_by_category: Dict[int, int],
    K: int,
) -> int:
    """Convenience wrapper: build hit curves then solve DP."""
    curves = []
    for c, ranks in ranks_by_category.items():
        size = int(eligible_size_by_category.get(c, 0))
        curves.append(category_hit_curve(ranks, size, K))
    return optimal_allocation_hits(curves, K)


def optimistic_ndcg_upper(
    hits: int,
    n_relevant: int,
    K: int,
) -> float:
    """Optimistic NDCG@K relaxation: place `hits` relevant items in positions 1..hits.

    Not an exact NDCG ceiling under within-category ordering constraints.
    """
    if K <= 0 or n_relevant <= 0:
        return 0.0
    h = min(int(hits), int(K), int(n_relevant))
    if h <= 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(1, K + 1, dtype=np.float64) + 1.0)
    dcg = float(discounts[:h].sum())
    ideal_h = min(int(n_relevant), int(K))
    idcg = float(discounts[:ideal_h].sum())
    return dcg / idcg if idcg > 0 else 0.0


def exhaustive_allocation_hits(
    category_curves: Sequence[np.ndarray],
    K: int,
) -> int:
    """Brute-force verifier for small instances."""
    curves = [np.asarray(h, dtype=np.int32) for h in category_curves if int(np.asarray(h)[min(K, len(h) - 1)]) > 0 or int(np.asarray(h).max()) > 0]
    if not curves:
        return 0
    n = len(curves)
    best = 0

    def rec(i: int, budget: int, hits: int) -> None:
        nonlocal best
        if i == n:
            if hits > best:
                best = hits
            return
        h = curves[i]
        # skip category
        rec(i + 1, budget, hits)
        for k in range(1, budget + 1):
            rec(i + 1, budget - k, hits + int(h[k]))

    rec(0, K, 0)
    return best
