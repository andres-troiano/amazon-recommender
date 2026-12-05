#!/usr/bin/env python3
"""Unit tests for the optimal category-allocation DP and rank helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from allocation import (
    category_hit_curve,
    exhaustive_allocation_hits,
    optimal_allocation_hits,
    optimal_allocation_hits_from_ranks,
)


def _assert_eq(a, b, msg: str = "") -> None:
    if a != b:
        raise AssertionError(f"{msg}: {a} != {b}")


def test_no_relevant_targets() -> None:
    h = category_hit_curve([], 10, 5)
    assert list(h) == [0, 0, 0, 0, 0, 0]
    _assert_eq(optimal_allocation_hits([h], 5), 0)


def test_multiple_targets_one_category() -> None:
    # ranks 2, 5 in a category of size 20; K=5 -> 2 hits; K=1 -> 0; K=2 -> 1
    h = category_hit_curve([2, 5], 20, 10)
    _assert_eq(int(h[1]), 0)
    _assert_eq(int(h[2]), 1)
    _assert_eq(int(h[5]), 2)
    _assert_eq(optimal_allocation_hits([h], 5), 2)
    _assert_eq(optimal_allocation_hits([h], 1), 0)


def test_competing_categories() -> None:
    # cat A: hit at rank 1; cat B: hits at 1 and 2. K=2 -> allocate both to B = 2 hits
    # (better than 1 from A + 1 from B)
    ha = category_hit_curve([1], 10, 5)
    hb = category_hit_curve([1, 2], 10, 5)
    _assert_eq(optimal_allocation_hits([ha, hb], 2), 2)
    _assert_eq(exhaustive_allocation_hits([ha, hb], 2), 2)
    # K=3 -> 1 from A + 2 from B = 3
    _assert_eq(optimal_allocation_hits([ha, hb], 3), 3)


def test_different_category_sizes() -> None:
    # Small category size caps allocation
    h = category_hit_curve([1, 2], 2, 5)
    _assert_eq(int(h[2]), 2)
    _assert_eq(int(h[5]), 2)  # cannot exceed eligible size
    _assert_eq(optimal_allocation_hits([h], 5), 2)


def test_k_larger_than_category() -> None:
    ranks = {0: [1], 1: [1]}
    sizes = {0: 1, 1: 3}
    _assert_eq(optimal_allocation_hits_from_ranks(ranks, sizes, 5), 2)


def test_tied_item_scores_via_ranks() -> None:
    # Tied demand implies stable secondary order already baked into ranks
    h1 = category_hit_curve([3, 3], 10, 5)  # both at rank 3? invalid uniquely — use 3,4
    h1 = category_hit_curve([3, 4], 10, 5)
    _assert_eq(int(h1[3]), 1)
    _assert_eq(int(h1[4]), 2)


def test_zero_demand_style_empty_prefix() -> None:
    # No hits in prefix even with large K if ranks are deep
    h = category_hit_curve([50, 80], 100, 10)
    _assert_eq(optimal_allocation_hits([h], 10), 0)


def test_empty_candidate_list() -> None:
    h = category_hit_curve([1], 0, 5)
    _assert_eq(int(h[1]), 0)
    _assert_eq(optimal_allocation_hits([h], 5), 0)


def test_dp_matches_exhaustive_random() -> None:
    rng = np.random.default_rng(0)
    for _ in range(30):
        n_cats = int(rng.integers(1, 5))
        K = int(rng.integers(1, 8))
        curves = []
        for _c in range(n_cats):
            n_hits = int(rng.integers(0, 4))
            size = int(rng.integers(max(n_hits, 1), 10))
            ranks = sorted(int(x) for x in rng.choice(np.arange(1, size + 1), size=n_hits, replace=False)) if n_hits else []
            curves.append(category_hit_curve(ranks, size, K))
        dp = optimal_allocation_hits(curves, K)
        ex = exhaustive_allocation_hits(curves, K)
        _assert_eq(dp, ex, "dp vs exhaustive")


def test_inequality_sanity() -> None:
    # Individual feasibility >= optimal allocation >= single-category greedy lower bound
    ranks = {0: [1, 5], 1: [2], 2: [1, 2, 3]}
    sizes = {0: 10, 1: 10, 2: 10}
    K = 3
    star = optimal_allocation_hits_from_ranks(ranks, sizes, K)
    indiv = sum(1 for rs in ranks.values() for r in rs if r <= K)
    unrest = min(K, sum(len(rs) for rs in ranks.values()))
    assert star <= indiv <= unrest or star <= unrest
    assert star <= indiv
    assert star <= unrest


def main() -> None:
    tests = [
        test_no_relevant_targets,
        test_multiple_targets_one_category,
        test_competing_categories,
        test_different_category_sizes,
        test_k_larger_than_category,
        test_tied_item_scores_via_ranks,
        test_zero_demand_style_empty_prefix,
        test_empty_candidate_list,
        test_dp_matches_exhaustive_random,
        test_inequality_sanity,
    ]
    for fn in tests:
        fn()
        print(f"OK {fn.__name__}")
    print(f"All {len(tests)} allocation tests passed.")


if __name__ == "__main__":
    main()
