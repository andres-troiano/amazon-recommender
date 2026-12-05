#!/usr/bin/env python3
"""Synthetic boundary cases and integrity checks for the contextual feasibility study."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from associations import estimate_train_associations
from context_ops import (
    demand_order,
    demand_recent_window,
    recall_at_k,
    select_first_eligible_anchors,
)
from lib import DAY_SECONDS, RESULTS_DIR, TRAIN_CUTOFF_UNIX, VAL_END_UNIX, last_complete_anchor_unix


def _combine_graph_and_demand(graph_items, demand_order_arr, seen, k):
    graph_slots = k // 2
    out = np.full(k, -1, dtype=np.int32)
    used = set()
    n = 0
    for it in graph_items:
        if n >= graph_slots:
            break
        it = int(it)
        if it < 0 or it in seen or it in used:
            continue
        out[n] = it
        used.add(it)
        n += 1
    for it in demand_order_arr:
        if n >= k:
            break
        it = int(it)
        if it in seen or it in used:
            continue
        out[n] = it
        used.add(it)
        n += 1
    return out


def test_last_complete_anchor_validation_h30():
    last = last_complete_anchor_unix(VAL_END_UNIX, 30)
    assert last == VAL_END_UNIX - 30 * DAY_SECONDS
    assert last == 1393718400


def test_anchor_selection_ignores_future_targets():
    bag_user = np.array([0, 0, 1, 1], dtype=np.int32)
    bag_day = np.array(
        [
            TRAIN_CUTOFF_UNIX,
            TRAIN_CUTOFF_UNIX + 40 * DAY_SECONDS,
            TRAIN_CUTOFF_UNIX + 70 * DAY_SECONDS,
            TRAIN_CUTOFF_UNIX + 10 * DAY_SECONDS,
        ],
        dtype=np.int64,
    )
    order = np.lexsort((bag_day, bag_user))
    bag_user = bag_user[order]
    bag_day = bag_day[order]
    sel = select_first_eligible_anchors(bag_user, bag_day, TRAIN_CUTOFF_UNIX, VAL_END_UNIX, 30)
    assert len(sel) == 2
    assert bag_day[sel[0]] == TRAIN_CUTOFF_UNIX
    assert bag_day[sel[1]] == TRAIN_CUTOFF_UNIX + 10 * DAY_SECONDS


def test_same_day_not_counted_as_association():
    user = np.array([0, 0, 0], dtype=np.int32)
    item = np.array([0, 1, 2], dtype=np.int32)
    rating = np.array([5.0, 5.0, 5.0])
    day0 = TRAIN_CUTOFF_UNIX - 60 * DAY_SECONDS
    day = np.array([day0, day0, day0 + DAY_SECONDS], dtype=np.int64)
    item_cat = np.zeros(10, dtype=np.int32)
    item_cat[1] = 1
    item_cat[2] = 2
    out = estimate_train_associations(user, item, rating, day, item_cat, 10, horizon_days=30)
    mat = out["user_support_mat"].tocoo()
    pairs = set(zip(mat.row.tolist(), mat.col.tolist()))
    assert (0, 1) not in pairs and (1, 0) not in pairs
    assert (0, 2) in pairs and (1, 2) in pairs


def test_targets_strictly_after_prediction_date():
    user = np.array([0, 0], dtype=np.int32)
    item = np.array([0, 1], dtype=np.int32)
    rating = np.array([5.0, 5.0])
    day0 = TRAIN_CUTOFF_UNIX - 60 * DAY_SECONDS
    day = np.array([day0, day0], dtype=np.int64)
    item_cat = np.zeros(5, dtype=np.int32)
    out = estimate_train_associations(user, item, rating, day, item_cat, 5, horizon_days=30)
    assert out["n_directional_pairs"] == 0


def test_demand_excludes_future_days():
    # 30d window is [as_of+1day - 30d, as_of+1day); includes as_of day, excludes later.
    pos_i = np.array([0, 0, 1], dtype=np.int32)
    pos_t = np.array([200, 200, 300], dtype=np.int64) * DAY_SECONDS
    as_of = 200 * DAY_SECONDS
    d = demand_recent_window(pos_i, pos_t, as_of, 30, 5)
    assert d[0] == 2.0
    assert d[1] == 0.0
    # day 190 is inside 30d window; day 300 is not
    pos_i2 = np.array([2, 3], dtype=np.int32)
    pos_t2 = np.array([190, 300], dtype=np.int64) * DAY_SECONDS
    d2 = demand_recent_window(pos_i2, pos_t2, as_of, 30, 5)
    assert d2[2] == 1.0
    assert d2[3] == 0.0


def test_seen_mask_and_dedup_combine():
    graph = np.array([1, 2, 3, 4, 5], dtype=np.int32)
    demand = np.array([2, 6, 7, 8, 9, 10], dtype=np.int32)
    seen = {1}
    out = _combine_graph_and_demand(graph, demand, seen, k=4)
    assert list(out) == [2, 3, 6, 7]
    assert len(out) == len(set(out.tolist()))


def test_recall_denominator_consistent():
    rec = np.array([1, 2, 3, -1], dtype=np.int32)
    tgt = np.array([2, 9], dtype=np.int32)
    assert recall_at_k(rec, tgt, 3) == 0.5
    assert recall_at_k(rec, tgt, 10) == 0.5


def test_train_assoc_window_inside_train():
    user = np.array([0, 0], dtype=np.int32)
    item = np.array([0, 1], dtype=np.int32)
    rating = np.array([5.0, 5.0])
    day = np.array(
        [TRAIN_CUTOFF_UNIX - 10 * DAY_SECONDS, TRAIN_CUTOFF_UNIX - DAY_SECONDS],
        dtype=np.int64,
    )
    item_cat = np.zeros(5, dtype=np.int32)
    out = estimate_train_associations(user, item, rating, day, item_cat, 5, horizon_days=30)
    assert out["n_complete_contexts"] == 0
    assert out["n_directional_pairs"] == 0


def test_results_artifacts_exist():
    a = json.loads((RESULTS_DIR / "stage_a_horizon_cohort.json").read_text())
    assert a["validation_cohort"]["funnel"]["conditional_ranking_cohort_size"] == 9502
    b = json.loads((RESULTS_DIR / "stage_bcd_results.json").read_text())
    assert b["guard_blocked_count"] == 0
    k100 = b["stage_d_fixed_budget_retrieval"]["budgets"]["100"]
    assert "recent_30d" in k100 and "combined" in k100


def test_demand_order_tiebreak_deterministic():
    scores = np.array([1.0, 1.0, 0.5])
    hist = np.array([10, 20, 0])
    order = demand_order(scores, hist)
    assert list(order) == [1, 0, 2]
