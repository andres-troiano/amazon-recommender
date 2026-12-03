"""Tests for ranking and rating-prediction metrics (src/evaluation/metrics.py).

All fixtures use the hand-checkable `tiny_snapshot` (see conftest.py):
  Rule A users u1,u2,u3,u4; Rule B users u1,u2,u3; cold users zcold1,zcold2.
  relevant targets: u1 {2,3,4}  u2 {6}  u3 {10}  u4 {7};  |C_u| = 10, 10, 2, 11;  |I_H| = 12.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Dict, List, Optional

import numpy as np
import pytest

from src.evaluation.metrics import (
    EvaluationInputError,
    evaluate_ranking,
    evaluate_rating_predictions,
)
from src.evaluation.scoring import (
    SOURCE_ITEM_FALLBACK,
    SOURCE_MODEL,
    SOURCE_PAD,
    SOURCE_USER_FALLBACK,
    Recommendations,
    select_cohort,
)

WIDTH = 20
RULE_A_LISTS = [
    [2, 9, 3, 10, 11, 4, 5, 6, 7, 8],  # u1: hits at ranks 1, 3, 6
    [1, 2, 3, 4, 7, 8, 9, 10, 11, 6],  # u2: hit at rank 10
    [11, 10],  # u3: hit at rank 2, only 2 candidates exist
    [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 7],  # u4: hit at rank 11
]
TARGETS = {"u1": {2, 3, 4}, "u2": {6}, "u3": {10}, "u4": {7}}
COLD_LISTS = [
    [2, 0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11],  # zcold1 (target 2): hit at rank 1
    [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 3],  # zcold2 (target 3): hit at rank 12
]
COLD_TARGETS = {"zcold1": {2}, "zcold2": {3}}


def make_recs(snap, cohort_name: str, lists: List[List[int]], sources: Optional[List[List[int]]] = None, **kw):
    cohort = snap.cohorts[cohort_name]
    items = np.full((len(lists), WIDTH), -1, dtype=np.int32)
    src = np.full((len(lists), WIDTH), SOURCE_PAD, dtype=np.int8)
    for r, row in enumerate(lists):
        items[r, : len(row)] = row
        src[r, : len(row)] = SOURCE_MODEL if sources is None else sources[r]
    return Recommendations(
        snapshot_id=snap.snapshot_id,
        mapping_version=snap.history.mapping_version,
        cohort_name=cohort_name,
        model_name="synthetic",
        k=WIDTH,
        eval_user_ids=cohort.eval_user_ids.copy(),
        user_indices=cohort.user_indices.copy(),
        items=items,
        sources=src,
        **kw,
    )


def disc(rank_1based: int) -> float:
    return 1.0 / math.log2(rank_1based + 1)


def reference_user_metrics(lst: List[int], targets: set, k: int) -> Dict[str, float]:
    """Brute-force per-user Precision/Recall/NDCG (independent of the vectorized code)."""
    hits = [1 if i in targets else 0 for i in lst[:k]]
    dcg = sum(h * disc(r + 1) for r, h in enumerate(hits))
    idcg = sum(disc(j + 1) for j in range(min(k, len(targets))))
    return {"precision": sum(hits) / k, "recall": sum(hits) / len(targets), "ndcg": dcg / idcg}


def macro(lists, target_sets, k, name):
    return float(np.mean([reference_user_metrics(l, t, k)[name] for l, t in zip(lists, target_sets)]))


# --------------------------------------------------------------------------------------
# Ranking metrics
# --------------------------------------------------------------------------------------
def test_rule_a_metrics_match_hand_calculation(tiny_snapshot):
    res = evaluate_ranking(tiny_snapshot, make_recs(tiny_snapshot, "rule_a", RULE_A_LISTS))
    m = res["metrics"]
    idcg3 = 1 + 1 / math.log2(3) + 1 / math.log2(4)  # ideal DCG for 3 relevant items

    # Precision: denominator is K even for u3 who has only 2 candidates.
    assert m["precision_at_5"] == pytest.approx((2 / 5 + 0 + 1 / 5 + 0) / 4)
    assert m["precision_at_10"] == pytest.approx((3 / 10 + 1 / 10 + 1 / 10 + 0) / 4)
    assert m["precision_at_20"] == pytest.approx((3 / 20 + 1 / 20 + 1 / 20 + 1 / 20) / 4)
    # Recall: zero-hit users (u2, u4 at K=5) contribute 0; u1 has multiple relevant items.
    assert m["recall_at_5"] == pytest.approx((2 / 3 + 0 + 1 + 0) / 4)
    assert m["recall_at_10"] == pytest.approx((1 + 1 + 1 + 0) / 4)
    assert m["recall_at_20"] == pytest.approx(1.0)
    # Binary NDCG with log2(rank+1) discount and ideal DCG over min(K, |R_u|) items.
    assert m["ndcg_at_5"] == pytest.approx(((1 + 0.5) / idcg3 + 0 + 1 / math.log2(3) + 0) / 4)
    assert m["ndcg_at_10"] == pytest.approx(
        ((1 + 0.5 + 1 / math.log2(7)) / idcg3 + 1 / math.log2(11) + 1 / math.log2(3) + 0) / 4
    )
    assert m["ndcg_at_20"] == pytest.approx(
        ((1 + 0.5 + 1 / math.log2(7)) / idcg3 + 1 / math.log2(11) + 1 / math.log2(3) + 1 / math.log2(12)) / 4
    )
    # Independent brute-force reference agrees for every metric/K.
    sets = [TARGETS[u] for u in ("u1", "u2", "u3", "u4")]
    for k in (5, 10, 20):
        for name in ("precision", "recall", "ndcg"):
            assert m[f"{name}_at_{k}"] == pytest.approx(macro(RULE_A_LISTS, sets, k, name))
    assert res["support"] == {"num_users": 4, "total_relevant_targets": 6, "catalog_size": 12}

    # Catalog coverage@10 uses the FULL historical catalog (12) as denominator: union of the
    # Top-10 lists is items 1..11 (item 0 is seen by every user and never recommended).
    assert m["catalog_coverage_at_10"] == pytest.approx(11 / 12)


def test_analytical_oracle_and_random_references_hand_calculated(tiny_snapshot):
    ref = evaluate_ranking(tiny_snapshot, make_recs(tiny_snapshot, "rule_a", RULE_A_LISTS))["references"]
    rel, cand = [3, 1, 1, 1], [10, 10, 2, 11]
    for k in (5, 10, 20):
        oracle = np.mean([min(k, r) / k for r in rel])
        rand = np.mean([min(k, c) * r / (k * c) for r, c in zip(rel, cand)])
        assert ref[f"oracle_precision_at_{k}"] == pytest.approx(oracle)
        assert ref[f"expected_random_precision_at_{k}"] == pytest.approx(rand)
    assert ref["oracle_precision_at_5"] == pytest.approx(0.3)  # (3/5 + 1/5 + 1/5 + 1/5) / 4
    assert ref["expected_random_precision_at_5"] == pytest.approx((0.3 + 0.1 + 0.2 + 1 / 11) / 4)
    # Model Precision@K can never exceed the oracle bound.
    res = evaluate_ranking(tiny_snapshot, make_recs(tiny_snapshot, "rule_a", RULE_A_LISTS))
    for k in (5, 10, 20):
        assert res["metrics"][f"precision_at_{k}"] <= ref[f"oracle_precision_at_{k}"] + 1e-12


def test_rule_b_cohort_and_cold_cohort_metrics(tiny_snapshot):
    rec_a = make_recs(tiny_snapshot, "rule_a", RULE_A_LISTS)
    rec_b = select_cohort(rec_a, tiny_snapshot.cohorts["rule_b"])
    res_b = evaluate_ranking(tiny_snapshot, rec_b)
    sets = [TARGETS[u] for u in ("u1", "u2", "u3")]
    for k in (5, 10, 20):
        for name in ("precision", "recall", "ndcg"):
            assert res_b["metrics"][f"{name}_at_{k}"] == pytest.approx(macro(RULE_A_LISTS[:3], sets, k, name))
    assert res_b["support"]["num_users"] == 3

    # Cold cohort: two users share user_idx == -1 yet are evaluated as distinct users.
    cold = make_recs(tiny_snapshot, "cold_users", COLD_LISTS)
    assert cold.user_indices.tolist() == [-1, -1]
    res_c = evaluate_ranking(tiny_snapshot, cold)
    csets = [COLD_TARGETS[u] for u in ("zcold1", "zcold2")]
    for k in (5, 10, 20):
        assert res_c["metrics"][f"recall_at_{k}"] == pytest.approx(macro(COLD_LISTS, csets, k, "recall"))
        assert res_c["metrics"][f"ndcg_at_{k}"] == pytest.approx(macro(COLD_LISTS, csets, k, "ndcg"))
    assert res_c["user_activity_segments"] is None and res_c["item_popularity_tiers"] is None


def test_relevant_items_missing_from_factor_catalog_stay_in_denominators_and_coverage(tiny_snapshot):
    item_has = np.ones(12, dtype=bool)
    item_has[[2, 7, 10, 11]] = False  # u1's and u4's relevant items (2, 7) have no factor
    M, U, F = SOURCE_MODEL, SOURCE_USER_FALLBACK, SOURCE_ITEM_FALLBACK
    sources = [[M] * 10, [M] * 10, [F, F], [U] * 11]
    recs = make_recs(
        tiny_snapshot,
        "rule_a",
        RULE_A_LISTS,
        sources,
        user_has_factor=np.array([True, True, True, False]),
        item_has_factor=item_has,
    )
    res = evaluate_ranking(tiny_snapshot, recs)
    # Recall still uses the complete relevant sets: identical to the factor-agnostic numbers.
    base = evaluate_ranking(tiny_snapshot, make_recs(tiny_snapshot, "rule_a", RULE_A_LISTS))
    assert res["metrics"] == base["metrics"]

    cov = res["factor_coverage"]
    assert cov["user_factor_coverage"] == pytest.approx(3 / 4)
    assert cov["item_factor_coverage"] == pytest.approx(8 / 12)
    # 6 relevant targets {2,3,4,6,10,7}; those with factors: 3, 4, 6 (2, 10, 7 lack factors).
    assert cov["relevant_targets_with_factor"] == 3 and cov["relevant_targets_total"] == 6
    assert cov["relevant_target_factor_coverage"] == pytest.approx(0.5)

    fb = res["fallback"]
    assert fb["users_without_factor"] == 1 and fb["user_fallback_rate"] == pytest.approx(0.25)
    expected = {  # K: (total, model, user_fb, item_fb, popularity_filled, padding)
        "5": (20, 10, 5, 2, 7, 3),
        "10": (40, 20, 10, 2, 12, 8),
        "20": (80, 20, 11, 2, 13, 47),
    }
    for k, (total, model, ufb, ifb, filled, pad) in expected.items():
        row = fb["per_k"][k]
        assert (row["total_slots"], row["model_slots"], row["user_fallback_slots"]) == (total, model, ufb)
        assert (row["item_fallback_slots"], row["popularity_filled_slots"], row["padding_slots"]) == (ifb, filled, pad)
        assert row["users_with_user_fallback"] == 1 and row["users_with_item_fallback"] == 1
        assert model + ufb + ifb + pad == total

    # Models without factors report no factor coverage.
    assert base["factor_coverage"] is None


def test_user_activity_and_zero_positive_segments(tiny_snapshot):
    res = evaluate_ranking(tiny_snapshot, make_recs(tiny_snapshot, "rule_a", RULE_A_LISTS))
    seg = res["user_activity_segments"]
    # u1, u2, u4 have 2/2/1 historical interactions -> "1-2"; u3 has 10 -> "10-19".
    assert seg["1-2"]["num_users"] == 3 and seg["1-2"]["user_share"] == pytest.approx(0.75)
    assert seg["1-2"]["metrics"]["precision_at_10"] == pytest.approx((0.3 + 0.1 + 0.0) / 3)
    assert seg["1-2"]["total_relevant_targets"] == 5
    assert seg["10-19"]["num_users"] == 1
    assert seg["10-19"]["metrics"]["recall_at_10"] == pytest.approx(1.0)
    assert seg["10-19"]["references"]["expected_random_precision_at_10"] == pytest.approx(0.1)
    # Empty segments: zero support, undefined (null) metrics, never 0.0.
    for empty in ("3-4", "5-9", "20+"):
        assert seg[empty]["num_users"] == 0
        assert all(v is None for v in seg[empty]["metrics"].values())
        assert all(v is None for v in seg[empty]["references"].values())
    # Rule A zero-positive-history subsegment is exactly u4 (hit at rank 11).
    zp = res["zero_positive_history_segment"]
    assert zp["num_users"] == 1
    assert zp["metrics"]["recall_at_10"] == 0.0 and zp["metrics"]["recall_at_20"] == 1.0
    assert zp["metrics"]["ndcg_at_20"] == pytest.approx(1 / math.log2(12))
    # Rule B excludes zero-positive users: the segment is empty and reported as null.
    rb = evaluate_ranking(tiny_snapshot, select_cohort(make_recs(tiny_snapshot, "rule_a", RULE_A_LISTS), tiny_snapshot.cohorts["rule_b"]))
    assert rb["zero_positive_history_segment"]["num_users"] == 0
    assert rb["zero_positive_history_segment"]["metrics"]["recall_at_10"] is None


def test_item_popularity_tiers_target_level_recall_differs_from_macro_recall(tiny_snapshot):
    tiers = np.full(12, 2, dtype=np.int8)  # tail
    tiers[2] = 0  # head
    tiers[[3, 4]] = 1  # mid_tail
    snap = replace(tiny_snapshot, history=replace(tiny_snapshot.history, item_pop_tier_ids=tiers))
    res = evaluate_ranking(snap, make_recs(snap, "rule_a", RULE_A_LISTS))
    t = res["item_popularity_tiers"]["tiers"]
    assert res["item_popularity_tiers"]["k"] == 10
    assert (t["head"]["catalog_items"], t["mid_tail"]["catalog_items"], t["tail"]["catalog_items"]) == (1, 2, 9)
    # Targets: u1 {2 head, 3/4 mid}; u2 {6}, u3 {10}, u4 {7} are tail. Top-10 hits: u1 all three,
    # u2 (rank 10), u3 (rank 2); u4's hit is at rank 11 (outside Top-10).
    assert (t["head"]["relevant_targets"], t["head"]["retrieved_targets"]) == (1, 1)
    assert (t["mid_tail"]["relevant_targets"], t["mid_tail"]["retrieved_targets"]) == (2, 2)
    assert (t["tail"]["relevant_targets"], t["tail"]["retrieved_targets"]) == (3, 2)
    assert t["tail"]["target_level_recall"] == pytest.approx(2 / 3)
    # Pooled target recall at 10 is 5/6, which is NOT the macro user Recall@10 (3/4).
    assert res["metrics"]["recall_at_10"] == pytest.approx(0.75)
    # Slots in the Top-10: head 3 (u1,u2,u4), mid_tail 6, tail 23 of 32 valid slots.
    assert (t["head"]["recommended_slots"], t["mid_tail"]["recommended_slots"], t["tail"]["recommended_slots"]) == (3, 6, 23)
    assert t["tail"]["recommended_slot_share"] == pytest.approx(23 / 32)
    # An empty tier would report null recall: make a catalog without mid_tail items.
    no_mid = replace(snap, history=replace(snap.history, item_pop_tier_ids=np.where(tiers == 1, 2, tiers).astype(np.int8)))
    t2 = evaluate_ranking(no_mid, make_recs(no_mid, "rule_a", RULE_A_LISTS))["item_popularity_tiers"]["tiers"]["mid_tail"]
    assert t2["relevant_targets"] == 0 and t2["target_level_recall"] is None


# --------------------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------------------
def _mutate(recs: Recommendations, row: int, new_row: List[int], sources: Optional[List[int]] = None) -> Recommendations:
    items, src = recs.items.copy(), recs.sources.copy()
    items[row] = -1
    src[row] = SOURCE_PAD
    items[row, : len(new_row)] = new_row
    src[row, : len(new_row)] = SOURCE_MODEL if sources is None else sources
    return replace(recs, items=items, sources=src)


def _bad_recs(snap):
    base = make_recs(snap, "rule_a", RULE_A_LISTS)
    ids = base.eval_user_ids
    return {
        "wrong_snapshot": replace(base, snapshot_id="other"),
        "wrong_mapping": replace(base, mapping_version="0" * 64),
        "unknown_cohort": replace(base, cohort_name="rule_z"),
        "misordered_users": replace(base, eval_user_ids=ids[::-1].copy()),
        "missing_user": replace(base, eval_user_ids=ids[:3], user_indices=base.user_indices[:3], items=base.items[:3], sources=base.sources[:3]),
        "duplicated_user": replace(base, eval_user_ids=np.array([ids[0], ids[0], ids[2], ids[3]])),
        "wrong_user_indices": replace(base, user_indices=base.user_indices[::-1].copy()),
        "item_out_of_range": _mutate(base, 0, [2, 9, 3, 10, 11, 4, 5, 6, 7, 12]),
        "item_below_pad": _mutate(base, 0, [2, 9, 3, 10, 11, 4, 5, 6, 7, -2]),
        "duplicate_item": _mutate(base, 0, [2, 9, 3, 10, 11, 4, 5, 6, 7, 2]),
        "seen_item_all_ratings": _mutate(base, 0, [2, 9, 3, 10, 11, 4, 5, 6, 7, 1]),  # i01 seen with 2*
        "seen_item_low_rating_u2": _mutate(base, 1, [5, 2, 3, 4, 7, 8, 9, 10, 11, 6]),  # i05 seen with 1*
        "shortfall": _mutate(base, 0, [2, 9, 3, 10, 11, 4, 5, 6, 7]),
        "shortfall_u3": _mutate(base, 2, [11]),
        "too_many_for_candidates": _mutate(base, 2, [11, 10, 9]),
        "non_trailing_padding": _mutate(base, 0, [2, 9, 3, -1, 11, 4, 5, 6, 7, 8]),
        "narrow_width": replace(base, items=base.items[:, :10], sources=base.sources[:, :10]),
        "pad_source_mismatch": replace(base, sources=np.where(base.items >= 0, SOURCE_MODEL, SOURCE_MODEL).astype(np.int8)),
        "unknown_source": _mutate(base, 0, [2, 9, 3, 10, 11, 4, 5, 6, 7, 8], [7] * 10),
        "factor_arrays_half_provided": replace(base, user_has_factor=np.ones(4, dtype=bool)),
    }


@pytest.mark.parametrize(
    "case",
    [
        "wrong_snapshot", "wrong_mapping", "unknown_cohort", "misordered_users", "missing_user",
        "duplicated_user", "wrong_user_indices", "item_out_of_range", "item_below_pad", "duplicate_item",
        "seen_item_all_ratings", "seen_item_low_rating_u2", "shortfall", "shortfall_u3",
        "too_many_for_candidates", "non_trailing_padding", "narrow_width", "pad_source_mismatch",
        "unknown_source", "factor_arrays_half_provided",
    ],
)
def test_invalid_recommendations_are_rejected(tiny_snapshot, case):
    with pytest.raises(EvaluationInputError):
        evaluate_ranking(tiny_snapshot, _bad_recs(tiny_snapshot)[case])


def test_cohort_user_without_eligible_targets_is_rejected(tiny_snapshot):
    cohort = tiny_snapshot.cohorts["rule_a"]
    # Remove u2's only relevant target (item 6): indptr [0,3,3,4,5].
    broken = replace(
        cohort,
        target_indptr=np.array([0, 3, 3, 4, 5], dtype=np.int64),
        target_item_indices=np.array([2, 3, 4, 10, 7], dtype=np.int32),
    )
    snap = replace(tiny_snapshot, cohorts={**tiny_snapshot.cohorts, "rule_a": broken})
    with pytest.raises(EvaluationInputError, match="without eligible relevant targets"):
        evaluate_ranking(snap, make_recs(snap, "rule_a", RULE_A_LISTS))


def test_evaluation_never_alters_inputs(tiny_snapshot):
    recs = make_recs(tiny_snapshot, "rule_a", RULE_A_LISTS)
    items, sources = recs.items.copy(), recs.sources.copy()
    tgt = tiny_snapshot.cohorts["rule_a"].target_item_indices.copy()
    evaluate_ranking(tiny_snapshot, recs)
    np.testing.assert_array_equal(recs.items, items)
    np.testing.assert_array_equal(recs.sources, sources)
    np.testing.assert_array_equal(tiny_snapshot.cohorts["rule_a"].target_item_indices, tgt)


# --------------------------------------------------------------------------------------
# Rating prediction metrics
# --------------------------------------------------------------------------------------
def test_rating_metrics_hand_calculated_with_clipping(tiny_snapshot):
    y_true = tiny_snapshot.warm_rating_true
    np.testing.assert_array_equal(y_true, [5, 5, 5, 3, 5, 5, 5])  # (u1: i2,i3,i4,i5), u2:i6, u3:i10, u4:i7
    y_pred = np.array([5.0, 4.0, 6.0, 3.0, 0.0, 5.5, 2.0])
    res = evaluate_rating_predictions(tiny_snapshot, y_pred)
    # Clipped predictions [5,4,5,3,1,5,2] -> errors [0,1,0,0,4,0,3].
    assert res["num_pairs"] == 7
    assert res["mae"] == pytest.approx(8 / 7)
    assert res["rmse"] == pytest.approx(math.sqrt(26 / 7))
    # Unclipped errors [0,1,1,0,5,0.5,3].
    assert res["mae_unclipped"] == pytest.approx(10.5 / 7)
    assert res["rmse_unclipped"] == pytest.approx(math.sqrt(36.25 / 7))
    # 6.0, 0.0 and 5.5 fall outside [1, 5]; exactly 5.0 does not.
    assert res["clipped_prediction_fraction"] == pytest.approx(3 / 7)
    assert "rmse_unclipped" not in evaluate_rating_predictions(tiny_snapshot, y_pred, include_unclipped=False)
    # In-range predictions are unaffected by clipping.
    exact = evaluate_rating_predictions(tiny_snapshot, y_true)
    assert exact["rmse"] == 0.0 and exact["mae"] == 0.0 and exact["clipped_prediction_fraction"] == 0.0


def test_rating_metrics_enforce_exact_warm_pair_alignment(tiny_snapshot):
    snap = tiny_snapshot
    good = np.full(7, 4.0)
    # Matching pair indices are accepted; any mismatch is rejected.
    evaluate_rating_predictions(snap, good, snap.warm_rating_user_idx, snap.warm_rating_item_idx)
    with pytest.raises(EvaluationInputError, match="not aligned"):
        evaluate_rating_predictions(snap, good, snap.warm_rating_user_idx[::-1].copy(), snap.warm_rating_item_idx)
    with pytest.raises(EvaluationInputError, match="not aligned"):
        evaluate_rating_predictions(snap, good, snap.warm_rating_user_idx, snap.warm_rating_item_idx[:-1])
    # Missing predictions are rejected rather than evaluating a smaller subset.
    for bad_value in (np.nan, np.inf, -np.inf):
        bad = good.copy()
        bad[3] = bad_value
        with pytest.raises(EvaluationInputError, match="missing or non-finite"):
            evaluate_rating_predictions(snap, bad)
    with pytest.raises(EvaluationInputError, match="does not match"):
        evaluate_rating_predictions(snap, good[:-1])
    with pytest.raises(EvaluationInputError, match="numeric"):
        evaluate_rating_predictions(snap, np.array(["a"] * 7))
