"""M2a.4: multi-source candidate pools, rank normalisation and hybrid reranking (src/models/hybrid.py)
and their diagnostics (src/evaluation/hybrid_benchmark.py) on synthetic worlds with hand-checkable parts."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.evaluation.baselines import recommend_popularity_cohort
from src.evaluation.hybrid_benchmark import (
    PATTERN_LABELS,
    candidate_report,
    final_list_report,
    gain_loss_vs_reference,
    independent_user,
    oracle_ndcg,
    per_user_ndcg,
    prefix_target_flags,
    select_best_hybrid,
    size_matched_recent_flags,
    target_source_bits,
    verify_hybrid_sample,
)
from src.evaluation.itemknn_benchmark import shuffled_history_donors
from src.evaluation.metrics import evaluate_ranking
from src.evaluation.scoring import (
    SOURCE_ITEM_FALLBACK,
    SOURCE_USER_FALLBACK,
    FactorArtifacts,
    ModelValidationError,
    select_cohort,
    validate_factors,
)
from src.evaluation.snapshots import build_snapshot, load_evaluation_snapshot
from src.models.hybrid import (
    SRC_ALS,
    SRC_KNN,
    SRC_RECENT,
    CandidatePools,
    beta_to_milli,
    check_artifact_alignment,
    generate_pools,
    hybrid_integer_scores,
    q2_from_twice_rank,
    recommend_hybrid,
    rerank_pools,
    twice_average_rank_desc,
)
from src.models.itemknn import build_neighbor_graph, cooccurrence_counts, load_positive_history, similarity_edges

CUT = 1_388_534_400
DAY = 86_400
DEPTH = 25
HALF_LIFE = 365.0
K = 20


# --------------------------------------------------------------------------------------
# Synthetic world: 90 users, 150 items; some users without positives, items without positives
# (only low ratings), an isolated user (a positive item nobody else liked), cold evaluation users.
# --------------------------------------------------------------------------------------
def _frames():
    rng = np.random.default_rng(11)
    n_users, n_items = 90, 150
    p = 1.0 / (np.arange(n_items) + 3)
    p /= p.sum()
    rows = []
    for u in range(n_users):
        its = rng.choice(n_items, size=int(rng.integers(1, 14)), replace=False, p=p)
        for i in its:
            if u < 4 or i >= 130:  # users 0..3 never positive; items 130.. only ever low-rated
                r = float(rng.integers(1, 4))
            else:
                r = float(rng.choice([1, 2, 3, 4, 5], p=[0.05, 0.1, 0.15, 0.3, 0.4]))
            rows.append((f"u{u:03d}", f"i{int(i):03d}", r, CUT - int(rng.integers(1, 400)) * DAY))
    rows += [("uAnchor", f"i{i:03d}", 4.0 if i < 130 else 3.0, CUT - 399 * DAY) for i in range(n_items)]  # every item in the catalog
    rows += [("uIso", "iIso", 5.0, CUT - 10 * DAY), ("uIso", "i003", 2.0, CUT - 10 * DAY)]  # positive item nobody else liked
    hist = pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "unix_timestamp"])
    ev = []
    for u in [f"u{x:03d}" for x in range(n_users)] + ["uIso", "c0", "c1", "c2"]:
        for i in rng.choice(n_items, size=int(rng.integers(1, 5)), replace=False):
            ev.append((u, f"i{int(i):03d}", float(rng.choice([3, 4, 5], p=[0.2, 0.4, 0.4])), CUT + int(rng.integers(1, 80)) * DAY))
    ev.append(("u010", "inew000", 5.0, CUT + DAY))  # item first seen in E: outside the catalog
    return hist, pd.DataFrame(ev, columns=["user_id", "item_id", "rating", "unix_timestamp"])


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    hist, ev = _frames()
    out = tmp_path_factory.mktemp("hybrid_world") / "snap"
    build_snapshot("dev_train_to_val", hist, ev, CUT, out)
    snap = load_evaluation_snapshot(out)
    h = snap.history
    ph = load_positive_history(h)
    C, _ = cooccurrence_counts(ph)
    r, c, s, _ = similarity_edges(C, 2.0)
    graph = build_neighbor_graph(r, c, s, h.num_items, 20, 2.0)
    rng = np.random.default_rng(3)
    pos_users = np.flatnonzero(h.user_hist_pos > 0)
    pos_items = np.flatnonzero(np.bincount(ph.indices, minlength=h.num_items) > 0)
    uf = rng.normal(size=(pos_users.size, 4)).astype(np.float32)
    vf = rng.normal(size=(pos_items.size, 4)).astype(np.float32)
    vf[1] = vf[0]  # two items with identical factors: exact ALS score ties for every user
    art = FactorArtifacts(snap.snapshot_id, h.mapping_version, pos_users.astype(np.int32), uf, pos_items.astype(np.int32), vf)
    factors = validate_factors(art, h, snap.snapshot_id)
    rule_a, rule_b = snap.cohorts["rule_a"], snap.cohorts["rule_b"]
    has_pos = h.user_hist_pos[rule_a.user_indices] > 0
    users = rule_a.user_indices[has_pos].astype(np.int64)
    pools, stats = generate_pools(h, factors, ph, graph, users, depth=DEPTH, half_life_days=HALF_LIFE, batch_size=16)
    return SimpleNamespace(snap=snap, h=h, ph=ph, graph=graph, factors=factors, art=art, rule_a=rule_a, rule_b=rule_b, users=users, has_pos=has_pos, pools=pools, stats=stats)


# --------------------------------------------------------------------------------------
# Rank normalisation, ties and missing support (hand-computed)
# --------------------------------------------------------------------------------------
def test_twice_average_rank_hand_values_ties_and_negative_scores():
    rows = np.array([0, 1, 0, 0, 1, 0])  # deliberately interleaved rows
    scores = np.array([0.5, 3.0, 0.9, 0.5, 3.0, -0.2], dtype=np.float32)
    r2 = twice_average_rank_desc(rows, scores)
    # row 0: 0.9 -> rank 1 (2); the two 0.5 tie for ranks 2,3 -> average 2.5 (5 each); -0.2 -> rank 4 (8)
    # row 1: both 3.0 tie for ranks 1,2 -> 1.5 (3 each)
    np.testing.assert_array_equal(r2, [5, 3, 2, 5, 3, 8])
    assert twice_average_rank_desc(np.empty(0, int), np.empty(0)).size == 0
    with pytest.raises(ModelValidationError):
        twice_average_rank_desc(np.array([0, 0]), np.array([1.0, np.nan]))


def test_q_normalisation_uses_the_complete_union_size_and_zero_for_missing_support():
    # M = 5 candidates; 4 of them factor-backed (ranks 1, 2.5, 2.5, 4), one factorless -> q = 0
    r2 = np.array([2, 5, 5, 8])
    q2 = q2_from_twice_rank(r2, np.full(4, 5))
    np.testing.assert_allclose(q2 / (2 * 5), [1.0, 0.7, 0.7, 0.4])  # (M - r + 1) / M with the SAME M = 5
    assert q2.min() > 0  # every supported candidate keeps a strictly positive signal; unsupported ones are stored as 0


def test_beta_to_milli_and_integer_scores_are_exact():
    assert [beta_to_milli(b) for b in (0.0, 0.1, 0.25, 0.5)] == [0, 100, 250, 500]
    for bad in (-0.1, 1.5, 0.1234):
        with pytest.raises(ValueError):
            beta_to_milli(bad)


def _manual_pools(q2r, q2a, q2k, items):
    n = len(items)
    return CandidatePools(
        depth=3, num_items=100, user_indices=np.array([0]), donor_indices=np.array([0]), indptr=np.array([0, n]),
        items=np.array(items, dtype=np.int32), member=np.full(n, 1, dtype=np.uint8), q2_recent=np.array(q2r, dtype=np.int16),
        q2_als=np.array(q2a, dtype=np.int16), q2_knn=np.array(q2k, dtype=np.int16), source_counts=np.zeros((1, 3), np.int32),
    )


def test_exact_hybrid_ties_are_resolved_by_canonical_item_index():
    # beta = 0.5, integer score = 1000 * q2_recent + 500 * (q2_als + q2_knn); pool items ascending: 2, 5, 9
    #   item 2: 1000 * 2 + 0 = 2000;  item 5: 1000 * 4 = 4000;  item 9: 1000 * 2 + 500 * (2 + 2) = 4000  -> exact tie 5 / 9
    pools = _manual_pools([2, 4, 2], [0, 0, 2], [0, 0, 2], [2, 5, 9])
    s = hybrid_integer_scores(pools, 0.5)
    assert s.tolist() == [2000, 4000, 4000]
    assert rerank_pools(pools, 0.5, k=3)[0][0].tolist() == [5, 9, 2]  # tie by canonical index, then the lower score
    # items 3 and 8 tie with 3 < 8 and an item 1 below both
    pools2 = _manual_pools([2, 2, 4], [0, 2, 0], [0, 2, 0], [1, 3, 8])
    assert rerank_pools(pools2, 0.5, k=3)[0][0].tolist() == [3, 8, 1]
    # beta = 0 ignores the collaborative signals entirely: only the Recent signal orders the list
    assert rerank_pools(pools2, 0.0, k=3)[0][0].tolist() == [8, 1, 3]


# --------------------------------------------------------------------------------------
# Candidate sources: native lists, no fallback, union, masks, identity
# --------------------------------------------------------------------------------------
def test_pool_matches_independent_reimplementation_for_every_user(world):
    pools = world.pools
    reranked = {b: rerank_pools(pools, b, K)[0] for b in (0.0, 0.1, 0.25, 0.5)}
    res = verify_hybrid_sample(world.h, world.factors, world.ph, world.graph, pools, reranked, HALF_LIFE, n_users=pools.num_users, k=K)
    assert res["unexplained_count"] == 0
    # beyond "no unexplained": on this world nothing even needs the near-tie explanation
    assert res["pool_equal"] == res["member_equal"] == res["q2_equal"] == res["source_counts_equal"] == res["sampled_users"]
    assert all(v == res["sampled_users"] for v in res["lists_exact"].values())
    # the world exercises tied ALS / ItemKNN scores (average ranks are half-integers -> odd doubled ranks -> odd q2)
    assert (pools.q2_als[pools.q2_als > 0] % 2 == 1).any() and (pools.q2_knn[pools.q2_knn > 0] % 2 == 1).any()


def test_source_lists_are_native_and_do_not_use_fallback(world):
    pools = world.pools
    assert pools.source_counts.max() <= DEPTH
    assert (pools.source_counts[:, 0] == DEPTH).all()  # Recent Popularity always has enough unseen items here
    rows = pools.entry_rows
    in_a, in_k = (pools.member & SRC_ALS) > 0, (pools.member & SRC_KNN) > 0
    # ALS candidates are factor-backed with a real score; ItemKNN candidates have strictly positive support
    assert (pools.q2_als[in_a] > 0).all() and (pools.q2_knn[in_k] > 0).all()
    assert (pools.q2_recent > 0).all()
    # per-user count of ALS-source entries equals the stored source count (nothing was filled in)
    assert np.array_equal(np.bincount(rows[in_a], minlength=pools.num_users), pools.source_counts[:, 1])
    assert np.array_equal(np.bincount(rows[in_k], minlength=pools.num_users), pools.source_counts[:, 2])
    # the isolated user has a positive item with no neighbours: zero ItemKNN candidates, yet a non-empty pool
    uiso = int(np.flatnonzero(world.h.user_ids == "uIso")[0])
    r = int(np.flatnonzero(pools.user_indices == uiso)[0])
    assert pools.source_counts[r, 2] == 0 and pools.sizes[r] >= DEPTH
    assert pools.source_counts[:, 2].min() == 0 and pools.source_counts[:, 2].max() > 0
    # some users genuinely have fewer than `depth` collaborative candidates (not padded with popularity)
    assert (pools.source_counts[:, 2] < DEPTH).any()


def test_union_is_deduplicated_canonical_and_aligned(world):
    pools, h = world.pools, world.h
    assert np.array_equal(pools.user_indices, world.rule_b.user_indices)  # positive-history users of Rule A == Rule B
    assert (pools.sizes >= DEPTH).all() and (pools.sizes <= 3 * DEPTH).all()
    keys = pools.entry_rows * h.num_items + pools.items.astype(np.int64)
    assert (np.diff(keys) > 0).all()  # unique per user and ascending canonical item index
    assert pools.items.min() >= 0 and pools.items.max() < h.num_items
    # membership bits reproduce exactly the three sets
    for r in (0, 1, pools.num_users - 1):
        ind = independent_user(h, world.factors, world.ph, world.graph, int(pools.user_indices[r]), int(pools.donor_indices[r]), DEPTH, HALF_LIFE, [0.1], K)
        lo, hi = int(pools.indptr[r]), int(pools.indptr[r + 1])
        assert pools.items[lo:hi].tolist() == ind["pool"]
        assert {i: int(m) for i, m in zip(pools.items[lo:hi].tolist(), pools.member[lo:hi].tolist())} == ind["member"]


def test_all_rating_seen_items_are_never_candidates_or_recommended(world):
    pools, h = world.pools, world.h
    low_rated_somewhere = 0
    for r in range(pools.num_users):
        u = int(pools.user_indices[r])
        seen = set(h.seen_indices[h.seen_indptr[u] : h.seen_indptr[u + 1]].tolist())
        lo, hi = int(pools.indptr[r]), int(pools.indptr[r + 1])
        assert not (set(pools.items[lo:hi].tolist()) & seen)
        low_rated_somewhere += len(seen) - int(h.user_hist_pos[u])
    assert low_rated_somewhere > 0  # the fixture contains low-rated seen items (masked as well)
    items, _ = rerank_pools(pools, 0.25, K)
    for r in range(pools.num_users):
        u = int(pools.user_indices[r])
        assert not (set(items[r].tolist()) & set(h.seen_indices[h.seen_indptr[u] : h.seen_indptr[u + 1]].tolist()))


def test_actual_scores_exist_outside_the_retrieval_lists(world):
    pools, h = world.pools, world.h
    in_a, in_k = (pools.member & SRC_ALS) > 0, (pools.member & SRC_KNN) > 0
    scored_not_retrieved_als = (~in_a) & (pools.q2_als > 0)
    supported_not_retrieved_knn = (~in_k) & (pools.q2_knn > 0)
    assert scored_not_retrieved_als.any() and supported_not_retrieved_knn.any()
    # factorless items (no positive history) only reach a pool through the Recent source when it is deep enough;
    # they are real candidates without an ALS signal (q = 0), while the ALS source itself never lists them
    deep, _ = generate_pools(h, world.factors, world.ph, world.graph, world.users[:6], depth=140, half_life_days=HALF_LIFE)
    factorless = ~world.factors.item_has_factor[deep.items]
    assert factorless.any() and (deep.q2_als[factorless] == 0).all()
    assert ((deep.member[factorless] & SRC_ALS) == 0).all() and ((deep.member[factorless] & SRC_RECENT) > 0).all()
    assert (deep.q2_als[~factorless] > 0).all()
    # an item with no collaborative support keeps q = 0 for ItemKNN, distinct from "not retrieved"
    unsupported = (~in_k) & (pools.q2_knn == 0)
    assert unsupported.any()
    # spot check: the stored ALS q of a not-retrieved item equals the rank implied by the actual float64 dot products
    r = int(np.flatnonzero(np.bincount(pools.entry_rows[scored_not_retrieved_als], minlength=pools.num_users) > 0)[0])
    ind = independent_user(h, world.factors, world.ph, world.graph, int(pools.user_indices[r]), int(pools.donor_indices[r]), DEPTH, HALF_LIFE, [0.1], K)
    lo, hi = int(pools.indptr[r]), int(pools.indptr[r + 1])
    for i, q, m in zip(pools.items[lo:hi].tolist(), pools.q2_als[lo:hi].tolist(), pools.member[lo:hi].tolist()):
        assert q == ind["q2_als"][i]
        if not m & SRC_ALS and q > 0:
            break
    else:
        raise AssertionError("no not-retrieved scored item found")


def test_no_positive_history_users_fall_back_to_historical_popularity(world):
    h = world.h
    assert (~world.has_pos).sum() >= 1  # Rule A holds users without positives
    recs, member, info = recommend_hybrid(h, world.snap.snapshot_id, world.rule_a, world.pools, 0.25, K, "hy")
    nh = np.flatnonzero(~world.has_pos)
    hp = recommend_popularity_cohort(h, world.snap.snapshot_id, world.rule_a, "historical_popularity", K)
    assert np.array_equal(recs.items[nh], hp.items[nh])
    assert (recs.sources[nh] == SOURCE_USER_FALLBACK).all() and (member[nh] == 0).all()
    assert info["no_history_fallback_users"] == nh.size and info["pool_shortfall_users"] == 0
    # positive-history users are hybrid slots
    assert (recs.sources[world.has_pos] == 0).all()
    ev = evaluate_ranking(world.snap, recs)  # validates unique, valid, unseen, correctly sized lists
    assert ev["support"]["num_users"] == world.rule_a.eval_user_ids.size


def test_cold_users_are_served_by_historical_popularity_with_empty_pools(world):
    h, sid = world.h, world.snap.snapshot_id
    cold = world.snap.cohorts["cold_users"]
    empty, _ = generate_pools(h, world.factors, world.ph, world.graph, np.empty(0, dtype=np.int64), depth=DEPTH)
    assert empty.num_users == 0 and empty.items.size == 0
    recs, member, info = recommend_hybrid(h, sid, cold, empty, 0.25, K, "cold")
    hp = recommend_popularity_cohort(h, sid, cold, "historical_popularity", K)
    assert np.array_equal(recs.items, hp.items) and (recs.sources[recs.items >= 0] == SOURCE_USER_FALLBACK).all()
    assert info["users_with_pool"] == 0 and (member == 0).all()
    assert evaluate_ranking(world.snap, recs)["metrics"] == evaluate_ranking(world.snap, hp)["metrics"]


def test_corrupted_or_inconsistent_artifacts_are_rejected_not_silently_replaced(world):
    h, ph = world.h, world.ph
    assert check_artifact_alignment(h, world.factors, ph)["users_without_positive_history"] > 0
    art = world.art
    drop = int(art.user_indices[5])  # a positive-history user whose factor vanished
    keep = art.user_indices != drop
    broken = validate_factors(replace(art, user_indices=art.user_indices[keep], user_factors=art.user_factors[keep]), h, world.snap.snapshot_id)
    with pytest.raises(ModelValidationError, match="lack a factor"):
        check_artifact_alignment(h, broken, ph)
    with pytest.raises(ModelValidationError):
        generate_pools(h, broken, ph, world.graph, np.array([drop]), depth=DEPTH)
    nopos = int(np.flatnonzero(h.user_hist_pos == 0)[0])  # a factor for a user without positives is inconsistent too
    extra = validate_factors(replace(art, user_indices=np.append(art.user_indices, nopos).astype(np.int32), user_factors=np.vstack([art.user_factors, art.user_factors[:1]])), h, world.snap.snapshot_id)
    with pytest.raises(ModelValidationError, match="without positive history"):
        check_artifact_alignment(h, extra, ph)
    nonfinite = replace(art, item_factors=np.where(np.arange(art.item_factors.shape[0])[:, None] == 2, np.nan, art.item_factors).astype(np.float32))
    with pytest.raises(ModelValidationError):
        validate_factors(nonfinite, h, world.snap.snapshot_id)


# --------------------------------------------------------------------------------------
# Beta-zero control, shortfall, evaluation contract
# --------------------------------------------------------------------------------------
def test_beta_zero_reproduces_recent_popularity_on_rule_b_and_differs_only_by_fallback_on_rule_a(world):
    h, sid = world.h, world.snap.snapshot_id
    recs_a, _, _ = recommend_hybrid(h, sid, world.rule_a, world.pools, 0.0, K, "beta0")
    recs_b = select_cohort(recs_a, world.rule_b)
    rp_b = recommend_popularity_cohort(h, sid, world.rule_b, "recent_popularity", K)
    assert np.array_equal(recs_b.items, rp_b.items)  # recommendation identity, including canonical tie-breaking
    res_b, res_rp = evaluate_ranking(world.snap, recs_b), evaluate_ranking(world.snap, rp_b)
    assert res_b["metrics"] == res_rp["metrics"]
    assert res_b["support"] == res_rp["support"]  # same relevance denominators
    # Rule A: identical for positive-history users, Historical Popularity (not Recent) for the no-history users
    rp_a = recommend_popularity_cohort(h, sid, world.rule_a, "recent_popularity", K)
    assert np.array_equal(recs_a.items[world.has_pos], rp_a.items[world.has_pos])
    assert not np.array_equal(recs_a.items[~world.has_pos], rp_a.items[~world.has_pos])


def test_pool_shortfall_is_filled_with_historical_popularity_and_reported(world):
    h, sid = world.h, world.snap.snapshot_id
    tiny, _ = generate_pools(h, world.factors, world.ph, world.graph, world.users, depth=1, half_life_days=HALF_LIFE)
    assert tiny.sizes.max() <= 3
    recs, member, info = recommend_hybrid(h, sid, world.rule_a, tiny, 0.5, 20, "short")
    assert info["pool_shortfall_users"] == world.has_pos.sum() and info["pool_shortfall_slots"] > 0
    fill = recs.sources == SOURCE_ITEM_FALLBACK
    assert (member[fill] == 0).all() and (member[recs.sources == 0] > 0).all()
    evaluate_ranking(world.snap, recs)  # unique, unseen, min(K, |C_u|) valid slots


def test_every_hybrid_list_is_valid_and_rule_b_is_derived_from_rule_a(world):
    h, sid = world.h, world.snap.snapshot_id
    for beta in (0.10, 0.25, 0.50):
        recs_a, _, _ = recommend_hybrid(h, sid, world.rule_a, world.pools, beta, K, "x")
        recs_b = select_cohort(recs_a, world.rule_b)
        res = evaluate_ranking(world.snap, recs_b)
        assert res["support"]["num_users"] == world.rule_b.eval_user_ids.size
        assert res["support"]["total_relevant_targets"] == int(np.diff(world.rule_b.target_indptr).sum())  # full denominators
    with pytest.raises(ValueError, match="Pools do not belong"):
        recommend_hybrid(h, sid, world.rule_b, replace(world.pools, user_indices=world.pools.user_indices[::-1].copy()), 0.1, K, "bad")


# --------------------------------------------------------------------------------------
# Candidate-generation diagnostics: denominators, oracle, size-matched pools
# --------------------------------------------------------------------------------------
def test_oracle_ndcg_uses_the_full_relevance_set_in_the_denominator():
    n_in, rel = np.array([2, 0, 5, 12]), np.array([3, 1, 12, 12])
    d = lambda m: sum(1 / math.log2(j + 1) for j in range(1, m + 1))  # noqa: E731
    expected = [d(2) / d(3), 0.0, d(5) / d(10), 1.0]
    np.testing.assert_allclose(oracle_ndcg(n_in, rel, 10), expected)


def test_candidate_report_matches_brute_force_and_keeps_all_targets_in_denominators(world):
    h, pools = world.h, world.pools
    matched = size_matched_recent_flags(h, world.rule_b, pools)
    rep = candidate_report(world.snap, world.rule_b, pools, matched)
    n_targets = int(world.rule_b.target_item_indices.size)
    assert rep["sources"]["union"]["targets_total"] == n_targets
    # brute force with python sets
    tot_union = tot_src = 0
    per = {nm: 0 for nm in ("recent", "als", "itemknn")}
    uniq = {nm: 0 for nm in per}
    oracle = []
    for r in range(pools.num_users):
        lo, hi = int(pools.indptr[r]), int(pools.indptr[r + 1])
        mem = dict(zip(pools.items[lo:hi].tolist(), pools.member[lo:hi].tolist()))
        tg = world.rule_b.target_item_indices[world.rule_b.target_indptr[r] : world.rule_b.target_indptr[r + 1]].tolist()
        for t in tg:
            m = mem.get(t, 0)
            tot_union += m > 0
            for nm, b in zip(per, (1, 2, 4)):
                per[nm] += bool(m & b)
                uniq[nm] += m == b
        inpool = sum(t in mem for t in tg)
        oracle.append((sum(1 / math.log2(j + 1) for j in range(1, min(10, inpool) + 1)) if inpool else 0.0) / sum(1 / math.log2(j + 1) for j in range(1, min(10, len(tg)) + 1)))
    assert rep["sources"]["union"]["targets_in_pool"] == tot_union
    for nm in per:
        assert rep["sources"][nm]["targets_in_pool"] == per[nm]
        assert rep["unique_relevant_targets_by_source"][nm] == uniq[nm]
    assert rep["sources"]["union"]["oracle_ndcg_at_10"] == pytest.approx(float(np.mean(oracle)))
    assert rep["sources"]["union"]["target_recall_micro"] == pytest.approx(tot_union / n_targets)
    assert rep["sources"]["union"]["user_recall_macro"] != rep["sources"]["union"]["target_recall_micro"]  # micro and macro recall differ
    assert sum(rep["targets_by_membership_pattern"].values()) + rep["targets_outside_every_source"] == n_targets
    assert set(rep["targets_by_membership_pattern"]) == set(PATTERN_LABELS.values())
    # signal-support shares are fractions of the union entries, with "retrieved" + "scored but not retrieved" + "no score" = 1 for ALS
    s = rep["signal_support_of_union_items"]
    assert s["als_retrieved"] + s["als_scored_but_not_retrieved"] + s["als_factorless_no_score"] == pytest.approx(1.0)
    assert s["itemknn_retrieved"] + s["itemknn_positive_support_but_not_retrieved"] + s["itemknn_no_positive_support"] == pytest.approx(1.0)


def test_size_matched_recent_pool_has_the_same_size_and_is_a_recent_prefix(world):
    h, pools = world.h, world.pools
    flags = size_matched_recent_flags(h, world.rule_b, pools)
    assert flags.size == world.rule_b.target_item_indices.size
    recent_pos = np.empty(h.num_items, dtype=np.int64)
    recent_pos[h.recent_pop_order] = np.arange(h.num_items)
    for r in (0, 7, pools.num_users - 1):
        u = int(pools.user_indices[r])
        seen = set(h.seen_indices[h.seen_indptr[u] : h.seen_indptr[u + 1]].tolist())
        eligible = [i for i in h.recent_pop_order.tolist() if i not in seen][: int(pools.sizes[r])]
        assert len(eligible) == int(pools.sizes[r])
        tg = world.rule_b.target_item_indices[world.rule_b.target_indptr[r] : world.rule_b.target_indptr[r + 1]]
        lo, hi = int(world.rule_b.target_indptr[r]), int(world.rule_b.target_indptr[r + 1])
        assert flags[lo:hi].tolist() == [int(t) in set(eligible) for t in tg.tolist()]
    # the size-matched pool contains the Recent Popularity source (depth items) whenever the union is larger
    bits = target_source_bits(pools, world.rule_b)
    assert flags[(bits & SRC_RECENT) > 0].all()


def test_final_list_report_and_gain_loss_are_consistent_with_the_evaluation_engine(world):
    h, sid = world.h, world.snap.snapshot_id
    recs_a, member_a, _ = recommend_hybrid(h, sid, world.rule_a, world.pools, 0.5, K, "x")
    recs_b = select_cohort(recs_a, world.rule_b)
    rows = np.flatnonzero(world.has_pos)
    rep = final_list_report(world.snap, world.rule_b, recs_b.items, member_a[rows], recs_b.sources, 10)
    res = evaluate_ranking(world.snap, recs_b)
    assert rep["hits"] == round(res["metrics"]["precision_at_10"] * 10 * res["support"]["num_users"])
    assert sum(v["hits"] for v in rep["by_exact_membership_pattern"].values()) + (rep["hits"] - rep["hits_from_hybrid_slots"]) == rep["hits"]
    assert rep["slots"] == rep["hybrid_slots"] + rep["fallback_slots"] == world.rule_b.eval_user_ids.size * 10
    rp = recommend_popularity_cohort(h, sid, world.rule_b, "recent_popularity", K)
    gl = gain_loss_vs_reference(world.rule_b, recs_b.items, rp.items, h.item_pop_tier_ids, h.num_items, 10)
    assert gl["hits"] - gl["reference_hits"] == gl["gained"] - gl["lost"]
    assert gl["hits"] == int(prefix_target_flags(world.rule_b, recs_b.items, h.num_items, 10).sum())
    assert per_user_ndcg(world.snap, recs_b)["ndcg_at_10"].mean() == pytest.approx(res["metrics"]["ndcg_at_10"], abs=1e-15)


def test_select_best_hybrid_ties_go_to_lower_beta_then_declared_order():
    rows = [{"beta": 0.25, "order": 2, "ndcg_at_10_rule_b": 0.02}, {"beta": 0.10, "order": 1, "ndcg_at_10_rule_b": 0.02}, {"beta": 0.50, "order": 3, "ndcg_at_10_rule_b": 0.01}]
    sel = select_best_hybrid(rows)
    assert sel["winner"]["beta"] == 0.10 and sel["exact_ties_with_orders"] == [2]


# --------------------------------------------------------------------------------------
# Joint permutation control
# --------------------------------------------------------------------------------------
def test_joint_permutation_regenerates_both_collaborative_lists_and_the_union(world):
    h = world.h
    donors, info = shuffled_history_donors(world.rule_b, h, 42)
    assert info["total_fixed_points"] == 0
    shuf, _ = generate_pools(h, world.factors, world.ph, world.graph, world.users, donors=donors, depth=DEPTH, half_life_days=HALF_LIFE)
    orig = world.pools
    # fixed: recipients, seen masks, Recent Popularity source, budget
    assert np.array_equal(shuf.user_indices, orig.user_indices) and np.array_equal(shuf.donor_indices, donors)
    assert np.array_equal(shuf.source_counts[:, 0], orig.source_counts[:, 0])
    for r in range(shuf.num_users):
        u = int(shuf.user_indices[r])
        lo, hi = int(shuf.indptr[r]), int(shuf.indptr[r + 1])
        assert not (set(shuf.items[lo:hi].tolist()) & set(h.seen_indices[h.seen_indptr[u] : h.seen_indptr[u + 1]].tolist()))
        rec = {int(i) for i, m in zip(shuf.items[lo:hi], shuf.member[lo:hi]) if m & SRC_RECENT}
        olo, ohi = int(orig.indptr[r]), int(orig.indptr[r + 1])
        assert rec == {int(i) for i, m in zip(orig.items[olo:ohi], orig.member[olo:ohi]) if m & SRC_RECENT}
    # regenerated: both collaborative member sets and the union itself differ for most users
    changed = np.array([not np.array_equal(shuf.items[shuf.indptr[r] : shuf.indptr[r + 1]], orig.items[orig.indptr[r] : orig.indptr[r + 1]]) for r in range(shuf.num_users)])
    assert changed.mean() > 0.8
    # the independent implementation using the DONOR factor/history and the RECIPIENT mask agrees with the regenerated pools
    reranked = {b: rerank_pools(shuf, b, K)[0] for b in (0.1, 0.5)}
    res = verify_hybrid_sample(h, world.factors, world.ph, world.graph, shuf, reranked, HALF_LIFE, n_users=shuf.num_users, k=K)
    assert res["unexplained_count"] == 0 and res["pool_equal"] == res["sampled_users"]
    # candidate reports can be computed on the shuffled pools with the same full denominators
    rep = candidate_report(world.snap, world.rule_b, shuf)
    assert rep["sources"]["union"]["targets_total"] == world.rule_b.target_item_indices.size
