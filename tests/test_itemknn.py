"""M2a.3: sparse ItemKNN (src/models/itemknn.py) and its Validation benchmark helpers."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest

from src.evaluation.itemknn_benchmark import (
    candidate_target_membership,
    knn_diagnostics,
    select_best_knn,
    shuffled_history_donors,
    subset_user_arrays,
    verify_cold_equivalence,
    verify_graph_sample,
    verify_recommendation_sample,
)
from src.evaluation.metrics import evaluate_ranking
from src.evaluation.scoring import SOURCE_PAD, ModelValidationError, select_cohort
from src.evaluation.snapshots import ACTIVITY_BINS, build_history_artifacts, load_history_artifacts
from src.models.itemknn import (
    SOURCE_COLLABORATIVE,
    SOURCE_NO_HISTORY_FALLBACK,
    SOURCE_SHORTFALL_FALLBACK,
    NeighborGraph,
    build_neighbor_graph,
    cooccurrence_counts,
    estimate_cooccurrence_size,
    history_weight_matrix,
    load_graph,
    load_positive_history,
    positive_history_from_arrays,
    recommend_itemknn,
    recommend_itemknn_cohort,
    save_graph_once,
    similarity_edges,
    temporal_weights,
)

CUTOFF = 1_388_534_400
DAY = 86_400
Row = Tuple[int, int, float, int]  # user, item, rating, days before the cutoff


def make_history(tmp_path: Path, rows: Sequence[Row], pop_order: Optional[np.ndarray] = None):
    df = pd.DataFrame(
        [(f"u{u:03d}", f"i{i:03d}", r, CUTOFF - d * DAY) for u, i, r, d in rows],
        columns=["user_id", "item_id", "rating", "unix_timestamp"],
    )
    build_history_artifacts(df, CUTOFF, tmp_path / "hist")
    history = load_history_artifacts(tmp_path / "hist")
    if pop_order is not None:
        history = replace(history, hist_pop_order=np.asarray(pop_order, dtype=np.int32))
    return history, load_positive_history(history)


def full_graph(ph, gamma: float, L: int) -> NeighborGraph:
    C, _ = cooccurrence_counts(ph)
    r, c, s, _ = similarity_edges(C, gamma)
    return build_neighbor_graph(r, c, s, ph.num_items, L, gamma)


# hand-computed fixture: 4 users, items 0..4 (item 4 has only a low rating -> zero support)
HAND_ROWS: List[Row] = (
    [(0, i, 5.0, 10) for i in (0, 1, 2)]
    + [(1, i, 4.0, 10) for i in (0, 1)]
    + [(2, i, 5.0, 10) for i in (1, 2, 3)]
    + [(3, 0, 5.0, 10)]
    + [(3, 4, 2.0, 10)]
)


# --------------------------------------------------------------------------------------
# Co-occurrence, similarity, shrinkage
# --------------------------------------------------------------------------------------
def test_cooccurrence_counts_match_hand_reference_and_use_int64(tmp_path):
    _, ph = make_history(tmp_path, HAND_ROWS)
    C, est = cooccurrence_counts(ph)
    expected = np.array(
        [
            [3, 2, 1, 0, 0],
            [2, 3, 2, 1, 0],
            [1, 2, 2, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    np.testing.assert_array_equal(C.toarray(), expected)
    assert C.dtype == np.int64
    assert (C != C.T).nnz == 0  # full co-occurrence is symmetric
    assert est["nnz_actual"] == 14 and est["nnz_upper_bound"] >= est["nnz_actual"]
    assert est["dense_item_item_cells"] == 25


def test_cosine_normalisation_and_shrinkage_match_hand_values(tmp_path):
    _, ph = make_history(tmp_path, HAND_ROWS)
    C, _ = cooccurrence_counts(ph)
    r, c, s0, cnt = similarity_edges(C, 0.0)
    sim0 = {(a, b): v for a, b, v in zip(r.tolist(), c.tolist(), s0.tolist())}
    assert sim0[(0, 1)] == pytest.approx(2 / math.sqrt(9))
    assert sim0[(0, 2)] == pytest.approx(1 / math.sqrt(6))
    assert sim0[(1, 2)] == pytest.approx(2 / math.sqrt(6))
    assert sim0[(1, 3)] == pytest.approx(1 / math.sqrt(3))
    assert sim0[(2, 3)] == pytest.approx(1 / math.sqrt(2))
    assert sim0[(0, 1)] == sim0[(1, 0)]  # untruncated similarity is symmetric
    _, _, s2, _ = similarity_edges(C, 2.0)
    sim2 = {(a, b): v for a, b, v in zip(r.tolist(), c.tolist(), s2.tolist())}
    for pair, cij in {(0, 1): 2, (0, 2): 1, (1, 2): 2, (1, 3): 1, (2, 3): 1}.items():
        assert sim2[pair] == pytest.approx(sim0[pair] * cij / (cij + 2.0))
    with pytest.raises(ValueError):
        similarity_edges(C, -1.0)


def test_zero_support_items_and_self_similarity_are_excluded(tmp_path):
    _, ph = make_history(tmp_path, HAND_ROWS)
    C, _ = cooccurrence_counts(ph)
    r, c, s, cnt = similarity_edges(C, 0.0)
    assert (r != c).all() and (cnt > 0).all() and (s > 0).all() and np.isfinite(s).all()
    assert 4 not in set(r.tolist()) | set(c.tolist())  # item 4 only has a low rating: no support at all
    graph = build_neighbor_graph(r, c, s, 5, 10, 0.0)
    assert graph.neighbor_counts[4] == 0 and 4 not in graph.indices
    assert all(j not in graph.indices[graph.indptr[j] : graph.indptr[j + 1]] for j in range(5))


def test_only_positives_enter_the_cooccurrence_matrix(tmp_path):
    rows = HAND_ROWS + [(0, 4, 3.0, 10), (1, 4, 1.0, 10), (2, 4, 2.0, 10)]  # low ratings co-occur with everything
    _, ph = make_history(tmp_path, rows)
    C, _ = cooccurrence_counts(ph)
    assert C.toarray()[4].sum() == 0 and ph.num_items == 5


def test_cooccurrence_refuses_to_exceed_the_memory_budget(tmp_path):
    _, ph = make_history(tmp_path, HAND_ROWS)
    with pytest.raises(MemoryError, match="blockwise"):
        cooccurrence_counts(ph, memory_budget_bytes=10)


# --------------------------------------------------------------------------------------
# Neighbour graph: determinism, truncation, orientation
# --------------------------------------------------------------------------------------
TIE_ROWS: List[Row] = [(0, i, 5.0, 5) for i in (0, 1, 2, 3)] + [(1, 0, 5.0, 5)]


def test_neighbour_truncation_is_deterministic_and_breaks_ties_by_item_index(tmp_path):
    _, ph = make_history(tmp_path, TIE_ROWS)
    g = full_graph(ph, 0.0, 2)
    # item 0: sims to 1, 2, 3 are all 1/sqrt(2) -> keep the two lowest item indices
    assert g.indices[g.indptr[0] : g.indptr[1]].tolist() == [1, 2]
    # item 1: item 2 and 3 (sim 1.0) outrank item 0 (sim 0.707); the tie keeps item 2 first
    assert g.indices[g.indptr[1] : g.indptr[2]].tolist() == [2, 3]
    big = full_graph(ph, 0.0, 3)
    assert big.indices[big.indptr[0] : big.indptr[1]].tolist() == [1, 2, 3]
    trunc = big.truncate(2)
    np.testing.assert_array_equal(trunc.indptr, g.indptr)
    np.testing.assert_array_equal(trunc.indices, g.indices)
    np.testing.assert_array_equal(trunc.data, g.data)
    assert trunc.fingerprint() == g.fingerprint()
    again = full_graph(ph, 0.0, 2)
    assert again.fingerprint() == g.fingerprint()
    with pytest.raises(ValueError):
        g.truncate(3)


def test_truncated_graph_is_oriented_source_to_neighbour_and_not_symmetric(tmp_path):
    _, ph = make_history(tmp_path, TIE_ROWS)
    g = full_graph(ph, 0.0, 1)
    S = g.to_csr()
    assert S[3, 1] > 0 and S[1, 3] == 0  # item 3 keeps neighbour 1; item 1 keeps neighbour 2 only
    assert (S != S.T).nnz > 0
    # score(u, i) = sum over the user's positives j of s(j -> i): rows of S are the user's items
    w = history_weight_matrix(ph, np.array([1]), None)  # user 1 has only item 0
    got = (w @ S).toarray()[0]
    expected = np.zeros(4)
    expected[1] = 1 / math.sqrt(2)  # only s(0 -> 1) is retained (L = 1)
    np.testing.assert_allclose(got, expected)


# --------------------------------------------------------------------------------------
# Temporal weights
# --------------------------------------------------------------------------------------
def test_temporal_weights_use_days_and_the_cutoff(tmp_path):
    ts = np.array([CUTOFF - 90 * DAY, CUTOFF - 180 * DAY, CUTOFF - 45 * DAY, CUTOFF - 1 * DAY])
    np.testing.assert_allclose(temporal_weights(ts, CUTOFF, 90.0), [0.5, 0.25, 2 ** -0.5, 2 ** (-1 / 90)])
    np.testing.assert_allclose(temporal_weights(ts, CUTOFF, 365.0)[0], 2 ** (-90 / 365))
    np.testing.assert_array_equal(temporal_weights(ts, CUTOFF, None), np.ones(4))
    assert (np.diff(temporal_weights(np.sort(ts), CUTOFF, 90.0)) > 0).all()  # more recent -> larger weight
    with pytest.raises(ValueError, match="cutoff"):
        temporal_weights(np.array([CUTOFF]), CUTOFF, 90.0)
    with pytest.raises(ValueError):
        temporal_weights(ts, CUTOFF, 0.0)
    with pytest.raises(ValueError, match="leakage"):
        positive_history_from_arrays(np.array([0]), np.array([0]), np.array([CUTOFF]), 1, 1, CUTOFF)
    with pytest.raises(ValueError, match="Duplicate"):
        positive_history_from_arrays(np.array([0, 0]), np.array([1, 1]), np.array([5, 6]), 1, 2, CUTOFF)


def test_temporal_weighting_changes_only_the_aggregation_of_user_history(tmp_path):
    # user 0: old positive on item 0 (400 days ago), recent positive on item 1 (1 day ago); neighbours differ
    rows: List[Row] = [
        (0, 0, 5.0, 400), (0, 1, 5.0, 1),
        (1, 0, 5.0, 10), (1, 2, 5.0, 10),  # item 0 -> item 2
        (2, 1, 5.0, 10), (2, 3, 5.0, 10),  # item 1 -> item 3
        (3, 2, 5.0, 10), (3, 3, 5.0, 10), (3, 4, 5.0, 10),
    ]
    history, ph = make_history(tmp_path, rows, pop_order=np.arange(5)[::-1])
    g = full_graph(ph, 0.0, 10)
    users = np.array([0])
    conv = recommend_itemknn(history, ph, g, users, k=2)[0]
    rec = recommend_itemknn(history, ph, g, users, k=2, half_life_days=90.0)[0]
    assert set(conv[0].tolist()) == set(rec[0].tolist())  # same candidates, different order
    s_item0 = g.to_csr()[0, 2]
    s_item1 = g.to_csr()[1, 3]
    assert s_item0 == pytest.approx(1 / math.sqrt(2 * 2)) and s_item1 == pytest.approx(1 / math.sqrt(2 * 2))
    # equal similarities: conventional ties -> item 2 first (lower index); temporal -> recent item 1's neighbour 3 first
    assert conv[0, 0] == 2 and rec[0, 0] == 3
    # the similarity graph itself is identical regardless of temporal weighting
    assert full_graph(ph, 0.0, 10).fingerprint() == g.fingerprint()


# --------------------------------------------------------------------------------------
# Recommendation semantics: masking, candidates, fallback sources
# --------------------------------------------------------------------------------------
def test_all_rating_seen_masking_and_strictly_positive_candidates(tmp_path):
    # user 0 has item 0 positive; item 1 is a very strong neighbour but user 0 rated it 2 (seen, low rating)
    rows: List[Row] = [
        (0, 0, 5.0, 5), (0, 1, 2.0, 5),
        (1, 0, 5.0, 5), (1, 1, 5.0, 5), (1, 2, 5.0, 5),
        (2, 0, 5.0, 5), (2, 1, 5.0, 5), (2, 3, 5.0, 5),
    ]
    history, ph = make_history(tmp_path, rows, pop_order=np.array([3, 2, 1, 0]))
    g = full_graph(ph, 0.0, 10)
    items, sources, diag, _ = recommend_itemknn(history, ph, g, np.array([0]), k=3)
    assert 1 not in items[0] and 0 not in items[0]  # rated-2 item and positive item stay masked
    assert items[0].tolist() == [2, 3, -1]  # tied candidates: lower item index first
    assert diag.num_candidates[0] == 2 and (sources[0][:2] == SOURCE_COLLABORATIVE).all()
    assert sources[0, 2] == SOURCE_PAD and items[0, 2] == -1  # only 2 eligible items exist: padded, not duplicated


def test_popularity_fill_no_history_fallback_and_padding_semantics(tmp_path):
    rows: List[Row] = [
        (0, 0, 5.0, 5), (0, 1, 5.0, 5), (1, 0, 5.0, 5), (1, 1, 5.0, 5), (1, 2, 5.0, 5),
        (2, 3, 1.0, 5),  # user 2: warm user without any positive
        (3, 4, 5.0, 5), (4, 5, 5.0, 5),  # users 3, 4: positives on items without neighbours (isolated)
        (5, 5, 5.0, 5), (5, 6, 2.0, 5),
    ]
    pop = np.array([6, 5, 4, 3, 2, 1, 0])
    history, ph = make_history(tmp_path, rows, pop_order=pop)
    g = full_graph(ph, 0.0, 10)
    # user 0: positives {0,1} -> only candidate: item 2 (neighbour of both), then popularity over unseen, not yet recommended
    users = np.array([0, 2, 3, -1])
    items, sources, diag, _ = recommend_itemknn(history, ph, g, users, k=4)
    assert items[0].tolist() == [2, 6, 5, 4] and sources[0].tolist() == [0, 2, 2, 2]
    assert diag.num_candidates[0] == 1 and diag.has_positive_history[0]
    # user 2 (no positives) and the cold user (-1): Historical Popularity only; cold user has an empty seen mask
    assert items[1].tolist() == [6, 5, 4, 2] and (sources[1] == SOURCE_NO_HISTORY_FALLBACK).all()  # item 3 seen by user 2
    assert items[3].tolist() == [6, 5, 4, 3] and (sources[3] == SOURCE_NO_HISTORY_FALLBACK).all()
    assert not diag.has_positive_history[1] and not diag.has_positive_history[3]
    # user 3: has a positive history but no collaborative candidate -> shortfall fallback, not "no history"
    assert diag.num_candidates[2] == 0 and diag.has_positive_history[2]
    assert (sources[2] == SOURCE_SHORTFALL_FALLBACK).all() and 4 not in items[2]  # own positive stays masked
    # no duplicates and nothing seen, for every user
    for r, u in enumerate(users.tolist()):
        row = items[r][items[r] >= 0].tolist()
        assert len(set(row)) == len(row)
        if u >= 0:
            seen = history.seen_indices[history.seen_indptr[u] : history.seen_indptr[u + 1]].tolist()
            assert not set(row) & set(seen)


def test_pad_only_when_fewer_than_k_eligible_items_exist(tmp_path):
    rows: List[Row] = [(0, 0, 5.0, 5), (0, 1, 5.0, 5), (1, 0, 5.0, 5), (1, 1, 5.0, 5), (1, 2, 5.0, 5)]
    history, ph = make_history(tmp_path, rows)
    g = full_graph(ph, 0.0, 10)
    items, sources, _, _ = recommend_itemknn(history, ph, g, np.array([0, 1]), k=5)
    assert items[0].tolist() == [2, -1, -1, -1, -1] and sources[0].tolist() == [0, -1, -1, -1, -1]
    assert (items[1] == -1).all()  # user 1 has seen the whole catalog


# --------------------------------------------------------------------------------------
# Independent dense reference on random fixtures
# --------------------------------------------------------------------------------------
def dense_reference(ph, history, user_idx: int, gamma: float, L: int, k: int, half_life: Optional[float]) -> List[int]:
    n_i = ph.num_items
    X = np.zeros((ph.num_users, n_i))
    for u in range(ph.num_users):
        X[u, ph.indices[ph.indptr[u] : ph.indptr[u + 1]]] = 1.0
    C = np.einsum("ui,uj->ij", X, X)  # einsum: avoids spurious Accelerate matmul FP warnings on macOS
    S = np.zeros((n_i, n_i))
    for j in range(n_i):
        cand = []
        for i in range(n_i):
            if i != j and C[j, i] > 0:
                cand.append((C[j, i] / math.sqrt(C[j, j] * C[i, i]) * C[j, i] / (C[j, i] + gamma), i))
        for s, i in sorted(cand, key=lambda t: (-t[0], t[1]))[:L]:
            S[j, i] = s
    w = np.zeros(n_i)
    lo, hi = ph.indptr[user_idx], ph.indptr[user_idx + 1]
    for j, t in zip(ph.indices[lo:hi], ph.timestamps[lo:hi]):
        w[j] = 1.0 if half_life is None else 2.0 ** (-((CUTOFF - t) / DAY) / half_life)
    score = np.einsum("i,ij->j", w, S)
    seen = set(history.seen_indices[history.seen_indptr[user_idx] : history.seen_indptr[user_idx + 1]].tolist())
    cand = sorted(((score[i], i) for i in range(n_i) if i not in seen and score[i] > 0), key=lambda t: (-t[0], t[1]))
    top = [i for _, i in cand[:k]]
    for i in history.hist_pop_order.tolist():
        if len(top) == k:
            break
        if i not in seen and i not in top:
            top.append(i)
    return top, dict((i, s) for s, i in cand)


@pytest.mark.parametrize("seed,gamma,L,half_life", [(0, 0.0, 3, None), (1, 10.0, 5, None), (2, 0.0, 50, 90.0), (3, 2.0, 2, 365.0)])
def test_sparse_aggregation_matches_independent_dense_reference(tmp_path, seed, gamma, L, half_life):
    rng = np.random.default_rng(seed)
    n_users, n_items, k = 30, 25, 6
    rows: List[Row] = []
    for u in range(n_users):
        n_seen = int(rng.integers(1, 9))
        for i in rng.choice(n_items, size=n_seen, replace=False):
            rows.append((u, int(i), float(rng.integers(1, 6)), int(rng.integers(1, 800))))
    rows += [(n_users, i, 5.0, 3) for i in range(n_items)]  # anchor user: every item exists in the catalog
    history, ph = make_history(tmp_path, rows, pop_order=rng.permutation(n_items))
    g = full_graph(ph, gamma, L)
    users = np.arange(n_users + 1)
    items, sources, diag, _ = recommend_itemknn(history, ph, g, users, k=k, half_life_days=half_life, batch_size=7)
    for u in users.tolist():
        expect, scores = dense_reference(ph, history, u, gamma, L, k, half_life)
        got = [int(i) for i in items[u].tolist() if i >= 0]
        n_collab = int((sources[u] == SOURCE_COLLABORATIVE).sum())
        assert n_collab == min(len(scores), k) and diag.num_candidates[u] == len(scores)
        for a, b in zip(got, expect):  # identical, or a floating-point near-tie ordered differently
            assert a == b or abs(scores[a] - scores[b]) <= 1e-12 * max(scores[a], scores[b])  # floating-point near-tie
        assert len(got) == len(expect)


# --------------------------------------------------------------------------------------
# Snapshot integration: identity, cohorts, denominators
# --------------------------------------------------------------------------------------
def test_recommendations_keep_identity_and_cohort_alignment_and_match_full_denominators(tiny_snapshot):
    snap = tiny_snapshot
    h = snap.history
    ph = load_positive_history(h)
    g = full_graph(ph, 0.0, 1)  # L = 1 starves the candidate set on purpose
    rule_a, rule_b = snap.cohorts["rule_a"], snap.cohorts["rule_b"]
    rec_a, diag_a = recommend_itemknn_cohort(h, snap.snapshot_id, rule_a, ph, g, "knn", k=20)
    np.testing.assert_array_equal(rec_a.eval_user_ids, rule_a.eval_user_ids)
    np.testing.assert_array_equal(rec_a.user_indices, rule_a.user_indices)
    rec_b = select_cohort(rec_a, rule_b)
    res_b = evaluate_ranking(snap, rec_b)  # raises on misaligned users, padding or seen-item leaks
    assert res_b["support"]["num_users"] == rule_b.eval_user_ids.size == 3
    rel = np.diff(rule_b.target_indptr)
    assert res_b["support"]["total_relevant_targets"] == int(rel.sum()) == 5  # denominators are the original sets

    # candidate generation vs the complete relevance sets: u1's targets (2, 3, 4) are not neighbourhood candidates
    flags = candidate_target_membership(h, ph, g, rule_a)
    assert flags.size == rule_a.target_item_indices.size
    u1 = int(np.flatnonzero(rule_a.eval_user_ids == "u1")[0])
    sl = slice(rule_a.target_indptr[u1], rule_a.target_indptr[u1 + 1])
    assert rule_a.target_item_indices[sl].tolist() == [2, 3, 4] and not flags[sl].any()
    assert diag_a.num_candidates[u1] == 0 and (rec_a.sources[u1][rec_a.items[u1] >= 0] == SOURCE_SHORTFALL_FALLBACK).all()
    sub_diag, sub_flags = subset_user_arrays(rule_a, rule_b, diag_a, flags)
    assert sub_flags.size == rule_b.target_item_indices.size and sub_diag.num_candidates.size == 3
    d = knn_diagnostics(snap, rule_b, rec_b, sub_diag, sub_flags)
    assert d["candidate_generation"]["targets"] == 5  # not-generated targets stay in the denominator
    assert d["fraction_users_without_collaborative_candidates"] > 0
    slots10 = d["slots"]["10"]
    assert slots10["collaborative_slots"] + slots10["fallback_shortfall_slots"] + slots10["fallback_no_positive_history_slots"] + slots10["padding_slots"] == slots10["total_slots"]

    # a complete neighbourhood (L large) generates u1's targets
    g_full = full_graph(ph, 0.0, 50)
    assert candidate_target_membership(h, ph, g_full, rule_a)[sl].all()
    # users without positive history are fully handled by Historical Popularity in Rule A
    rec_full, diag_full = recommend_itemknn_cohort(h, snap.snapshot_id, rule_a, ph, g_full, "knn", k=20)
    u4 = int(np.flatnonzero(rule_a.eval_user_ids == "u4")[0])
    assert not diag_full.has_positive_history[u4] and (rec_full.sources[u4][rec_full.items[u4] >= 0] == SOURCE_NO_HISTORY_FALLBACK).all()


def test_cold_users_reproduce_the_historical_popularity_reference(tiny_snapshot):
    from src.evaluation.baselines import recommend_popularity_cohort

    snap = tiny_snapshot
    ph = load_positive_history(snap.history)
    g = full_graph(ph, 0.0, 5)
    ref_recs = recommend_popularity_cohort(snap.history, snap.snapshot_id, snap.cohorts["cold_users"], "historical_popularity")
    reference = evaluate_ranking(snap, ref_recs)
    out = verify_cold_equivalence(snap, ph, g, reference)
    assert out["all_slots_are_no_history_fallback"] and out["max_abs_metric_difference_vs_stored_historical_popularity"] == 0.0
    broken = json.loads(json.dumps(reference))
    broken["metrics"]["ndcg_at_10"] += 0.1
    with pytest.raises(ModelValidationError):
        verify_cold_equivalence(snap, ph, g, broken)


# --------------------------------------------------------------------------------------
# Shuffled-history control
# --------------------------------------------------------------------------------------
def _bins_fixture(tmp_path):
    rng = np.random.default_rng(5)
    n_users, n_items = 60, 20
    rows: List[Row] = []
    for u in range(n_users):
        for i in rng.choice(n_items, size=int(rng.integers(2, 9)), replace=False):
            rows.append((u, int(i), float(rng.integers(3, 6)), int(rng.integers(1, 300))))
    rows += [(n_users, i, 5.0, 3) for i in range(n_items)]
    return make_history(tmp_path, rows, pop_order=rng.permutation(n_items))


def test_shuffled_history_invariants(tmp_path):
    from src.evaluation.snapshots import CohortTargets

    history, ph = _bins_fixture(tmp_path)
    users = np.arange(60, dtype=np.int32)
    cohort = CohortTargets(
        cohort_name="rule_b", user_indices=users, eval_user_ids=history.user_ids[users],
        target_indptr=np.arange(61, dtype=np.int64), target_item_indices=np.zeros(60, dtype=np.int32),
        num_unseen_candidates=np.zeros(60, dtype=np.int32), activity_bins=history.user_activity_bins[users],
        hist_pos_counts=history.user_hist_pos[users],
    )
    donors, info = shuffled_history_donors(cohort, history, seed=42)
    donors2, _ = shuffled_history_donors(cohort, history, seed=42)
    np.testing.assert_array_equal(donors, donors2)  # deterministic
    assert (donors != users).all() and info["total_fixed_points"] == 0  # zero fixed points
    np.testing.assert_array_equal(np.sort(donors), users)  # a permutation of the cohort
    for b in ACTIVITY_BINS:  # donors come from the same total-activity bin
        m = cohort.activity_bins == b
        assert (history.user_activity_bins[donors[m]] == b).all()
    assert not np.array_equal(shuffled_history_donors(cohort, history, seed=7)[0], donors)

    g = full_graph(ph, 0.0, 20)
    base = recommend_itemknn(history, ph, g, users, k=10)
    shuf = recommend_itemknn(history, ph, g, users, k=10, donor_users=donors)
    same = recommend_itemknn(history, ph, g, users, k=10, donor_users=users)
    np.testing.assert_array_equal(same[0], base[0])  # identity donors == the unshuffled model
    for r, u in enumerate(users.tolist()):  # recipient seen mask is preserved
        seen = set(history.seen_indices[history.seen_indptr[u] : history.seen_indptr[u + 1]].tolist())
        assert not set(shuf[0][r][shuf[0][r] >= 0].tolist()) & seen
    # scoring uses the donor's history: user r with donor d gets the list of d's history under r's mask
    r = 3
    d = int(donors[r])
    manual = recommend_itemknn(history, ph, g, np.array([users[r]]), k=10, donor_users=np.array([d]))
    np.testing.assert_array_equal(manual[0][0], shuf[0][r])
    assert (shuf[2].has_positive_history == (history.user_hist_pos[donors] > 0)).all()
    assert (shuf[0] != base[0]).any()


def test_derangement_requires_at_least_two_users_per_bin():
    from src.evaluation.itemknn_benchmark import _derangement

    with pytest.raises(ValueError):
        _derangement(1, np.random.default_rng(0))
    perm = _derangement(2, np.random.default_rng(0))
    assert perm.tolist() == [1, 0]


# --------------------------------------------------------------------------------------
# Artifacts, selection and independent real-data style checks
# --------------------------------------------------------------------------------------
def test_graph_artifact_round_trip_and_tamper_detection(tmp_path):
    _, ph = make_history(tmp_path, HAND_ROWS)
    g = full_graph(ph, 2.0, 2)
    manifest = save_graph_once(g, tmp_path / "graph")
    loaded = load_graph(tmp_path / "graph", g.num_items, 2, 2.0)
    assert loaded.fingerprint() == g.fingerprint() == manifest["graph_fingerprint"]
    np.testing.assert_array_equal(loaded.data, g.data)  # bit-exact float64
    with pytest.raises(FileExistsError):
        save_graph_once(g, tmp_path / "graph")
    with pytest.raises(ValueError, match="fingerprint"):
        load_graph(tmp_path / "graph", g.num_items, 1, 2.0)  # different parameters than recorded
    path = tmp_path / "graph" / "neighbor_graph.npz"
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="sha256"):
        load_graph(tmp_path / "graph", g.num_items, 2, 2.0)


def test_select_best_knn_applies_the_declared_tie_rule():
    rows = [
        {"run": 1, "status": "ok", "max_neighbors": 50, "ndcg_at_10_rule_b": 0.01},
        {"run": 2, "status": "ok", "max_neighbors": 50, "ndcg_at_10_rule_b": 0.02},
        {"run": 3, "status": "ok", "max_neighbors": 200, "ndcg_at_10_rule_b": 0.02},
        {"run": 4, "status": "failed", "max_neighbors": 200, "ndcg_at_10_rule_b": 0.5},
    ]
    sel = select_best_knn(rows)
    assert sel["winner"]["run"] == 2 and sel["exact_ties_with_runs"] == [3]  # lower neighbour count wins the tie
    rows[1]["max_neighbors"] = 200
    assert select_best_knn(rows)["winner"]["run"] == 2  # then declared order
    assert select_best_knn([rows[3]])["status"] == "no_successful_configuration"


def test_independent_verification_helpers_agree_with_the_engine(tmp_path):
    history, ph = _bins_fixture(tmp_path)
    g = full_graph(ph, 10.0, 5)
    out = verify_graph_sample(history, ph, g, n_sources=10)
    assert out["neighbor_list_mismatches"] == 0 and out["max_abs_similarity_error"] < 1e-12
    from src.evaluation.snapshots import CohortTargets

    users = np.arange(61, dtype=np.int32)
    cohort = CohortTargets("rule_a", users, history.user_ids[users], np.arange(62, dtype=np.int64), np.zeros(61, dtype=np.int32),
                           np.zeros(61, dtype=np.int32), history.user_activity_bins[users], history.user_hist_pos[users])
    recs, _ = recommend_itemknn_cohort(history, "snap", cohort, ph, g, "knn", k=8, half_life_days=90.0)
    res = verify_recommendation_sample(history, ph, g, cohort, recs, n_users=40, half_life_days=90.0)
    assert res["unexplained_differences"] == 0 and res["sampled_users"] == 40
    bad = replace(recs, items=recs.items[:, ::-1].copy())
    assert verify_recommendation_sample(history, ph, g, cohort, bad, n_users=40, half_life_days=90.0)["unexplained_differences"] > 0


def test_size_estimate_is_computed_before_the_product(tmp_path):
    _, ph = make_history(tmp_path, HAND_ROWS)
    est = estimate_cooccurrence_size(ph)
    n = ph.counts
    assert est["off_diagonal_upper_bound"] == int((n * (n - 1)).sum()) == 3 * 2 + 2 * 1 + 3 * 2 + 0 + 0
    assert est["estimated_peak_bytes"] == est["nnz_upper_bound"] * est["bytes_per_upper_bound_entry"]
