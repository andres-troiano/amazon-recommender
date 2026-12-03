"""Tests for the shared exact scoring engine (src/evaluation/scoring.py)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.scoring import (
    SOURCE_ITEM_FALLBACK,
    SOURCE_MODEL,
    SOURCE_PAD,
    SOURCE_USER_FALLBACK,
    FactorArtifacts,
    ModelValidationError,
    extract_topk,
    rank_static_order,
    rank_users,
    recommend_cohort,
    recommend_static_cohort,
    score_pairs,
    select_cohort,
    validate_factors,
)
from src.evaluation.snapshots import build_history_artifacts, load_history_artifacts

CUTOFF = 1_388_534_400
NEG_INF = -np.inf


# --------------------------------------------------------------------------------------
# Top-K kernel vs. exhaustive lexicographic reference
# --------------------------------------------------------------------------------------
def reference_topk(scores: np.ndarray, k: int) -> np.ndarray:
    out = np.full((scores.shape[0], k), -1, dtype=np.int32)
    for r, row in enumerate(scores):
        cols = np.flatnonzero(row > NEG_INF)
        order = np.lexsort((cols, -row[cols]))  # primary: -score, secondary: column
        sel = cols[order][:k]
        out[r, : sel.size] = sel
    return out


def test_extract_topk_matches_exhaustive_reference_on_random_and_tied_scores():
    rng = np.random.default_rng(0)
    n_cases = 0
    for n_cols in (0, 1, 3, 7, 20, 64, 150):
        for k in (1, 5, 20, 100, 200):
            for kind in ("tied", "continuous", "negative_tied"):
                n_rows = 40
                if kind == "continuous":
                    scores = rng.normal(size=(n_rows, n_cols)).astype(np.float32)
                elif kind == "tied":
                    scores = rng.integers(0, 4, size=(n_rows, n_cols)).astype(np.float32)
                else:
                    scores = (-rng.integers(1, 5, size=(n_rows, n_cols))).astype(np.float32)
                # Random masking with varying density, including fully masked rows.
                density = rng.random(n_rows)[:, None]
                scores[rng.random((n_rows, n_cols)) < density] = NEG_INF
                if n_rows:
                    scores[0, :] = NEG_INF  # fully masked row
                np.testing.assert_array_equal(extract_topk(scores, k), reference_topk(scores, k))
                n_cases += 1
    assert n_cases == 7 * 5 * 3


def test_extract_topk_tie_at_kth_boundary_prefers_lowest_column():
    # Five columns tie at the best score; k=3 must pick the three lowest column indices,
    # even though argpartition alone could return any three of them.
    scores = np.array([[1.0, 5.0, 5.0, 2.0, 5.0, 5.0, 5.0, 0.0]], dtype=np.float32)
    np.testing.assert_array_equal(extract_topk(scores, 3), [[1, 2, 4]])
    # Tie straddling the boundary: 2 strictly better, 3-way tie for the last slot.
    scores = np.array([[9.0, 3.0, 8.0, 3.0, 3.0, 1.0]], dtype=np.float32)
    np.testing.assert_array_equal(extract_topk(scores, 4), [[0, 2, 1, 3]])
    # Negative scores and zero are ordinary scores; only -inf is masked.
    scores = np.array([[-1.0, 0.0, -0.0, -3.0, NEG_INF]], dtype=np.float32)
    np.testing.assert_array_equal(extract_topk(scores, 5), [[1, 2, 0, 3, -1]])


def test_extract_topk_shortfalls_and_degenerate_shapes():
    # Zero columns, zero rows, fully masked row, fewer eligible than k, k > columns.
    np.testing.assert_array_equal(extract_topk(np.empty((2, 0), np.float32), 4), -np.ones((2, 4)))
    assert extract_topk(np.empty((0, 5), np.float32), 3).shape == (0, 3)
    masked = np.full((1, 6), NEG_INF, dtype=np.float32)
    np.testing.assert_array_equal(extract_topk(masked, 3), [[-1, -1, -1]])
    two_eligible = np.array([[NEG_INF, 2.0, NEG_INF, 7.0, NEG_INF, NEG_INF]], dtype=np.float32)
    np.testing.assert_array_equal(extract_topk(two_eligible, 4), [[3, 1, -1, -1]])
    np.testing.assert_array_equal(extract_topk(two_eligible, 10), [[3, 1] + [-1] * 8])
    # Kth score finite but a later slot is a shortfall: exactly-k eligible still works.
    exact = np.array([[NEG_INF, 2.0, 1.0, NEG_INF]], dtype=np.float32)
    np.testing.assert_array_equal(extract_topk(exact, 2), [[1, 2]])


def test_extract_topk_rejects_nan_and_positive_infinity():
    for bad in (np.nan, np.inf):
        scores = np.array([[1.0, bad, 2.0]], dtype=np.float32)
        with pytest.raises(ModelValidationError):
            extract_topk(scores, 2)


# --------------------------------------------------------------------------------------
# Static ordering helper
# --------------------------------------------------------------------------------------
def test_rank_static_order_skips_seen_and_pads_only_when_exhausted(tiny_snapshot):
    history = tiny_snapshot.history
    order = np.arange(12, dtype=np.int32)[::-1].copy()  # 11,10,...,0
    # u1 (idx 1) saw {0,1}; u3 (idx 3) saw 0..9; cold user (-1) saw nothing; hA (idx 0) saw all.
    out = rank_static_order(history, order, np.array([1, 3, -1, 0]), k=4)
    np.testing.assert_array_equal(out[0], [11, 10, 9, 8])
    np.testing.assert_array_equal(out[1], [11, 10, -1, -1])  # only i10, i11 unseen
    np.testing.assert_array_equal(out[2], [11, 10, 9, 8])
    np.testing.assert_array_equal(out[3], [-1, -1, -1, -1])
    # Seen items inside the head of the order are skipped, deeper items fill in.
    out = rank_static_order(history, np.arange(12, dtype=np.int32), np.array([1]), k=3)
    np.testing.assert_array_equal(out[0], [2, 3, 4])
    with pytest.raises(ValueError):
        rank_static_order(history, np.zeros(12, dtype=np.int32), np.array([1]), k=3)


# --------------------------------------------------------------------------------------
# Randomized exact agreement with a brute-force policy reference
# --------------------------------------------------------------------------------------
def build_random_case(tmp_path: Path, seed: int, n_users: int = 30, n_items: int = 50, d: int = 3):
    rng = np.random.default_rng(seed)
    item_has = rng.random(n_items) < 0.7
    item_has[:5], item_has[-6:] = True, False
    user_has = rng.random(n_users) < 0.75
    user_has[[0, 1, 3]], user_has[2] = True, False

    rows = []
    for u in range(n_users):
        if u == 0:  # sees every factor-backed item -> fully masked factor candidates
            seen = np.flatnonzero(item_has)
        elif u == 1:  # sees the whole catalog -> no candidates at all
            seen = np.arange(n_items)
        else:
            seen = rng.choice(n_items, size=int(rng.integers(1, 16)), replace=False)
        for i in seen:  # ALL ratings mask: seen items carry ratings 1..5
            rows.append((f"u{u:03d}", f"i{i:03d}", float(rng.integers(1, 6))))
    rows += [("zz", f"i{i:03d}", 5.0) for i in range(n_items)]  # anchor user keeps catalog complete
    df = pd.DataFrame(rows, columns=["user_id", "item_id", "rating"])
    df["unix_timestamp"] = CUTOFF - 86_400
    build_history_artifacts(df, CUTOFF, tmp_path / "hist")
    history = load_history_artifacts(tmp_path / "hist")
    history = replace(history, hist_pop_order=rng.permutation(n_items).astype(np.int32))

    u_dense = rng.integers(-2, 3, size=(n_users, d)).astype(np.float32)
    u_dense[3] = 0.0  # valid zero-valued factor (distinct from a missing factor)
    v_dense = rng.integers(-2, 3, size=(n_items, d)).astype(np.float32)
    u_rows = rng.permutation(np.flatnonzero(user_has))  # arbitrary artifact order
    i_rows = rng.permutation(np.flatnonzero(item_has))
    artifacts = FactorArtifacts(
        snapshot_id="snap",
        mapping_version=history.mapping_version,
        user_indices=u_rows.astype(np.int32),
        user_factors=u_dense[u_rows],
        item_indices=i_rows.astype(np.int64),
        item_factors=v_dense[i_rows],
    )
    return history, artifacts, (u_dense, v_dense, user_has, item_has)


def reference_rank(history, u, dense, k):
    u_dense, v_dense, user_has, item_has = dense
    n_items = history.num_items
    seen = set(history.seen_indices[history.seen_indptr[u] : history.seen_indptr[u + 1]].tolist()) if u >= 0 else set()
    pop = history.hist_pop_order.tolist()
    if u < 0 or not user_has[u]:
        items = [i for i in pop if i not in seen][:k]
        src = [SOURCE_USER_FALLBACK] * len(items)
    else:
        score = {
            i: float(u_dense[u].astype(np.float64) @ v_dense[i].astype(np.float64))
            for i in range(n_items)
            if item_has[i] and i not in seen
        }
        model = sorted(score, key=lambda i: (-score[i], i))[:k]
        fill = [i for i in pop if not item_has[i] and i not in seen][: k - len(model)]
        items, src = model + fill, [SOURCE_MODEL] * len(model) + [SOURCE_ITEM_FALLBACK] * len(fill)
    pad = k - len(items)
    return items + [-1] * pad, src + [SOURCE_PAD] * pad


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rank_users_matches_bruteforce_policy_for_all_batch_sizes_and_k(tmp_path, seed):
    history, artifacts, dense = build_random_case(tmp_path, seed)
    factors = validate_factors(artifacts, history, "snap")
    users = np.concatenate([np.arange(30), [-1, -1]]).astype(np.int64)  # incl. cold sentinel

    for k in (5, 20, 45):
        expected = [reference_rank(history, int(u), dense, k) for u in users]
        exp_items = np.array([e[0] for e in expected], dtype=np.int32)
        exp_src = np.array([e[1] for e in expected], dtype=np.int8)
        for batch_size in (1, 7, 512):  # integer factors -> exact scores -> batch-invariant
            items, sources, has_factor, stats = rank_users(history, users, factors, k, batch_size)
            np.testing.assert_array_equal(items, exp_items)
            np.testing.assert_array_equal(sources, exp_src)
            assert stats["fp_warning_count"] == 0 and stats["scores_checked_finite_before_masking"]
        np.testing.assert_array_equal(has_factor[:30], dense[2])
        assert not has_factor[30:].any()

        # Never recommend a seen item (all ratings), never duplicate.
        for row, u in zip(items, users):
            valid = row[row >= 0]
            assert len(set(valid.tolist())) == valid.size
            if u >= 0:
                seen = history.seen_indices[history.seen_indptr[u] : history.seen_indptr[u + 1]]
                assert not set(valid.tolist()) & set(seen.tolist())

    # Top-5 / Top-10 are truncations of the Top-20 list (items and sources).
    i20, s20, _, _ = rank_users(history, users, factors, 20)
    for k in (5, 10):
        ik, sk, _, _ = rank_users(history, users, factors, k)
        np.testing.assert_array_equal(ik, i20[:, :k])
        np.testing.assert_array_equal(sk, s20[:, :k])


def test_random_case_covers_required_edge_populations(tmp_path):
    history, artifacts, dense = build_random_case(tmp_path, 0)
    factors = validate_factors(artifacts, history, "snap")
    items, sources, has_factor, _ = rank_users(history, np.arange(30), factors, 20, 8)
    # Fully masked factor candidates: only the factorless items remain, all as item fallback.
    assert (sources[0] == SOURCE_MODEL).sum() == 0
    assert (sources[0] == SOURCE_ITEM_FALLBACK).sum() == (~dense[3]).sum()
    assert (items[1] == -1).all() and (sources[1] == SOURCE_PAD).all()  # no candidates at all
    assert not has_factor[2] and (sources[2] == SOURCE_USER_FALLBACK).all()  # missing user factor
    assert has_factor[3] and (sources[3] == SOURCE_MODEL).sum() > 0  # zero factor is NOT missing
    # Zero-valued user: all scores tie at 0 -> lowest canonical item indices first.
    u3_model = items[3][sources[3] == SOURCE_MODEL]
    backed_unseen = [
        i
        for i in range(history.num_items)
        if dense[3][i]
        and i not in set(history.seen_indices[history.seen_indptr[3] : history.seen_indptr[4]].tolist())
    ]
    np.testing.assert_array_equal(u3_model, backed_unseen[: u3_model.size])


# --------------------------------------------------------------------------------------
# Hand-checked policy on the tiny snapshot
# --------------------------------------------------------------------------------------
def _tiny_factors(snapshot, user_values):
    """Items 0..8 factor-backed with 1-D factor [i] (score = i * user value); 9..11 factorless."""
    h = snapshot.history
    order = np.array([5, 0, 8, 2, 7, 1, 6, 3, 4])  # arbitrary order
    users = np.array(sorted(user_values))[::-1]
    return FactorArtifacts(
        snapshot_id=snapshot.snapshot_id,
        mapping_version=h.mapping_version,
        user_indices=users.astype(np.int32),
        user_factors=np.array([[user_values[u]] for u in users], dtype=np.float32),
        item_indices=order.astype(np.int32),
        item_factors=order.astype(np.float32)[:, None],
    )


def test_policy_on_tiny_snapshot_negative_zero_masked_and_fallback_slots(tiny_snapshot):
    h = tiny_snapshot.history
    np.testing.assert_array_equal(h.hist_pop_order, np.arange(12))  # precondition for the lists below
    vf = validate_factors(_tiny_factors(tiny_snapshot, {1: 1.0, 2: 0.0, 3: 1.0, 4: -1.0}), h, tiny_snapshot.snapshot_id)
    users = np.array([1, 2, 3, 4, 0, -1])  # u1 u2 u3 u4 hA cold
    items, sources, has_factor, _ = rank_users(h, users, vf, k=20)

    M, F, U, P = SOURCE_MODEL, SOURCE_ITEM_FALLBACK, SOURCE_USER_FALLBACK, SOURCE_PAD

    def check(row, exp_items, exp_sources):
        np.testing.assert_array_equal(items[row][: len(exp_items)], exp_items)
        np.testing.assert_array_equal(sources[row][: len(exp_items)], exp_sources)
        assert (items[row][len(exp_items) :] == -1).all() and (sources[row][len(exp_items) :] == P).all()

    # u1 (+1, seen {0,1}): scores = item idx -> 8..2, then factorless 9,10,11 in popularity order.
    check(0, [8, 7, 6, 5, 4, 3, 2, 9, 10, 11], [M] * 7 + [F] * 3)
    # u2 (zero factor, seen {0,5}): valid zeros tie -> canonical ascending, still model slots.
    check(1, [1, 2, 3, 4, 6, 7, 8, 9, 10, 11], [M] * 7 + [F] * 3)
    # u3 (seen 0..9): every factor-backed item masked -> only factorless candidates, <K total.
    check(2, [10, 11], [F, F])
    # u4 (-1, seen {0}): negative scores rank 1,2,..8; factorless items stay below ALL of them.
    check(3, list(range(1, 12)), [M] * 8 + [F] * 3)
    # hA saw the whole catalog: nothing to recommend.
    check(4, [], [])
    # Cold user (-1) and user without factor use Historical Popularity on the full catalog.
    check(5, list(range(12)), [U] * 12)
    np.testing.assert_array_equal(has_factor, [True, True, True, True, False, False])

    # Fallback slot counts reconstructed at each K from the single Top-20 list.
    counts = {k: (int((sources[0, :k] == F).sum()), int((sources[5, :k] == U).sum())) for k in (5, 10, 20)}
    assert counts == {5: (0, 5), 10: (3, 10), 20: (3, 12)}


def test_scoring_uses_only_history_not_evaluation_targets(tiny_snapshot):
    h = tiny_snapshot.history
    vf = validate_factors(_tiny_factors(tiny_snapshot, {1: 1.0, 2: 1.0, 3: 1.0}), h, tiny_snapshot.snapshot_id)
    cohort = tiny_snapshot.cohorts["rule_a"]
    scrambled = replace(cohort, target_item_indices=np.zeros_like(cohort.target_item_indices))
    a = recommend_cohort(h, tiny_snapshot.snapshot_id, cohort, vf, "m")
    b = recommend_cohort(h, tiny_snapshot.snapshot_id, scrambled, vf, "m")
    np.testing.assert_array_equal(a.items, b.items)


# --------------------------------------------------------------------------------------
# Recommendation contract and cohort consistency
# --------------------------------------------------------------------------------------
def test_recommendations_identity_cold_users_and_rule_a_rule_b_consistency(tiny_snapshot):
    snap, h = tiny_snapshot, tiny_snapshot.history
    vf = validate_factors(_tiny_factors(snap, {1: 1.0, 2: 0.0, 3: 1.0}), h, snap.snapshot_id)  # u4 has no factor

    rule_a = recommend_cohort(h, snap.snapshot_id, snap.cohorts["rule_a"], vf, "synthetic")
    assert rule_a.snapshot_id == snap.snapshot_id and rule_a.mapping_version == h.mapping_version
    assert rule_a.cohort_name == "rule_a" and rule_a.k == 20
    assert rule_a.eval_user_ids.tolist() == ["u1", "u2", "u3", "u4"]
    assert rule_a.user_has_factor.tolist() == [True, True, True, False]

    # Rule B = direct scoring of the subset == selection from Rule A (identical lists).
    rule_b_direct = recommend_cohort(h, snap.snapshot_id, snap.cohorts["rule_b"], vf, "synthetic", batch_size=2)
    rule_b = select_cohort(rule_a, snap.cohorts["rule_b"])
    assert rule_b.eval_user_ids.tolist() == ["u1", "u2", "u3"]
    np.testing.assert_array_equal(rule_b.items, rule_b_direct.items)
    np.testing.assert_array_equal(rule_b.sources, rule_b_direct.sources)
    with pytest.raises(ValueError):  # cold users are not part of Rule A's recommendations
        select_cohort(rule_a, snap.cohorts["cold_users"])

    # Cold users share user_idx == -1: identity must come from eval_user_ids.
    cold = recommend_cohort(h, snap.snapshot_id, snap.cohorts["cold_users"], vf, "synthetic")
    assert cold.user_indices.tolist() == [-1, -1]
    assert cold.eval_user_ids.tolist() == ["zcold1", "zcold2"]
    assert (cold.sources[cold.items >= 0] == SOURCE_USER_FALLBACK).all()
    assert not cold.user_has_factor.any()

    static = recommend_static_cohort(h, snap.snapshot_id, snap.cohorts["rule_a"], h.hist_pop_order, "hist_pop")
    assert static.user_has_factor is None and (static.sources[static.items >= 0] == SOURCE_MODEL).all()


# --------------------------------------------------------------------------------------
# Factor / score validation
# --------------------------------------------------------------------------------------
def _good_factors(snapshot, **overrides):
    h = snapshot.history
    base = dict(
        snapshot_id=snapshot.snapshot_id,
        mapping_version=h.mapping_version,
        user_indices=np.array([1, 2], dtype=np.int32),
        user_factors=np.ones((2, 2), dtype=np.float32),
        item_indices=np.array([0, 3, 4], dtype=np.int32),
        item_factors=np.ones((3, 2), dtype=np.float32),
    )
    base.update(overrides)
    return FactorArtifacts(**base)


@pytest.mark.parametrize(
    "overrides",
    [
        {"snapshot_id": "other_snapshot"},
        {"mapping_version": "deadbeef"},
        {"user_indices": np.array([1, 1], dtype=np.int32)},  # duplicate user
        {"item_indices": np.array([0, 3, 3], dtype=np.int32)},  # duplicate item
        {"user_indices": np.array([1, 5], dtype=np.int32)},  # out of range (|U_H| = 5)
        {"item_indices": np.array([0, 3, 12], dtype=np.int32)},  # out of range (|I_H| = 12)
        {"item_indices": np.array([0, -1, 4], dtype=np.int32)},
        {"user_indices": np.array([1.0, 2.0])},  # non-integer indices
        {"user_factors": np.ones((3, 2), dtype=np.float32)},  # rows != indices
        {"item_factors": np.ones((3, 3), dtype=np.float32)},  # latent dimension mismatch
        {"item_factors": np.ones(3, dtype=np.float32)},  # wrong ndim
        {"user_factors": np.ones((2, 2), dtype=np.int64)},  # non-float dtype
        {"user_factors": np.array([[1.0, np.nan], [1.0, 1.0]], dtype=np.float32)},
        {"item_factors": np.array([[1.0, 1.0], [np.inf, 1.0], [1.0, 1.0]], dtype=np.float32)},
        {"item_factors": np.full((3, 2), 1e300, dtype=np.float64)},  # overflows float32
    ],
)
def test_validate_factors_rejects_incompatible_or_corrupt_artifacts(tiny_snapshot, overrides):
    with pytest.raises(ModelValidationError):
        validate_factors(_good_factors(tiny_snapshot, **overrides), tiny_snapshot.history, tiny_snapshot.snapshot_id)


def test_validate_factors_accepts_unordered_artifacts_and_distinguishes_zero_from_missing(tiny_snapshot):
    art = _good_factors(
        tiny_snapshot,
        user_indices=np.array([2, 1], dtype=np.int64),
        user_factors=np.array([[0.0, 0.0], [1.0, 2.0]], dtype=np.float64),
        item_indices=np.array([4, 0, 3], dtype=np.int32),
        item_factors=np.array([[4.0, 4.0], [0.0, 0.0], [3.0, 3.0]], dtype=np.float32),
    )
    vf = validate_factors(art, tiny_snapshot.history, tiny_snapshot.snapshot_id)
    assert vf.item_cols.tolist() == [0, 3, 4]  # canonical ascending order
    np.testing.assert_array_equal(vf.item_factors, [[0, 0], [3, 3], [4, 4]])
    assert vf.user_has_factor.tolist() == [False, True, True, False, False]  # zero row at idx 2 is "present"
    assert vf.item_has_factor[0] and not vf.item_has_factor[1]  # zero item factor present, i01 missing


def test_non_finite_learned_scores_are_rejected_not_masked(tiny_snapshot):
    big = np.float32(3e38)
    art = _good_factors(
        tiny_snapshot,
        user_indices=np.array([1], dtype=np.int32),
        user_factors=np.array([[big]], dtype=np.float32),
        item_indices=np.array([3], dtype=np.int32),
        item_factors=np.array([[big]], dtype=np.float32),
    )
    vf = validate_factors(art, tiny_snapshot.history, tiny_snapshot.snapshot_id)
    with pytest.raises(ModelValidationError, match="non-finite"):
        rank_users(tiny_snapshot.history, np.array([1]), vf)  # 3e38 * 3e38 overflows float32


def test_score_pairs_matches_manual_dot_products_and_flags_missing_factors(tiny_snapshot):
    art = _good_factors(
        tiny_snapshot,
        user_factors=np.array([[1.0, 2.0], [0.0, -1.0]], dtype=np.float32),
        item_factors=np.array([[1.0, 1.0], [2.0, 0.5], [0.0, 0.0]], dtype=np.float32),
    )
    vf = validate_factors(art, tiny_snapshot.history, tiny_snapshot.snapshot_id)
    # users idx 1,2 have factors; items idx 0,3,4 have factors.
    out = score_pairs(vf, np.array([1, 1, 2, 3, 1]), np.array([0, 3, 4, 0, 5]))
    np.testing.assert_allclose(out[:3], [3.0, 3.0, 0.0])  # 1*1+2*1, 1*2+2*0.5, 0*... (item 4 zero)
    assert np.isnan(out[3]) and np.isnan(out[4])  # user 3 / item 5 have no factor
    with pytest.raises(ValueError):
        score_pairs(vf, np.array([99]), np.array([0]))
