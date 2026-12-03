"""Tests for the M1.2 baselines (src/evaluation/baselines.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.baselines import (
    fit_global_mean,
    fit_user_item_bias,
    load_history_ratings,
    predict_bias,
    predict_global_mean,
    random_hit_sanity,
    random_rank_users,
    recommend_popularity_cohort,
    recommend_random_cohort,
    user_seed,
)
from src.evaluation.metrics import EvaluationInputError, evaluate_ranking
from src.evaluation.reporting import evaluate_rating_boundary
from src.evaluation.snapshots import (
    CohortTargets,
    build_history_artifacts,
    build_snapshot,
    load_evaluation_snapshot,
    load_history_artifacts,
)

CUTOFF = 1_388_534_400
DAY = 86_400


# --------------------------------------------------------------------------------------
# Random
# --------------------------------------------------------------------------------------
def test_random_is_reproducible_and_independent_of_order_and_cohort(tiny_snapshot):
    h, snap = tiny_snapshot.history, tiny_snapshot
    a = snap.cohorts["rule_a"]
    base = random_rank_users(h, a.eval_user_ids, a.user_indices, 42, 20)
    np.testing.assert_array_equal(base, random_rank_users(h, a.eval_user_ids, a.user_indices, 42, 20))
    assert not np.array_equal(base, random_rank_users(h, a.eval_user_ids, a.user_indices, 43, 20))

    perm = np.array([3, 0, 2, 1])  # reordered users keep their own lists
    shuffled = random_rank_users(h, a.eval_user_ids[perm], a.user_indices[perm], 42, 20)
    np.testing.assert_array_equal(shuffled, base[perm])

    b = snap.cohorts["rule_b"]  # Rule B (u1,u2,u3) generated directly == Rule A's first three rows
    np.testing.assert_array_equal(random_rank_users(h, b.eval_user_ids, b.user_indices, 42, 20), base[:3])

    # Stream depends on the canonical user id, not on user_idx: cold users all share -1.
    cold = snap.cohorts["cold_users"]
    assert cold.user_indices.tolist() == [-1, -1]
    lists = random_rank_users(h, cold.eval_user_ids, cold.user_indices, 42, 20)
    assert user_seed(42, "zcold1") != user_seed(42, "zcold2")
    assert not np.array_equal(lists[0], lists[1])
    assert user_seed(42, "u1") == user_seed(42, "u1") and user_seed(42, "u1") != user_seed(7, "u1")


def test_random_lists_are_valid_exclude_seen_and_pass_evaluation_validation(tiny_snapshot):
    h = tiny_snapshot.history
    for name in ("rule_a", "rule_b", "cold_users"):
        recs = recommend_random_cohort(h, tiny_snapshot.snapshot_id, tiny_snapshot.cohorts[name], 42, 20)
        evaluate_ranking(tiny_snapshot, recs)  # raises on seen items, duplicates, bad padding/shortfall
    a = recommend_random_cohort(h, tiny_snapshot.snapshot_id, tiny_snapshot.cohorts["rule_a"], 42, 20)
    # Candidate sets: u1 {2..11}, u2 {1,2,3,4,6..11}, u3 {10,11}, u4 {1..11}; k=20 returns all of them.
    assert sorted(a.items[0][a.items[0] >= 0].tolist()) == list(range(2, 12))
    assert sorted(a.items[1][a.items[1] >= 0].tolist()) == [1, 2, 3, 4, 6, 7, 8, 9, 10, 11]
    assert sorted(a.items[2][a.items[2] >= 0].tolist()) == [10, 11]
    assert sorted(a.items[3][a.items[3] >= 0].tolist()) == list(range(1, 12))
    small = random_rank_users(h, a.eval_user_ids, a.user_indices, 42, 3)  # k < |C_u|: subset of candidates
    assert (small[:, :2] >= 0).all() and set(small[1].tolist()) <= {1, 2, 3, 4, 6, 7, 8, 9, 10, 11}
    assert small[2].tolist()[2] == -1  # u3 only has two candidates


def test_random_sampling_is_uniform_over_unseen_items(tiny_snapshot):
    h = tiny_snapshot.history
    # (a) First slot of u1 (10 candidates 2..11) is uniform: chi-square, 9 dof, p = 0.001 -> 27.9.
    first = np.zeros(12)
    for s in range(4000):
        first[random_rank_users(h, np.array(["u1"]), np.array([1]), s, 20)[0, 0]] += 1
    assert first[:2].sum() == 0
    expected = 4000 / 10
    chi2 = ((first[2:] - expected) ** 2 / expected).sum()
    assert chi2 < 27.9
    # (b) With k=3 of 11 candidates (u4), each candidate is included with probability 3/11.
    inc = np.zeros(12)
    n = 6000
    for s in range(n):
        row = random_rank_users(h, np.array(["u4"]), np.array([4]), s, 3)[0]
        assert len(set(row.tolist())) == 3
        inc[row] += 1
    assert inc[0] == 0
    p = 3 / 11
    sd = np.sqrt(n * p * (1 - p))
    assert (np.abs(inc[1:] - n * p) < 5 * sd).all()


def test_random_hit_sanity_matches_exact_hypergeometric_moments(tiny_snapshot):
    cohort = tiny_snapshot.cohorts["rule_a"]  # R=[3,1,1,1], C=[10,10,2,11]
    s = random_hit_sanity(cohort, precision_at_k=0.0, k=5, num_users=4)
    draws = np.array([5, 5, 2, 5.0])
    p = np.array([3 / 10, 1 / 10, 1 / 2, 1 / 11])
    assert s["expected_hits"] == pytest.approx((draws * p).sum())
    var = draws * p * (1 - p) * (np.array([10, 10, 2, 11.0]) - draws) / (np.array([10, 10, 2, 11.0]) - 1)
    assert s["sd_hits"] == pytest.approx(np.sqrt(var.sum()))
    assert s["observed_hits"] == 0.0


# --------------------------------------------------------------------------------------
# Popularity
# --------------------------------------------------------------------------------------
def _cohort_for(user_ids, user_indices) -> CohortTargets:
    n = len(user_ids)
    return CohortTargets(
        cohort_name="rule_a",
        user_indices=np.array(user_indices, dtype=np.int32),
        eval_user_ids=np.array(user_ids),
        target_indptr=np.zeros(n + 1, dtype=np.int64),
        target_item_indices=np.empty(0, dtype=np.int32),
        num_unseen_candidates=np.zeros(n, dtype=np.int32),
        activity_bins=np.array(["1-2"] * n),
        hist_pos_counts=np.zeros(n, dtype=np.int32),
    )


def test_historical_and_recent_popularity_use_frozen_orders_without_fallback_labels(tmp_path):
    rows = []

    def add(u, item, r, days_before):
        rows.append({"user_id": u, "item_id": item, "rating": r, "unix_timestamp": CUTOFF - days_before * DAY})

    for u in ("x1", "x2", "x3", "x4"):
        add(u, "A", 5.0, 200)  # A: 4 old positives
    for u in ("x1", "x2"):
        add(u, "B", 5.0, 10)  # B: 2 recent positives
    add("x3", "C", 4.0, 5)  # C: 1 recent + 2 old positives
    add("x4", "C", 5.0, 100)
    add("x5", "C", 5.0, 100)
    add("x5", "D", 2.0, 1)  # D: no positives
    build_history_artifacts(pd.DataFrame(rows), CUTOFF, tmp_path / "h")
    h = load_history_artifacts(tmp_path / "h")
    assert h.hist_pop_order.tolist() == [0, 2, 1, 3]  # A(4) C(3) B(2) D(0)
    assert h.recent_pop_order.tolist() == [1, 2, 0, 3]  # B(2 recent) C(1) A(0, hist 4) D(0, hist 0)

    x5 = h.user_ids.tolist().index("x5")  # saw C and D
    cohort = _cohort_for(["x5"], [x5])
    hist = recommend_popularity_cohort(h, "s", cohort, "historical_popularity", k=3)
    recent = recommend_popularity_cohort(h, "s", cohort, "recent_popularity", k=3)
    assert hist.items[0].tolist() == [0, 1, -1]  # A, B (C and D are seen)
    assert recent.items[0].tolist() == [1, 0, -1]  # B before A under the recent order
    for r in (hist, recent):  # ordinary model slots, not missing-factor fallback
        assert set(r.sources[0].tolist()) <= {0, -1} and r.user_has_factor is None
    with pytest.raises(ValueError):
        recommend_popularity_cohort(h, "s", cohort, "popular", k=3)


def test_popularity_slots_are_model_slots_in_evaluation_output(tiny_snapshot):
    recs = recommend_popularity_cohort(
        tiny_snapshot.history, tiny_snapshot.snapshot_id, tiny_snapshot.cohorts["rule_a"], "historical_popularity"
    )
    fb = evaluate_ranking(tiny_snapshot, recs)["fallback"]["per_k"]["20"]
    assert fb["popularity_filled_slots"] == 0 and fb["model_slots"] == 10 + 10 + 2 + 11


# --------------------------------------------------------------------------------------
# Global mean
# --------------------------------------------------------------------------------------
def test_global_mean_uses_all_history_ratings_and_ignores_evaluation(tiny_snapshot):
    u, i, r = load_history_ratings(tiny_snapshot.history)
    assert r.size == 27 and (r < 4).sum() == 3  # ratings below 4 are included
    mu = fit_global_mean(r)
    assert mu == pytest.approx(124 / 27)
    assert mu == pytest.approx(tiny_snapshot.history.manifest["global_mean_rating"])
    pred = predict_global_mean(mu, tiny_snapshot.warm_rating_user_idx, tiny_snapshot.warm_rating_item_idx)
    assert (pred == mu).all() and pred.shape == tiny_snapshot.warm_rating_true.shape
    with pytest.raises(ValueError):
        fit_global_mean(np.array([]))


# --------------------------------------------------------------------------------------
# User + item bias
# --------------------------------------------------------------------------------------
HAND = dict(
    user_idx=np.array([0, 0, 1]),
    item_idx=np.array([0, 1, 0]),
    ratings=np.array([5.0, 3.0, 4.0]),
    num_users=2,
    num_items=2,
    mu=4.0,
)


def test_bias_first_sweep_matches_hand_calculation():
    # centered = [1, -1, 0]; lam=1. Users: (1-1)/(1+2)=0, 0/(1+1)=0. Items: i0 (1+0)/(1+2)=1/3, i1 -1/(1+1)=-1/2.
    m = fit_user_item_bias(**HAND, lam=1.0, max_iter=1)
    np.testing.assert_allclose(m.user_bias, [0.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(m.item_bias, [1 / 3, -1 / 2])
    d = m.diagnostics
    assert d["objective_initial"] == pytest.approx(2.0)  # sum of squared centered ratings, zero biases
    # SSE = (2/3)^2 + (1/2)^2 + (1/3)^2 = 29/36 ; penalty = 1/9 + 1/4 = 13/36 -> J = 42/36 = 7/6
    assert d["objective_final"] == pytest.approx(7 / 6)
    assert d["iterations"] == 1 and d["converged"] is False  # non-convergence is reported
    np.testing.assert_allclose(predict_bias(m, [0, 0, 1], [0, 1, 0]), [4 + 1 / 3, 4 - 1 / 2, 4 + 1 / 3])


def _random_ratings(seed, n_users=30, n_items=20, n=300):
    rng = np.random.default_rng(seed)
    pairs = rng.choice(n_users * n_items, size=n, replace=False)
    return pairs // n_items, pairs % n_items, rng.integers(1, 6, size=n).astype(float), n_users, n_items


def test_bias_alternating_updates_converge_to_the_exact_ridge_solution():
    u, i, r, nu, ni = _random_ratings(0)
    mu = r.mean()
    for lam in (1.0, 5.0, 50.0):
        m = fit_user_item_bias(u, i, r, nu, ni, mu, lam, max_iter=5000, tol=1e-12)
        design = np.zeros((r.size, nu + ni))
        design[np.arange(r.size), u] = 1.0
        design[np.arange(r.size), nu + i] = 1.0
        exact = np.linalg.solve(design.T @ design + lam * np.eye(nu + ni), design.T @ (r - mu))
        np.testing.assert_allclose(np.concatenate([m.user_bias, m.item_bias]), exact, atol=1e-8)
        assert m.diagnostics["converged"] and m.diagnostics["objective_monotone_nonincreasing"]


def test_bias_regularization_shrinks_biases_and_ratings_with_few_observations_most():
    u, i, r, nu, ni = _random_ratings(1)
    mu = r.mean()
    norms = []
    for lam in (1.0, 5.0, 20.0, 50.0, 1e9):
        m = fit_user_item_bias(u, i, r, nu, ni, mu, lam, max_iter=2000, tol=1e-10)
        norms.append(float(m.user_bias @ m.user_bias + m.item_bias @ m.item_bias))
    assert all(a > b for a, b in zip(norms, norms[1:]))
    assert norms[-1] < 1e-12  # huge lambda -> predictions collapse to the global mean
    # A user with a single extreme rating is shrunk more than one with many identical ratings.
    uu = np.concatenate([[0], np.ones(20, dtype=int)])
    ii = np.concatenate([[0], np.arange(20)])
    rr = np.concatenate([[5.0], np.full(20, 5.0)])
    m = fit_user_item_bias(uu, ii, rr, 2, 20, 3.0, 5.0, max_iter=2000, tol=1e-10)
    assert 0 < m.user_bias[0] < m.user_bias[1]


def test_bias_fit_validates_inputs_and_is_deterministic():
    with pytest.raises(ValueError):
        fit_user_item_bias(**{**HAND, "num_users": 1}, lam=1.0)  # index out of range
    with pytest.raises(ValueError):
        fit_user_item_bias(**HAND, lam=-1.0)
    a = fit_user_item_bias(**HAND, lam=5.0)
    b = fit_user_item_bias(**HAND, lam=5.0)
    np.testing.assert_array_equal(a.user_bias, b.user_bias)
    with pytest.raises(ValueError):
        predict_bias(a, [5], [0])  # unknown user never silently defaults


def test_bias_fit_depends_only_on_history_not_on_evaluation_data(tmp_path):
    rng = np.random.default_rng(3)
    rows = [
        {"user_id": f"u{u}", "item_id": f"i{i}", "rating": float(rng.integers(1, 6)), "unix_timestamp": CUTOFF - DAY}
        for u in range(15)
        for i in rng.choice(10, size=4, replace=False)
    ]
    hist = pd.DataFrame(rows)
    ev1 = pd.DataFrame([{"user_id": "u0", "item_id": "i9", "rating": 5.0, "unix_timestamp": CUTOFF + DAY}])
    ev2 = pd.DataFrame(
        [{"user_id": f"u{u}", "item_id": "i0", "rating": 1.0, "unix_timestamp": CUTOFF + 5 * DAY} for u in range(15)]
        + [{"user_id": "new", "item_id": "i1", "rating": 5.0, "unix_timestamp": CUTOFF + DAY}]
    )
    fits = []
    for k, ev in enumerate((ev1, ev2)):
        build_snapshot("dev_train_to_val", hist, ev, CUTOFF, tmp_path / f"s{k}")
        # Only the history directory is loaded: the evaluation directory is never read.
        h = load_history_artifacts(tmp_path / f"s{k}" / "history")
        u, i, r = load_history_ratings(h)
        fits.append(fit_user_item_bias(u, i, r, h.num_users, h.num_items, fit_global_mean(r), 5.0))
    np.testing.assert_array_equal(fits[0].user_bias, fits[1].user_bias)
    np.testing.assert_array_equal(fits[0].item_bias, fits[1].item_bias)
    assert fits[0].mu == fits[1].mu


def test_rating_predictions_are_aligned_with_explicit_warm_pairs(tiny_snapshot):
    snap = tiny_snapshot
    u, i, r = load_history_ratings(snap.history)
    mu = fit_global_mean(r)
    model = fit_user_item_bias(u, i, r, snap.history.num_users, snap.history.num_items, mu, 5.0)
    pu, pi = snap.warm_rating_user_idx, snap.warm_rating_item_idx
    res = evaluate_rating_boundary(snap, predict_bias(model, pu, pi), pu, pi)
    assert res["num_pairs"] == 7 and res["missing_predictions_count"] == 0
    assert res["num_unique_users"] == 4 and res["num_unique_items"] == 7
    with pytest.raises(EvaluationInputError, match="explicit"):
        evaluate_rating_boundary(snap, predict_bias(model, pu, pi), None, None)
    with pytest.raises(EvaluationInputError, match="not aligned"):
        evaluate_rating_boundary(snap, predict_bias(model, pu, pi), pu[::-1].copy(), pi)
    bad = predict_bias(model, pu, pi)
    bad[2] = np.nan
    with pytest.raises(EvaluationInputError, match="missing or non-finite"):
        evaluate_rating_boundary(snap, bad, pu, pi)
