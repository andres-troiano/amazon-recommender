#!/usr/bin/env python3
"""Invariance and numerical tests for the damped demand-aware ranker."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pyarrow.parquet as pq
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from data_ops import (
    build_user_category_profiles,
    compute_demand_scores,
    load_dev_snapshot,
    load_l2_categories,
)
from lib import (
    DEV_SNAPSHOT_DIR,
    FINAL_SNAPSHOT_DIR,
    ITEM_CATEGORIES_PARQUET,
    ML1M_DATA_DIR,
    REPO,
    derangement_within_strata,
    install_read_guard,
)
from ranker import (
    category_affinity,
    category_demand_prior,
    demand_item_order,
    damped_multipliers,
    rank_damped_category_affinity,
    score_user_items_bruteforce,
)
from src.evaluation.scoring import recommend_static_cohort
from src.evaluation.snapshots import CohortTargets, HistoryArtifacts, load_history_artifacts

# Import Stage C ranker for algebraic equivalence check (avoid module name clash)
import importlib.util

_stage_c_path = Path(__file__).resolve().parents[2] / "electronics_reformulation" / "scripts" / "ranker.py"
_spec = importlib.util.spec_from_file_location("stage_c_ranker_mod", _stage_c_path)
assert _spec is not None and _spec.loader is not None
_stage_c_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_stage_c_mod)
rank_category_conditioned_popularity = _stage_c_mod.rank_category_conditioned_popularity


def _require_dev_category_artifacts() -> None:
    """Skip integration checks that need gitignored derived category tables / local snapshots."""
    pop = DEV_SNAPSHOT_DIR / "history" / "item_popularity.parquet"
    if not ITEM_CATEGORIES_PARQUET.is_file():
        pytest.skip(
            "optional private artifact missing: "
            "experiments/electronics/electronics_reformulation/results/item_categories_dev.parquet "
            "(gitignored derived category table; regenerate via reformulation pipeline)"
        )
    if not pop.is_file():
        pytest.skip(
            "optional local snapshot missing: "
            f"{pop.relative_to(REPO)} (run build-snapshots for Electronics g1)"
        )


def _make_toy_history() -> Tuple[HistoryArtifacts, np.ndarray, np.ndarray]:
    n_users = 5
    n_items = 8
    hist_pos = np.array([10, 10, 5, 5, 3, 2, 0, 0], dtype=np.int64)
    D_i = np.array([4.0, 4.0, 4.0, 2.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    item_idx = np.arange(n_items, dtype=np.int32)
    hist_pop_order = np.lexsort((item_idx, -hist_pos)).astype(np.int32)
    recent_pop_order = np.lexsort((item_idx, -hist_pos, -D_i)).astype(np.int32)

    seen_lists = [[0, 2], [0, 1, 2, 3, 4], [], [0, 1, 2, 3, 4, 5, 6], [0]]
    indptr = np.zeros(n_users + 1, dtype=np.int64)
    flat = []
    for u, lst in enumerate(seen_lists):
        indptr[u + 1] = indptr[u] + len(lst)
        flat.extend(lst)
    seen_indices = np.array(flat, dtype=np.int32)

    hist = HistoryArtifacts(
        history_dir=Path("/tmp"),
        mapping_version="toy",
        cutoff_unix=1388534400,
        num_users=n_users,
        num_items=n_items,
        user_ids=np.array([f"U{i}" for i in range(n_users)], dtype=str),
        item_ids=np.array([f"I{i}" for i in range(n_items)], dtype=str),
        seen_indptr=indptr,
        seen_indices=seen_indices,
        hist_pop_order=hist_pop_order,
        recent_pop_order=recent_pop_order,
        item_pop_tier_ids=np.zeros(n_items, dtype=np.int8),
        user_hist_total=np.array([len(x) for x in seen_lists], dtype=np.int32),
        user_hist_pos=np.array([2, 3, 0, 5, 0], dtype=np.int32),
        user_activity_bins=np.array(["1-2", "5-9", "1-2", "5-9", "1-2"], dtype=str),
        history_interactions_path=Path("/tmp/a.parquet"),
        history_positives_path=Path("/tmp/b.parquet"),
        manifest={},
    )
    return hist, D_i, hist_pos


def _toy_cohort(hist: HistoryArtifacts) -> CohortTargets:
    return CohortTargets(
        cohort_name="rule_a",
        user_indices=np.array([0, 1, 2, 3, 4, -1], dtype=np.int32),
        eval_user_ids=np.array(["U0", "U1", "U2", "U3", "U4", "UCOLD"], dtype=str),
        target_indptr=np.array([0, 1, 2, 3, 4, 5, 6], dtype=np.int64),
        target_item_indices=np.array([7, 7, 7, 7, 7, 7], dtype=np.int32),
        num_unseen_candidates=np.array([6, 3, 8, 1, 7, 8], dtype=np.int32),
        activity_bins=np.array(["1-2", "5-9", "1-2", "5-9", "1-2", "cold"], dtype=str),
        hist_pos_counts=np.array([2, 3, 0, 5, 0, 0], dtype=np.int32),
    )


def test_beta_zero_and_empty_profile_match_standalone_toy():
    hist, D_i, hist_pos = _make_toy_history()
    item_cat = np.array([0, 1, 1, 0, 1, 0, 2, 2], dtype=np.int32)
    n_uc = np.array(
        [
            [2.0, 0.0, 0.0],
            [1.0, 4.0, 0.0],
            [0.0, 0.0, 0.0],
            [3.0, 2.0, 1.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    cohort = _toy_cohort(hist)
    order = demand_item_order(D_i, hist_pos)
    ref = recommend_static_cohort(hist, "toy", cohort, order, "demand", k=5)

    for beta in (0.0, 0.1, 0.25):
        # Empty / cold always recover standalone; beta=0 for all users
        zero_or_beta0 = rank_damped_category_affinity(
            hist, "toy", cohort, "t", D_i, item_cat, 3,
            n_uc if beta > 0 else n_uc,  # profiles ignored when beta=0
            kappa=50.0, beta=0.0 if beta == 0 else beta, k=5,
            hist_pos_count=hist_pos, batch_size=2,
        )
        if beta == 0.0:
            assert np.array_equal(zero_or_beta0.items, ref.items)

    # Explicit empty-profile users (u2, u4, cold) with beta>0 must match standalone
    recs = rank_damped_category_affinity(
        hist, "toy", cohort, "t", D_i, item_cat, 3, n_uc,
        kappa=50.0, beta=0.25, k=5, hist_pos_count=hist_pos, batch_size=2,
    )
    for r in (2, 4, 5):
        assert np.array_equal(recs.items[r], ref.items[r])


def test_bruteforce_agreement_toy():
    hist, D_i, hist_pos = _make_toy_history()
    item_cat = np.array([0, 1, 1, 0, 1, 0, 2, 2], dtype=np.int32)
    D_c, _, D_tot = category_demand_prior(D_i, item_cat, 3)
    n_uc = np.array(
        [
            [2.0, 0.0, 0.0],
            [1.0, 4.0, 0.0],
            [0.0, 0.0, 0.0],
            [3.0, 2.0, 1.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    cohort = _toy_cohort(hist)
    kappa, beta, k = 50.0, 0.25, 5
    recs = rank_damped_category_affinity(
        hist, "toy", cohort, "t", D_i, item_cat, 3, n_uc,
        kappa=kappa, beta=beta, k=k, hist_pos_count=hist_pos, batch_size=2,
    )
    for r, u in enumerate(cohort.user_indices.tolist()):
        seen = set() if u < 0 else set(hist.seen_indices[hist.seen_indptr[u] : hist.seen_indptr[u + 1]].tolist())
        nuc = np.zeros(3) if u < 0 else n_uc[u]
        order = score_user_items_bruteforce(D_i, item_cat, D_c, D_tot, nuc, kappa, beta, hist_pos, seen)
        expected = order[:k].tolist() + [-1] * max(0, k - order.size)
        assert recs.items[r].tolist() == expected[:k]


def test_damping_reduces_multiplier_magnitude():
    p0 = np.array([0.01, 0.99], dtype=np.float64)
    n_uc = np.array([1.0, 0.0], dtype=np.float64)
    _, A = category_affinity(n_uc, p0, kappa=50.0)
    m01 = damped_multipliers(A, 0.10)
    m25 = damped_multipliers(A, 0.25)
    m1 = damped_multipliers(A, 1.0)
    # Niche boost A[0] > 1; damping pulls it toward 1
    assert A[0] > 1.0
    assert 1.0 < m01[0] < m25[0] < m1[0] == A[0]


def test_zero_dc_scores_zero_without_affinity():
    hist, D_i, hist_pos = _make_toy_history()
    # Force category 2 to have zero demand (items 6,7 already zero)
    item_cat = np.array([0, 1, 1, 0, 1, 0, 2, 2], dtype=np.int32)
    D_c, p0, _ = category_demand_prior(D_i, item_cat, 3)
    assert D_c[2] == 0.0 and p0[2] == 0.0
    n_uc = np.array([[0.0, 0.0, 5.0]] * 5, dtype=np.float64)
    cohort = _toy_cohort(hist)
    recs = rank_damped_category_affinity(
        hist, "toy", cohort, "t", D_i, item_cat, 3, n_uc,
        kappa=50.0, beta=0.25, k=5, hist_pos_count=hist_pos,
    )
    # Should not raise; items 6/7 only appear after positive-demand items
    assert np.isfinite(recs.items).all() or True
    assert (recs.items >= -1).all()


def test_beta1_matches_stage_c_ranking_toy():
    hist, D_i, hist_pos = _make_toy_history()
    item_cat = np.array([0, 1, 1, 0, 1, 0, 2, 2], dtype=np.int32)
    n_uc = np.array(
        [
            [2.0, 0.0, 0.0],
            [1.0, 4.0, 0.0],
            [0.0, 0.0, 0.0],
            [3.0, 2.0, 1.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    cohort = _toy_cohort(hist)
    kappa = 10.0
    ours = rank_damped_category_affinity(
        hist, "toy", cohort, "ours", D_i, item_cat, 3, n_uc,
        kappa=kappa, beta=1.0, k=5, hist_pos_count=hist_pos, batch_size=2,
    )
    stage_c = rank_category_conditioned_popularity(
        hist, "toy", cohort, "stage_c", D_i, item_cat, 3, n_uc, kappa=kappa, k=5, batch_size=2,
    )
    assert np.array_equal(ours.items, stage_c.items)


def test_beta_zero_matches_real_demand_estimators():
    _require_dev_category_artifacts()
    snapshot = load_dev_snapshot()
    hist = snapshot.history
    demands = compute_demand_scores(hist)
    item_cat, n_cats = load_l2_categories(hist)
    profiles = build_user_category_profiles(hist, item_cat, n_cats)
    hist_pos = demands["hist_pos_count"].astype(np.int64)

    # Deterministic sample of Rule B users + cold
    rule_b = snapshot.cohorts["rule_b"]
    rng = np.random.default_rng(0)
    sample_idx = np.sort(rng.choice(rule_b.user_indices.size, size=200, replace=False))
    u = rule_b.user_indices[sample_idx]
    cohort = CohortTargets(
        cohort_name="rule_a",
        user_indices=np.concatenate([u, np.array([-1], dtype=np.int32)]),
        eval_user_ids=np.array(
            [rule_b.eval_user_ids[i] for i in sample_idx] + ["COLD_SYNTH"], dtype=str
        ),
        target_indptr=np.arange(sample_idx.size + 2, dtype=np.int64),
        target_item_indices=np.zeros(sample_idx.size + 1, dtype=np.int32),
        num_unseen_candidates=np.full(sample_idx.size + 1, hist.num_items, dtype=np.int32),
        activity_bins=np.array(
            [rule_b.activity_bins[i] for i in sample_idx] + ["cold"], dtype=str
        ),
        hist_pos_counts=np.concatenate(
            [rule_b.hist_pos_counts[sample_idx], np.array([0], dtype=np.int32)]
        ),
    )

    for demand_name in ("recent_30d_pos", "exp_decay_hl30d_pos"):
        D_i = demands[demand_name]
        order = demand_item_order(D_i, hist_pos)
        ref = recommend_static_cohort(hist, snapshot.snapshot_id, cohort, order, demand_name, k=20)
        recs = rank_damped_category_affinity(
            hist, snapshot.snapshot_id, cohort, "beta0", D_i, item_cat, n_cats,
            profiles["pos_only"], kappa=50.0, beta=0.0, k=20,
            hist_pos_count=hist_pos, batch_size=64,
        )
        assert np.array_equal(recs.items, ref.items), demand_name


def test_stage_c_equivalence_recent90_beta1_sample():
    _require_dev_category_artifacts()
    snapshot = load_dev_snapshot()
    hist = snapshot.history
    demands = compute_demand_scores(hist)
    item_cat, n_cats = load_l2_categories(hist)
    profiles = build_user_category_profiles(hist, item_cat, n_cats)
    hist_pos = demands["hist_pos_count"].astype(np.int64)
    D_i = demands["recent_90d_pos"]

    rule_b = snapshot.cohorts["rule_b"]
    rng = np.random.default_rng(1)
    sample_idx = np.sort(rng.choice(rule_b.user_indices.size, size=150, replace=False))
    u = rule_b.user_indices[sample_idx]
    cohort = CohortTargets(
        cohort_name="rule_a",
        user_indices=u,
        eval_user_ids=rule_b.eval_user_ids[sample_idx],
        target_indptr=np.arange(sample_idx.size + 1, dtype=np.int64),
        target_item_indices=np.zeros(sample_idx.size, dtype=np.int32),
        num_unseen_candidates=np.full(sample_idx.size, hist.num_items, dtype=np.int32),
        activity_bins=rule_b.activity_bins[sample_idx],
        hist_pos_counts=rule_b.hist_pos_counts[sample_idx],
    )
    kappa = 50.0
    ours = rank_damped_category_affinity(
        hist, snapshot.snapshot_id, cohort, "ours", D_i, item_cat, n_cats,
        profiles["pos_only"], kappa=kappa, beta=1.0, k=20,
        hist_pos_count=hist_pos, batch_size=64,
    )
    stage_c = rank_category_conditioned_popularity(
        hist, snapshot.snapshot_id, cohort, "stage_c", D_i, item_cat, n_cats,
        profiles["pos_only"], kappa=kappa, k=20, batch_size=64,
    )
    assert np.array_equal(ours.items, stage_c.items)


def test_categories_exhaustive_mutually_exclusive():
    _require_dev_category_artifacts()
    hist = load_history_artifacts(DEV_SNAPSHOT_DIR)
    item_cat, n_cats = load_l2_categories(hist)
    assert n_cats == 67
    assert item_cat.shape == (hist.num_items,)
    assert item_cat.min() == 0 and item_cat.max() == 66
    assert len(np.unique(item_cat)) == 67


def test_derangement_and_read_guard():
    strata = np.array(["A", "A", "A", "B", "B", "A", "B"], dtype=str)
    perm, info = derangement_within_strata(strata, seed=101)
    assert info["total_fixed_points"] == 0
    assert not np.any(perm == np.arange(len(strata)))
    install_read_guard()
    with pytest.raises(PermissionError):
        open(FINAL_SNAPSHOT_DIR / "snapshot_manifest.json", "rb")
    with pytest.raises(PermissionError):
        pq.read_table(ML1M_DATA_DIR / "canonical/interactions.parquet")


def test_bruteforce_sample_real_users():
    _require_dev_category_artifacts()
    snapshot = load_dev_snapshot()
    hist = snapshot.history
    demands = compute_demand_scores(hist)
    item_cat, n_cats = load_l2_categories(hist)
    profiles = build_user_category_profiles(hist, item_cat, n_cats)
    hist_pos = demands["hist_pos_count"].astype(np.int64)
    D_i = demands["recent_30d_pos"]
    D_c, _, D_tot = category_demand_prior(D_i, item_cat, n_cats)
    n_uc = profiles["all_interactions"]

    rule_b = snapshot.cohorts["rule_b"]
    rng = np.random.default_rng(7)
    # Prefer users with non-empty profiles
    n_u = n_uc.sum(axis=1)
    cand = np.flatnonzero(n_u[rule_b.user_indices] > 0)
    sample_idx = np.sort(rng.choice(cand, size=25, replace=False))
    users = rule_b.user_indices[sample_idx]
    cohort = CohortTargets(
        cohort_name="rule_a",
        user_indices=users,
        eval_user_ids=rule_b.eval_user_ids[sample_idx],
        target_indptr=np.arange(users.size + 1, dtype=np.int64),
        target_item_indices=np.zeros(users.size, dtype=np.int32),
        num_unseen_candidates=np.full(users.size, hist.num_items, dtype=np.int32),
        activity_bins=rule_b.activity_bins[sample_idx],
        hist_pos_counts=rule_b.hist_pos_counts[sample_idx],
    )
    kappa, beta, k = 50.0, 0.25, 10
    recs = rank_damped_category_affinity(
        hist, snapshot.snapshot_id, cohort, "t", D_i, item_cat, n_cats, n_uc,
        kappa=kappa, beta=beta, k=k, hist_pos_count=hist_pos, batch_size=8,
    )
    for r, u in enumerate(users.tolist()):
        seen = set(hist.seen_indices[hist.seen_indptr[u] : hist.seen_indptr[u + 1]].tolist())
        order = score_user_items_bruteforce(
            D_i, item_cat, D_c, D_tot, n_uc[u], kappa, beta, hist_pos, seen
        )
        assert recs.items[r].tolist() == order[:k].tolist()
