#!/usr/bin/env python3
"""Unit and numerical verification tests for the Electronics reformulation diagnostics."""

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

from lib import (
    DEV_SNAPSHOT_DIR,
    FINAL_SNAPSHOT_DIR,
    ML1M_DATA_DIR,
    REPO,
    derangement_within_strata,
    install_read_guard,
    paired_bootstrap_ci,
)
from ranker import rank_category_conditioned_popularity
from src.evaluation.baselines import recommend_popularity_cohort
from src.evaluation.snapshots import CohortTargets, HistoryArtifacts, load_history_artifacts

ITEM_CATEGORIES_DEV = (
    REPO / "experiments/electronics/electronics_reformulation/results/item_categories_dev.parquet"
)


def _require_dev_category_artifacts() -> None:
    """Skip integration checks that need gitignored derived category tables / local snapshots."""
    pop = DEV_SNAPSHOT_DIR / "history" / "item_popularity.parquet"
    if not ITEM_CATEGORIES_DEV.is_file():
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


def _make_toy_history() -> Tuple[HistoryArtifacts, np.ndarray]:
    n_users = 5
    n_items = 8
    hist_pos = np.array([10, 10, 5, 5, 3, 2, 0, 0], dtype=np.int64)
    recent_pos = np.array([4, 4, 4, 2, 0, 0, 0, 0], dtype=np.float64)
    item_idx = np.arange(n_items, dtype=np.int32)
    hist_pop_order = np.lexsort((item_idx, -hist_pos)).astype(np.int32)
    recent_pop_order = np.lexsort((item_idx, -hist_pos, -recent_pos)).astype(np.int32)

    seen_lists = [
        [0, 2],
        [0, 1, 2, 3, 4],
        [],
        [0, 1, 2, 3, 4, 5, 6],
        [0],
    ]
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
    return hist, recent_pos


def test_derangement_within_strata():
    strata = np.array(["A", "A", "A", "B", "B", "A", "B"], dtype=str)
    perm1, info = derangement_within_strata(strata, seed=101)
    perm2, _ = derangement_within_strata(strata, seed=101)
    assert np.array_equal(perm1, perm2)
    assert info["total_fixed_points"] == 0
    for s in ("A", "B"):
        idx = np.flatnonzero(strata == s)
        assert not np.any(perm1[idx] == idx)
        assert sorted(perm1[idx].tolist()) == sorted(idx.tolist())
    with pytest.raises(ValueError):
        derangement_within_strata(np.array(["A", "A", "SINGLETON"], dtype=str), seed=101)


def test_ranker_matches_brute_force_with_ties_zero_dc_and_fallback():
    hist, D_i = _make_toy_history()
    item_cat = np.array([0, 1, 1, 0, 1, 0, 2, 2], dtype=np.int32)
    D_c = np.bincount(item_cat, weights=D_i, minlength=3).astype(np.float64)
    D_tot = float(D_i.sum())
    kappa = 4.0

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
    hist_pos = np.array([10, 10, 5, 5, 3, 2, 0, 0], dtype=np.int64)

    cohort = CohortTargets(
        cohort_name="rule_a",
        user_indices=np.array([0, 1, 2, 3, 4, -1], dtype=np.int32),
        eval_user_ids=np.array(["U0", "U1", "U2", "U3", "U4", "UCOLD"], dtype=str),
        target_indptr=np.array([0, 1, 2, 3, 4, 5, 6], dtype=np.int64),
        target_item_indices=np.array([7, 7, 7, 7, 7, 7], dtype=np.int32),
        num_unseen_candidates=np.array([6, 3, 8, 1, 7, 8], dtype=np.int32),
        activity_bins=np.array(["1-2", "5-9", "1-2", "5-9", "1-2", "cold"], dtype=str),
        hist_pos_counts=np.array([2, 3, 0, 5, 0, 0], dtype=np.int32),
    )

    k = 5
    recs = rank_category_conditioned_popularity(
        history=hist,
        snapshot_id="toy",
        cohort=cohort,
        model_name="test",
        item_recent_pos=D_i,
        item_cat=item_cat,
        num_categories=3,
        user_cat_counts=n_uc,
        kappa=kappa,
        k=k,
        batch_size=2,
    )

    for r, u in enumerate(cohort.user_indices.tolist()):
        seen = set() if u < 0 else set(hist.seen_indices[hist.seen_indptr[u] : hist.seen_indptr[u + 1]].tolist())
        n_u = 0.0 if u < 0 else float(n_uc[u].sum())
        cands = []
        for i in range(hist.num_items):
            if i in seen:
                continue
            ci = int(item_cat[i])
            if D_i[i] == 0.0 or D_c[ci] == 0.0:
                s = 0.0
            else:
                nuc = 0.0 if u < 0 else float(n_uc[u, ci])
                s = (D_i[i] / (n_u + kappa)) * (nuc / D_c[ci] + kappa / D_tot)
            cands.append((i, s, int(hist_pos[i])))
        cands.sort(key=lambda t: (-t[1], -t[2], t[0]))
        expected = [t[0] for t in cands[:k]] + [-1] * max(0, k - len(cands))
        assert recs.items[r].tolist() == expected


def test_disabled_personalization_matches_recent_popularity_toy():
    hist, D_i = _make_toy_history()
    item_cat = np.array([0, 1, 1, 0, 1, 0, 2, 2], dtype=np.int32)
    zero_nuc = np.zeros((hist.num_users, 3), dtype=np.float64)
    cohort = CohortTargets(
        cohort_name="rule_a",
        user_indices=np.array([0, 1, 2, 3, 4, -1], dtype=np.int32),
        eval_user_ids=np.array(["U0", "U1", "U2", "U3", "U4", "UCOLD"], dtype=str),
        target_indptr=np.array([0, 1, 2, 3, 4, 5, 6], dtype=np.int64),
        target_item_indices=np.array([7, 7, 7, 7, 7, 7], dtype=np.int32),
        num_unseen_candidates=np.array([6, 3, 8, 1, 7, 8], dtype=np.int32),
        activity_bins=np.array(["1-2", "5-9", "1-2", "5-9", "1-2", "cold"], dtype=str),
        hist_pos_counts=np.array([2, 3, 0, 5, 0, 0], dtype=np.int32),
    )
    recs_disabled = rank_category_conditioned_popularity(
        hist, "toy", cohort, "disabled", D_i, item_cat, 3, zero_nuc, kappa=10.0, k=5
    )
    recs_pop = recommend_popularity_cohort(hist, "toy", cohort, "recent_popularity", k=5)
    assert np.array_equal(recs_disabled.items, recs_pop.items)


def test_disabled_personalization_matches_recent_popularity_real_history():
    _require_dev_category_artifacts()
    hist = load_history_artifacts(DEV_SNAPSHOT_DIR)
    item_pop = (
        pq.read_table(
            DEV_SNAPSHOT_DIR / "history" / "item_popularity.parquet",
            columns=["item_idx", "recent_90d_pos_count"],
        )
        .to_pandas()
        .sort_values("item_idx", kind="mergesort")
    )
    D_i = item_pop["recent_90d_pos_count"].to_numpy(dtype=np.float64)
    cats_df = (
        pq.read_table(
            REPO / "experiments/electronics/electronics_reformulation/results/item_categories_dev.parquet",
            columns=["item_idx", "l2_pooled_id"],
        )
        .to_pandas()
        .sort_values("item_idx", kind="mergesort")
    )
    item_cat = cats_df["l2_pooled_id"].to_numpy(dtype=np.int32)
    C = int(item_cat.max()) + 1

    zero_u = np.flatnonzero(hist.user_hist_pos == 0)[:50]
    active_u = np.arange(0, 250, dtype=np.int32)
    u_sel = np.unique(np.concatenate([zero_u, active_u])).astype(np.int32)
    u_with_cold = np.concatenate([u_sel, np.array([-1], dtype=np.int32)])
    uids = np.array([hist.user_ids[u] if u >= 0 else "COLD_SYNTH" for u in u_with_cold], dtype=str)
    seen_cnt = np.where(u_with_cold >= 0, np.diff(hist.seen_indptr)[np.maximum(u_with_cold, 0)], 0)
    cohort = CohortTargets(
        cohort_name="rule_a",
        user_indices=u_with_cold,
        eval_user_ids=uids,
        target_indptr=np.arange(u_with_cold.size + 1, dtype=np.int64),
        target_item_indices=np.zeros(u_with_cold.size, dtype=np.int32),
        num_unseen_candidates=(hist.num_items - seen_cnt).astype(np.int32),
        activity_bins=np.array(
            [hist.user_activity_bins[u] if u >= 0 else "cold" for u in u_with_cold], dtype=str
        ),
        hist_pos_counts=np.where(u_with_cold >= 0, hist.user_hist_pos[np.maximum(u_with_cold, 0)], 0).astype(
            np.int32
        ),
    )

    zero_nuc = np.zeros((hist.num_users, C), dtype=np.float64)
    recs_disabled = rank_category_conditioned_popularity(
        hist, "dev_train_to_val", cohort, "disabled", D_i, item_cat, C, zero_nuc, kappa=10.0, k=20, batch_size=64
    )
    recs_pop = recommend_popularity_cohort(hist, "dev_train_to_val", cohort, "recent_popularity", k=20)
    assert np.array_equal(recs_disabled.items, recs_pop.items)


def test_paired_bootstrap_ci():
    rng = np.random.default_rng(7)
    a = rng.normal(loc=0.02, scale=0.02, size=1000)
    b = np.zeros(1000)
    res = paired_bootstrap_ci(a, b, n_replicates=500, seed=123)
    assert res["ci95_diff"][0] < res["obs_diff"] < res["ci95_diff"][1]
    assert res["n_users"] == 1000


def test_read_guard_blocks_test_and_movielens():
    install_read_guard()
    with pytest.raises(PermissionError):
        open(FINAL_SNAPSHOT_DIR / "snapshot_manifest.json", "rb")
    with pytest.raises(PermissionError):
        pq.read_table(ML1M_DATA_DIR / "canonical/interactions.parquet")
