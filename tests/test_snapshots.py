"""Tests for leak-free history and evaluation snapshot construction and M0.1 verification."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from src.evaluation.snapshots import (
    build_evaluation_artifacts,
    build_history_artifacts,
    build_snapshot,
    compute_mapping_fingerprint,
    load_evaluation_snapshot,
    load_history_artifacts,
)

CUTOFF = 1_388_534_400  # 2014-01-01T00:00:00Z
DAY = 86_400


def _make_synthetic_history() -> pd.DataFrame:
    """Synthetic H covering:
    - U1: 3 total reviews (2 pos, 1 neg) -> Rule B eligible
    - U2: 2 total reviews (0 pos, ratings 1 & 2) -> Rule A only (zero-positive warm user)
    - U3: 1 total review (1 pos) -> warm user, used for zero-target test
    - Items: I1 (2 pos, 1 recent), I2 (1 pos, 1 recent), I3 (1 pos, 0 recent), I4 (0 pos, only rating 2)
    """
    return pd.DataFrame(
        [
            # U1: I1 (5*, old), I2 (4*, recent boundary exact cutoff - 90d), I4 (2*, recent)
            {"user_id": "U1", "item_id": "I1", "rating": 5.0, "unix_timestamp": CUTOFF - 100 * DAY},
            {"user_id": "U1", "item_id": "I2", "rating": 4.0, "unix_timestamp": CUTOFF - 90 * DAY},
            {"user_id": "U1", "item_id": "I4", "rating": 2.0, "unix_timestamp": CUTOFF - 10 * DAY},
            # U2: I2 (1*, recent), I3 (3*, old) -> 0 positives in H
            {"user_id": "U2", "item_id": "I2", "rating": 1.0, "unix_timestamp": CUTOFF - 5 * DAY},
            {"user_id": "U2", "item_id": "I3", "rating": 3.0, "unix_timestamp": CUTOFF - 90 * DAY - 1},
            # U3: I1 (5*, recent: cutoff - 1s), I3 (4*, just outside recent: cutoff - 90d - 1s)
            {"user_id": "U3", "item_id": "I1", "rating": 5.0, "unix_timestamp": CUTOFF - 1},
            {"user_id": "U3", "item_id": "I3", "rating": 4.0, "unix_timestamp": CUTOFF - 90 * DAY - 1},
        ]
    )


def _make_synthetic_eval() -> pd.DataFrame:
    """Synthetic E covering WW, WC, CW, CC, low ratings, cold users, and seen overlap."""
    return pd.DataFrame(
        [
            # U1 (warm, hist_pos=2):
            # - I3 (warm, unseen, 5*) -> relevant target
            # - I_COLD (cold item, 5*) -> WC, excluded from R_u, counted in cold-item share
            # - I1 (warm, SEEN in H, 4*) -> seen-item overlap test! excluded from R_u
            {"user_id": "U1", "item_id": "I3", "rating": 5.0, "unix_timestamp": CUTOFF},
            {"user_id": "U1", "item_id": "I_COLD", "rating": 5.0, "unix_timestamp": CUTOFF + DAY},
            {"user_id": "U1", "item_id": "I1", "rating": 4.0, "unix_timestamp": CUTOFF + 2 * DAY},
            # U2 (warm, hist_pos=0):
            # - I4 (warm item with 0 hist positives!, unseen, 4*) -> relevant target -> Rule A (not Rule B)
            # - I1 (warm, unseen, 2*) -> low rating: NOT relevant, YES in warm_rating_pairs
            {"user_id": "U2", "item_id": "I4", "rating": 4.0, "unix_timestamp": CUTOFF + DAY},
            {"user_id": "U2", "item_id": "I1", "rating": 2.0, "unix_timestamp": CUTOFF + 2 * DAY},
            # U3 (warm, hist_pos=2): only low rating in E -> warm user with 0 eligible targets
            {"user_id": "U3", "item_id": "I2", "rating": 3.0, "unix_timestamp": CUTOFF + DAY},
            # U_COLD_1 (cold user): I2 (warm, 5*) -> Cold-user cohort; I_COLD (cold, 5*) -> CC
            {"user_id": "U_COLD_1", "item_id": "I2", "rating": 5.0, "unix_timestamp": CUTOFF + DAY},
            {"user_id": "U_COLD_1", "item_id": "I_COLD", "rating": 5.0, "unix_timestamp": CUTOFF + 2 * DAY},
            # U_COLD_2 (cold user): only low rating on warm item -> cold user with 0 eligible targets
            {"user_id": "U_COLD_2", "item_id": "I3", "rating": 2.0, "unix_timestamp": CUTOFF + DAY},
        ]
    )


def test_mapping_fingerprint_unambiguous_and_deterministic():
    fp1 = compute_mapping_fingerprint(["a", "bc"], ["d"])
    fp2 = compute_mapping_fingerprint(["ab", "c"], ["d"])
    fp3 = compute_mapping_fingerprint(["a", "bc"], ["d"])
    assert fp1 == fp3
    assert fp1 != fp2


def test_history_isolation_from_future_interactions(tmp_path):
    h_df = _make_synthetic_history()
    e1 = _make_synthetic_eval()

    # Mutate E heavily: add new future users/items, change ratings, add interactions on H items
    e2 = pd.concat(
        [
            e1.assign(rating=1.0),
            pd.DataFrame(
                [
                    {"user_id": "U_FUTURE_X", "item_id": "I_FUTURE_Y", "rating": 5.0, "unix_timestamp": CUTOFF + 10 * DAY},
                    {"user_id": "U1", "item_id": "I4", "rating": 5.0, "unix_timestamp": CUTOFF + 20 * DAY},
                ]
            ),
        ],
        ignore_index=True,
    )

    dir1 = tmp_path / "snap1"
    dir2 = tmp_path / "snap2"
    res1 = build_snapshot("dev_train_to_val", h_df, e1, CUTOFF, dir1)
    res2 = build_snapshot("dev_train_to_val", h_df, e2, CUTOFF, dir2)

    assert res1.history_manifest["mapping_version"] == res2.history_manifest["mapping_version"]
    for key in (
        "num_interactions",
        "num_positive_interactions",
        "num_recent_positive_interactions",
        "num_users",
        "num_items",
        "global_mean_rating",
        "user_activity_bin_counts",
        "item_popularity_tier_counts",
    ):
        assert res1.history_manifest[key] == res2.history_manifest[key]

    h1 = load_history_artifacts(dir1)
    h2 = load_history_artifacts(dir2)
    np.testing.assert_array_equal(h1.user_ids, h2.user_ids)
    np.testing.assert_array_equal(h1.item_ids, h2.item_ids)
    np.testing.assert_array_equal(h1.seen_indptr, h2.seen_indptr)
    np.testing.assert_array_equal(h1.seen_indices, h2.seen_indices)
    np.testing.assert_array_equal(h1.hist_pop_order, h2.hist_pop_order)
    np.testing.assert_array_equal(h1.recent_pop_order, h2.recent_pop_order)
    np.testing.assert_array_equal(h1.item_pop_tier_ids, h2.item_pop_tier_ids)


def test_deterministic_mappings_and_artifacts_under_shuffled_input(tmp_path):
    h_df = _make_synthetic_history()
    e_df = _make_synthetic_eval()
    h_shuf = h_df.sample(frac=1.0, random_state=123).reset_index(drop=True)
    e_shuf = e_df.sample(frac=1.0, random_state=456).reset_index(drop=True)

    s1 = build_snapshot("dev_train_to_val", h_df, e_df, CUTOFF, tmp_path / "s1")
    s2 = build_snapshot("dev_train_to_val", h_shuf, e_shuf, CUTOFF, tmp_path / "s2")

    assert s1.history_manifest["mapping_version"] == s2.history_manifest["mapping_version"]

    snap1 = load_evaluation_snapshot(tmp_path / "s1")
    snap2 = load_evaluation_snapshot(tmp_path / "s2")

    np.testing.assert_array_equal(snap1.history.user_ids, snap2.history.user_ids)
    np.testing.assert_array_equal(snap1.history.item_ids, snap2.history.item_ids)
    np.testing.assert_array_equal(snap1.history.seen_indptr, snap2.history.seen_indptr)
    np.testing.assert_array_equal(snap1.history.seen_indices, snap2.history.seen_indices)
    np.testing.assert_array_equal(snap1.warm_rating_user_idx, snap2.warm_rating_user_idx)
    np.testing.assert_array_equal(snap1.warm_rating_item_idx, snap2.warm_rating_item_idx)
    np.testing.assert_array_equal(snap1.warm_rating_true, snap2.warm_rating_true)
    for cname in ("rule_a", "rule_b", "cold_users"):
        c1, c2 = snap1.cohorts[cname], snap2.cohorts[cname]
        np.testing.assert_array_equal(c1.user_indices, c2.user_indices)
        np.testing.assert_array_equal(c1.eval_user_ids, c2.eval_user_ids)
        np.testing.assert_array_equal(c1.target_indptr, c2.target_indptr)
        np.testing.assert_array_equal(c1.target_item_indices, c2.target_item_indices)
        np.testing.assert_array_equal(c1.num_unseen_candidates, c2.num_unseen_candidates)


def test_history_artifacts_seen_csr_positives_popularity_tiebreak_and_recent_window(tmp_path):
    h_df = _make_synthetic_history()
    hist_dir = tmp_path / "history"
    manifest = build_history_artifacts(h_df, CUTOFF, hist_dir)

    # History-only loader must work without any evaluation directory present
    hist = load_history_artifacts(hist_dir)
    assert hist.user_ids.tolist() == ["U1", "U2", "U3"]
    assert hist.item_ids.tolist() == ["I1", "I2", "I3", "I4"]

    # All-rating seen-item CSR includes ratings 1, 2, 3, 4, 5
    # U1 (idx 0) saw I1(0), I2(1), I4(3) (including 2* on I4)
    # U2 (idx 1) saw I2(1), I3(2) (only 1* and 3*)
    # U3 (idx 2) saw I1(0), I3(2)
    assert hist.seen_indices[hist.seen_indptr[0] : hist.seen_indptr[1]].tolist() == [0, 1, 3]
    assert hist.seen_indices[hist.seen_indptr[1] : hist.seen_indptr[2]].tolist() == [1, 2]
    assert hist.seen_indices[hist.seen_indptr[2] : hist.seen_indptr[3]].tolist() == [0, 2]

    # Positive-only history table: strictly rating >= 4.0 and weight == 1.0
    pos_df = pq.read_table(hist.history_positives_path).to_pandas()
    assert len(pos_df) == 4  # (U1,I1), (U1,I2), (U3,I1), (U3,I3)
    assert np.all(pos_df["weight"].to_numpy() == np.float32(1.0))
    assert manifest["num_users_with_zero_positives"] == 1  # U2
    assert manifest["num_items_with_zero_positives"] == 1  # I4 remains in catalog!

    # Popularity counts & exact recent 90-day boundary:
    # I1: hist_pos=2, recent_pos=1 (cutoff - 1s included; cutoff - 100d excluded)
    # I2: hist_pos=1, recent_pos=1 (cutoff - 90d exact start included; U2 1* excluded)
    # I3: hist_pos=1, recent_pos=0 (cutoff - 90d - 1s excluded)
    # I4: hist_pos=0, recent_pos=0
    pop_df = pq.read_table(hist_dir / "item_popularity.parquet").to_pandas().sort_values("item_idx")
    assert pop_df["hist_pos_count"].tolist() == [2, 1, 1, 0]
    assert pop_df["recent_90d_pos_count"].tolist() == [1, 1, 0, 0]

    # Historical Popularity tie-breaking: I1 (2), then tie between I2(1) & I3(1) -> I2 < I3, then I4(0)
    assert hist.hist_pop_order.tolist() == [0, 1, 2, 3]

    # Recent Popularity tie-breaking:
    # I1 (recent=1, hist=2) beats I2 (recent=1, hist=1) via Historical Popularity secondary key!
    # Then I3 (recent=0, hist=1) beats I4 (recent=0, hist=0) via Historical Popularity!
    assert hist.recent_pop_order.tolist() == [0, 1, 2, 3]

    # Verify tertiary canonical item_idx tie-breaking when recent AND hist counts are equal
    tie_h = pd.DataFrame(
        [
            {"user_id": "U1", "item_id": "B_ITEM", "rating": 5.0, "unix_timestamp": CUTOFF - DAY},
            {"user_id": "U1", "item_id": "A_ITEM", "rating": 5.0, "unix_timestamp": CUTOFF - DAY},
            {"user_id": "U1", "item_id": "C_ITEM", "rating": 2.0, "unix_timestamp": CUTOFF - DAY},
        ]
    )
    build_history_artifacts(tie_h, CUTOFF, tmp_path / "tie_hist")
    tie_loaded = load_history_artifacts(tmp_path / "tie_hist")
    assert tie_loaded.item_ids.tolist() == ["A_ITEM", "B_ITEM", "C_ITEM"]
    assert tie_loaded.hist_pop_order.tolist() == [0, 1, 2]
    assert tie_loaded.recent_pop_order.tolist() == [0, 1, 2]


def test_history_and_eval_chronology_guards(tmp_path):
    h_bad = _make_synthetic_history()
    h_bad.loc[0, "unix_timestamp"] = CUTOFF  # violates H < cutoff
    with pytest.raises(ValueError, match="History leakage guard"):
        build_history_artifacts(h_bad, CUTOFF, tmp_path / "bad_h")

    h_ok = _make_synthetic_history()
    build_history_artifacts(h_ok, CUTOFF, tmp_path / "ok_h")

    e_bad = _make_synthetic_eval()
    e_bad.loc[0, "unix_timestamp"] = CUTOFF - 1  # violates E >= cutoff
    with pytest.raises(ValueError, match="Evaluation chronology guard"):
        build_evaluation_artifacts(tmp_path / "ok_h", e_bad, tmp_path / "bad_e")


def test_cohorts_targets_candidates_warm_pairs_and_analytical_references(tmp_path):
    h_df = _make_synthetic_history()
    e_df = _make_synthetic_eval()
    snap_dir = tmp_path / "snap"
    res = build_snapshot("dev_train_to_val", h_df, e_df, CUTOFF, snap_dir)
    snap = load_evaluation_snapshot(snap_dir)
    diag = res.eligibility_diagnostics

    # 2x2 warm/cold interaction matrix (total 9 rows in E):
    # WW: (U1,I3), (U1,I1), (U2,I4), (U2,I1), (U3,I2) = 5
    # WC: (U1,I_COLD) = 1
    # CW: (U_COLD_1,I2), (U_COLD_2,I3) = 2
    # CC: (U_COLD_1,I_COLD) = 1
    q = diag["interaction_quadrants"]
    assert q["warm_user_warm_item"]["count"] == 5
    assert q["warm_user_cold_item"]["count"] == 1
    assert q["cold_user_warm_item"]["count"] == 2
    assert q["cold_user_cold_item"]["count"] == 1

    # Seen-item overlap: (U1, I1) appeared in H and again in E with rating 4*
    assert diag["positive_coverage"]["seen_item_overlap_all"] == 1
    assert diag["positive_coverage"]["seen_item_overlap_positives"] == 1

    # Common warm-pair rating population: ALL 5 WW rows (including U2->I1 2* and U3->I2 3*)
    assert len(snap.warm_rating_true) == 5
    assert sorted(snap.warm_rating_true.tolist()) == [2.0, 3.0, 4.0, 4.0, 5.0]

    # Cohorts (model-independent):
    # Rule A: U1 (target I3=2, |C_u| = 4 - 3 = 1) and U2 (target I4=3, |C_u| = 4 - 2 = 2)
    # Rule B: U1 only (U2 has hist_pos=0)
    # Cold users: U_COLD_1 (target I2=1, |C_u| = 4)
    # Excluded (0 eligible targets): U3 (warm) and U_COLD_2 (cold)
    rule_a = snap.cohorts["rule_a"]
    rule_b = snap.cohorts["rule_b"]
    cold = snap.cohorts["cold_users"]

    assert rule_a.eval_user_ids.tolist() == ["U1", "U2"]
    assert rule_a.user_indices.tolist() == [0, 1]
    assert rule_a.target_item_indices.tolist() == [2, 3]  # U1->I3(2) [seen I1 & cold I_COLD excluded], U2->I4(3)
    assert rule_a.num_unseen_candidates.tolist() == [1, 2]

    assert rule_b.eval_user_ids.tolist() == ["U1"]
    assert rule_b.user_indices.tolist() == [0]
    assert rule_b.target_item_indices.tolist() == [2]
    assert rule_b.num_unseen_candidates.tolist() == [1]

    assert cold.eval_user_ids.tolist() == ["U_COLD_1"]
    assert cold.user_indices.tolist() == [-1]
    assert cold.target_item_indices.tolist() == [1]
    assert cold.num_unseen_candidates.tolist() == [4]

    assert diag["user_level"]["warm_users_without_eligible_targets"] == 1
    assert diag["user_level"]["cold_users_without_eligible_targets"] == 1
    assert diag["cohorts"]["rule_a_minus_rule_b_zero_pos_users"] == 1

    # Analytical Oracle Precision@5 & Expected Random Precision@5 (testing |C_u| < K formula!)
    # Rule A: U1 has |R|=1, |C|=1; U2 has |R|=1, |C|=2; K=5 -> min(5, |C|) = |C|
    # Expected Random P@5 for U1: min(5, 1)*1 / (5*1) = 1/5 = 0.2
    # Expected Random P@5 for U2: min(5, 2)*1 / (5*2) = 1/5 = 0.2
    # Oracle P@5 for both: min(5, 1) / 5 = 0.2
    ra_diag = diag["cohorts"]["rule_a"]
    assert math.isclose(ra_diag["oracle_precision_at_5"], 0.2, abs_tol=1e-12)
    assert math.isclose(ra_diag["expected_random_precision_at_5"], 0.2, abs_tol=1e-12)
    assert math.isclose(ra_diag["expected_random_precision_at_10"], 0.1, abs_tol=1e-12)

    # Cold user: |R|=1, |C|=4, K=5 -> min(5, 4)*1 / (5*4) = 0.2
    assert math.isclose(diag["cohorts"]["cold_users"]["expected_random_precision_at_5"], 0.2, abs_tol=1e-12)


def test_snapshot_overwrite_protection(tmp_path):
    h_df = _make_synthetic_history()
    e_df = _make_synthetic_eval()
    snap_dir = tmp_path / "snap"
    build_snapshot("dev_train_to_val", h_df, e_df, CUTOFF, snap_dir, force=False)
    with pytest.raises(FileExistsError):
        build_snapshot("dev_train_to_val", h_df, e_df, CUTOFF, snap_dir, force=False)


@pytest.mark.real_data
def test_real_data_snapshots_reproduce_m01_counts(repo_root: Path):
    snapshots_root = repo_root / "data/processed/protocol_v1/snapshots"
    dev_dir = snapshots_root / "dev_train_to_val"
    final_dir = snapshots_root / "final_trainval_to_test"
    if not (dev_dir / "snapshot_manifest.json").exists() or not (final_dir / "snapshot_manifest.json").exists():
        pytest.skip("Real protocol_v1 snapshots not materialized yet.")

    m01_path = repo_root / "docs/local/m0_1/intermediate/split_feasibility.json"
    m01 = json.loads(m01_path.read_text())
    m01_g1 = next(g for g in m01["global_splits"] if g["id"] == "G1_cal_80_10_10")

    checks = [
        ("dev_train_to_val", dev_dir, m01_g1["frozen_train_val"], 61_195, 51_086, 49_584, 139_795),
        ("final_trainval_to_test", final_dir, m01_g1["retrained_train_val_test"], 62_396, 49_928, 48_856, 137_161),
    ]

    for sid, sdir, m01_ref, exp_items, exp_rule_a, exp_rule_b, exp_ww in checks:
        # History-only loader works cleanly
        hist = load_history_artifacts(sdir)
        assert hist.num_items == exp_items
        assert hist.num_users == m01_ref["history_users"]

        snap = load_evaluation_snapshot(sdir)
        assert snap.snapshot_id == sid
        diag = snap.eligibility_diagnostics

        assert diag["history_catalog_size"] == exp_items
        assert diag["cohorts"]["rule_a"]["num_users"] == exp_rule_a
        assert diag["cohorts"]["rule_b"]["num_users"] == exp_rule_b
        assert len(snap.cohorts["rule_a"].user_indices) == exp_rule_a
        assert len(snap.cohorts["rule_b"].user_indices) == exp_rule_b
        assert diag["warm_rating_pairs"]["num_pairs"] == exp_ww
        assert len(snap.warm_rating_true) == exp_ww

        # Exact 2x2 interaction quadrants against M0.1
        for quad in ("warm_user_warm_item", "warm_user_cold_item", "cold_user_warm_item", "cold_user_cold_item"):
            assert diag["interaction_quadrants"][quad]["count"] == m01_ref["interaction_warm_cold_matrix"][quad]["count"]

        # Zero seen-item overlap
        assert diag["positive_coverage"]["seen_item_overlap_all"] == 0
        assert diag["positive_coverage"]["seen_item_overlap_positives"] == 0

        # Exact total relevant targets & Oracle P@K against M0.1
        m01_ra = m01_ref["eligibility_rules"]["RuleA_warm_ge1_rel_incat"]
        m01_rb = m01_ref["eligibility_rules"]["RuleB_hist_pos_ge1_rel_incat"]
        assert diag["cohorts"]["rule_a"]["total_relevant_targets"] == m01_ra["total_rel_items"]
        assert diag["cohorts"]["rule_b"]["total_relevant_targets"] == m01_rb["total_rel_items"]
        for k in (5, 10, 20):
            assert math.isclose(diag["cohorts"]["rule_a"][f"oracle_precision_at_{k}"], m01_ra[f"oracle_p_at_{k}"], abs_tol=1e-12)
            assert math.isclose(diag["cohorts"]["rule_b"][f"oracle_precision_at_{k}"], m01_rb[f"oracle_p_at_{k}"], abs_tol=1e-12)

        # Cold-user cohort measured and non-empty
        assert diag["cohorts"]["cold_users"]["num_users"] > 0
        assert diag["cohorts"]["cold_users"]["num_users"] <= diag["user_level"]["cold_users"]
