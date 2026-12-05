"""Focused synthetic verification tests for M2a.1 diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/."
        )



import numpy as np
import pandas as pd
import pytest

M2A1_DIR = Path(__file__).resolve().parent
if str(M2A1_DIR) not in sys.path:
    sys.path.insert(0, str(M2A1_DIR))

from diag_lib import (  # noqa: E402
    build_pair_populations,
    build_popularity_matched_controls,
    compute_objective_decomposition,
    dense_objective_reference,
    deterministic_derangement,
    evaluate_rule_b_with_per_user,
    paired_bootstrap_ci,
    pearson_and_spearman,
    permute_user_factors_within_bins,
    roc_auc_from_scores,
    two_way_anova_grid,
)
from src.evaluation.scoring import FactorArtifacts, recommend_cohort, validate_factors  # noqa: E402
from src.evaluation.snapshots import build_snapshot, load_evaluation_snapshot  # noqa: E402


def _make_synthetic_snapshot(tmp_path: Path):
    """Build a synthetic dev_train_to_val snapshot with multiple activity bins, low ratings,
    factorless items (0 positives in history), and Rule A-only zero-positive users.
    """
    cutoff = 1_388_534_400
    day = 86_400
    h_ts = cutoff - 5 * day
    e_ts = cutoff + day

    def row(u, i, r, t):
        return {"user_id": u, "item_id": f"i{i:03d}", "rating": float(r), "unix_timestamp": t}

    # 30 items: i000..i027 have positives, i028..i029 have ONLY 2* in history (factorless in implicit ALS)
    hist = []
    # Anchor user u00 sees items i000..i027 positive, i028..i029 low
    for j in range(28):
        hist.append(row("u00", j, 5.0, h_ts))
    hist.append(row("u00", 28, 2.0, h_ts))
    hist.append(row("u00", 29, 1.0, h_ts))

    # Bin 1-2 users: u01, u02, u03 (2 reviews each, >=1 positive)
    hist += [row("u01", 0, 5.0, h_ts), row("u01", 1, 1.0, h_ts)]  # u01 rated i001 1*
    hist += [row("u02", 2, 5.0, h_ts), row("u02", 3, 2.0, h_ts)]
    hist += [row("u03", 4, 4.0, h_ts), row("u03", 5, 3.0, h_ts)]

    # Bin 3-4 users: u04, u05, u06 (3 reviews each, >=1 positive)
    hist += [row("u04", 0, 5.0, h_ts), row("u04", 2, 5.0, h_ts), row("u04", 6, 2.0, h_ts)]
    hist += [row("u05", 1, 5.0, h_ts), row("u05", 4, 5.0, h_ts), row("u05", 7, 1.0, h_ts)]
    hist += [row("u06", 0, 4.0, h_ts), row("u06", 3, 5.0, h_ts), row("u06", 8, 5.0, h_ts)]

    # Zero-positive user (Rule A only): u07
    hist += [row("u07", 0, 2.0, h_ts)]

    # Create varying item popularity among i000..i027 using extra helper users u10..u19
    for k in range(10):
        uid = f"u{10 + k:02d}"
        # Every helper likes i000 (head) and some mid/tail items
        hist.append(row(uid, 0, 5.0, h_ts))
        hist.append(row(uid, 1 + (k % 5), 5.0, h_ts))
        hist.append(row(uid, 10 + k, 4.0, h_ts))

    # Evaluation interactions (>= cutoff)
    ev = [
        row("u01", 10, 5.0, e_ts),
        row("u01", 28, 5.0, e_ts),  # factorless target!
        row("u01", 11, 2.0, e_ts),  # Pop E low-rating validation
        row("u02", 12, 5.0, e_ts),
        row("u02", 13, 1.0, e_ts),
        row("u03", 14, 5.0, e_ts),
        row("u04", 15, 5.0, e_ts),
        row("u05", 16, 4.0, e_ts),
        row("u06", 17, 5.0, e_ts),
        row("u07", 18, 5.0, e_ts),
        row("zcold", 0, 5.0, e_ts),
    ]
    snap_dir = tmp_path / "syn_snap"
    build_snapshot("dev_train_to_val", pd.DataFrame(hist), pd.DataFrame(ev), cutoff, snap_dir)
    return load_evaluation_snapshot(snap_dir)


def _make_synthetic_factors(snap, seed: int = 7, dim: int = 4) -> FactorArtifacts:
    """FactorArtifacts covering ONLY users/items with >= 1 positive in history."""
    h = snap.history
    rng = np.random.default_rng(seed)
    pos_u = np.flatnonzero(h.user_hist_pos > 0).astype(np.int32)
    # Items 0..27 have positives, items 28..29 have 0 positives
    ipop = pd.read_parquet(h.history_dir / "item_popularity.parquet").sort_values("item_idx")
    pos_i = ipop.loc[ipop["hist_pos_count"] > 0, "item_idx"].to_numpy(dtype=np.int32)
    u_fac = rng.normal(0.0, 0.5, size=(pos_u.size, dim)).astype(np.float32)
    i_fac = rng.normal(0.0, 0.5, size=(pos_i.size, dim)).astype(np.float32)
    return FactorArtifacts(
        snapshot_id=snap.snapshot_id,
        mapping_version=h.mapping_version,
        user_indices=pos_u,
        user_factors=u_fac,
        item_indices=pos_i,
        item_factors=i_fac,
    )


def test_deterministic_derangement_invariants():
    for n in (2, 3, 10, 200):
        p1 = deterministic_derangement(n, np.random.default_rng(42))
        p2 = deterministic_derangement(n, np.random.default_rng(42))
        p3 = deterministic_derangement(n, np.random.default_rng(43))
        assert np.array_equal(p1, p2)
        assert p1.shape == (n,)
        assert np.array_equal(np.sort(p1), np.arange(n))
        assert not np.any(p1 == np.arange(n)), "derangement must have zero fixed points"
        if n > 4:
            assert not np.array_equal(p1, p3)
    with pytest.raises(ValueError):
        deterministic_derangement(1, np.random.default_rng(42))


def test_within_bin_permutation_preserves_distributions_and_identities(tmp_path):
    snap = _make_synthetic_snapshot(tmp_path)
    # Make every user in snap Rule B have >= 2 members per bin; check bins in syn_snap
    # u01..u03 are 1-2; u04..u06 and u10..u19? Wait: u10..u19 have no eval target so Rule B is u01..u06.
    # Rule B has u01,u02,u03 in bin 1-2 (size 3) and u04,u05,u06 in bin 3-4 (size 3).
    rb = snap.cohorts["rule_b"]
    # Filter to only bins present in rb for a self-contained test or add users in all 5 bins:
    assert set(np.unique(rb.activity_bins).tolist()) == {"1-2", "3-4"}

    # Build a synthetic snapshot with all 5 bins having >= 2 Rule B users
    cutoff = 1_388_534_400
    h_ts, e_ts = cutoff - 86_400, cutoff + 86_400
    rows_h, rows_e = [], []
    # Anchor for items i00..i39
    for j in range(40):
        rows_h.append({"user_id": "ua", "item_id": f"i{j:02d}", "rating": 5.0, "unix_timestamp": h_ts})
    specs = [("b1", 1, 2), ("b2", 3, 2), ("b3", 5, 2), ("b4", 10, 2), ("b5", 20, 2)]
    for prefix, n_hist, n_u in specs:
        for k in range(n_u):
            uid = f"{prefix}_{k}"
            for j in range(n_hist):
                rows_h.append({"user_id": uid, "item_id": f"i{j:02d}", "rating": 5.0, "unix_timestamp": h_ts})
            rows_e.append({"user_id": uid, "item_id": "i35", "rating": 5.0, "unix_timestamp": e_ts})
    s2_dir = tmp_path / "all_bins"
    build_snapshot("dev_train_to_val", pd.DataFrame(rows_h), pd.DataFrame(rows_e), cutoff, s2_dir)
    snap2 = load_evaluation_snapshot(s2_dir)
    fac2 = _make_synthetic_factors(snap2, seed=11, dim=4)

    perm_fac, meta = permute_user_factors_within_bins(fac2, snap2.cohorts["rule_b"], snap2.history, seed=42)
    assert np.array_equal(perm_fac.user_indices, fac2.user_indices)
    assert np.array_equal(perm_fac.item_indices, fac2.item_indices)
    assert np.array_equal(perm_fac.item_factors, fac2.item_factors)

    # Non-Rule-B user ("ua") untouched
    ua_idx = int(np.flatnonzero(snap2.history.user_ids == "ua")[0])
    ua_row = int(np.flatnonzero(fac2.user_indices == ua_idx)[0])
    assert np.array_equal(perm_fac.user_factors[ua_row], fac2.user_factors[ua_row])

    # Within every bin: every user changed factor AND exact multiset preserved
    rb2 = snap2.cohorts["rule_b"]
    row_of_u = {int(u): r for r, u in enumerate(fac2.user_indices.tolist())}
    for b in meta["bins"]:
        bu = rb2.user_indices[rb2.activity_bins == b]
        orig_rows = np.array([row_of_u[int(u)] for u in bu])
        A = fac2.user_factors[orig_rows]
        B = perm_fac.user_factors[orig_rows]
        assert not np.any(np.all(A == B, axis=1))
        # Exact multiset via lexicographic sort of rows
        ord_a = np.lexsort(A.T)
        ord_b = np.lexsort(B.T)
        assert np.array_equal(A[ord_a], B[ord_b])


def test_all_rating_masking_preserved_under_permutation(tmp_path):
    """If u rated item i_bad 1* in history, and u receives v's factor that strongly prefers i_bad,
    i_bad MUST still be masked for u, and v's seen items must NOT be masked for u."""
    cutoff = 1_388_534_400
    h_ts, e_ts = cutoff - 86_400, cutoff + 86_400
    rows_h = [{"user_id": "ua", "item_id": f"i{j:02d}", "rating": 5.0, "unix_timestamp": h_ts} for j in range(25)]
    # uA (bin 1-2): i00=5*, i01=1* (bad!). vB (bin 1-2): i02=5*, i03=1*.
    # Give same bin 1-2 for all other bins too so permute_user_factors_within_bins works cleanly:
    # We'll test direct scoring on a 2-user bin via deterministic swap.
    rows_h += [
        {"user_id": "uA", "item_id": "i00", "rating": 5.0, "unix_timestamp": h_ts},
        {"user_id": "uA", "item_id": "i01", "rating": 1.0, "unix_timestamp": h_ts},
        {"user_id": "uB", "item_id": "i02", "rating": 5.0, "unix_timestamp": h_ts},
        {"user_id": "uB", "item_id": "i03", "rating": 1.0, "unix_timestamp": h_ts},
    ]
    rows_e = [
        {"user_id": "uA", "item_id": "i10", "rating": 5.0, "unix_timestamp": e_ts},
        {"user_id": "uB", "item_id": "i11", "rating": 5.0, "unix_timestamp": e_ts},
    ]
    s_dir = tmp_path / "mask_snap"
    build_snapshot("dev_train_to_val", pd.DataFrame(rows_h), pd.DataFrame(rows_e), cutoff, s_dir)
    snap = load_evaluation_snapshot(s_dir)
    h = snap.history

    u_map = {uid: i for i, uid in enumerate(h.user_ids.tolist())}
    i_map = {iid: i for i, iid in enumerate(h.item_ids.tolist())}
    # Construct factors where uB's factor vector gives huge score to i01 (uA's 1* seen item)
    # and uA's factor vector gives huge score to i02 (uB's 5* seen item)
    n_u, n_i, d = h.num_users, h.num_items, 4
    u_fac = np.zeros((n_u, d), dtype=np.float32)
    i_fac = np.zeros((n_i, d), dtype=np.float32)
    u_fac[u_map["uB"], 0] = 10.0
    i_fac[i_map["i01"], 0] = 10.0  # score(uB, i01) = 100
    i_fac[i_map["i02"], 0] = 5.0   # score(uB, i02) = 50 (seen by uB, unseen by uA!)
    u_fac[u_map["uA"], 1] = 10.0
    i_fac[i_map["i03"], 1] = 10.0

    fac = FactorArtifacts(
        snapshot_id=snap.snapshot_id,
        mapping_version=h.mapping_version,
        user_indices=np.arange(n_u, dtype=np.int32),
        user_factors=u_fac,
        item_indices=np.arange(n_i, dtype=np.int32),
        item_factors=i_fac,
    )
    # Swap uA <-> uB manually (simulating derangement of bin 1-2 of size 2)
    swapped_u_fac = u_fac.copy()
    swapped_u_fac[u_map["uA"]] = u_fac[u_map["uB"]]
    swapped_u_fac[u_map["uB"]] = u_fac[u_map["uA"]]
    fac_swapped = FactorArtifacts(
        snapshot_id=snap.snapshot_id,
        mapping_version=h.mapping_version,
        user_indices=fac.user_indices.copy(),
        user_factors=swapped_u_fac,
        item_indices=fac.item_indices.copy(),
        item_factors=i_fac.copy(),
    )
    val_swapped = validate_factors(fac_swapped, h, snap.snapshot_id)
    recs = recommend_cohort(h, snap.snapshot_id, snap.cohorts["rule_b"], val_swapped, "swap_test", k=20)
    row_uA = int(np.flatnonzero(recs.eval_user_ids == "uA")[0])
    row_uB = int(np.flatnonzero(recs.eval_user_ids == "uB")[0])
    # uA now has uB's factor: i01 (score 100) MUST BE MASKED because uA rated i01=1*; i02 (score 50, seen by uB) MUST BE RECOMMENDED at slot 0!
    assert i_map["i01"] not in recs.items[row_uA]
    assert i_map["i00"] not in recs.items[row_uA]
    assert recs.items[row_uA, 0] == i_map["i02"]
    # uB now has uA's factor: i03 (score 100, rated 1* by uB) MUST BE MASKED!
    assert i_map["i03"] not in recs.items[row_uB]
    assert i_map["i02"] not in recs.items[row_uB]


def test_gram_objective_decomposition_and_als_wr_step():
    """Verify Gram-matrix decomposition matches brute-force dense objective and ALS-WR updates decrease L_total."""
    rng = np.random.default_rng(123)
    # Matrix with 7 history users (only 5 have positives), 6 history items (only 4 have positives)
    n_u_hist, n_i_hist = 7, 6
    u_ids = np.array([5, 1, 3, 0, 6], dtype=np.int32)  # non-contiguous, unsorted
    i_ids = np.array([4, 2, 0, 1], dtype=np.int32)
    pos_u = np.array([0, 0, 1, 3, 5, 5, 6, 3], dtype=np.int32)
    pos_i = np.array([0, 2, 1, 4, 2, 1, 4, 0], dtype=np.int32)
    pos_w = np.ones(pos_u.size, dtype=np.float64)

    rank = 3
    reg_param = 0.15
    alpha = 25.0
    X = rng.normal(0.0, 0.3, size=(u_ids.size, rank)).astype(np.float64)
    Y = rng.normal(0.0, 0.3, size=(i_ids.size, rank)).astype(np.float64)
    fac = FactorArtifacts("dev_train_to_val", "mv", u_ids, X.astype(np.float32), i_ids, Y.astype(np.float32))

    # Map pos_u, pos_i to local 0..nu-1, 0..ni-1
    u_row_map = {int(u): r for r, u in enumerate(u_ids.tolist())}
    i_row_map = {int(i): r for r, i in enumerate(i_ids.tolist())}
    pos_u_row = np.array([u_row_map[int(u)] for u in pos_u])
    pos_i_row = np.array([i_row_map[int(i)] for i in pos_i])

    # Use float32-quantized factors inside dense ref to match fac
    ref = dense_objective_reference(
        fac.user_factors.astype(np.float64),
        fac.item_factors.astype(np.float64),
        pos_u_row,
        pos_i_row,
        reg_param,
        alpha,
    )
    got = compute_objective_decomposition(fac, pos_u, pos_i, pos_w, n_u_hist, n_i_hist, reg_param, alpha, chunk=3)
    for key in ("L_positive", "L_unknown", "L_reg", "L_total"):
        assert abs(got[key] - ref[key]) / max(ref[key], 1e-12) < 1e-13
    assert got["trace_vs_elem_abs_diff"] < 1e-13
    assert got["all_values_finite"]

    # Now run exact ALS-WR alternating solves in float64 and verify L_total strictly decreases and gradient -> 0
    X64 = X.copy()
    Y64 = Y.copy()
    eye = np.eye(rank)
    nu, ni = X64.shape[0], Y64.shape[0]
    P_mask = np.zeros((nu, ni), dtype=bool)
    P_mask[pos_u_row, pos_i_row] = True
    prev_tot = dense_objective_reference(X64, Y64, pos_u_row, pos_i_row, reg_param, alpha)["L_total"]

    for _ in range(15):
        # Update items first (matching Spark ALS order)
        gx = X64.T @ X64
        for j in range(ni):
            u_mask = P_mask[:, j]
            n_j = int(u_mask.sum())
            X_j = X64[u_mask]
            A = gx + alpha * (X_j.T @ X_j) + (reg_param * n_j) * eye
            b = (1.0 + alpha) * X_j.sum(axis=0)
            Y64[j] = np.linalg.solve(A, b)
        # Update users second
        gy = Y64.T @ Y64
        for u in range(nu):
            i_mask = P_mask[u, :]
            n_u = int(i_mask.sum())
            Y_u = Y64[i_mask]
            A = gy + alpha * (Y_u.T @ Y_u) + (reg_param * n_u) * eye
            b = (1.0 + alpha) * Y_u.sum(axis=0)
            X64[u] = np.linalg.solve(A, b)
        cur = dense_objective_reference(X64, Y64, pos_u_row, pos_i_row, reg_param, alpha)["L_total"]
        assert cur <= prev_tot + 1e-12
        prev_tot = cur

    # Verify user-side gradient of L_total is 0 (proving L_reg = reg * n_u * ||x_u||^2 matches ALS-WR)
    S = X64 @ Y64.T
    C = np.where(P_mask, 1.0 + alpha, 1.0)
    P_mat = P_mask.astype(np.float64)
    n_u_vec = P_mask.sum(axis=1, keepdims=True)
    # 0.5 * dL/dX = ((C * (S - P)) @ Y) + reg * n_u * X
    grad_X = (C * (S - P_mat)) @ Y64 + reg_param * n_u_vec * X64
    assert np.linalg.norm(grad_X) < 1e-10


def test_pair_populations_and_popularity_matching(tmp_path):
    snap = _make_synthetic_snapshot(tmp_path)
    fac = _make_synthetic_factors(snap, seed=5, dim=4)

    pops1 = build_pair_populations(snap, fac.item_indices, m_per_d=2, m_per_user=2, seed_matched_d=101, seed_uniform_rb=102)
    pops2 = build_pair_populations(snap, fac.item_indices, m_per_d=2, m_per_user=2, seed_matched_d=101, seed_uniform_rb=102)

    # Reproducibility
    for k in ("A", "B", "C_matched_D", "C_uniform", "D", "E"):
        assert np.array_equal(pops1[k]["user_idx"], pops2[k]["user_idx"])
        assert np.array_equal(pops1[k]["item_idx"], pops2[k]["item_idx"])

    # Factorless item 28 was a target for u01 -> excluded from D_val_pos_factor_backed!
    assert pops1["counts"]["D_excluded"] == 1
    assert pops1["counts"]["A_excluded"] == 0

    # Disjointness of A, B, C, D, E
    n_i = snap.history.num_items
    keys = {}
    for name in ("A", "B", "C_matched_D", "C_uniform", "D", "E"):
        k_arr = pops1[name]["user_idx"].astype(np.int64) * n_i + pops1[name]["item_idx"].astype(np.int64)
        keys[name] = set(k_arr.tolist())
    assert keys["A"].isdisjoint(keys["B"])
    assert keys["A"].isdisjoint(keys["D"])
    assert keys["A"].isdisjoint(keys["E"])
    assert keys["D"].isdisjoint(keys["E"])
    assert (keys["A"] | keys["B"]).isdisjoint(keys["C_matched_D"])
    assert (keys["A"] | keys["B"]).isdisjoint(keys["C_uniform"])

    # Popularity matching: within-user, avoids S_u and E_u, same tier, reproducible
    pm1 = build_popularity_matched_controls(snap, fac.item_indices, pops1["D"]["user_idx"], pops1["D"]["item_idx"], rel_tol=0.10, seed=103)
    pm2 = build_popularity_matched_controls(snap, fac.item_indices, pops1["D"]["user_idx"], pops1["D"]["item_idx"], rel_tol=0.10, seed=103)
    assert np.array_equal(pm1["control_item_idx"], pm2["control_item_idx"])
    assert pm1["matching_quality"]["exact_tier_match_rate"] == 1.0

    # Check every matched control is unseen in history and not in validation warm pairs
    ctrl_keys = set((pm1["user_idx"].astype(np.int64) * n_i + pm1["control_item_idx"].astype(np.int64)).tolist())
    val_keys = set((snap.warm_rating_user_idx.astype(np.int64) * n_i + snap.warm_rating_item_idx.astype(np.int64)).tolist())
    assert ctrl_keys.isdisjoint(keys["A"] | keys["B"])
    assert ctrl_keys.isdisjoint(val_keys)
    assert set(pm1["control_item_idx"].tolist()).issubset(set(fac.item_indices.tolist()))


def test_auc_bootstrap_and_anova_identities(tmp_path):
    # Exact tie-aware AUC check
    pos = np.array([0.9, 0.5, 0.1])
    neg = np.array([0.8, 0.5, 0.0])
    # Pairs: (0.9>{0.8,0.5,0}) = 3; (0.5 vs {0.8,0.5,0}) = 1.5; (0.1 vs {0.8,0.5,0}) = 1 => 5.5/9
    assert abs(roc_auc_from_scores(pos, neg) - (5.5 / 9.0)) < 1e-12

    # Bootstrap reproducibility
    d = np.array([0.0, 0.2, -0.1, 0.05, 0.0], dtype=np.float64)
    b1 = paired_bootstrap_ci(d, n_boot=50, seed=20261204)
    b2 = paired_bootstrap_ci(d, n_boot=50, seed=20261204)
    assert b1 == b2

    # ANOVA identity check on tiny synthetic snapshot (need >=2 users in a bin so use all_bins)
    cutoff = 1_388_534_400
    h_ts, e_ts = cutoff - 86_400, cutoff + 86_400
    rows_h = [{"user_id": "ua", "item_id": f"i{j:02d}", "rating": 5.0, "unix_timestamp": h_ts} for j in range(15)]
    rows_e = []
    for k in range(4):
        uid = f"u{k}"
        rows_h.append({"user_id": uid, "item_id": f"i{k:02d}", "rating": 5.0, "unix_timestamp": h_ts})
        rows_e.append({"user_id": uid, "item_id": "i10", "rating": 5.0, "unix_timestamp": e_ts})
    build_snapshot("dev_train_to_val", pd.DataFrame(rows_h), pd.DataFrame(rows_e), cutoff, tmp_path / "an_snap")
    snap = load_evaluation_snapshot(tmp_path / "an_snap")
    fac = _make_synthetic_factors(snap, seed=19, dim=4)
    shuf, _ = permute_user_factors_within_bins(fac, snap.cohorts["rule_b"], snap.history, seed=42)
    res = two_way_anova_grid(fac, shuf, snap.history, snap.cohorts["rule_b"], n_users=4, n_items=10, seed=104)
    assert res["orig_anova"]["anova_identity_rel_err"] < 1e-12
    assert abs(
        res["orig_anova"]["share_user_main"]
        + res["orig_anova"]["share_item_main"]
        + res["orig_anova"]["share_interaction"]
        - 1.0
    ) < 1e-12
    c = pearson_and_spearman(np.array([1.0, 2.0, 3.0]), np.array([1.0, 4.0, 9.0]))
    assert abs(c["spearman_rho"] - 1.0) < 1e-12
