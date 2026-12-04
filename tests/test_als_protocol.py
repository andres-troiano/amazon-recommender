"""M2a: protocol ALS training input, parameter propagation, factor export and evaluation integration.

Host tests use only NumPy/pandas (plus the shared `tiny_snapshot` fixture). Tests using the
`spark` fixture need a JVM and run in the Docker environment (skipped on the host).
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.evaluation.als_benchmark import (
    ALS_SUMMARY_FAMILY,
    evaluate_benchmark,
    grid_boundary_flags,
    load_baseline_references,
    select_best,
    summarize_benchmark,
    verify_against_float64,
)
from src.evaluation.baseline_benchmark import run_validation_baselines
from src.evaluation.metrics import EvaluationInputError, evaluate_ranking
from src.evaluation.reporting import evaluate_rating_boundary, load_benchmark_runs
from src.evaluation.scoring import FactorArtifacts, ModelValidationError, recommend_cohort, score_pairs, validate_factors
from src.models import als_protocol as ap
from src.models.als_protocol import (
    FAMILY_EXPLICIT,
    FAMILY_IMPLICIT,
    AlsConfig,
    check_factor_coverage,
    expected_factor_coverage,
    factors_from_frames,
    load_factors,
    normal_equation_check,
    read_training_arrays,
    save_factors_once,
    validate_training_input,
)

SID = "dev_train_to_val"


# ---------------------------------------------------------------------------------------
# Declared search space and configuration semantics
# ---------------------------------------------------------------------------------------
def test_declared_grid_is_exactly_the_approved_search_space():
    grid = ap.declared_grid()
    ex = [c for c in grid if c.family == FAMILY_EXPLICIT]
    im = [c for c in grid if c.family == FAMILY_IMPLICIT]
    assert (len(ex), len(im), len(grid)) == (6, 8, 14)
    assert {(c.rank, c.reg_param) for c in ex} == {(r, g) for r in (32, 64) for g in (0.05, 0.20, 0.80)}
    assert {(c.rank, c.reg_param, c.alpha) for c in im} == {(r, g, a) for r in (32, 64) for g in (0.05, 0.20) for a in (10.0, 40.0)}
    assert all(c.alpha is None for c in ex)  # alpha is inactive (never presented as tuned) for explicit
    assert all(c.max_iter == 10 and c.seed == 42 for c in grid)
    ids = [c.config_id for c in grid]
    assert len(set(ids)) == len(ids)
    assert set(ap.PILOT_CONFIG_IDS) <= set(ids) and len(ap.PILOT_CONFIG_IDS) == 2
    d1, d2 = ap.grid_declaration(), ap.grid_declaration()
    assert d1["declaration_sha256"] == d2["declaration_sha256"] and d1["total_configurations"] == 14
    assert d1["fixed_settings"]["nonnegative"] is False  # unconstrained factors


def test_config_validation_rejects_inconsistent_alpha_and_nonpositive_values():
    with pytest.raises(ValueError):
        AlsConfig(FAMILY_EXPLICIT, 32, 0.1, 10.0)
    with pytest.raises(ValueError):
        AlsConfig(FAMILY_IMPLICIT, 32, 0.1, None)
    with pytest.raises(ValueError):
        AlsConfig(FAMILY_EXPLICIT, 0, 0.1, None)
    with pytest.raises(KeyError):
        ap.config_by_id("als_explicit_r128_reg0.1")  # outside the declared grid: the grid cannot be expanded


def test_config_id_encodes_non_default_iteration_count_and_keeps_m2a_ids(tmp_path):
    base = AlsConfig(FAMILY_IMPLICIT, 64, 1.0, 40.0)
    assert base.config_id == "als_implicit_r64_reg1_a40"  # maxIter == 10: same id scheme as M2a
    long = replace(base, max_iter=30)
    assert long.config_id == "als_implicit_r64_reg1_a40_it30" and long.config_id != base.config_id
    assert long.to_dict()["max_iter"] == 30
    assert all("_it" not in c.config_id for c in ap.declared_grid())  # every M2a id is unchanged
    # explicit configs and the closed M2a grid are mutually exclusive in run_training
    with pytest.raises(ValueError, match="either explicit"):
        ap.run_training(tmp_path, tmp_path, "X", ["als_implicit_r64_reg0.05_a40"], configs=[base])


def test_only_the_development_snapshot_is_accepted():
    with pytest.raises(ValueError, match="Development snapshot"):
        ap.assert_dev_snapshot("final_trainval_to_test")


def test_final_snapshot_training_requires_explicit_opt_in_and_nothing_else_is_opened():
    final = ap.FINAL_SNAPSHOT_ID
    assert final == "final_trainval_to_test"
    ap.assert_training_snapshot(SID)  # Development: always allowed
    ap.assert_training_snapshot(SID, allow_final=True)
    ap.assert_training_snapshot(final, allow_final=True)  # M2b refit: explicit opt-in
    with pytest.raises(ValueError, match="Development snapshot"):
        ap.assert_training_snapshot(final)  # default stays Development-only (M2a behaviour)
    for bogus in ("dev", "final", "protocol_v2", ""):
        with pytest.raises(ValueError, match="Development snapshot"):
            ap.assert_training_snapshot(bogus, allow_final=True)  # the opt-in admits exactly one extra snapshot
    with pytest.raises(ValueError, match="Development snapshot"):
        ap.run_training(Path("."), Path("."), "X", ["als_implicit_r64_reg0.05_a40"], snapshot_id=final)


def test_factor_export_for_the_final_snapshot_needs_the_opt_in_and_keeps_all_validation(tiny_snapshot):
    h = tiny_snapshot.history
    ids_u, ids_i = np.arange(h.num_users), np.arange(h.num_items)
    uf, vf = np.ones((h.num_users, 3), np.float32), np.ones((h.num_items, 3), np.float32)
    final = ap.FINAL_SNAPSHOT_ID
    with pytest.raises(ValueError, match="Development snapshot"):
        factors_from_frames(ids_u, uf, ids_i, vf, h, final)
    art = factors_from_frames(ids_u, uf, ids_i, vf, h, final, allow_final=True)
    assert art.snapshot_id == final and art.mapping_version == h.mapping_version
    # the integrity checks are unchanged under the opt-in
    with pytest.raises(ModelValidationError, match="duplicate"):
        factors_from_frames(np.array([0, 0, 1, 2, 3]), uf[:5], ids_i, vf, h, final, allow_final=True)
    nan = uf.copy(); nan[1, 0] = np.nan
    with pytest.raises(ModelValidationError, match="non-finite"):
        factors_from_frames(ids_u, nan, ids_i, vf, h, final, allow_final=True)
    # factors labelled with the Final snapshot are rejected by the engine for any other snapshot
    with pytest.raises(ModelValidationError, match="snapshot_id"):
        validate_factors(art, h, SID)


# ---------------------------------------------------------------------------------------
# Training input semantics (history artifacts only)
# ---------------------------------------------------------------------------------------
def test_explicit_training_input_is_all_raw_historical_ratings(tiny_snapshot):
    h = tiny_snapshot.history
    s = validate_training_input(h, FAMILY_EXPLICIT)
    assert s["num_rows"] == h.manifest["num_interactions"] == 12 + 2 + 2 + 10 + 1
    assert s["num_low_rating_rows_included"] == 3  # u1:i01 2*, u2:i05 1*, u4:i00 2*
    assert s["rating_counts"]["1"] == 1 and s["rating_counts"]["2"] == 2
    arr = read_training_arrays(h, FAMILY_EXPLICIT)
    assert set(np.unique(arr["value"])) <= {1.0, 2.0, 3.0, 4.0, 5.0}


def test_implicit_training_input_is_positives_only_with_unit_strength(tiny_snapshot):
    h = tiny_snapshot.history
    s = validate_training_input(h, FAMILY_IMPLICIT)
    assert s["num_rows"] == h.manifest["num_positive_interactions"] == 12 + 1 + 1 + 10
    assert s["value_min"] == s["value_max"] == 1.0 and s["num_low_rating_rows_included"] == 0
    arr = read_training_arrays(h, FAMILY_IMPLICIT)
    pairs = set(zip(arr["user_idx"].tolist(), arr["item_idx"].tolist()))
    uid = {u: i for i, u in enumerate(h.user_ids.tolist())}
    iid = {i: n for n, i in enumerate(h.item_ids.tolist())}
    assert (uid["u1"], iid["i01"]) not in pairs  # 2-star review is not a positive preference
    assert (uid["u2"], iid["i05"]) not in pairs  # 1-star
    assert uid["u4"] not in arr["user_idx"]  # zero-positive user: no implicit training rows
    # ... yet all historical interactions remain in the seen-item mask
    assert h.seen_indptr[uid["u4"] + 1] - h.seen_indptr[uid["u4"]] == 1


def test_training_input_never_contains_evaluation_targets(tiny_snapshot):
    h = tiny_snapshot.history
    uid = {u: i for i, u in enumerate(h.user_ids.tolist())}
    iid = {i: n for n, i in enumerate(h.item_ids.tolist())}
    for fam in (FAMILY_EXPLICIT, FAMILY_IMPLICIT):
        a = read_training_arrays(h, fam)
        pairs = set(zip(a["user_idx"].tolist(), a["item_idx"].tolist()))
        for u, i in (("u1", "i02"), ("u1", "i03"), ("u2", "i06"), ("u3", "i10"), ("u4", "i07")):  # future targets
            assert (uid[u], iid[i]) not in pairs
        assert "zcold1" not in set(h.user_ids.tolist())  # cold users are outside the mapping
    ts = pq.read_table(h.history_positives_path, columns=["unix_timestamp"]).column(0).to_numpy()
    assert int(ts.max()) < h.cutoff_unix


def test_tampered_training_inputs_are_rejected(tiny_snapshot, tmp_path):
    h = tiny_snapshot.history
    t = pq.read_table(h.history_positives_path)
    # (a) a low-rating pair injected as a positive
    uid = {u: i for i, u in enumerate(h.user_ids.tolist())}
    iid = {i: n for n, i in enumerate(h.item_ids.tolist())}
    rows = {c: t.column(c).to_pylist() for c in t.column_names}
    rows["user_idx"].append(uid["u1"]); rows["item_idx"].append(iid["i01"])
    rows["unix_timestamp"].append(rows["unix_timestamp"][0]); rows["weight"].append(1.0)
    bad = tmp_path / "bad_pos.parquet"
    pq.write_table(pa.table({k: pa.array(v, type=t.schema.field(k).type) for k, v in rows.items()}), bad)
    with pytest.raises(ModelValidationError):
        validate_training_input(replace(h, history_positives_path=bad), FAMILY_IMPLICIT)
    # (b) a confidence weight other than 1.0
    w = np.ones(t.num_rows, dtype=np.float32)
    w[0] = 2.0
    bad2 = tmp_path / "bad_w.parquet"
    pq.write_table(t.set_column(t.column_names.index("weight"), "weight", pa.array(w, type=pa.float32())), bad2)
    with pytest.raises(ModelValidationError, match="1.0"):
        validate_training_input(replace(h, history_positives_path=bad2), FAMILY_IMPLICIT)
    # (c) centered/altered explicit ratings
    f = pq.read_table(h.history_interactions_path)
    r = f.column("rating").to_numpy() - 0.5
    bad3 = tmp_path / "bad_r.parquet"
    pq.write_table(f.set_column(f.column_names.index("rating"), "rating", pa.array(r, type=pa.float64())), bad3)
    with pytest.raises(ModelValidationError):
        validate_training_input(replace(h, history_interactions_path=bad3), FAMILY_EXPLICIT)


# ---------------------------------------------------------------------------------------
# Factor export alignment and validation
# ---------------------------------------------------------------------------------------
def _factors(snapshot, dim=3, seed=0, drop_users=(), shuffle=True, noncontiguous_ids=None):
    h = snapshot.history
    rng = np.random.default_rng(seed)
    uids = np.array([u for u in range(h.num_users) if u not in set(drop_users)], dtype=np.int64)
    iids = np.arange(h.num_items, dtype=np.int64)
    uf = rng.normal(size=(uids.size, dim)).astype(np.float32)
    vf = rng.normal(size=(iids.size, dim)).astype(np.float32)
    if shuffle:
        pu, pi = rng.permutation(uids.size), rng.permutation(iids.size)
        uids, uf, iids, vf = uids[pu], uf[pu], iids[pi], vf[pi]
    return factors_from_frames(uids, uf, iids, vf, h, snapshot.snapshot_id)


def test_export_uses_spark_ids_not_row_order_and_roundtrips(tiny_snapshot, tmp_path):
    h = tiny_snapshot.history
    rng = np.random.default_rng(5)
    uids, iids = np.arange(h.num_users), np.arange(h.num_items)
    uf, vf = rng.normal(size=(uids.size, 3)).astype(np.float32), rng.normal(size=(iids.size, 3)).astype(np.float32)
    pu, pi = rng.permutation(uids.size), rng.permutation(iids.size)
    base = factors_from_frames(uids, uf, iids, vf, h, SID)
    shuf = factors_from_frames(uids[pu], uf[pu], iids[pi], vf[pi], h, SID)
    assert not np.array_equal(base.user_indices, shuf.user_indices)  # Spark may return rows in any order
    # the same id -> factor mapping gives identical recommendations whatever the row order
    ra = recommend_cohort(h, SID, tiny_snapshot.cohorts["rule_a"], validate_factors(base, h, SID), "m")
    rs = recommend_cohort(h, SID, tiny_snapshot.cohorts["rule_a"], validate_factors(shuf, h, SID), "m")
    assert np.array_equal(ra.items, rs.items)
    path = tmp_path / "f.npz"
    digest = save_factors_once(shuf, path)
    back = load_factors(path, digest)
    assert np.array_equal(back.user_indices, shuf.user_indices) and np.array_equal(back.item_factors, shuf.item_factors)
    assert back.snapshot_id == SID and back.mapping_version == h.mapping_version
    with pytest.raises(FileExistsError):
        save_factors_once(shuf, path)  # non-overwriting
    with pytest.raises(ModelValidationError, match="digest"):
        load_factors(path, "0" * 64)


def test_export_validation_rejects_corrupt_or_incompatible_factors(tiny_snapshot):
    h = tiny_snapshot.history
    ok_u, ok_i = np.arange(h.num_users), np.arange(h.num_items)
    uf, vf = np.ones((h.num_users, 3), np.float32), np.ones((h.num_items, 3), np.float32)

    def build(u=ok_u, f=uf, i=ok_i, g=vf, hist=h, sid=SID):
        return factors_from_frames(u, f, i, g, hist, sid)

    build()  # sanity
    with pytest.raises(ModelValidationError, match="duplicate"):
        build(u=np.array([0, 0, 1, 2, 3]))
    with pytest.raises(ModelValidationError, match="out of range"):
        build(i=ok_i + h.num_items)
    nan = uf.copy(); nan[1, 0] = np.nan
    with pytest.raises(ModelValidationError, match="non-finite"):
        build(f=nan)
    with pytest.raises(ModelValidationError, match="dimension"):
        build(g=np.ones((h.num_items, 4), np.float32))
    with pytest.raises(ModelValidationError, match="rows"):
        build(f=uf[:-1])
    with pytest.raises(ValueError, match="Development snapshot"):
        build(sid="final_trainval_to_test")


def test_incompatible_mapping_or_snapshot_is_rejected_by_the_engine(tiny_snapshot):
    h = tiny_snapshot.history
    good = _factors(tiny_snapshot)
    wrong_map = replace(good, mapping_version="0" * 64)
    with pytest.raises(ModelValidationError, match="mapping"):
        validate_factors(wrong_map, h, SID)
    wrong_snap = replace(good, snapshot_id="final_trainval_to_test")
    with pytest.raises(ModelValidationError, match="snapshot_id"):
        validate_factors(wrong_snap, h, SID)


def test_factor_coverage_must_equal_training_population(tiny_snapshot):
    h = tiny_snapshot.history
    arr = read_training_arrays(h, FAMILY_IMPLICIT)
    exp = expected_factor_coverage(h, arr)
    assert exp["users_in_training"] == 4 and exp["users_in_history"] == 5  # u4 has no positive -> no factor
    # exact coverage passes; a factor for the zero-positive user (invented) or a missing one is rejected
    uids = np.unique(arr["user_idx"]); iids = np.unique(arr["item_idx"])
    ok = factors_from_frames(uids, np.ones((uids.size, 2), np.float32), iids, np.ones((iids.size, 2), np.float32), h, SID)
    assert check_factor_coverage(ok, exp)["user_factor_coverage"] == pytest.approx(0.8)
    extra = factors_from_frames(np.arange(5), np.ones((5, 2), np.float32), iids, np.ones((iids.size, 2), np.float32), h, SID)
    with pytest.raises(ModelValidationError, match="training input"):
        check_factor_coverage(extra, exp)
    short = factors_from_frames(uids[:-1], np.ones((uids.size - 1, 2), np.float32), iids, np.ones((iids.size, 2), np.float32), h, SID)
    with pytest.raises(ModelValidationError, match="training input"):
        check_factor_coverage(short, exp)


# ---------------------------------------------------------------------------------------
# Integration with the exact evaluation engine and the rating boundary
# ---------------------------------------------------------------------------------------
def test_factors_flow_through_the_ranking_engine_with_missing_user_fallback(tiny_snapshot):
    h = tiny_snapshot.history
    uid = {u: i for i, u in enumerate(h.user_ids.tolist())}
    f = _factors(tiny_snapshot, drop_users=(uid["u4"],))  # u4 (Rule A only) has no factor
    v = validate_factors(f, h, SID)
    rec_a = recommend_cohort(h, SID, tiny_snapshot.cohorts["rule_a"], v, "als_test")
    res = evaluate_ranking(tiny_snapshot, rec_a)
    assert res["support"]["num_users"] == 4 and res["fallback"]["users_without_factor"] == 1
    # every metric finite, floating-point check against an independent float64 evaluation
    chk = verify_against_float64(tiny_snapshot, f, rec_a, n_users=10)
    assert chk["num_mismatches_not_explained_by_float32_rounding"] == 0


def test_explicit_rating_predictions_are_aligned_and_missing_factors_rejected(tiny_snapshot):
    h = tiny_snapshot.history
    f = _factors(tiny_snapshot)
    v = validate_factors(f, h, SID)
    u, i = tiny_snapshot.warm_rating_user_idx, tiny_snapshot.warm_rating_item_idx
    preds = score_pairs(v, u, i)
    assert np.isfinite(preds).all() and preds.shape == tiny_snapshot.warm_rating_true.shape
    m = evaluate_rating_boundary(tiny_snapshot, preds, u, i)
    assert m["num_pairs"] == u.size and m["missing_predictions_count"] == 0
    # scores can be unbounded (no ranking clipping) but ratings are clipped for RMSE
    big = preds * 1000.0
    mb = evaluate_rating_boundary(tiny_snapshot, big, u, i)
    assert mb["clipped_prediction_fraction"] > 0 and mb["rmse"] <= 4.0 + 1e-9 and mb["rmse_unclipped"] > mb["rmse"]
    # explicit pair indices are mandatory and must be exactly the warm pairs
    with pytest.raises(EvaluationInputError):
        evaluate_rating_boundary(tiny_snapshot, preds, None, None)
    with pytest.raises(EvaluationInputError):
        evaluate_rating_boundary(tiny_snapshot, preds, u[::-1].copy(), i[::-1].copy())
    # a user without factor produces NaN scores which are rejected, never dropped
    f2 = _factors(tiny_snapshot, drop_users=(int(u[0]),))
    p2 = score_pairs(validate_factors(f2, h, SID), u, i)
    assert np.isnan(p2).any()
    with pytest.raises(EvaluationInputError, match="missing or non-finite"):
        evaluate_rating_boundary(tiny_snapshot, p2, u, i)


# ---------------------------------------------------------------------------------------
# Normal-equation (Spark ALS-WR semantics) checker
# ---------------------------------------------------------------------------------------
def _solve_users(train, item_f, reg, weighted, implicit=False, alpha=0.0):
    rank = item_f.shape[1]
    out = {}
    gram = item_f.T @ item_f
    for u in np.unique(train["user_idx"]):
        m = train["user_idx"] == u
        y = item_f[train["item_idx"][m]]
        n = int(m.sum())
        c1 = alpha * np.abs(train["value"][m])
        if implicit:
            a = gram + (y * c1[:, None]).T @ y
            b = ((1 + c1)[:, None] * y).sum(0)
        else:
            a = y.T @ y
            b = (train["value"][m][:, None] * y).sum(0)
        out[int(u)] = np.linalg.solve(a + reg * (n if weighted else 1.0) * np.eye(rank), b)
    return out


@pytest.mark.parametrize("family,alpha", [(FAMILY_EXPLICIT, None), (FAMILY_IMPLICIT, 10.0)])
def test_normal_equation_check_discriminates_weighted_lambda(tiny_snapshot, family, alpha):
    h = tiny_snapshot.history
    train = read_training_arrays(h, family)
    cfg = AlsConfig(family, 3, 0.3, alpha)
    rng = np.random.default_rng(1)
    vf = rng.normal(size=(h.num_items, 3))
    for weighted, expect in ((True, True), (False, False)):
        sol = _solve_users(train, vf, cfg.reg_param, weighted, cfg.implicit_prefs, alpha or 0.0)
        uids = np.array(sorted(sol)); uf = np.stack([sol[u] for u in uids])
        art = factors_from_frames(uids, uf.astype(np.float32), np.arange(h.num_items), vf.astype(np.float32), h, SID)
        res = normal_equation_check(art, cfg, train, h, n_users=50)
        if expect:
            assert res["relative_residual_weighted_lambda_max"] < 1e-5 and res["weighted_lambda_semantics_confirmed"]
        else:
            assert res["relative_residual_weighted_lambda_max"] > 1e-3 and not res["weighted_lambda_semantics_confirmed"]


# ---------------------------------------------------------------------------------------
# Stage 2 end-to-end on the tiny snapshot (smoke labelled; no Spark)
# ---------------------------------------------------------------------------------------
def _fake_train_dir(snapshot, factors_root, benchmark_id, cfg, factors, status="ok", mapping=None):
    d = factors_root / SID / benchmark_id / cfg.config_id
    d.mkdir(parents=True)
    if status != "ok":
        (d / "train_manifest.json").write_text(json.dumps({
            "status": "failed", "benchmark_id": benchmark_id, "config": cfg.to_dict(), "snapshot_id": SID,
            "failure": {"type": "MemoryError", "message": "synthetic failure"}}))
        return d
    digest = save_factors_once(factors, d / "factors.npz")
    (d / "train_manifest.json").write_text(json.dumps({
        "status": "ok", "benchmark_id": benchmark_id, "config": cfg.to_dict(), "snapshot_id": SID,
        "mapping_version": mapping or snapshot.history.mapping_version, "dataset_fingerprint": None,
        "fixed_settings": ap.FIXED_ALS_SETTINGS, "validation": {"train_fit": {"train_rmse_clipped": 0.5}},
        "timings_sec": {"fit": 1.0, "export": 0.1, "total": 2.0}, "artifact": {"factors_file": "factors.npz", "factors_sha256": digest},
    }))
    return d


def test_stage2_end_to_end_smoke_selection_failures_and_rejections(tiny_snapshot, tmp_path):
    runs, froot = tmp_path / "runs", tmp_path / "factors"
    base = run_validation_baselines(tiny_snapshot, runs, smoke=True, log_to_mlflow=False)
    summary_id = Path(base["summary_dir"]).name
    bid = "SMOKE_TEST_BENCH"
    grid = [AlsConfig(FAMILY_EXPLICIT, 32, 0.05, None), AlsConfig(FAMILY_EXPLICIT, 64, 0.05, None),
            AlsConfig(FAMILY_IMPLICIT, 32, 0.05, 10.0), AlsConfig(FAMILY_IMPLICIT, 64, 0.05, 10.0)]
    f1, f2 = _factors(tiny_snapshot, seed=1), _factors(tiny_snapshot, seed=2)
    h = tiny_snapshot.history
    uid = {u: i for i, u in enumerate(h.user_ids.tolist())}
    fi = _factors(tiny_snapshot, seed=3, drop_users=(uid["u4"],))  # implicit: no factor for the zero-positive user
    _fake_train_dir(tiny_snapshot, froot, bid, grid[0], f1)
    _fake_train_dir(tiny_snapshot, froot, bid, grid[1], f2)
    _fake_train_dir(tiny_snapshot, froot, bid, grid[2], fi)
    _fake_train_dir(tiny_snapshot, froot, bid, grid[3], None, status="failed")

    out = evaluate_benchmark(tiny_snapshot, runs, froot, bid, [c.config_id for c in grid], smoke=True,
                             log_to_mlflow=False, baseline_summary_id=summary_id)
    assert [r["status"] for r in out["results"]] == ["ok", "ok", "ok", "failed"]
    assert set(out["cold_checks"]) == {FAMILY_EXPLICIT, FAMILY_IMPLICIT}  # verified once per family, not per config
    assert all(c["all_slots_are_user_fallback"] for c in out["cold_checks"].values())

    r0 = out["results"][0]
    rb = r0["ranking"]["cohorts"]["rule_b"]
    assert r0["ranking"]["cohorts"]["rule_a"]["support"]["num_users"] == 4 and rb["support"]["num_users"] == 3
    assert r0["rating"]["metrics"]["num_pairs"] == tiny_snapshot.warm_rating_true.size
    assert r0["rating"]["metrics"]["missing_predictions_count"] == 0
    assert "vs_global_mean" in r0["rating"]["comparison"] and "vs_user_item_bias" in r0["rating"]["comparison"]
    assert out["results"][2]["rating"] is None  # implicit scores are never evaluated as ratings
    assert out["results"][2]["ranking"]["cohorts"]["rule_a"]["fallback"]["users_without_factor"] == 1

    # evaluating the same configuration twice in a benchmark id is refused (non-overwriting, no duplicates)
    with pytest.raises(FileExistsError):
        evaluate_benchmark(tiny_snapshot, runs, froot, bid, [grid[0].config_id], smoke=True, log_to_mlflow=False,
                           baseline_summary_id=summary_id)

    refs = load_baseline_references(runs, SID, summary_id, check_frozen_values=False)
    s = summarize_benchmark(tiny_snapshot, runs, froot, bid, refs, run_type="smoke_test", log_to_mlflow=False, grid=grid)
    sel = s["selection"]
    assert sel["ranking_by_family"][FAMILY_EXPLICIT]["config_id"] in {grid[0].config_id, grid[1].config_id}
    assert sel["explicit_rating"]["config_id"] in {grid[0].config_id, grid[1].config_id}
    assert FAMILY_IMPLICIT in sel["ranking_by_family"]
    statuses = {e["config_id"]: e["status"] for e in s["ledger"]}
    assert statuses[grid[3].config_id] == "failed"  # failures stay in the consolidated ledger
    assert load_benchmark_runs(runs) == []  # smoke runs never appear as benchmark runs

    # incompatible mapping in the training manifest is rejected
    bad = "SMOKE_BAD_MAPPING"
    _fake_train_dir(tiny_snapshot, froot, bad, grid[0], f1, mapping="f" * 64)
    with pytest.raises(ModelValidationError, match="mapping"):
        evaluate_benchmark(tiny_snapshot, runs, froot, bad, [grid[0].config_id], smoke=True, log_to_mlflow=False,
                           baseline_summary_id=summary_id)


def test_selection_ties_prefer_lower_rank_then_declared_order():
    grid = [AlsConfig(FAMILY_EXPLICIT, 64, 0.05, None), AlsConfig(FAMILY_EXPLICIT, 32, 0.2, None), AlsConfig(FAMILY_EXPLICIT, 32, 0.8, None)]
    order = {c.config_id: i for i, c in enumerate(grid)}
    entries = [{"status": "ok", "config_id": c.config_id, "config": c.to_dict(), "v": 0.5} for c in grid]
    assert select_best(entries, lambda e: e["v"], True, order)["config_id"] == grid[1].config_id  # rank 32, earlier
    entries[2]["v"] = 0.6
    assert select_best(entries, lambda e: e["v"], True, order)["config_id"] == grid[2].config_id
    assert select_best(entries, lambda e: e["v"], False, order)["config_id"] == grid[1].config_id
    entries[0]["status"] = "failed"
    assert select_best([entries[0]], lambda e: 0.0, True, order) is None
    flags = grid_boundary_flags(grid[1].to_dict(), FAMILY_EXPLICIT)
    assert flags["rank"]["at_boundary"] and flags["rank"]["two_valued_dimension"] and not flags["regParam"]["at_boundary"]


# ---------------------------------------------------------------------------------------
# Spark-dependent tests (Docker)
# ---------------------------------------------------------------------------------------
@pytest.mark.spark
def test_spark_training_frames_follow_family_semantics(spark, tiny_snapshot):
    h = tiny_snapshot.history
    ex = ap.load_training_frame(spark, h, FAMILY_EXPLICIT).toPandas()
    im = ap.load_training_frame(spark, h, FAMILY_IMPLICIT).toPandas()
    assert len(ex) == h.manifest["num_interactions"] and len(im) == h.manifest["num_positive_interactions"]
    assert sorted(ex["rating"].unique().tolist()) == [1.0, 2.0, 4.0, 5.0]  # raw, low ratings kept
    assert im["rating"].tolist() == [1.0] * len(im)  # binary strength 1.0
    assert str(ex["user_idx"].dtype) == "int32" and str(ex["rating"].dtype) == "float32"


@pytest.mark.spark
@pytest.mark.parametrize("family,alpha", [(FAMILY_EXPLICIT, None), (FAMILY_IMPLICIT, 7.0)])
def test_spark_parameters_are_propagated_and_read_back(spark, tiny_snapshot, family, alpha):
    cfg = AlsConfig(family, 3, 0.37, alpha, max_iter=4, seed=42)
    est = ap.build_als(cfg)
    eff = ap.read_back_params(est)
    ap.assert_params_respected(cfg, eff)
    assert eff["rank"] == 3 and eff["regParam"] == pytest.approx(0.37) and eff["maxIter"] == 4
    assert eff["implicitPrefs"] is (family == FAMILY_IMPLICIT) and eff["nonnegative"] is False
    if alpha:
        assert eff["alpha"] == pytest.approx(7.0)
    model = est.fit(ap.load_training_frame(spark, tiny_snapshot.history, family))
    eff_m = ap.read_back_params(model)
    ap.assert_params_respected(cfg, eff_m)  # values reach the JVM estimator that produced the model
    assert int(model.rank) == 3
    with pytest.raises(ModelValidationError):
        ap.assert_params_respected(replace(cfg, reg_param=0.5), eff_m)


@pytest.mark.spark
@pytest.mark.parametrize("family,alpha", [(FAMILY_EXPLICIT, None), (FAMILY_IMPLICIT, 10.0)])
def test_spark_train_export_verify_and_evaluate(spark, tiny_snapshot, tmp_path, family, alpha):
    h = tiny_snapshot.history
    cfg = AlsConfig(family, 3, 0.1, alpha, max_iter=5)
    m = ap.train_and_export_one(spark, cfg, h, SID, "SMOKE_SPARK", tmp_path / "factors")
    assert m["status"] == "ok" and m["trained_on"].startswith("history artifacts only")
    assert m["effective_spark_params"]["rank"] == 3
    cov = m["factor_coverage"]
    assert cov["users_in_training"] == (5 if family == FAMILY_EXPLICIT else 4)  # implicit: zero-positive user has no factor
    assert cov["items_in_training"] == 12
    assert m["validation"]["spark_prediction_agreement"]["max_abs_diff"] < 1e-3
    assert m["validation"]["normal_equation_check"]["relative_residual_weighted_lambda_max"] < 1e-3
    assert m["validation"]["artifact_round_trip_exact"]
    assert (tmp_path / "factors" / SID / "SMOKE_SPARK" / cfg.config_id / "train_manifest.json").exists()
    # the exported artifact feeds the NumPy engine unchanged
    f = load_factors(tmp_path / "factors" / SID / "SMOKE_SPARK" / cfg.config_id / "factors.npz", m["artifact"]["factors_sha256"])
    v = validate_factors(f, h, SID)
    assert v.dim == 3
    res = evaluate_ranking(tiny_snapshot, recommend_cohort(h, SID, tiny_snapshot.cohorts["rule_a"], v, cfg.config_id))
    assert res["support"]["num_users"] == 4
    # a configuration directory is never reused
    with pytest.raises(FileExistsError):
        ap.train_and_export_one(spark, cfg, h, SID, "SMOKE_SPARK", tmp_path / "factors")


@pytest.mark.spark
def test_spark_training_refuses_non_development_snapshot(spark, tiny_snapshot, tmp_path):
    cfg = AlsConfig(FAMILY_EXPLICIT, 3, 0.1, None, max_iter=2)
    with pytest.raises(ValueError, match="Development snapshot"):
        ap.train_and_export_one(spark, cfg, tiny_snapshot.history, "final_trainval_to_test", "x", tmp_path)
