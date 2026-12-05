"""Focused tests for MovieLens 1M integration, isolation, and pilot compatibility.

Covers:
1. MovieLens `.dat` parsing and canonical data contract (rejecting malformed lines, duplicates, invalid fields).
2. Configurable temporal cutoffs and frozen `ml1m_g1` boundaries.
3. Dataset and snapshot isolation (preventing cross-dataset mixing and accidental writes to Electronics namespaces).
4. History-only fitting and evaluation leakage prevention.
5. Artifact and mapping compatibility across snapshots/datasets.
6. Reused candidate, seen-mask, tie-break, ranking-baseline, and ALS evaluation semantics.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from src.etl.protocol_data import (
    DEFAULT_DATASET_ID,
    DEFAULT_SPLIT_ID,
    ML1M_DATASET_ID,
    ML1M_SPLIT_ID,
    ML1M_T1_UNIX,
    ML1M_T2_UNIX,
    DataContractError,
    prepare_protocol_data,
)
from src.evaluation.als_benchmark import (
    assert_benchmark_namespace_isolated,
    evaluate_benchmark,
    load_baseline_references,
    summarize_benchmark,
)
from src.evaluation.baseline_benchmark import run_ranking_baselines
from src.evaluation.scoring import FactorArtifacts, ModelValidationError, validate_factors
from src.evaluation.snapshots import (
    ML1M_SNAPSHOT_SPECS,
    build_snapshot,
    build_snapshots_from_split,
    load_evaluation_snapshot,
    load_history_artifacts,
)
from src.models import als_protocol as ap
from src.models.als_protocol import (
    FAMILY_IMPLICIT,
    ML1M_DEV_SNAPSHOT_ID,
    ML1M_FINAL_SNAPSHOT_ID,
    AlsConfig,
    assert_als_namespace_isolated,
    assert_dev_snapshot,
    assert_training_snapshot,
    factors_from_frames,
)


def _write_dat(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")
    return path


def _synthetic_ml1m_dat_lines() -> list[str]:
    # Frozen MovieLens cutoffs: T1 = 975715200 (2000-12-02), T2 = 978134400 (2000-12-30)
    # Unique (user_id, item_id) pairs across the dataset (matching ML-1M raw data contract):
    # Train: u1..u5 (u1, u2 have positives; u3 has only low rating 2; u4, u5 have positives)
    # Val: u1 positive on unseen item 12; u2 positive on unseen item 12;
    #      u3 positive on unseen item 12 (Rule A but NOT Rule B); u6 positive on item 10 (cold user);
    #      u1 positive on item 99 (cold item absent from train catalog)
    # Test: u1 positive on item 13
    t_tr1 = ML1M_T1_UNIX - 20 * 86400
    t_tr2 = ML1M_T1_UNIX - 12345  # non-midnight second-level timestamp
    t_va1 = ML1M_T1_UNIX + 3601
    t_va2 = ML1M_T2_UNIX - 77
    t_te1 = ML1M_T2_UNIX + 500
    return [
        f"1::10::5::{t_tr1}",
        f"1::11::4::{t_tr2}",
        f"2::10::4::{t_tr1}",
        f"2::11::2::{t_tr2}",  # low rating: in seen mask, excluded from positives
        f"3::10::2::{t_tr1}",  # u3 has no historical positive -> Rule A only
        f"4::12::5::{t_tr1}",
        f"5::13::4::{t_tr2}",
        f"1::12::5::{t_va1}",  # Rule B target
        f"2::12::4::{t_va2}",  # Rule B target
        f"3::12::5::{t_va1}",  # Rule A target (zero historical positives)
        f"1::99::5::{t_va2}",  # cold item in val -> excluded from historical catalog
        f"6::10::4::{t_va1}",  # cold user -> cold_users cohort
        f"1::13::5::{t_te1}",
    ]


# --------------------------------------------------------------------------------------
# 1 & 2. MovieLens `.dat` parsing, canonical data contract, configurable cutoffs
# --------------------------------------------------------------------------------------
@pytest.mark.spark
def test_movielens_dat_etl_preserves_ratings_and_second_timestamps(spark, tmp_path):
    raw_dat = _write_dat(tmp_path / "ratings.dat", _synthetic_ml1m_dat_lines())
    out_dir = tmp_path / "movielens_1m"
    res = prepare_protocol_data(
        input_path=raw_dat,
        output_dir=out_dir,
        split_id=ML1M_SPLIT_ID,
        dataset_id=ML1M_DATASET_ID,
        spark=spark,
    )
    ds = res.dataset_manifest
    sp = res.split_manifest
    assert ds["dataset_id"] == ML1M_DATASET_ID
    assert ds["validation"]["total_rows"] == 13
    assert ds["validation"]["duplicate_rows"] == 0
    assert ds["validation"]["timestamp_granularity"]["all_daily_utc"] is False
    assert sp["cutoffs"]["t1_unix"] == ML1M_T1_UNIX
    assert sp["cutoffs"]["t2_unix"] == ML1M_T2_UNIX
    assert sp["conservation_verified"] is True
    assert sp["strict_chronology_verified"] is True
    assert sp["partitions"]["train"]["rows"] == 7
    assert sp["partitions"]["val"]["rows"] == 5
    assert sp["partitions"]["test"]["rows"] == 1

    # Verify build_snapshots_from_split for ml1m_g1
    built = build_snapshots_from_split(
        out_dir, split_id=ML1M_SPLIT_ID, snapshot_ids=[ML1M_DEV_SNAPSHOT_ID]
    )
    snap = load_evaluation_snapshot(built[ML1M_DEV_SNAPSHOT_ID].snapshot_dir)
    assert snap.snapshot_id == ML1M_DEV_SNAPSHOT_ID
    assert snap.history.num_users == 5
    assert snap.history.num_items == 4  # items 10, 11, 12, 13 (item 99 is val-only)
    assert snap.cohorts["rule_a"].eval_user_ids.tolist() == ["1", "2", "3"]
    assert snap.cohorts["rule_b"].eval_user_ids.tolist() == ["1", "2"]
    assert snap.cohorts["cold_users"].eval_user_ids.tolist() == ["6"]
    # User 2 saw 2 items (10 as 4, 11 as 2), has 1 historical positive, and 1 Val target (12)
    u2_idx = int(np.where(snap.history.user_ids == "2")[0][0])
    assert int(snap.history.user_hist_pos[u2_idx]) == 1
    assert int(snap.history.seen_indptr[u2_idx + 1] - snap.history.seen_indptr[u2_idx]) == 2
    u2_pos = 1
    assert snap.cohorts["rule_b"].target_indptr[u2_pos + 1] - snap.cohorts["rule_b"].target_indptr[u2_pos] == 1


@pytest.mark.spark
@pytest.mark.parametrize(
    "bad_lines",
    [
        ["1::10::5"],  # missing timestamp field
        ["1::10::5::975715200::extra"],  # extra delimiter
        ["1::10::3.5::975715200"],  # fractional rating outside whole stars {1..5}
        ["1::10::0::975715200"],  # out of range rating
        ["1::10::5::975715200.5"],  # fractional unix timestamp
        ["1::10::5::975715100", "1::10::4::975715200"],  # duplicate (user, item) pair
    ],
)
def test_movielens_dat_rejects_malformed_or_duplicate_rows(spark, tmp_path, bad_lines):
    raw_dat = _write_dat(tmp_path / "bad_ratings.dat", bad_lines)
    with pytest.raises(DataContractError):
        prepare_protocol_data(
            input_path=raw_dat,
            output_dir=tmp_path / "movielens_1m",
            split_id=ML1M_SPLIT_ID,
            dataset_id=ML1M_DATASET_ID,
            spark=spark,
        )


@pytest.mark.spark
def test_configurable_temporal_cutoffs_and_manifest_snapshot_build(spark, tmp_path):
    # Custom cutoffs with explicit t1_unix / t2_unix
    t1 = 975000000
    t2 = 976000000
    lines = [
        f"1::10::5::{t1 - 10}",
        f"2::11::4::{t1}",
        f"1::11::4::{t1 + 5}",
        f"2::10::5::{t2}",
    ]
    raw_dat = _write_dat(tmp_path / "custom.dat", lines)
    out_dir = tmp_path / "custom_ml"
    res = prepare_protocol_data(
        input_path=raw_dat,
        output_dir=out_dir,
        split_id=ML1M_SPLIT_ID,
        dataset_id=ML1M_DATASET_ID,
        t1_unix=t1,
        t2_unix=t2,
        spark=spark,
    )
    assert res.split_manifest["cutoffs"]["t1_unix"] == t1
    assert res.split_manifest["cutoffs"]["t2_unix"] == t2
    # Default static check rejects custom cutoff mismatch unless cutoffs_from_manifest=True
    with pytest.raises(ValueError, match="cutoff"):
        build_snapshots_from_split(out_dir, split_id=ML1M_SPLIT_ID, snapshot_ids=[ML1M_DEV_SNAPSHOT_ID])
    built = build_snapshots_from_split(
        out_dir,
        split_id=ML1M_SPLIT_ID,
        snapshot_ids=[ML1M_DEV_SNAPSHOT_ID],
        cutoffs_from_manifest=True,
    )
    assert built[ML1M_DEV_SNAPSHOT_ID].snapshot_manifest["cutoff_unix"] == t1


# --------------------------------------------------------------------------------------
# 3 & 7. Dataset/snapshot isolation & protection against accidental Electronics writes
# --------------------------------------------------------------------------------------
def test_dataset_and_snapshot_isolation_blocks_electronics_writes(repo_root: Path, tmp_path: Path):
    # Snapshot & ALS guards
    assert_dev_snapshot(ML1M_DEV_SNAPSHOT_ID)
    assert_training_snapshot(ML1M_DEV_SNAPSHOT_ID)
    with pytest.raises(ValueError, match="Development snapshot"):
        assert_dev_snapshot(ML1M_FINAL_SNAPSHOT_ID)
    # Final-history training requires explicit opt-in for both Electronics and MovieLens.
    with pytest.raises(ValueError, match="Development snapshot"):
        assert_training_snapshot(ML1M_FINAL_SNAPSHOT_ID, allow_final=False)
    # Approved protocol (commit 4f651e2): allow_final=True authorizes MovieLens final-history fitting.
    assert_training_snapshot(ML1M_FINAL_SNAPSHOT_ID, allow_final=True)

    # Electronics namespace protection across ETL, snapshots, ALS, baselines, and ALS benchmark
    electronics_processed = repo_root / "data/processed/protocol_v1"
    electronics_artifacts = repo_root / "artifacts/protocol_v1"
    dummy_input = tmp_path / "dummy.dat"
    dummy_input.write_text("1::10::5::975715000\n")

    with pytest.raises(ValueError, match="protocol_v1"):
        prepare_protocol_data(
            input_path=dummy_input,
            output_dir=electronics_processed,
            split_id=ML1M_SPLIT_ID,
            dataset_id=ML1M_DATASET_ID,
        )
    with pytest.raises(ValueError, match="non-Electronics"):
        prepare_protocol_data(
            input_path=dummy_input,
            output_dir=electronics_processed,
            split_id=DEFAULT_SPLIT_ID,
            dataset_id="other_dataset",
        )
    with pytest.raises(ValueError, match="must use split_id"):
        prepare_protocol_data(
            input_path=dummy_input,
            output_dir=tmp_path / "ml",
            split_id=DEFAULT_SPLIT_ID,
            dataset_id=ML1M_DATASET_ID,
        )
    with pytest.raises(ValueError, match="protocol_v1"):
        build_snapshots_from_split(
            electronics_processed, split_id=ML1M_SPLIT_ID, snapshot_ids=[ML1M_DEV_SNAPSHOT_ID]
        )
    with pytest.raises(ValueError, match="protocol_v1"):
        assert_als_namespace_isolated(
            ML1M_DEV_SNAPSHOT_ID, electronics_artifacts / "factors", tmp_path / "movielens_1m"
        )
    with pytest.raises(ValueError, match="protocol_v1"):
        assert_benchmark_namespace_isolated(
            ML1M_DEV_SNAPSHOT_ID, electronics_artifacts / "runs", tmp_path / "factors"
        )


# --------------------------------------------------------------------------------------
# 4, 5, 6. History-only fitting, artifact/mapping compatibility, reused scoring & metrics
# --------------------------------------------------------------------------------------
def test_history_only_isolation_and_mapping_compatibility(tmp_path: Path):
    import pandas as pd

    cut = ML1M_T1_UNIX
    hist = pd.DataFrame(
        [
            {"user_id": "1", "item_id": "10", "rating": 5.0, "unix_timestamp": cut - 200},
            {"user_id": "1", "item_id": "11", "rating": 2.0, "unix_timestamp": cut - 100},
            {"user_id": "2", "item_id": "11", "rating": 5.0, "unix_timestamp": cut - 50},
        ]
    )
    ev1 = pd.DataFrame(
        [
            {"user_id": "1", "item_id": "12", "rating": 5.0, "unix_timestamp": cut + 10},
        ]
    )
    ev2 = pd.DataFrame(
        [
            {"user_id": "1", "item_id": "12", "rating": 5.0, "unix_timestamp": cut + 10},
            {"user_id": "999", "item_id": "888", "rating": 5.0, "unix_timestamp": cut + 20},
            {"user_id": "2", "item_id": "10", "rating": 4.0, "unix_timestamp": cut + 30},
        ]
    )
    r1 = build_snapshot(ML1M_DEV_SNAPSHOT_ID, hist, ev1, cut, tmp_path / "s1", dataset_id=ML1M_DATASET_ID, split_id=ML1M_SPLIT_ID)
    r2 = build_snapshot(ML1M_DEV_SNAPSHOT_ID, hist, ev2, cut, tmp_path / "s2", dataset_id=ML1M_DATASET_ID, split_id=ML1M_SPLIT_ID)
    assert r1.history_manifest["mapping_version"] == r2.history_manifest["mapping_version"]

    h1 = load_history_artifacts(tmp_path / "s1")
    h2 = load_history_artifacts(tmp_path / "s2")
    assert np.array_equal(h1.hist_pop_order, h2.hist_pop_order)
    assert np.array_equal(h1.recent_pop_order, h2.recent_pop_order)
    assert np.array_equal(h1.seen_indices, h2.seen_indices)

    # Factors built for another snapshot_id or mapping_version must fail validation
    uf = np.ones((h1.num_users, 4), dtype=np.float32)
    vf = np.ones((h1.num_items, 4), dtype=np.float32)
    art = factors_from_frames(np.arange(h1.num_users), uf, np.arange(h1.num_items), vf, h1, ML1M_DEV_SNAPSHOT_ID)
    with pytest.raises(ModelValidationError, match="snapshot_id"):
        validate_factors(art, h1, "dev_train_to_val")
    bad_map = replace(art, mapping_version="0" * 64)
    with pytest.raises(ModelValidationError, match="mapping_version"):
        validate_factors(bad_map, h1, ML1M_DEV_SNAPSHOT_ID)


def test_reused_ranking_baselines_and_als_smoke_on_movielens_snapshot(tiny_snapshot, tmp_path):
    # Relabel tiny_snapshot as ml1m_dev_train_to_val in an isolated tmp_path to exercise
    # run_ranking_baselines + load_baseline_references + evaluate_benchmark + summarize_benchmark
    import pandas as pd

    cut = ML1M_T1_UNIX
    hist = pd.DataFrame(
        [
            {"user_id": "1", "item_id": "10", "rating": 5.0, "unix_timestamp": cut - 10 * 86400},
            {"user_id": "1", "item_id": "11", "rating": 2.0, "unix_timestamp": cut - 5 * 86400},
            {"user_id": "2", "item_id": "11", "rating": 5.0, "unix_timestamp": cut - 2 * 86400},
            {"user_id": "3", "item_id": "12", "rating": 4.0, "unix_timestamp": cut - 100 * 86400},
            {"user_id": "4", "item_id": "13", "rating": 3.0, "unix_timestamp": cut - 100},
        ]
    )
    ev = pd.DataFrame(
        [
            {"user_id": "1", "item_id": "12", "rating": 5.0, "unix_timestamp": cut + 10},
            {"user_id": "1", "item_id": "11", "rating": 5.0, "unix_timestamp": cut + 20},  # seen (2.0 in H) -> masked
            {"user_id": "2", "item_id": "10", "rating": 5.0, "unix_timestamp": cut + 30},
            {"user_id": "4", "item_id": "10", "rating": 4.0, "unix_timestamp": cut + 40},  # Rule A only
            {"user_id": "9", "item_id": "10", "rating": 5.0, "unix_timestamp": cut + 50},  # Cold user
        ]
    )
    snap_dir = tmp_path / "ml_data" / "snapshots" / ML1M_DEV_SNAPSHOT_ID
    build_snapshot(ML1M_DEV_SNAPSHOT_ID, hist, ev, cut, snap_dir, dataset_id=ML1M_DATASET_ID, split_id=ML1M_SPLIT_ID)
    snap = load_evaluation_snapshot(snap_dir)
    runs_root = tmp_path / "ml_art" / "runs"

    res = run_ranking_baselines(
        snap,
        runs_root,
        smoke=True,
        log_to_mlflow=False,
    )
    assert set(res["ranking_runs"]) == {"random", "historical_popularity", "recent_popularity"}
    refs = load_baseline_references(
        runs_root,
        snapshot_id=ML1M_DEV_SNAPSHOT_ID,
        summary_id=res["summary_run_id"],
        check_frozen_values=False,
        ranking_only=True,
    )
    assert "global_mean" not in refs and "user_item_bias" not in refs

    # Verify a matching Implicit ALS factor artifact integrates cleanly via evaluate_benchmark + summarize_benchmark
    cfg = AlsConfig(FAMILY_IMPLICIT, 32, 0.05, 10.0)
    bid = "SMOKE_ML1M"
    cdir = tmp_path / "ml_art" / "factors" / ML1M_DEV_SNAPSHOT_ID / bid / cfg.config_id
    h = snap.history
    rng = np.random.default_rng(42)
    pos_users = np.flatnonzero(h.user_hist_pos > 0).astype(np.int32)
    uf = rng.normal(size=(pos_users.size, 32)).astype(np.float32)
    vf = rng.normal(size=(h.num_items, 32)).astype(np.float32)
    art = FactorArtifacts(
        snapshot_id=ML1M_DEV_SNAPSHOT_ID,
        mapping_version=h.mapping_version,
        user_indices=pos_users,
        user_factors=uf,
        item_indices=np.arange(h.num_items, dtype=np.int32),
        item_factors=vf,
    )
    sha = ap.save_factors_once(art, cdir / ap.FACTORS_FILE)
    ap.write_manifest_once(
        cdir / ap.TRAIN_MANIFEST_FILE,
        {
            "status": "ok",
            "benchmark_id": bid,
            "config": cfg.to_dict(),
            "snapshot_id": ML1M_DEV_SNAPSHOT_ID,
            "mapping_version": h.mapping_version,
            "dataset_fingerprint": None,
            "fixed_settings": ap.FIXED_ALS_SETTINGS,
            "artifact": {"factors_file": ap.FACTORS_FILE, "factors_sha256": sha},
            "timings_sec": {"fit": 0.1, "export": 0.01, "total": 0.11},
        },
    )
    ev_out = evaluate_benchmark(
        snap,
        runs_root,
        tmp_path / "ml_art" / "factors",
        bid,
        configs=[cfg],
        smoke=True,
        log_to_mlflow=False,
        baseline_summary_id=res["summary_run_id"],
        check_frozen_values=False,
        ranking_only=True,
    )
    assert len(ev_out["results"]) == 1
    assert ev_out["results"][0]["rating"] is None
    assert ev_out["cold_checks"][FAMILY_IMPLICIT]["all_slots_are_user_fallback"] is True

    summ = summarize_benchmark(
        snap,
        runs_root,
        tmp_path / "ml_art" / "factors",
        bid,
        refs,
        run_type="smoke_test",
        log_to_mlflow=False,
        grid=[cfg],
        families=(FAMILY_IMPLICIT,),
        declaration_sha256="0" * 64,
    )
    assert summ["selection"]["ranking_by_family"][FAMILY_IMPLICIT]["config_id"] == cfg.config_id
    assert summ["selection"]["explicit_rating"] is None


@pytest.mark.spark
def test_movielens_spark_als_training_and_isolation(spark, tmp_path):
    raw_dat = _write_dat(tmp_path / "ratings.dat", _synthetic_ml1m_dat_lines())
    out_dir = tmp_path / "movielens_1m"
    prepare_protocol_data(
        input_path=raw_dat,
        output_dir=out_dir,
        split_id=ML1M_SPLIT_ID,
        dataset_id=ML1M_DATASET_ID,
        spark=spark,
    )
    built = build_snapshots_from_split(
        out_dir,
        split_id=ML1M_SPLIT_ID,
        snapshot_ids=[ML1M_DEV_SNAPSHOT_ID],
    )
    snap_dir = built[ML1M_DEV_SNAPSHOT_ID].snapshot_dir
    h = load_history_artifacts(snap_dir)
    cfg = AlsConfig(FAMILY_IMPLICIT, 4, 0.05, 10.0)
    factors_root = tmp_path / "ml_art" / "factors"
    manifest = ap.train_and_export_one(
        spark,
        cfg,
        h,
        ML1M_DEV_SNAPSHOT_ID,
        "SMOKE_ML1M_SPARK",
        factors_root,
        protocol_dir=out_dir,
    )
    assert manifest["status"] == "ok"
    assert manifest["snapshot_id"] == ML1M_DEV_SNAPSHOT_ID
    assert manifest["training_input"]["value_min"] == 1.0
    assert manifest["training_input"]["value_max"] == 1.0
    assert manifest["validation"]["spark_prediction_agreement"]["max_abs_diff"] < 1e-4
    assert manifest["validation"]["normal_equation_check"]["relative_residual_weighted_lambda_max"] < 1e-4
    assert manifest["validation"]["artifact_round_trip_exact"] is True
    # Cannot write ml1m factors into Electronics artifacts/protocol_v1
    with pytest.raises(ValueError, match="protocol_v1"):
        ap.train_and_export_one(
            spark,
            cfg,
            h,
            ML1M_DEV_SNAPSHOT_ID,
            "SMOKE_ML1M_SPARK",
            Path("/workspace/artifacts/protocol_v1/factors"),
            protocol_dir=out_dir,
        )

