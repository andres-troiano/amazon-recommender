"""Tests for canonical Spark ETL, data contract validation, and G1 temporal partitioning."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from src.etl.protocol_data import (
    G1_T1_UNIX,
    G1_T2_UNIX,
    DataContractError,
    prepare_protocol_data,
    split_g1_temporal,
    validate_and_canonicalize,
)


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


@pytest.mark.spark
def test_validate_and_canonicalize_preserves_all_valid_ratings_and_utc_timestamps(spark, tmp_path):
    records = [
        {"reviewerID": "U2", "asin": "B2", "overall": 1.0, "unixReviewTime": G1_T1_UNIX - 86400},
        {"reviewerID": "U1", "asin": "B1", "overall": 2.0, "unixReviewTime": G1_T1_UNIX - 1},
        {"reviewerID": "U1", "asin": "B2", "overall": 3.0, "unixReviewTime": G1_T1_UNIX},
        {"reviewerID": "U2", "asin": "B1", "overall": 4.0, "unixReviewTime": G1_T2_UNIX - 1},
        {"reviewerID": "U3", "asin": "B3", "overall": 5.0, "unixReviewTime": G1_T2_UNIX},
    ]
    raw_path = _write_jsonl(tmp_path / "reviews.json", records)
    raw_df = spark.read.option("mode", "FAILFAST").json(str(raw_path))

    canon_df, stats = validate_and_canonicalize(raw_df)
    assert stats["total_rows"] == 5
    assert stats["unique_pairs"] == 5
    assert stats["duplicate_rows"] == 0
    assert stats["unique_users"] == 3
    assert stats["unique_items"] == 3
    assert stats["positive_rows"] == 2
    # D3: sub-day timestamps are allowed by universal ETL and accurately logged
    assert stats["timestamp_granularity"]["daily_utc_aligned_rows"] == 3
    assert stats["timestamp_granularity"]["non_daily_utc_rows"] == 2
    assert stats["timestamp_granularity"]["all_daily_utc"] is False

    collected = {(r["user_id"], r["item_id"]): (r["rating"], r["unix_timestamp"]) for r in canon_df.collect()}
    assert collected[("U2", "B2")] == (1.0, G1_T1_UNIX - 86400)
    assert collected[("U3", "B3")] == (5.0, G1_T2_UNIX)


@pytest.mark.spark
@pytest.mark.parametrize(
    "bad_records",
    [
        # Null user_id
        [{"reviewerID": None, "asin": "B1", "overall": 5.0, "unixReviewTime": G1_T1_UNIX}],
        # Whitespace-only item_id
        [{"reviewerID": "U1", "asin": "   ", "overall": 4.0, "unixReviewTime": G1_T1_UNIX}],
        # Out-of-range rating (0.0)
        [{"reviewerID": "U1", "asin": "B1", "overall": 0.0, "unixReviewTime": G1_T1_UNIX}],
        # Fractional rating (3.5) — must fail before any cast
        [{"reviewerID": "U1", "asin": "B1", "overall": 3.5, "unixReviewTime": G1_T1_UNIX}],
        # Rating > 5
        [{"reviewerID": "U1", "asin": "B1", "overall": 6.0, "unixReviewTime": G1_T1_UNIX}],
        # Fractional unix timestamp — must fail before LongType cast
        [{"reviewerID": "U1", "asin": "B1", "overall": 5.0, "unixReviewTime": 1388534400.5}],
        # Non-positive unix timestamp
        [{"reviewerID": "U1", "asin": "B1", "overall": 5.0, "unixReviewTime": 0}],
        # Missing required timestamp column
        [{"reviewerID": "U1", "asin": "B1", "overall": 5.0}],
        # String-typed fractional rating — rejected before DoubleType cast
        [{"reviewerID": "U1", "asin": "B1", "overall": "3.5", "unixReviewTime": G1_T1_UNIX}],
        # String-typed non-numeric rating — rejected before DoubleType cast
        [{"reviewerID": "U1", "asin": "B1", "overall": "five", "unixReviewTime": G1_T1_UNIX}],
        # String-typed fractional timestamp — rejected before LongType cast
        [{"reviewerID": "U1", "asin": "B1", "overall": 5.0, "unixReviewTime": "1388534400.5"}],
        # String-typed non-numeric timestamp — rejected before LongType cast
        [{"reviewerID": "U1", "asin": "B1", "overall": 5.0, "unixReviewTime": "2014-01-01"}],
    ],
)
def test_validate_and_canonicalize_rejects_invalid_source_fields(spark, tmp_path, bad_records):
    raw_path = _write_jsonl(tmp_path / "bad.json", bad_records)
    raw_df = spark.read.option("mode", "FAILFAST").json(str(raw_path))
    with pytest.raises(DataContractError):
        validate_and_canonicalize(raw_df)


@pytest.mark.spark
def test_validate_and_canonicalize_rejects_duplicate_user_item_pairs(spark, tmp_path):
    records = [
        {"reviewerID": "U1", "asin": "B1", "overall": 4.0, "unixReviewTime": G1_T1_UNIX - 86400},
        {"reviewerID": "U1", "asin": "B1", "overall": 5.0, "unixReviewTime": G1_T1_UNIX},
        {"reviewerID": "U2", "asin": "B2", "overall": 3.0, "unixReviewTime": G1_T2_UNIX},
    ]
    raw_path = _write_jsonl(tmp_path / "dups.json", records)
    raw_df = spark.read.option("mode", "FAILFAST").json(str(raw_path))
    with pytest.raises(DataContractError, match="Duplicate"):
        validate_and_canonicalize(raw_df)


@pytest.mark.spark
def test_g1_temporal_split_boundaries_conservation_and_disjointness(spark, tmp_path):
    records = [
        {"reviewerID": "U1", "asin": "I1", "overall": 5.0, "unixReviewTime": G1_T1_UNIX - 1},  # train
        {"reviewerID": "U1", "asin": "I2", "overall": 4.0, "unixReviewTime": G1_T1_UNIX},      # val (exact T1)
        {"reviewerID": "U2", "asin": "I1", "overall": 3.0, "unixReviewTime": G1_T2_UNIX - 1},  # val
        {"reviewerID": "U2", "asin": "I2", "overall": 2.0, "unixReviewTime": G1_T2_UNIX},      # test (exact T2)
        {"reviewerID": "U3", "asin": "I3", "overall": 1.0, "unixReviewTime": G1_T2_UNIX + 86400},  # test
    ]
    raw_path = _write_jsonl(tmp_path / "boundary.json", records)
    raw_df = spark.read.option("mode", "FAILFAST").json(str(raw_path))
    canon_df, _ = validate_and_canonicalize(raw_df)

    parts, stats = split_g1_temporal(canon_df)
    assert stats["conservation_verified"] is True
    assert stats["strict_chronology_verified"] is True
    assert stats["pair_overlaps"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert stats["partitions"]["train"]["rows"] == 1
    assert stats["partitions"]["val"]["rows"] == 2
    assert stats["partitions"]["test"]["rows"] == 2

    train_ts = [r["unix_timestamp"] for r in parts["train"].collect()]
    val_ts = [r["unix_timestamp"] for r in parts["val"].collect()]
    test_ts = [r["unix_timestamp"] for r in parts["test"].collect()]
    assert max(train_ts) < G1_T1_UNIX
    assert min(val_ts) == G1_T1_UNIX and max(val_ts) < G1_T2_UNIX
    assert min(test_ts) == G1_T2_UNIX


@pytest.mark.spark
def test_prepare_protocol_data_end_to_end_and_overwrite_protection(spark, tmp_path):
    records = [
        {"reviewerID": "U1", "asin": "I1", "overall": 5.0, "unixReviewTime": G1_T1_UNIX - 86400},
        {"reviewerID": "U2", "asin": "I2", "overall": 4.0, "unixReviewTime": G1_T1_UNIX},
        {"reviewerID": "U3", "asin": "I3", "overall": 3.0, "unixReviewTime": G1_T2_UNIX},
    ]
    raw_path = _write_jsonl(tmp_path / "mini.json", records)
    out_dir = tmp_path / "protocol_v1"

    res = prepare_protocol_data(
        input_path=raw_path,
        output_dir=out_dir,
        dataset_id="synthetic_mini",
        force=False,
        spark=spark,
    )
    assert res.canonical_path.exists()
    assert res.dataset_manifest_path.exists()
    assert res.split_manifest_path.exists()
    assert res.dataset_manifest["validation"]["timestamp_granularity"]["all_daily_utc"] is True

    # Overwrite protection without force=True
    with pytest.raises(FileExistsError):
        prepare_protocol_data(
            input_path=raw_path,
            output_dir=out_dir,
            dataset_id="synthetic_mini",
            force=False,
            spark=spark,
        )

    # Explicit force=True succeeds
    res2 = prepare_protocol_data(
        input_path=raw_path,
        output_dir=out_dir,
        dataset_id="synthetic_mini",
        force=True,
        spark=spark,
    )
    assert res2.split_manifest["total_rows"] == 3


@pytest.mark.real_data
def test_real_data_canonical_and_g1_splits_match_m01(repo_root: Path):
    protocol_dir = repo_root / "data/processed/protocol_v1"
    dataset_manifest_path = protocol_dir / "dataset_manifest.json"
    split_manifest_path = protocol_dir / "splits/g1/split_manifest.json"
    if not dataset_manifest_path.exists() or not split_manifest_path.exists():
        pytest.skip("Real protocol_v1 canonical/split artifacts not materialized yet.")

    ds_manifest = json.loads(dataset_manifest_path.read_text())
    sp_manifest = json.loads(split_manifest_path.read_text())

    # Exact M0.1 dataset verification (including D3 daily UTC assertion on real dataset)
    val = ds_manifest["validation"]
    assert val["total_rows"] == 1_689_188
    assert val["unique_pairs"] == 1_689_188
    assert val["duplicate_rows"] == 0
    assert val["unique_users"] == 192_403
    assert val["unique_items"] == 63_001
    assert val["positive_rows"] == 1_356_067
    assert val["timestamp_granularity"]["all_daily_utc"] is True
    assert val["timestamp_granularity"]["non_daily_utc_rows"] == 0

    # Exact G1 partition counts & invariants
    assert sp_manifest["total_rows"] == 1_689_188
    assert sp_manifest["conservation_verified"] is True
    assert sp_manifest["strict_chronology_verified"] is True
    assert sp_manifest["pair_overlaps"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert sp_manifest["partitions"]["train"]["rows"] == 1_348_000
    assert sp_manifest["partitions"]["val"]["rows"] == 173_110
    assert sp_manifest["partitions"]["test"]["rows"] == 168_078

    # Cross-check actual Parquet files via PyArrow
    assert pq.read_table(protocol_dir / "canonical/interactions.parquet").num_rows == 1_689_188
    assert pq.read_table(protocol_dir / "splits/g1/train.parquet").num_rows == 1_348_000
    assert pq.read_table(protocol_dir / "splits/g1/val.parquet").num_rows == 173_110
    assert pq.read_table(protocol_dir / "splits/g1/test.parquet").num_rows == 168_078
