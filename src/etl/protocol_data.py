"""Timestamp-preserving canonical ETL and G1 temporal partitioning for Protocol v1.

Responsibilities:
- Read raw review interactions (JSON/JSON.GZ/CSV/TSV) in PySpark with UTC timezone.
- Validate source fields strictly BEFORE any potentially lossy transformation or cast.
- Reject nulls, invalid ratings, invalid timestamps, and duplicate (user_id, item_id) pairs.
- Preserve all valid interactions (no silent deduplication or k-core filtering).
- Write canonical interactions and G1 global temporal partitions under data/processed/protocol_v1/.
- Record dataset and split provenance manifests and protect existing outputs against overwrite.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from loguru import logger
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DecimalType,
    DoubleType,
    FloatType,
    IntegralType,
    LongType,
    StringType,
)

from src.etl.spark_preprocess import get_spark

PROTOCOL_VERSION = "v1.0"
DEFAULT_DATASET_ID = "amazon_electronics_5core"
DEFAULT_SPLIT_ID = "g1"

# Approved G1 half-open UTC boundaries (docs/local/evaluation_protocol.md Section 3)
G1_T1_UTC = "2014-01-01T00:00:00Z"
G1_T1_UNIX = 1388534400
G1_T2_UTC = "2014-04-01T00:00:00Z"
G1_T2_UNIX = 1396310400

# Frozen MovieLens 1M half-open UTC boundaries (docs/local/movielens_1m_protocol_addendum.md)
ML1M_DATASET_ID = "movielens_1m"
ML1M_SPLIT_ID = "ml1m_g1"
ML1M_T1_UTC = "2000-12-02T00:00:00Z"
ML1M_T1_UNIX = 975715200
ML1M_T2_UTC = "2000-12-30T00:00:00Z"
ML1M_T2_UNIX = 978134400

APPROVED_SPLIT_CUTOFFS: Dict[str, Tuple[int, int]] = {
    DEFAULT_SPLIT_ID: (G1_T1_UNIX, G1_T2_UNIX),
    ML1M_SPLIT_ID: (ML1M_T1_UNIX, ML1M_T2_UNIX),
}

# Plausible UTC Unix timestamp range: (1970-01-01, 2100-01-01]
MIN_VALID_UNIX_TS = 1
MAX_VALID_UNIX_TS = 4102444800

ALLOWED_RATINGS = (1.0, 2.0, 3.0, 4.0, 5.0)
CANONICAL_COLUMNS = ("user_id", "item_id", "rating", "unix_timestamp", "timestamp_utc")


class DataContractError(ValueError):
    """Raised when raw input data violates the Protocol v1 data contract."""


@dataclass(frozen=True)
class PrepareDataResult:
    canonical_path: Path
    dataset_manifest_path: Path
    split_dir: Path
    split_manifest_path: Path
    dataset_manifest: Dict[str, Any]
    split_manifest: Dict[str, Any]


def compute_file_sha256(path: Path, chunk_size: int = 8 << 20) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_git_provenance(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Capture current git revision and dirty working-tree status without raising."""
    cwd = str(repo_root) if repo_root else None
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return {"git_revision": rev, "git_dirty": bool(status)}
    except Exception:  # noqa: BLE001
        return {"git_revision": None, "git_dirty": None}


def _iso_utc(unix_ts: Optional[int]) -> Optional[str]:
    if unix_ts is None:
        return None
    return datetime.fromtimestamp(int(unix_ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _date_utc(unix_ts: Optional[int]) -> Optional[str]:
    if unix_ts is None:
        return None
    return datetime.fromtimestamp(int(unix_ts), tz=timezone.utc).strftime("%Y-%m-%d")


def _read_raw_reviews(spark: SparkSession, input_path: Path) -> DataFrame:
    """Read raw review records with FAILFAST mode so corrupt lines are never silently dropped."""
    if not input_path.exists():
        raise FileNotFoundError(f"Raw reviews input file not found: {input_path}")

    path_str = str(input_path)
    if path_str.endswith(".json") or path_str.endswith(".json.gz"):
        return spark.read.option("mode", "FAILFAST").json(path_str)
    if path_str.endswith(".tsv") or path_str.endswith(".txt"):
        return (
            spark.read.option("header", True)
            .option("inferSchema", False)
            .option("sep", "\t")
            .option("mode", "FAILFAST")
            .csv(path_str)
        )
    if path_str.endswith(".csv"):
        return (
            spark.read.option("header", True)
            .option("inferSchema", False)
            .option("mode", "FAILFAST")
            .csv(path_str)
        )
    if path_str.endswith(".parquet"):
        return spark.read.parquet(path_str)
    if path_str.endswith(".dat"):
        # MovieLens 1M ratings.dat: UserID::MovieID::Rating::Timestamp (no header)
        raw_lines = spark.read.text(path_str)
        parts = F.split(F.col("value"), "::")
        bad_count = raw_lines.where(F.size(parts) != 4).count()
        if bad_count > 0:
            raise DataContractError(
                f"Malformed .dat input in {input_path}: {bad_count} row(s) do not have 4 '::'-delimited fields."
            )
        return raw_lines.select(
            parts.getItem(0).alias("user_id"),
            parts.getItem(1).alias("item_id"),
            parts.getItem(2).alias("rating"),
            parts.getItem(3).alias("unix_timestamp"),
        )

    raise DataContractError(f"Unsupported input format for canonical ETL: {input_path}")


def _resolve_source_columns(df: DataFrame) -> Dict[str, str]:
    """Identify source column names for the four required canonical fields."""
    candidates = {
        "user_id": ("user_id", "reviewerID"),
        "item_id": ("item_id", "asin"),
        "rating": ("rating", "overall"),
        "unix_timestamp": ("unix_timestamp", "unixReviewTime"),
    }
    cols = set(df.columns)
    resolved: Dict[str, str] = {}
    missing = []
    for canonical_name, options in candidates.items():
        found = next((c for c in options if c in cols), None)
        if found is None:
            missing.append(f"{canonical_name} (expected one of {options})")
        else:
            resolved[canonical_name] = found

    if missing:
        raise DataContractError(f"Missing required source columns: {', '.join(missing)}")
    return resolved


def validate_and_canonicalize(raw_df: DataFrame) -> Tuple[DataFrame, Dict[str, Any]]:
    """Validate source fields before lossy casts and return canonical DataFrame + validation stats.

    Raises DataContractError explicitly on any invalid field, missing value, unsupported type,
    or duplicate (user_id, item_id) pair. Never silently drops or deduplicates rows.
    """
    col_map = _resolve_source_columns(raw_df)
    schema_by_name = {f.name: f.dataType for f in raw_df.schema.fields}

    user_col_name = col_map["user_id"]
    item_col_name = col_map["item_id"]
    rating_col_name = col_map["rating"]
    ts_col_name = col_map["unix_timestamp"]

    user_type = schema_by_name[user_col_name]
    item_type = schema_by_name[item_col_name]
    rating_type = schema_by_name[rating_col_name]
    ts_type = schema_by_name[ts_col_name]

    if not isinstance(user_type, StringType):
        raise DataContractError(
            f"Source user column '{user_col_name}' must be StringType, got {user_type.simpleString()}"
        )
    if not isinstance(item_type, StringType):
        raise DataContractError(
            f"Source item column '{item_col_name}' must be StringType, got {item_type.simpleString()}"
        )

    u_raw = F.col(user_col_name)
    i_raw = F.col(item_col_name)
    r_raw = F.col(rating_col_name)
    t_raw = F.col(ts_col_name)

    # Pre-cast validation expressions on raw columns (no lossy casts before validation)
    user_invalid_expr = u_raw.isNull() | (F.length(F.trim(u_raw)) == 0)
    item_invalid_expr = i_raw.isNull() | (F.length(F.trim(i_raw)) == 0)

    if isinstance(rating_type, (FloatType, DoubleType)):
        rating_invalid_expr = (
            r_raw.isNull() | F.isnan(r_raw) | (~r_raw.isin(*ALLOWED_RATINGS))
        )
        rating_canon_expr = r_raw.cast(DoubleType())
    elif isinstance(rating_type, IntegralType):
        rating_invalid_expr = r_raw.isNull() | (~r_raw.isin(1, 2, 3, 4, 5))
        rating_canon_expr = r_raw.cast(DoubleType())
    elif isinstance(rating_type, DecimalType):
        rating_invalid_expr = r_raw.isNull() | (~r_raw.isin(1, 2, 3, 4, 5))
        rating_canon_expr = r_raw.cast(DoubleType())
    elif isinstance(rating_type, StringType):
        # Validate exact integer/decimal string in {1..5} before casting to double
        rating_invalid_expr = r_raw.isNull() | (~F.trim(r_raw).rlike(r"^[1-5](\.0+)?$"))
        rating_canon_expr = F.trim(r_raw).cast(DoubleType())
    else:
        raise DataContractError(
            f"Source rating column '{rating_col_name}' has unsupported type: {rating_type.simpleString()}"
        )

    if isinstance(ts_type, IntegralType):
        ts_invalid_expr = (
            t_raw.isNull()
            | (t_raw.cast(LongType()) < F.lit(MIN_VALID_UNIX_TS))
            | (t_raw.cast(LongType()) > F.lit(MAX_VALID_UNIX_TS))
        )
        ts_canon_expr = t_raw.cast(LongType())
    elif isinstance(ts_type, (FloatType, DoubleType)):
        # Reject NaN, Inf, or fractional epoch seconds before casting to LongType
        ts_invalid_expr = (
            t_raw.isNull()
            | F.isnan(t_raw)
            | (t_raw != F.floor(t_raw))
            | (t_raw < F.lit(float(MIN_VALID_UNIX_TS)))
            | (t_raw > F.lit(float(MAX_VALID_UNIX_TS)))
        )
        ts_canon_expr = t_raw.cast(LongType())
    elif isinstance(ts_type, DecimalType):
        ts_invalid_expr = (
            t_raw.isNull()
            | (t_raw != F.floor(t_raw))
            | (t_raw < F.lit(MIN_VALID_UNIX_TS))
            | (t_raw > F.lit(MAX_VALID_UNIX_TS))
        )
        ts_canon_expr = t_raw.cast(LongType())
    elif isinstance(ts_type, StringType):
        ts_trimmed = F.trim(t_raw)
        ts_is_int = ts_trimmed.rlike(r"^[0-9]+$")
        ts_as_long = F.when(ts_is_int, ts_trimmed.cast(LongType()))
        ts_invalid_expr = (
            t_raw.isNull()
            | (~ts_is_int)
            | ts_as_long.isNull()
            | (ts_as_long < F.lit(MIN_VALID_UNIX_TS))
            | (ts_as_long > F.lit(MAX_VALID_UNIX_TS))
        )
        ts_canon_expr = ts_trimmed.cast(LongType())
    else:
        raise DataContractError(
            f"Source timestamp column '{ts_col_name}' has unsupported type: {ts_type.simpleString()}"
        )

    validation_row = raw_df.agg(
        F.count(F.lit(1)).alias("total_rows"),
        F.sum(F.when(user_invalid_expr, 1).otherwise(0)).alias("invalid_user_id"),
        F.sum(F.when(item_invalid_expr, 1).otherwise(0)).alias("invalid_item_id"),
        F.sum(F.when(rating_invalid_expr, 1).otherwise(0)).alias("invalid_rating"),
        F.sum(F.when(ts_invalid_expr, 1).otherwise(0)).alias("invalid_unix_timestamp"),
    ).first()

    total_rows = int(validation_row["total_rows"])
    if total_rows == 0:
        raise DataContractError("Input dataset contains 0 rows.")

    invalid_counts = {
        "invalid_user_id": int(validation_row["invalid_user_id"] or 0),
        "invalid_item_id": int(validation_row["invalid_item_id"] or 0),
        "invalid_rating": int(validation_row["invalid_rating"] or 0),
        "invalid_unix_timestamp": int(validation_row["invalid_unix_timestamp"] or 0),
    }
    failures = {k: v for k, v in invalid_counts.items() if v > 0}
    if failures:
        raise DataContractError(f"Source field validation failed: {failures}")

    canonical_df = raw_df.select(
        u_raw.alias("user_id"),
        i_raw.alias("item_id"),
        rating_canon_expr.alias("rating"),
        ts_canon_expr.alias("unix_timestamp"),
        F.timestamp_seconds(ts_canon_expr).alias("timestamp_utc"),
    )

    # Verify strict (user_id, item_id) uniqueness without deduplicating
    unique_pairs = canonical_df.select("user_id", "item_id").distinct().count()
    duplicate_rows = total_rows - unique_pairs
    if duplicate_rows != 0:
        raise DataContractError(
            f"Duplicate (user_id, item_id) pairs detected: {duplicate_rows} extra rows "
            f"({unique_pairs} unique pairs across {total_rows} total rows)."
        )

    # Compute descriptive stats & timestamp granularity (D3: logged, not universal hard failure)
    stats_row = canonical_df.agg(
        F.countDistinct("user_id").alias("unique_users"),
        F.countDistinct("item_id").alias("unique_items"),
        F.min("unix_timestamp").alias("min_unix_timestamp"),
        F.max("unix_timestamp").alias("max_unix_timestamp"),
        F.avg("rating").alias("rating_mean"),
        F.sum(F.when(F.col("rating") >= F.lit(4.0), 1).otherwise(0)).alias("positive_rows"),
        F.sum(F.when((F.col("unix_timestamp") % F.lit(86400)) == 0, 1).otherwise(0)).alias(
            "daily_utc_aligned_rows"
        ),
        F.sum(F.when(F.col("timestamp_utc").isNull(), 1).otherwise(0)).alias("null_timestamp_utc"),
    ).first()

    if int(stats_row["null_timestamp_utc"] or 0) > 0:
        raise DataContractError("Null values produced in derived timestamp_utc column.")

    rating_counts_rows = (
        canonical_df.groupBy("rating").agg(F.count(F.lit(1)).alias("cnt")).orderBy("rating").collect()
    )
    rating_counts = {str(float(r["rating"])): int(r["cnt"]) for r in rating_counts_rows}

    daily_aligned = int(stats_row["daily_utc_aligned_rows"] or 0)
    non_daily = total_rows - daily_aligned
    min_ts = int(stats_row["min_unix_timestamp"])
    max_ts = int(stats_row["max_unix_timestamp"])

    validation_stats: Dict[str, Any] = {
        "source_columns": col_map,
        "source_types": {k: schema_by_name[v].simpleString() for k, v in col_map.items()},
        "total_rows": total_rows,
        "unique_pairs": unique_pairs,
        "duplicate_rows": 0,
        "unique_users": int(stats_row["unique_users"]),
        "unique_items": int(stats_row["unique_items"]),
        "positive_rows": int(stats_row["positive_rows"]),
        "positive_share": float(stats_row["positive_rows"] / total_rows),
        "rating_mean": float(stats_row["rating_mean"]),
        "rating_counts": rating_counts,
        "min_unix_timestamp": min_ts,
        "max_unix_timestamp": max_ts,
        "min_timestamp_utc": _iso_utc(min_ts),
        "max_timestamp_utc": _iso_utc(max_ts),
        "timestamp_granularity": {
            "daily_utc_aligned_rows": daily_aligned,
            "non_daily_utc_rows": non_daily,
            "all_daily_utc": non_daily == 0,
        },
        "invalid_counts": invalid_counts,
    }
    return canonical_df, validation_stats


def _partition_summary(df: DataFrame, name: str, rule: str) -> Dict[str, Any]:
    row = df.agg(
        F.count(F.lit(1)).alias("rows"),
        F.countDistinct("user_id").alias("unique_users"),
        F.countDistinct("item_id").alias("unique_items"),
        F.min("unix_timestamp").alias("min_ts"),
        F.max("unix_timestamp").alias("max_ts"),
        F.avg("rating").alias("rating_mean"),
        F.sum(F.when(F.col("rating") >= F.lit(4.0), 1).otherwise(0)).alias("positive_rows"),
    ).first()
    n_rows = int(row["rows"])
    min_ts = int(row["min_ts"]) if row["min_ts"] is not None else None
    max_ts = int(row["max_ts"]) if row["max_ts"] is not None else None
    pos_rows = int(row["positive_rows"] or 0)
    return {
        "partition": name,
        "rule": rule,
        "rows": n_rows,
        "unique_users": int(row["unique_users"]),
        "unique_items": int(row["unique_items"]),
        "min_unix_timestamp": min_ts,
        "max_unix_timestamp": max_ts,
        "min_date_utc": _date_utc(min_ts),
        "max_date_utc": _date_utc(max_ts),
        "rating_mean": float(row["rating_mean"]) if n_rows > 0 else None,
        "positive_rows": pos_rows,
        "positive_share": float(pos_rows / n_rows) if n_rows > 0 else None,
    }


def split_g1_temporal(
    canonical_df: DataFrame,
    t1_unix: int = G1_T1_UNIX,
    t2_unix: int = G1_T2_UNIX,
) -> Tuple[Dict[str, DataFrame], Dict[str, Any]]:
    """Split canonical interactions using half-open UTC boundaries [ -inf, T1 ), [ T1, T2 ), [ T2, +inf ).

    Verifies exact row conservation, strict chronology, and pairwise disjointness.
    """
    if t1_unix >= t2_unix:
        raise ValueError(f"Expected t1_unix < t2_unix, got t1={t1_unix}, t2={t2_unix}")

    train_df = canonical_df.where(F.col("unix_timestamp") < F.lit(t1_unix))
    val_df = canonical_df.where(
        (F.col("unix_timestamp") >= F.lit(t1_unix)) & (F.col("unix_timestamp") < F.lit(t2_unix))
    )
    test_df = canonical_df.where(F.col("unix_timestamp") >= F.lit(t2_unix))

    total_rows = canonical_df.count()
    train_stats = _partition_summary(train_df, "train", f"unix_timestamp < {t1_unix}")
    val_stats = _partition_summary(val_df, "val", f"{t1_unix} <= unix_timestamp < {t2_unix}")
    test_stats = _partition_summary(test_df, "test", f"unix_timestamp >= {t2_unix}")

    sum_rows = train_stats["rows"] + val_stats["rows"] + test_stats["rows"]
    if sum_rows != total_rows:
        raise DataContractError(
            f"Partition conservation violated: train+val+test={sum_rows} != total={total_rows}"
        )

    # Strict chronology checks on non-empty partitions
    if train_stats["rows"] > 0 and train_stats["max_unix_timestamp"] >= t1_unix:
        raise DataContractError("Chronology violation: train max timestamp >= T1")
    if val_stats["rows"] > 0 and (
        val_stats["min_unix_timestamp"] < t1_unix or val_stats["max_unix_timestamp"] >= t2_unix
    ):
        raise DataContractError("Chronology violation: val timestamps outside [T1, T2)")
    if test_stats["rows"] > 0 and test_stats["min_unix_timestamp"] < t2_unix:
        raise DataContractError("Chronology violation: test min timestamp < T2")

    # Explicit pair disjointness verification across partitions
    overlap_tv = train_df.select("user_id", "item_id").join(
        val_df.select("user_id", "item_id"), on=["user_id", "item_id"], how="inner"
    ).count()
    overlap_tt = train_df.select("user_id", "item_id").join(
        test_df.select("user_id", "item_id"), on=["user_id", "item_id"], how="inner"
    ).count()
    overlap_vt = val_df.select("user_id", "item_id").join(
        test_df.select("user_id", "item_id"), on=["user_id", "item_id"], how="inner"
    ).count()
    if overlap_tv > 0 or overlap_tt > 0 or overlap_vt > 0:
        raise DataContractError(
            f"Partition pair overlap detected: train-val={overlap_tv}, train-test={overlap_tt}, val-test={overlap_vt}"
        )

    for p in (train_stats, val_stats, test_stats):
        p["share"] = float(p["rows"] / total_rows) if total_rows > 0 else 0.0

    split_stats = {
        "cutoffs": {
            "t1_unix": int(t1_unix),
            "t1_utc": _iso_utc(t1_unix),
            "t2_unix": int(t2_unix),
            "t2_utc": _iso_utc(t2_unix),
            "rule": "Train: t < T1 | Val: T1 <= t < T2 | Test: t >= T2 (half-open UTC)",
        },
        "total_rows": total_rows,
        "conservation_verified": True,
        "strict_chronology_verified": True,
        "pair_overlaps": {
            "train_val": overlap_tv,
            "train_test": overlap_tt,
            "val_test": overlap_vt,
        },
        "partitions": {
            "train": train_stats,
            "val": val_stats,
            "test": test_stats,
        },
    }
    return {"train": train_df, "val": val_df, "test": test_df}, split_stats


def _check_no_overwrite(paths: Tuple[Path, ...], force: bool) -> None:
    if force:
        return
    existing = [str(p) for p in paths if p.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing protocol_v1 outputs without --force: "
            + ", ".join(existing)
        )


def _assert_etl_namespace_isolated(dataset_id: str, split_id: str, output_dir: Path) -> None:
    """Prevent cross-dataset writes into the Electronics protocol_v1 or MovieLens namespaces."""
    resolved = output_dir.resolve()
    repo_root = Path(__file__).resolve().parents[2]
    electronics_dir = (repo_root / "data/processed/protocol_v1").resolve()
    ml1m_dir = (repo_root / "data/processed/movielens_1m").resolve()

    if dataset_id == ML1M_DATASET_ID and split_id != ML1M_SPLIT_ID:
        raise ValueError(f"Dataset {ML1M_DATASET_ID!r} must use split_id {ML1M_SPLIT_ID!r}, got {split_id!r}")
    if dataset_id == DEFAULT_DATASET_ID and split_id != DEFAULT_SPLIT_ID:
        raise ValueError(f"Dataset {DEFAULT_DATASET_ID!r} must use split_id {DEFAULT_SPLIT_ID!r}, got {split_id!r}")
    if (dataset_id == ML1M_DATASET_ID or split_id == ML1M_SPLIT_ID) and "protocol_v1" in resolved.parts:
        raise ValueError(f"Refusing to write MovieLens outputs under protocol_v1 path: {output_dir}")
    if (resolved == electronics_dir or electronics_dir in resolved.parents) and (
        dataset_id != DEFAULT_DATASET_ID or split_id != DEFAULT_SPLIT_ID
    ):
        raise ValueError(f"Refusing to write non-Electronics dataset/split ({dataset_id}, {split_id}) into {output_dir}")
    if (resolved == ml1m_dir or ml1m_dir in resolved.parents) and (
        dataset_id != ML1M_DATASET_ID or split_id != ML1M_SPLIT_ID
    ):
        raise ValueError(f"Refusing to write non-MovieLens dataset/split ({dataset_id}, {split_id}) into {output_dir}")


def prepare_protocol_data(
    input_path: Path,
    output_dir: Path,
    split_id: str = DEFAULT_SPLIT_ID,
    dataset_id: str = DEFAULT_DATASET_ID,
    t1_unix: Optional[int] = None,
    t2_unix: Optional[int] = None,
    force: bool = False,
    spark: Optional[SparkSession] = None,
) -> PrepareDataResult:
    """Run canonical data validation, write canonical Parquet, and materialize temporal partitions."""
    if split_id not in APPROVED_SPLIT_CUTOFFS:
        raise ValueError(
            f"Unsupported split_id '{split_id}'. Approved split IDs: {sorted(APPROVED_SPLIT_CUTOFFS)}"
        )
    _assert_etl_namespace_isolated(dataset_id, split_id, Path(output_dir))
    default_t1, default_t2 = APPROVED_SPLIT_CUTOFFS[split_id]
    eff_t1 = default_t1 if t1_unix is None else int(t1_unix)
    eff_t2 = default_t2 if t2_unix is None else int(t2_unix)

    t0 = time.perf_counter()
    canonical_path = output_dir / "canonical" / "interactions.parquet"
    dataset_manifest_path = output_dir / "dataset_manifest.json"
    split_dir = output_dir / "splits" / split_id
    split_manifest_path = split_dir / "split_manifest.json"
    part_paths = (
        split_dir / "train.parquet",
        split_dir / "val.parquet",
        split_dir / "test.parquet",
    )

    _check_no_overwrite(
        (canonical_path, dataset_manifest_path, split_manifest_path, *part_paths),
        force=force,
    )

    logger.info(f"Computing SHA-256 fingerprint for raw dataset: {input_path}")
    file_size_bytes = input_path.stat().st_size
    dataset_fingerprint = compute_file_sha256(input_path)

    owns_spark = spark is None
    spark_session = spark if spark is not None else get_spark("amazon-recommender-protocol-etl")
    spark_session.conf.set("spark.sql.session.timeZone", "UTC")

    try:
        logger.info(f"Reading raw reviews from {input_path} (FAILFAST mode, UTC session)")
        raw_df = _read_raw_reviews(spark_session, input_path)

        logger.info("Validating data contract before canonical casts")
        canonical_df, validation_stats = validate_and_canonicalize(raw_df)
        canonical_df = canonical_df.cache()

        logger.info(
            f"Validated {validation_stats['total_rows']:,} interactions "
            f"({validation_stats['unique_users']:,} users x {validation_stats['unique_items']:,} items, "
            f"0 duplicates, all_daily_utc={validation_stats['timestamp_granularity']['all_daily_utc']})"
        )

        # Write canonical table sorted deterministically
        canonical_path.parent.mkdir(parents=True, exist_ok=True)
        (
            canonical_df.repartition(8)
            .sortWithinPartitions("unix_timestamp", "user_id", "item_id")
            .write.mode("overwrite")
            .parquet(str(canonical_path))
        )
        logger.info(f"Wrote canonical interactions to {canonical_path}")

        # Split temporal partitions
        logger.info(f"Materializing {split_id} global temporal partitions under {split_dir}")
        partitions, split_stats = split_g1_temporal(canonical_df, t1_unix=eff_t1, t2_unix=eff_t2)

        split_dir.mkdir(parents=True, exist_ok=True)
        write_parts = {"train": 8, "val": 2, "test": 2}
        for name, n_files in write_parts.items():
            out_path = split_dir / f"{name}.parquet"
            (
                partitions[name]
                .repartition(n_files)
                .sortWithinPartitions("unix_timestamp", "user_id", "item_id")
                .write.mode("overwrite")
                .parquet(str(out_path))
            )
            p_info = split_stats["partitions"][name]
            logger.info(
                f"Wrote {name}: {p_info['rows']:,} rows "
                f"({p_info['unique_users']:,} users, {p_info['unique_items']:,} items, "
                f"{p_info['min_date_utc']}..{p_info['max_date_utc']})"
            )

        elapsed_sec = round(time.perf_counter() - t0, 3)
        git_prov = collect_git_provenance(Path(__file__).resolve().parents[2])
        created_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        software_versions = {
            "python": platform.python_version(),
            "pyspark": spark_session.version,
        }

        dataset_manifest: Dict[str, Any] = {
            "protocol_version": PROTOCOL_VERSION,
            "dataset_id": dataset_id,
            "source_path": str(input_path),
            "source_file_size_bytes": file_size_bytes,
            "dataset_fingerprint_sha256": dataset_fingerprint,
            "canonical_path": str(canonical_path),
            "schema": {
                "user_id": "string",
                "item_id": "string",
                "rating": "double",
                "unix_timestamp": "int64",
                "timestamp_utc": "timestamp_utc",
            },
            "validation": validation_stats,
            "created_at_utc": created_at_utc,
            "elapsed_sec": elapsed_sec,
            "software_versions": software_versions,
            **git_prov,
        }

        split_manifest: Dict[str, Any] = {
            "protocol_version": PROTOCOL_VERSION,
            "dataset_id": dataset_id,
            "dataset_fingerprint_sha256": dataset_fingerprint,
            "split_id": split_id,
            "split_dir": str(split_dir),
            **split_stats,
            "created_at_utc": created_at_utc,
            "elapsed_sec": elapsed_sec,
            "software_versions": software_versions,
            **git_prov,
        }

        dataset_manifest_path.write_text(json.dumps(dataset_manifest, indent=2) + "\n")
        split_manifest_path.write_text(json.dumps(split_manifest, indent=2) + "\n")
        logger.info(f"Wrote dataset manifest ({dataset_manifest_path}) and split manifest ({split_manifest_path})")

        canonical_df.unpersist()

        return PrepareDataResult(
            canonical_path=canonical_path,
            dataset_manifest_path=dataset_manifest_path,
            split_dir=split_dir,
            split_manifest_path=split_manifest_path,
            dataset_manifest=dataset_manifest,
            split_manifest=split_manifest,
        )
    finally:
        if owns_spark:
            spark_session.stop()


__all__ = [
    "ALLOWED_RATINGS",
    "APPROVED_SPLIT_CUTOFFS",
    "CANONICAL_COLUMNS",
    "DEFAULT_DATASET_ID",
    "DEFAULT_SPLIT_ID",
    "DataContractError",
    "G1_T1_UNIX",
    "G1_T1_UTC",
    "G1_T2_UNIX",
    "G1_T2_UTC",
    "ML1M_DATASET_ID",
    "ML1M_SPLIT_ID",
    "ML1M_T1_UNIX",
    "ML1M_T1_UTC",
    "ML1M_T2_UNIX",
    "ML1M_T2_UTC",
    "PROTOCOL_VERSION",
    "PrepareDataResult",
    "collect_git_provenance",
    "compute_file_sha256",
    "prepare_protocol_data",
    "split_g1_temporal",
    "validate_and_canonicalize",
]
