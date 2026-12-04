"""Leak-free evaluation snapshot construction and loading for Protocol v1.

Builds the two approved G1 benchmark snapshots:
  - dev_train_to_val:       H = train,         E = val  (cutoff 2014-01-01T00:00:00Z)
  - final_trainval_to_test: H = train + val,   E = test (cutoff 2014-04-01T00:00:00Z)

Design invariants:
  1. `build_history_artifacts` receives ONLY history H and cutoff_unix — it has no access
     to evaluation data E, preventing future leakage by construction.
  2. `build_evaluation_artifacts` reads frozen history artifacts + E without mutating history.
  3. Future model training and baseline fitting load `HistoryArtifacts` via
     `load_history_artifacts()` without ever loading evaluation targets.
  4. User and item indices are dense int32 (0..N-1) sorted in canonical UTF-8 codepoint order,
     so integer tie-breaking matches canonical ID tie-breaking identically.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

PROTOCOL_VERSION = "v1.0"
DEFAULT_DATASET_ID = "amazon_electronics_5core"
DEFAULT_SPLIT_ID = "g1"
RECENT_WINDOW_DAYS = 90
POSITIVE_RATING_THRESHOLD = 4.0
EVAL_K_VALUES = (5, 10, 20)

ACTIVITY_BINS = ("1-2", "3-4", "5-9", "10-19", "20+")
POP_TIER_ORDER = ("head", "mid_tail", "tail")
POP_TIER_TO_ID = {"head": 0, "mid_tail": 1, "tail": 2}

SNAPSHOT_SPECS: Dict[str, Dict[str, Any]] = {
    "dev_train_to_val": {
        "history_partitions": ("train",),
        "eval_partition": "val",
        "cutoff_unix": 1388534400,  # 2014-01-01T00:00:00Z
        "cutoff_utc": "2014-01-01T00:00:00Z",
        "stage": "development",
    },
    "final_trainval_to_test": {
        "history_partitions": ("train", "val"),
        "eval_partition": "test",
        "cutoff_unix": 1396310400,  # 2014-04-01T00:00:00Z
        "cutoff_utc": "2014-04-01T00:00:00Z",
        "stage": "final",
    },
}

ML1M_SPLIT_ID = "ml1m_g1"
ML1M_DATASET_ID = "movielens_1m"
ML1M_SNAPSHOT_SPECS: Dict[str, Dict[str, Any]] = {
    "ml1m_dev_train_to_val": {
        "history_partitions": ("train",),
        "eval_partition": "val",
        "cutoff_unix": 975715200,  # 2000-12-02T00:00:00Z
        "cutoff_utc": "2000-12-02T00:00:00Z",
        "stage": "development",
    },
    "ml1m_final_trainval_to_test": {
        "history_partitions": ("train", "val"),
        "eval_partition": "test",
        "cutoff_unix": 978134400,  # 2000-12-30T00:00:00Z
        "cutoff_utc": "2000-12-30T00:00:00Z",
        "stage": "final",
    },
}

SPLIT_SNAPSHOT_SPECS: Dict[str, Dict[str, Dict[str, Any]]] = {
    DEFAULT_SPLIT_ID: SNAPSHOT_SPECS,
    ML1M_SPLIT_ID: ML1M_SNAPSHOT_SPECS,
}


@dataclass(frozen=True)
class HistoryArtifacts:
    """History-only snapshot artifacts safe for model training and baseline fitting."""

    history_dir: Path
    mapping_version: str
    cutoff_unix: int
    num_users: int
    num_items: int
    user_ids: np.ndarray  # str (|U_H|,) ordered by user_idx
    item_ids: np.ndarray  # str (|I_H|,) ordered by item_idx
    seen_indptr: np.ndarray  # int64 (|U_H| + 1,)
    seen_indices: np.ndarray  # int32 (|H|,) sorted ascending per user
    hist_pop_order: np.ndarray  # int32 (|I_H|,) item_idx sorted by (-hist_pos, item_idx)
    recent_pop_order: np.ndarray  # int32 (|I_H|,) sorted by (-recent_90d_pos, -hist_pos, item_idx)
    item_pop_tier_ids: np.ndarray  # int8 (|I_H|,): 0=head, 1=mid_tail, 2=tail
    user_hist_total: np.ndarray  # int32 (|U_H|,)
    user_hist_pos: np.ndarray  # int32 (|U_H|,)
    user_activity_bins: np.ndarray  # str (|U_H|,)
    history_interactions_path: Path
    history_positives_path: Path
    manifest: Dict[str, Any]


@dataclass(frozen=True)
class CohortTargets:
    """Compact CSR representation of relevant future targets for a single evaluation cohort."""

    cohort_name: str  # "rule_a" | "rule_b" | "cold_users"
    user_indices: np.ndarray  # int32 (N_u,); -1 for cold users
    eval_user_ids: np.ndarray  # str (N_u,) canonical user_id
    target_indptr: np.ndarray  # int64 (N_u + 1,)
    target_item_indices: np.ndarray  # int32 (total_targets,)
    num_unseen_candidates: np.ndarray  # int32 (N_u,) = |C_u|
    activity_bins: np.ndarray  # str (N_u,)
    hist_pos_counts: np.ndarray  # int32 (N_u,)


@dataclass(frozen=True)
class EvaluationSnapshot:
    """Full snapshot (history + evaluation) used by the offline evaluation engine."""

    snapshot_id: str
    snapshot_dir: Path
    history: HistoryArtifacts
    cohorts: Dict[str, CohortTargets]  # keys: "rule_a", "rule_b", "cold_users"
    warm_rating_user_idx: np.ndarray  # int32 (N_warm_pairs,)
    warm_rating_item_idx: np.ndarray  # int32 (N_warm_pairs,)
    warm_rating_true: np.ndarray  # float64 (N_warm_pairs,)
    eligibility_diagnostics: Dict[str, Any]
    manifest: Dict[str, Any]


@dataclass(frozen=True)
class SnapshotBuildResult:
    snapshot_id: str
    snapshot_dir: Path
    manifest_path: Path
    history_manifest: Dict[str, Any]
    eligibility_diagnostics: Dict[str, Any]
    snapshot_manifest: Dict[str, Any]


def _iso_utc(unix_ts: int) -> str:
    return datetime.fromtimestamp(int(unix_ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _collect_git_provenance(repo_root: Optional[Path] = None) -> Dict[str, Any]:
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


def compute_mapping_fingerprint(user_ids: Sequence[str], item_ids: Sequence[str]) -> str:
    """Compute an unambiguous, deterministic SHA-256 fingerprint over ordered ID lists.

    Uses 4-byte big-endian length-prefixed UTF-8 framing so no ID value can collide
    with structural delimiters.
    """
    h = hashlib.sha256()
    h.update(b"protocol_v1_mapping\n")
    h.update(f"users:{len(user_ids)}\n".encode("ascii"))
    for uid in user_ids:
        b = str(uid).encode("utf-8")
        h.update(len(b).to_bytes(4, "big"))
        h.update(b)
    h.update(f"items:{len(item_ids)}\n".encode("ascii"))
    for iid in item_ids:
        b = str(iid).encode("utf-8")
        h.update(len(b).to_bytes(4, "big"))
        h.update(b)
    return h.hexdigest()


def _assign_activity_bins(counts: np.ndarray) -> np.ndarray:
    """Map historical total review counts (>= 1) to frozen protocol activity bins."""
    bins = np.empty(len(counts), dtype="<U5")
    bins[(counts >= 1) & (counts <= 2)] = "1-2"
    bins[(counts >= 3) & (counts <= 4)] = "3-4"
    bins[(counts >= 5) & (counts <= 9)] = "5-9"
    bins[(counts >= 10) & (counts <= 19)] = "10-19"
    bins[counts >= 20] = "20+"
    if np.any(counts < 1):
        raise ValueError("Historical user activity count must be >= 1 for all users in U_H.")
    return bins


def _assign_pop_tiers(hist_pop_rank: np.ndarray, n_items: int) -> Tuple[np.ndarray, Dict[str, int]]:
    """Assign head (top 1%), mid_tail (next 19%), tail (remaining 80%) via floor boundaries."""
    if n_items == 0:
        return np.empty(0, dtype="<U8"), {"head": 0, "mid_tail": 0, "tail": 0}
    n_head = max(1, math.floor(0.01 * n_items))
    n_top20 = max(n_head, math.floor(0.20 * n_items))

    tiers = np.full(n_items, "tail", dtype="<U8")
    tiers[hist_pop_rank < n_top20] = "mid_tail"
    tiers[hist_pop_rank < n_head] = "head"

    counts = {
        "head": int(n_head),
        "mid_tail": int(n_top20 - n_head),
        "tail": int(n_items - n_top20),
    }
    return tiers, counts


def _quantiles_summary(arr: np.ndarray) -> Dict[str, float]:
    if len(arr) == 0:
        return {}
    qs = [0.0, 0.25, 0.50, 0.75, 0.90, 0.95, 1.0]
    vals = np.quantile(arr, qs)
    labels = ["min", "p25", "median", "p75", "p90", "p95", "max"]
    out = {lbl: float(v) for lbl, v in zip(labels, vals)}
    out["mean"] = float(np.mean(arr))
    return out


def _validate_partition_df(df: pd.DataFrame, name: str) -> None:
    required = {"user_id", "item_id", "rating", "unix_timestamp"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{name} DataFrame missing required columns: {sorted(missing)}")
    if len(df) == 0:
        raise ValueError(f"{name} DataFrame must not be empty.")
    if df[["user_id", "item_id", "rating", "unix_timestamp"]].isna().any().any():
        raise ValueError(f"{name} DataFrame contains null values in required columns.")
    if df.duplicated(subset=["user_id", "item_id"]).any():
        n_dup = int(df.duplicated(subset=["user_id", "item_id"]).sum())
        raise ValueError(f"{name} DataFrame contains {n_dup} duplicate (user_id, item_id) pairs.")


def _write_parquet_table(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, str(path), compression="snappy")


def build_history_artifacts(
    history_df: pd.DataFrame,
    cutoff_unix: int,
    output_dir: Path,
    recent_window_days: int = RECENT_WINDOW_DAYS,
    force: bool = False,
) -> Dict[str, Any]:
    """Build all history-only snapshot artifacts strictly from H and cutoff_unix.

    Does not accept or inspect any evaluation partition data.
    """
    _validate_partition_df(history_df, "history_df")

    if output_dir.exists() and any(output_dir.iterdir()) and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing history artifacts at {output_dir} without force=True."
        )

    ts_raw = history_df["unix_timestamp"].to_numpy(dtype=np.int64)
    if int(ts_raw.max()) >= int(cutoff_unix):
        raise ValueError(
            f"History leakage guard failed: max(history unix_timestamp)={int(ts_raw.max())} "
            f">= cutoff_unix={int(cutoff_unix)}"
        )

    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Deterministic canonical mappings (UTF-8 codepoint ascending order)
    user_ids_list = sorted(history_df["user_id"].astype(str).unique().tolist())
    item_ids_list = sorted(history_df["item_id"].astype(str).unique().tolist())
    n_users = len(user_ids_list)
    n_items = len(item_ids_list)

    mapping_version = compute_mapping_fingerprint(user_ids_list, item_ids_list)

    user_id_to_idx = {uid: idx for idx, uid in enumerate(user_ids_list)}
    item_id_to_idx = {iid: idx for idx, iid in enumerate(item_ids_list)}

    user_map_table = pa.table(
        {
            "user_idx": pa.array(np.arange(n_users, dtype=np.int32), type=pa.int32()),
            "user_id": pa.array(user_ids_list, type=pa.string()),
        }
    )
    item_map_table = pa.table(
        {
            "item_idx": pa.array(np.arange(n_items, dtype=np.int32), type=pa.int32()),
            "item_id": pa.array(item_ids_list, type=pa.string()),
        }
    )
    _write_parquet_table(user_map_table, output_dir / "user_map.parquet")
    _write_parquet_table(item_map_table, output_dir / "item_map.parquet")

    # 2. Index interactions and sort deterministically by (user_idx, item_idx)
    u_idx = history_df["user_id"].astype(str).map(user_id_to_idx).to_numpy(dtype=np.int32)
    i_idx = history_df["item_id"].astype(str).map(item_id_to_idx).to_numpy(dtype=np.int32)
    ratings = history_df["rating"].to_numpy(dtype=np.float64)

    order = np.lexsort((i_idx, u_idx))
    u_idx = u_idx[order]
    i_idx = i_idx[order]
    ratings = ratings[order]
    ts = ts_raw[order]

    # 3. Historical interactions (all ratings 1..5)
    hist_inter_table = pa.table(
        {
            "user_idx": pa.array(u_idx, type=pa.int32()),
            "item_idx": pa.array(i_idx, type=pa.int32()),
            "rating": pa.array(ratings, type=pa.float64()),
            "unix_timestamp": pa.array(ts, type=pa.int64()),
        }
    )
    _write_parquet_table(hist_inter_table, output_dir / "history_interactions.parquet")

    # 4. Positive-only historical interactions (rating >= 4.0, binary weight = 1.0)
    is_pos = ratings >= POSITIVE_RATING_THRESHOLD
    n_pos = int(np.sum(is_pos))
    hist_pos_table = pa.table(
        {
            "user_idx": pa.array(u_idx[is_pos], type=pa.int32()),
            "item_idx": pa.array(i_idx[is_pos], type=pa.int32()),
            "unix_timestamp": pa.array(ts[is_pos], type=pa.int64()),
            "weight": pa.array(np.ones(n_pos, dtype=np.float32), type=pa.float32()),
        }
    )
    _write_parquet_table(hist_pos_table, output_dir / "history_positives.parquet")

    # 5. All-rating seen-item CSR (u_idx, i_idx already sorted ascending by (user_idx, item_idx))
    user_total_counts = np.bincount(u_idx, minlength=n_users).astype(np.int32)
    seen_indptr = np.zeros(n_users + 1, dtype=np.int64)
    np.cumsum(user_total_counts, out=seen_indptr[1:])
    np.savez(
        output_dir / "seen_items_csr.npz",
        indptr=seen_indptr,
        indices=i_idx.astype(np.int32),
    )

    # 6. User historical activity statistics and segments
    user_pos_counts = np.bincount(u_idx[is_pos], minlength=n_users).astype(np.int32)
    user_activity_bins = _assign_activity_bins(user_total_counts)
    user_stats_table = pa.table(
        {
            "user_idx": pa.array(np.arange(n_users, dtype=np.int32), type=pa.int32()),
            "user_id": pa.array(user_ids_list, type=pa.string()),
            "hist_total_count": pa.array(user_total_counts, type=pa.int32()),
            "hist_pos_count": pa.array(user_pos_counts, type=pa.int32()),
            "activity_bin": pa.array(user_activity_bins.tolist(), type=pa.string()),
        }
    )
    _write_parquet_table(user_stats_table, output_dir / "user_history_stats.parquet")

    # 7. Historical & Recent (90-day) Popularity statistics and item popularity tiers
    item_idx_arr = np.arange(n_items, dtype=np.int32)
    item_total_counts = np.bincount(i_idx, minlength=n_items).astype(np.int64)
    item_pos_counts = np.bincount(i_idx[is_pos], minlength=n_items).astype(np.int64)

    recent_start_unix = int(cutoff_unix) - int(recent_window_days) * 86400
    in_recent_pos = is_pos & (ts >= recent_start_unix) & (ts < int(cutoff_unix))
    item_recent_pos_counts = np.bincount(i_idx[in_recent_pos], minlength=n_items).astype(np.int64)

    # Historical Popularity tie-breaking: (-hist_pos_count, canonical item_idx ASC)
    hist_pop_order = np.lexsort((item_idx_arr, -item_pos_counts)).astype(np.int32)
    hist_pop_rank = np.empty(n_items, dtype=np.int32)
    hist_pop_rank[hist_pop_order] = np.arange(n_items, dtype=np.int32)

    # Recent Popularity tie-breaking: (-recent_90d_pos_count, -hist_pos_count, canonical item_idx ASC)
    recent_pop_order = np.lexsort(
        (item_idx_arr, -item_pos_counts, -item_recent_pos_counts)
    ).astype(np.int32)
    recent_pop_rank = np.empty(n_items, dtype=np.int32)
    recent_pop_rank[recent_pop_order] = np.arange(n_items, dtype=np.int32)

    pop_tiers, tier_counts = _assign_pop_tiers(hist_pop_rank, n_items)

    item_pop_table = pa.table(
        {
            "item_idx": pa.array(item_idx_arr, type=pa.int32()),
            "item_id": pa.array(item_ids_list, type=pa.string()),
            "hist_total_count": pa.array(item_total_counts, type=pa.int64()),
            "hist_pos_count": pa.array(item_pos_counts, type=pa.int64()),
            "recent_90d_pos_count": pa.array(item_recent_pos_counts, type=pa.int64()),
            "hist_pop_rank": pa.array(hist_pop_rank, type=pa.int32()),
            "recent_pop_rank": pa.array(recent_pop_rank, type=pa.int32()),
            "pop_tier": pa.array(pop_tiers.tolist(), type=pa.string()),
        }
    )
    _write_parquet_table(item_pop_table, output_dir / "item_popularity.parquet")

    activity_bin_counts = {
        b: int(np.sum(user_activity_bins == b)) for b in ACTIVITY_BINS
    }

    history_manifest: Dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "mapping_version": mapping_version,
        "cutoff_unix": int(cutoff_unix),
        "cutoff_utc": _iso_utc(cutoff_unix),
        "recent_window_days": int(recent_window_days),
        "recent_window_start_unix": recent_start_unix,
        "recent_window_start_utc": _iso_utc(recent_start_unix),
        "recent_window_end_unix": int(cutoff_unix),
        "recent_window_end_utc": _iso_utc(cutoff_unix),
        "recent_window_rule": "[cutoff_unix - recent_window_days * 86400, cutoff_unix)",
        "num_interactions": int(len(u_idx)),
        "num_positive_interactions": n_pos,
        "positive_share": float(n_pos / len(u_idx)),
        "num_recent_positive_interactions": int(np.sum(in_recent_pos)),
        "num_users": n_users,
        "num_items": n_items,
        "num_users_with_zero_positives": int(np.sum(user_pos_counts == 0)),
        "num_items_with_zero_positives": int(np.sum(item_pos_counts == 0)),
        "global_mean_rating": float(np.mean(ratings)),
        "global_std_rating": float(np.std(ratings, ddof=0)),
        "min_unix_timestamp": int(ts.min()),
        "max_unix_timestamp": int(ts.max()),
        "min_timestamp_utc": _iso_utc(int(ts.min())),
        "max_timestamp_utc": _iso_utc(int(ts.max())),
        "user_activity_bin_counts": activity_bin_counts,
        "item_popularity_tier_counts": tier_counts,
        "item_popularity_tier_rule": {
            "head": "rank < max(1, floor(0.01 * |I_H|))",
            "mid_tail": "head_end <= rank < max(head_end, floor(0.20 * |I_H|))",
            "tail": "rank >= mid_tail_end",
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    (output_dir / "history_manifest.json").write_text(json.dumps(history_manifest, indent=2) + "\n")
    return history_manifest


def load_history_artifacts(path: Path) -> HistoryArtifacts:
    """Load ONLY history artifacts (never touches evaluation/ targets).

    Accepts either a snapshot directory (containing `history/`) or a direct `history/` path.
    """
    history_dir = path / "history" if (path / "history").is_dir() else path
    manifest_path = history_dir / "history_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"history_manifest.json not found in {history_dir}")

    manifest = json.loads(manifest_path.read_text())

    user_map_df = pq.read_table(history_dir / "user_map.parquet").to_pandas()
    item_map_df = pq.read_table(history_dir / "item_map.parquet").to_pandas()
    user_stats_df = pq.read_table(history_dir / "user_history_stats.parquet").to_pandas()
    item_pop_df = pq.read_table(history_dir / "item_popularity.parquet").to_pandas()

    seen_npz = np.load(history_dir / "seen_items_csr.npz", allow_pickle=False)
    seen_indptr = seen_npz["indptr"].astype(np.int64)
    seen_indices = seen_npz["indices"].astype(np.int32)

    # Ensure arrays are aligned to 0..N-1 order
    user_map_df = user_map_df.sort_values("user_idx", kind="mergesort")
    item_map_df = item_map_df.sort_values("item_idx", kind="mergesort")
    user_stats_df = user_stats_df.sort_values("user_idx", kind="mergesort")
    item_pop_df = item_pop_df.sort_values("item_idx", kind="mergesort")

    n_items = len(item_map_df)
    hist_pop_order = np.empty(n_items, dtype=np.int32)
    hist_pop_order[item_pop_df["hist_pop_rank"].to_numpy(dtype=np.int32)] = item_pop_df[
        "item_idx"
    ].to_numpy(dtype=np.int32)

    recent_pop_order = np.empty(n_items, dtype=np.int32)
    recent_pop_order[item_pop_df["recent_pop_rank"].to_numpy(dtype=np.int32)] = item_pop_df[
        "item_idx"
    ].to_numpy(dtype=np.int32)

    item_pop_tier_ids = (
        item_pop_df["pop_tier"].map(POP_TIER_TO_ID).to_numpy(dtype=np.int8)
    )

    return HistoryArtifacts(
        history_dir=history_dir,
        mapping_version=str(manifest["mapping_version"]),
        cutoff_unix=int(manifest["cutoff_unix"]),
        num_users=len(user_map_df),
        num_items=n_items,
        user_ids=np.array(user_map_df["user_id"].astype(str).tolist(), dtype=str),
        item_ids=np.array(item_map_df["item_id"].astype(str).tolist(), dtype=str),
        seen_indptr=seen_indptr,
        seen_indices=seen_indices,
        hist_pop_order=hist_pop_order,
        recent_pop_order=recent_pop_order,
        item_pop_tier_ids=item_pop_tier_ids,
        user_hist_total=user_stats_df["hist_total_count"].to_numpy(dtype=np.int32),
        user_hist_pos=user_stats_df["hist_pos_count"].to_numpy(dtype=np.int32),
        user_activity_bins=np.array(
            user_stats_df["activity_bin"].astype(str).tolist(), dtype=str
        ),
        history_interactions_path=history_dir / "history_interactions.parquet",
        history_positives_path=history_dir / "history_positives.parquet",
        manifest=manifest,
    )


def _compute_seen_overlap_mask(
    eval_u_idx: np.ndarray,
    eval_i_idx: np.ndarray,
    seen_indptr: np.ndarray,
    seen_indices: np.ndarray,
    n_items: int,
) -> np.ndarray:
    """Vectorized check of whether each (user_idx, item_idx) pair appears in seen_items CSR."""
    n = len(eval_u_idx)
    seen_mask = np.zeros(n, dtype=bool)
    warm_both = (eval_u_idx >= 0) & (eval_i_idx >= 0)
    if not np.any(warm_both) or len(seen_indices) == 0:
        return seen_mask

    # Build sorted 64-bit composite keys from CSR: key = u * n_items + i
    n_users = len(seen_indptr) - 1
    row_counts = np.diff(seen_indptr)
    hist_u = np.repeat(np.arange(n_users, dtype=np.int64), row_counts)
    hist_keys = hist_u * np.int64(n_items) + seen_indices.astype(np.int64)

    wb_positions = np.flatnonzero(warm_both)
    eval_keys = (
        eval_u_idx[wb_positions].astype(np.int64) * np.int64(n_items)
        + eval_i_idx[wb_positions].astype(np.int64)
    )
    ins = np.searchsorted(hist_keys, eval_keys)
    in_bounds = ins < len(hist_keys)
    matched = np.zeros(len(wb_positions), dtype=bool)
    matched[in_bounds] = hist_keys[ins[in_bounds]] == eval_keys[in_bounds]
    seen_mask[wb_positions] = matched
    return seen_mask


def analytical_precision_references(
    rel_counts: np.ndarray,
    cand_counts: np.ndarray,
    k_values: Sequence[int] = EVAL_K_VALUES,
) -> Dict[str, float]:
    """Oracle and analytical expected-Random Precision@K, macro-averaged over users.

    Single definition shared by snapshot diagnostics and the evaluation metrics
    (Protocol Section 8):
      oracle:           mean( min(K, |R_u|) / K )
      expected random:  mean( min(K, |C_u|) * |R_u| / (K * |C_u|) )
    Empty cohorts yield 0.0 (callers that need "undefined" must check support first).
    """
    rel = np.asarray(rel_counts, dtype=np.int64)
    cand = np.asarray(cand_counts, dtype=np.int64)
    oracle: Dict[str, float] = {}
    expected_random: Dict[str, float] = {}
    for k in k_values:
        if len(rel) == 0:
            oracle[f"oracle_precision_at_{k}"] = 0.0
            expected_random[f"expected_random_precision_at_{k}"] = 0.0
        else:
            oracle[f"oracle_precision_at_{k}"] = float(np.mean(np.minimum(k, rel) / float(k)))
            expected_random[f"expected_random_precision_at_{k}"] = float(
                np.mean(
                    np.minimum(k, cand).astype(np.float64)
                    * rel.astype(np.float64)
                    / (float(k) * cand.astype(np.float64))
                )
            )
    return {**oracle, **expected_random}


def _build_and_save_cohort_csr(
    cohort_name: str,
    cohort_df: pd.DataFrame,
    rel_eval_uid: np.ndarray,
    rel_item_idx: np.ndarray,
    out_path: Path,
) -> Dict[str, Any]:
    """Save compact per-cohort target CSR and compute analytical Oracle / Random references."""
    # cohort_df is already sorted by canonical eval_user_id ASC
    eval_user_ids = cohort_df["eval_user_id"].astype(str).tolist()
    n_cohort = len(eval_user_ids)
    user_indices = cohort_df["user_idx"].to_numpy(dtype=np.int32)
    cand_counts = cohort_df["num_unseen_candidates"].to_numpy(dtype=np.int32)
    activity_bins = cohort_df["activity_bin"].astype(str).tolist()
    hist_pos_counts = cohort_df["hist_pos_count"].to_numpy(dtype=np.int32)
    hist_total_counts = cohort_df["hist_total_count"].to_numpy(dtype=np.int32)

    if n_cohort == 0:
        indptr = np.zeros(1, dtype=np.int64)
        target_items = np.empty(0, dtype=np.int32)
    else:
        uid_to_pos = {uid: pos for pos, uid in enumerate(eval_user_ids)}
        # Filter relevant rows belonging to this cohort
        rel_pos_list = [uid_to_pos.get(uid, -1) for uid in rel_eval_uid]
        rel_pos = np.asarray(rel_pos_list, dtype=np.int32)
        keep = rel_pos >= 0
        kept_pos = rel_pos[keep]
        kept_items = rel_item_idx[keep].astype(np.int32)

        # Sort by (cohort_pos, item_idx)
        ord_idx = np.lexsort((kept_items, kept_pos))
        kept_pos = kept_pos[ord_idx]
        kept_items = kept_items[ord_idx]

        counts = np.bincount(kept_pos, minlength=n_cohort).astype(np.int64)
        if np.any(counts < 1):
            raise ValueError(f"Cohort {cohort_name} contains a user with 0 relevant targets.")
        indptr = np.zeros(n_cohort + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])
        target_items = kept_items

    np.savez(
        out_path,
        user_indices=user_indices,
        eval_user_ids=np.array(eval_user_ids, dtype=str),
        target_indptr=indptr,
        target_item_indices=target_items,
        num_unseen_candidates=cand_counts,
        activity_bins=np.array(activity_bins, dtype=str),
        hist_pos_counts=hist_pos_counts,
    )

    rel_counts = np.diff(indptr).astype(np.int64)

    summary: Dict[str, Any] = {
        "cohort_name": cohort_name,
        "num_users": n_cohort,
        "total_relevant_targets": int(rel_counts.sum()) if n_cohort > 0 else 0,
        "relevant_targets_per_user": _quantiles_summary(rel_counts),
        **analytical_precision_references(rel_counts, cand_counts),
    }
    if cohort_name in ("rule_a", "rule_b"):
        ab_arr = np.array(activity_bins, dtype=str)
        summary["activity_bin_counts"] = {
            b: int(np.sum(ab_arr == b)) for b in ACTIVITY_BINS
        }
        summary["hist_total_quantiles"] = _quantiles_summary(hist_total_counts)
        summary["hist_pos_quantiles"] = _quantiles_summary(hist_pos_counts)
        summary["num_zero_hist_pos_users"] = int(np.sum(hist_pos_counts == 0))
    return summary


def build_evaluation_artifacts(
    history_dir: Path,
    eval_df: pd.DataFrame,
    output_dir: Path,
    force: bool = False,
) -> Dict[str, Any]:
    """Build model-independent evaluation cohorts, targets, warm rating pairs, and diagnostics.

    Reads frozen history artifacts from `history_dir` without modifying them.
    """
    _validate_partition_df(eval_df, "eval_df")

    if output_dir.exists() and any(output_dir.iterdir()) and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing evaluation artifacts at {output_dir} without force=True."
        )

    t0 = time.perf_counter()
    hist = load_history_artifacts(history_dir)

    ts_eval = eval_df["unix_timestamp"].to_numpy(dtype=np.int64)
    if int(ts_eval.min()) < hist.cutoff_unix:
        raise ValueError(
            f"Evaluation chronology guard failed: min(eval unix_timestamp)={int(ts_eval.min())} "
            f"< cutoff_unix={hist.cutoff_unix}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    user_id_to_idx = {uid: idx for idx, uid in enumerate(hist.user_ids.tolist())}
    item_id_to_idx = {iid: idx for idx, iid in enumerate(hist.item_ids.tolist())}

    eval_u_str = eval_df["user_id"].astype(str).to_numpy()
    eval_i_str = eval_df["item_id"].astype(str).to_numpy()
    eval_r = eval_df["rating"].to_numpy(dtype=np.float64)

    eval_u_idx = np.array([user_id_to_idx.get(u, -1) for u in eval_u_str], dtype=np.int32)
    eval_i_idx = np.array([item_id_to_idx.get(i, -1) for i in eval_i_str], dtype=np.int32)

    in_hu = eval_u_idx >= 0
    in_hi = eval_i_idx >= 0
    is_pos = eval_r >= POSITIVE_RATING_THRESHOLD

    seen_mask = _compute_seen_overlap_mask(
        eval_u_idx, eval_i_idx, hist.seen_indptr, hist.seen_indices, hist.num_items
    )
    seen_total = int(np.sum(seen_mask))
    seen_pos = int(np.sum(seen_mask & is_pos))

    # 1. 2x2 warm/cold interaction matrix
    n_eval = len(eval_df)
    ww_mask = in_hu & in_hi
    wc_mask = in_hu & (~in_hi)
    cw_mask = (~in_hu) & in_hi
    cc_mask = (~in_hu) & (~in_hi)

    ww_count = int(np.sum(ww_mask))
    wc_count = int(np.sum(wc_mask))
    cw_count = int(np.sum(cw_mask))
    cc_count = int(np.sum(cc_mask))

    # 2. Common warm-pair rating evaluation table (all ratings 1..5, NOT filtered to positives/Rule B)
    ww_u = eval_u_idx[ww_mask]
    ww_i = eval_i_idx[ww_mask]
    ww_r = eval_r[ww_mask]
    ww_order = np.lexsort((ww_i, ww_u))
    ww_u = ww_u[ww_order]
    ww_i = ww_i[ww_order]
    ww_r = ww_r[ww_order]

    warm_pairs_table = pa.table(
        {
            "user_idx": pa.array(ww_u, type=pa.int32()),
            "item_idx": pa.array(ww_i, type=pa.int32()),
            "rating": pa.array(ww_r, type=pa.float64()),
        }
    )
    _write_parquet_table(warm_pairs_table, output_dir / "warm_rating_pairs.parquet")

    # 3. Positive future target breakdown & cold-item target share
    total_eval_pos = int(np.sum(is_pos))
    pos_in_cat_all = int(np.sum(is_pos & in_hi))
    pos_cold_item_all = int(np.sum(is_pos & (~in_hi)))
    pos_warm_u_all = int(np.sum(is_pos & in_hu))
    pos_warm_u_in_cat = int(np.sum(is_pos & in_hu & in_hi))
    pos_warm_u_cold_item = int(np.sum(is_pos & in_hu & (~in_hi)))
    pos_cold_u_in_cat = int(np.sum(is_pos & (~in_hu) & in_hi))

    is_eligible_target = is_pos & in_hi & (~seen_mask)
    pos_warm_u_in_cat_unseen = int(np.sum(is_eligible_target & in_hu))

    # 4. Per-user cohort membership (model-independent)
    work_df = pd.DataFrame(
        {
            "eval_user_id": eval_u_str,
            "user_idx": eval_u_idx,
            "is_pos": is_pos.astype(np.int32),
            "is_pos_cold_item": (is_pos & (~in_hi)).astype(np.int32),
            "is_eligible_target": is_eligible_target.astype(np.int32),
        }
    )
    per_user = (
        work_df.groupby("eval_user_id", sort=False)
        .agg(
            user_idx=("user_idx", "first"),
            num_eval_interactions=("is_pos", "size"),
            num_eval_positives_all=("is_pos", "sum"),
            num_eval_positives_cold_item=("is_pos_cold_item", "sum"),
            num_eligible_targets=("is_eligible_target", "sum"),
        )
        .reset_index()
    )
    # Sort strictly by canonical UTF-8 codepoint order of eval_user_id
    canonical_order = sorted(
        range(len(per_user)), key=lambda idx: str(per_user["eval_user_id"].iat[idx])
    )
    per_user = per_user.iloc[canonical_order].reset_index(drop=True)

    u_idx_col = per_user["user_idx"].to_numpy(dtype=np.int32)
    is_warm_u_col = u_idx_col >= 0

    hist_total_col = np.zeros(len(per_user), dtype=np.int32)
    hist_pos_col = np.zeros(len(per_user), dtype=np.int32)
    activity_bin_col = np.full(len(per_user), "cold", dtype="<U5")

    warm_u_indices = u_idx_col[is_warm_u_col]
    hist_total_col[is_warm_u_col] = hist.user_hist_total[warm_u_indices]
    hist_pos_col[is_warm_u_col] = hist.user_hist_pos[warm_u_indices]
    activity_bin_col[is_warm_u_col] = hist.user_activity_bins[warm_u_indices]

    # Candidate count |C_u| = |I_H| - |S_u| (for cold users |S_u| = 0, so |C_u| = |I_H|)
    num_unseen_cand_col = (hist.num_items - hist_total_col).astype(np.int32)
    num_rel_col = per_user["num_eligible_targets"].to_numpy(dtype=np.int32)

    in_rule_a = is_warm_u_col & (num_rel_col >= 1)
    in_rule_b = in_rule_a & (hist_pos_col >= 1)
    in_cold_user_cohort = (~is_warm_u_col) & (num_rel_col >= 1)

    per_user["is_warm_user"] = is_warm_u_col
    per_user["hist_total_count"] = hist_total_col
    per_user["hist_pos_count"] = hist_pos_col
    per_user["activity_bin"] = activity_bin_col
    per_user["num_unseen_candidates"] = num_unseen_cand_col
    per_user["in_rule_a"] = in_rule_a
    per_user["in_rule_b"] = in_rule_b
    per_user["in_cold_user_cohort"] = in_cold_user_cohort

    cohorts_table = pa.table(
        {
            "eval_user_id": pa.array(per_user["eval_user_id"].astype(str).tolist(), type=pa.string()),
            "user_idx": pa.array(u_idx_col, type=pa.int32()),
            "is_warm_user": pa.array(is_warm_u_col, type=pa.bool_()),
            "hist_total_count": pa.array(hist_total_col, type=pa.int32()),
            "hist_pos_count": pa.array(hist_pos_col, type=pa.int32()),
            "activity_bin": pa.array(activity_bin_col.tolist(), type=pa.string()),
            "num_eval_interactions": pa.array(
                per_user["num_eval_interactions"].to_numpy(dtype=np.int32), type=pa.int32()
            ),
            "num_eval_positives_all": pa.array(
                per_user["num_eval_positives_all"].to_numpy(dtype=np.int32), type=pa.int32()
            ),
            "num_eval_positives_cold_item": pa.array(
                per_user["num_eval_positives_cold_item"].to_numpy(dtype=np.int32), type=pa.int32()
            ),
            "num_eligible_targets": pa.array(num_rel_col, type=pa.int32()),
            "num_unseen_candidates": pa.array(num_unseen_cand_col, type=pa.int32()),
            "in_rule_a": pa.array(in_rule_a, type=pa.bool_()),
            "in_rule_b": pa.array(in_rule_b, type=pa.bool_()),
            "in_cold_user_cohort": pa.array(in_cold_user_cohort, type=pa.bool_()),
        }
    )
    _write_parquet_table(cohorts_table, output_dir / "cohorts.parquet")

    # 5. Save per-cohort target CSRs + analytical references
    rel_eval_uid = eval_u_str[is_eligible_target]
    rel_item_idx = eval_i_idx[is_eligible_target]

    rule_a_summary = _build_and_save_cohort_csr(
        "rule_a",
        per_user[in_rule_a],
        rel_eval_uid,
        rel_item_idx,
        output_dir / "targets_rule_a_csr.npz",
    )
    rule_b_summary = _build_and_save_cohort_csr(
        "rule_b",
        per_user[in_rule_b],
        rel_eval_uid,
        rel_item_idx,
        output_dir / "targets_rule_b_csr.npz",
    )
    cold_summary = _build_and_save_cohort_csr(
        "cold_users",
        per_user[in_cold_user_cohort],
        rel_eval_uid,
        rel_item_idx,
        output_dir / "targets_cold_users_csr.npz",
    )

    # 6. Item-level warm/cold counts in E
    eval_unique_items = pd.Series(eval_i_str).nunique()
    warm_items_in_eval = int(pd.Series(eval_i_idx[in_hi]).nunique())
    cold_items_in_eval = int(eval_unique_items - warm_items_in_eval)

    n_eval_users = len(per_user)
    n_warm_users = int(np.sum(is_warm_u_col))
    n_cold_users = int(n_eval_users - n_warm_users)
    warm_users_no_target = int(np.sum(is_warm_u_col & (num_rel_col == 0)))
    cold_users_no_target = int(np.sum((~is_warm_u_col) & (num_rel_col == 0)))

    diagnostics: Dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "mapping_version": hist.mapping_version,
        "history_catalog_size": hist.num_items,
        "history_users": hist.num_users,
        "eval_interactions": n_eval,
        "eval_min_timestamp_utc": _iso_utc(int(ts_eval.min())),
        "eval_max_timestamp_utc": _iso_utc(int(ts_eval.max())),
        "interaction_quadrants": {
            "warm_user_warm_item": {"count": ww_count, "share": float(ww_count / n_eval)},
            "warm_user_cold_item": {"count": wc_count, "share": float(wc_count / n_eval)},
            "cold_user_warm_item": {"count": cw_count, "share": float(cw_count / n_eval)},
            "cold_user_cold_item": {"count": cc_count, "share": float(cc_count / n_eval)},
        },
        "user_level": {
            "active_eval_users": n_eval_users,
            "warm_users": n_warm_users,
            "warm_users_share": float(n_warm_users / n_eval_users),
            "cold_users": n_cold_users,
            "cold_users_share": float(n_cold_users / n_eval_users),
            "users_without_eligible_targets_total": warm_users_no_target + cold_users_no_target,
            "warm_users_without_eligible_targets": warm_users_no_target,
            "cold_users_without_eligible_targets": cold_users_no_target,
        },
        "item_level": {
            "active_eval_items": int(eval_unique_items),
            "warm_items": warm_items_in_eval,
            "warm_items_share": float(warm_items_in_eval / eval_unique_items),
            "cold_items": cold_items_in_eval,
            "cold_items_share": float(cold_items_in_eval / eval_unique_items),
        },
        "positive_coverage": {
            "total_eval_positives": total_eval_pos,
            "positives_in_catalog_all": pos_in_cat_all,
            "positives_in_catalog_all_share": float(pos_in_cat_all / total_eval_pos)
            if total_eval_pos
            else 0.0,
            "positives_cold_item_all": pos_cold_item_all,
            "cold_item_target_share_all": float(pos_cold_item_all / total_eval_pos)
            if total_eval_pos
            else 0.0,
            "positives_warm_users_all": pos_warm_u_all,
            "positives_warm_users_in_catalog": pos_warm_u_in_cat,
            "positives_warm_users_cold_item": pos_warm_u_cold_item,
            "cold_item_target_share_warm_users": float(pos_warm_u_cold_item / pos_warm_u_all)
            if pos_warm_u_all
            else 0.0,
            "positives_warm_users_in_catalog_unseen": pos_warm_u_in_cat_unseen,
            "positives_cold_users_in_catalog": pos_cold_u_in_cat,
            "seen_item_overlap_all": seen_total,
            "seen_item_overlap_positives": seen_pos,
        },
        "warm_rating_pairs": {
            "num_pairs": ww_count,
            "unique_users": int(len(np.unique(ww_u))) if ww_count > 0 else 0,
            "unique_items": int(len(np.unique(ww_i))) if ww_count > 0 else 0,
            "rating_mean": float(np.mean(ww_r)) if ww_count > 0 else None,
            "rating_std": float(np.std(ww_r, ddof=0)) if ww_count > 0 else None,
        },
        "cohorts": {
            "rule_a": rule_a_summary,
            "rule_b": rule_b_summary,
            "cold_users": cold_summary,
            "rule_a_minus_rule_b_zero_pos_users": int(
                rule_a_summary["num_users"] - rule_b_summary["num_users"]
            ),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }

    (output_dir / "eligibility_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2) + "\n"
    )
    return diagnostics


def _load_cohort_csr(npz_path: Path, cohort_name: str) -> CohortTargets:
    data = np.load(npz_path, allow_pickle=False)
    return CohortTargets(
        cohort_name=cohort_name,
        user_indices=data["user_indices"].astype(np.int32),
        eval_user_ids=data["eval_user_ids"].astype(str),
        target_indptr=data["target_indptr"].astype(np.int64),
        target_item_indices=data["target_item_indices"].astype(np.int32),
        num_unseen_candidates=data["num_unseen_candidates"].astype(np.int32),
        activity_bins=data["activity_bins"].astype(str),
        hist_pos_counts=data["hist_pos_counts"].astype(np.int32),
    )


def load_evaluation_snapshot(snapshot_dir: Path) -> EvaluationSnapshot:
    """Load full evaluation snapshot (history + evaluation) for offline evaluation."""
    manifest_path = snapshot_dir / "snapshot_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"snapshot_manifest.json not found in {snapshot_dir}")
    manifest = json.loads(manifest_path.read_text())

    history = load_history_artifacts(snapshot_dir / "history")
    eval_dir = snapshot_dir / "evaluation"
    diagnostics = json.loads((eval_dir / "eligibility_diagnostics.json").read_text())

    if diagnostics["mapping_version"] != history.mapping_version:
        raise ValueError(
            f"Snapshot mapping_version mismatch between history ({history.mapping_version}) "
            f"and evaluation ({diagnostics['mapping_version']})."
        )

    cohorts = {
        "rule_a": _load_cohort_csr(eval_dir / "targets_rule_a_csr.npz", "rule_a"),
        "rule_b": _load_cohort_csr(eval_dir / "targets_rule_b_csr.npz", "rule_b"),
        "cold_users": _load_cohort_csr(eval_dir / "targets_cold_users_csr.npz", "cold_users"),
    }

    warm_pairs_df = pq.read_table(eval_dir / "warm_rating_pairs.parquet").to_pandas()
    return EvaluationSnapshot(
        snapshot_id=str(manifest["snapshot_id"]),
        snapshot_dir=snapshot_dir,
        history=history,
        cohorts=cohorts,
        warm_rating_user_idx=warm_pairs_df["user_idx"].to_numpy(dtype=np.int32),
        warm_rating_item_idx=warm_pairs_df["item_idx"].to_numpy(dtype=np.int32),
        warm_rating_true=warm_pairs_df["rating"].to_numpy(dtype=np.float64),
        eligibility_diagnostics=diagnostics,
        manifest=manifest,
    )


def build_snapshot(
    snapshot_id: str,
    history_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    cutoff_unix: int,
    snapshot_dir: Path,
    dataset_id: str = DEFAULT_DATASET_ID,
    split_id: str = DEFAULT_SPLIT_ID,
    recent_window_days: int = RECENT_WINDOW_DAYS,
    force: bool = False,
) -> SnapshotBuildResult:
    """Orchestrate strictly isolated history + evaluation artifact construction for one snapshot."""
    t0 = time.perf_counter()
    manifest_path = snapshot_dir / "snapshot_manifest.json"
    if manifest_path.exists() and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing snapshot at {snapshot_dir} without --force."
        )

    history_dir = snapshot_dir / "history"
    eval_dir = snapshot_dir / "evaluation"

    logger.info(f"[{snapshot_id}] Building history artifacts strictly from H ({len(history_df):,} rows)")
    history_manifest = build_history_artifacts(
        history_df=history_df,
        cutoff_unix=cutoff_unix,
        output_dir=history_dir,
        recent_window_days=recent_window_days,
        force=force,
    )

    logger.info(
        f"[{snapshot_id}] Building evaluation artifacts from frozen history + E ({len(eval_df):,} rows)"
    )
    diagnostics = build_evaluation_artifacts(
        history_dir=history_dir,
        eval_df=eval_df,
        output_dir=eval_dir,
        force=force,
    )

    elapsed_sec = round(time.perf_counter() - t0, 3)
    git_prov = _collect_git_provenance(Path(__file__).resolve().parents[2])
    snapshot_manifest: Dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "dataset_id": dataset_id,
        "split_id": split_id,
        "snapshot_id": snapshot_id,
        "mapping_version": history_manifest["mapping_version"],
        "cutoff_unix": int(cutoff_unix),
        "cutoff_utc": _iso_utc(cutoff_unix),
        "history_dir": str(history_dir),
        "evaluation_dir": str(eval_dir),
        "history_summary": {
            "num_interactions": history_manifest["num_interactions"],
            "num_positive_interactions": history_manifest["num_positive_interactions"],
            "num_users": history_manifest["num_users"],
            "num_items": history_manifest["num_items"],
            "global_mean_rating": history_manifest["global_mean_rating"],
        },
        "eligibility_summary": {
            "active_eval_users": diagnostics["user_level"]["active_eval_users"],
            "warm_users": diagnostics["user_level"]["warm_users"],
            "cold_users": diagnostics["user_level"]["cold_users"],
            "rule_a_users": diagnostics["cohorts"]["rule_a"]["num_users"],
            "rule_b_users": diagnostics["cohorts"]["rule_b"]["num_users"],
            "cold_user_cohort_users": diagnostics["cohorts"]["cold_users"]["num_users"],
            "warm_rating_pairs": diagnostics["warm_rating_pairs"]["num_pairs"],
            "seen_item_overlap_all": diagnostics["positive_coverage"]["seen_item_overlap_all"],
        },
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_sec": elapsed_sec,
        "software_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pa.__version__,
        },
        **git_prov,
    }
    manifest_path.write_text(json.dumps(snapshot_manifest, indent=2) + "\n")
    logger.info(
        f"[{snapshot_id}] Snapshot complete in {elapsed_sec:.2f}s | "
        f"|U_H|={history_manifest['num_users']:,}, |I_H|={history_manifest['num_items']:,}, "
        f"RuleA={diagnostics['cohorts']['rule_a']['num_users']:,}, "
        f"RuleB={diagnostics['cohorts']['rule_b']['num_users']:,}, "
        f"Cold={diagnostics['cohorts']['cold_users']['num_users']:,}, "
        f"WarmPairs={diagnostics['warm_rating_pairs']['num_pairs']:,}"
    )
    return SnapshotBuildResult(
        snapshot_id=snapshot_id,
        snapshot_dir=snapshot_dir,
        manifest_path=manifest_path,
        history_manifest=history_manifest,
        eligibility_diagnostics=diagnostics,
        snapshot_manifest=snapshot_manifest,
    )


def _read_parquet_partition(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Split partition not found: {path}")
    cols = ["user_id", "item_id", "rating", "unix_timestamp"]
    return pq.read_table(str(path), columns=cols).to_pandas()


def _assert_snapshot_namespace_isolated(
    protocol_dir: Path, split_id: str, snapshot_ids: Sequence[str], dataset_id: str
) -> None:
    resolved = protocol_dir.resolve()
    repo_root = Path(__file__).resolve().parents[2]
    electronics_dir = (repo_root / "data/processed/protocol_v1").resolve()
    ml1m_dir = (repo_root / "data/processed/movielens_1m").resolve()

    is_ml1m = split_id == ML1M_SPLIT_ID or dataset_id == ML1M_DATASET_ID or any(
        s.startswith("ml1m_") for s in snapshot_ids
    )
    if is_ml1m and ("protocol_v1" in resolved.parts or resolved == electronics_dir or electronics_dir in resolved.parents):
        raise ValueError(f"Refusing to mix MovieLens snapshot/split into protocol_v1 path: {protocol_dir}")
    if (resolved == ml1m_dir or ml1m_dir in resolved.parents) and (
        split_id != ML1M_SPLIT_ID or dataset_id != ML1M_DATASET_ID
    ):
        raise ValueError(f"Refusing to write non-MovieLens snapshot ({split_id}, {dataset_id}) into {protocol_dir}")


def build_snapshots_from_split(
    protocol_dir: Path,
    split_id: str = DEFAULT_SPLIT_ID,
    snapshot_ids: Optional[Sequence[str]] = None,
    force: bool = False,
    cutoffs_from_manifest: bool = False,
) -> Dict[str, SnapshotBuildResult]:
    """Build approved evaluation snapshots from materialized split Parquet partitions."""
    if split_id not in SPLIT_SNAPSHOT_SPECS:
        raise ValueError(
            f"Unsupported split_id '{split_id}'. Approved split IDs: {sorted(SPLIT_SNAPSHOT_SPECS)}"
        )

    specs = SPLIT_SNAPSHOT_SPECS[split_id]
    requested = list(snapshot_ids) if snapshot_ids else list(specs.keys())
    unknown = [s for s in requested if s not in specs]
    if unknown:
        raise ValueError(
            f"Unsupported snapshot IDs for split {split_id!r}: {unknown}. Allowed: {list(specs.keys())}"
        )

    split_dir = protocol_dir / "splits" / split_id
    split_manifest_path = split_dir / "split_manifest.json"
    default_ds = ML1M_DATASET_ID if split_id == ML1M_SPLIT_ID else DEFAULT_DATASET_ID
    dataset_id = default_ds
    split_manifest: Optional[Dict[str, Any]] = None
    if split_manifest_path.exists():
        split_manifest = json.loads(split_manifest_path.read_text())
        dataset_id = str(split_manifest.get("dataset_id", default_ds))

    _assert_snapshot_namespace_isolated(protocol_dir, split_id, requested, dataset_id)

    # Load required partitions once
    needed_parts = set()
    for sid in requested:
        spec = specs[sid]
        needed_parts.update(spec["history_partitions"])
        needed_parts.add(spec["eval_partition"])

    loaded_parts = {
        p: _read_parquet_partition(split_dir / f"{p}.parquet") for p in sorted(needed_parts)
    }

    results: Dict[str, SnapshotBuildResult] = {}
    for sid in requested:
        spec = specs[sid]
        cutoff_unix = int(spec["cutoff_unix"])
        if split_manifest is not None and "cutoffs" in split_manifest:
            key = "t1_unix" if spec["stage"] == "development" else "t2_unix"
            manifest_cutoff = int(split_manifest["cutoffs"][key])
            if cutoffs_from_manifest:
                cutoff_unix = manifest_cutoff
            elif manifest_cutoff != cutoff_unix:
                raise ValueError(
                    f"Split manifest cutoff {key}={manifest_cutoff} disagrees with {sid} expected cutoff={cutoff_unix}"
                )

        hist_parts = [loaded_parts[p] for p in spec["history_partitions"]]
        history_df = (
            hist_parts[0]
            if len(hist_parts) == 1
            else pd.concat(hist_parts, ignore_index=True)
        )
        eval_df = loaded_parts[spec["eval_partition"]]

        snapshot_dir = protocol_dir / "snapshots" / sid
        results[sid] = build_snapshot(
            snapshot_id=sid,
            history_df=history_df,
            eval_df=eval_df,
            cutoff_unix=cutoff_unix,
            snapshot_dir=snapshot_dir,
            dataset_id=dataset_id,
            split_id=split_id,
            force=force,
        )
    return results


#: Public alias: vectorized check of (user_idx, item_idx) pairs against the seen-item CSR.
compute_seen_overlap_mask = _compute_seen_overlap_mask

__all__ = [
    "analytical_precision_references",
    "compute_seen_overlap_mask",
    "ACTIVITY_BINS",
    "DEFAULT_DATASET_ID",
    "DEFAULT_SPLIT_ID",
    "EVAL_K_VALUES",
    "POP_TIER_ORDER",
    "POP_TIER_TO_ID",
    "POSITIVE_RATING_THRESHOLD",
    "PROTOCOL_VERSION",
    "RECENT_WINDOW_DAYS",
    "ML1M_DATASET_ID",
    "ML1M_SNAPSHOT_SPECS",
    "ML1M_SPLIT_ID",
    "SNAPSHOT_SPECS",
    "SPLIT_SNAPSHOT_SPECS",
    "CohortTargets",
    "EvaluationSnapshot",
    "HistoryArtifacts",
    "SnapshotBuildResult",
    "build_evaluation_artifacts",
    "build_history_artifacts",
    "build_snapshot",
    "build_snapshots_from_split",
    "compute_mapping_fingerprint",
    "load_evaluation_snapshot",
    "load_history_artifacts",
]
