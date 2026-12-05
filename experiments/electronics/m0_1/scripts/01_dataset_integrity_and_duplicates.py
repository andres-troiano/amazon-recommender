#!/usr/bin/env python3
"""M0.1 Step 1: Raw and processed dataset integrity + duplicate interaction audit.

Read-only inspection of:
  - data/raw/reviews_electronics.json.gz
  - data/raw/meta_Electronics.json.gz (aggregate item coverage only)
  - data/processed/{interactions,user_map,item_map,popular_items}.parquet

Outputs (under experiments/electronics/m0_1/intermediate/):
  - integrity_and_duplicates.json
  - raw_interactions_indexed.parquet (numeric only: user_idx, item_idx, rating, unixReviewTime)

Privacy/constraint guarantee:
  - Does NOT persist or print raw user IDs, item IDs, reviewer names, or review text.
"""

from __future__ import annotations

import ast
import gzip
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/."
        )

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[4]
RAW_REVIEWS = REPO_ROOT / "data/raw/reviews_electronics.json.gz"
RAW_META = REPO_ROOT / "data/raw/meta_Electronics.json.gz"
PROCESSED_DIR = REPO_ROOT / "data/processed"
OUT_DIR = REPO_ROOT / "experiments/electronics/m0_1/intermediate"


def _sha256_str(val: Any) -> str:
    if val is None:
        return "<NONE>"
    return hashlib.sha256(str(val).encode("utf-8", errors="replace")).hexdigest()[:16]


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load processed lookup maps and parquet tables
    user_map_tbl = pq.ParquetDataset(PROCESSED_DIR / "user_map.parquet").read()
    item_map_tbl = pq.ParquetDataset(PROCESSED_DIR / "item_map.parquet").read()
    inter_tbl = pq.ParquetDataset(PROCESSED_DIR / "interactions.parquet").read()
    pop_tbl = pq.ParquetDataset(PROCESSED_DIR / "popular_items.parquet").read()

    user_id_to_idx: Dict[str, int] = dict(
        zip(
            user_map_tbl["user_id"].to_pylist(),
            user_map_tbl["user_idx"].to_pylist(),
        )
    )
    item_id_to_idx: Dict[str, int] = dict(
        zip(
            item_map_tbl["item_id"].to_pylist(),
            item_map_tbl["item_idx"].to_pylist(),
        )
    )

    # 2. Stream raw reviews JSON.gz
    key_presence: Counter[str] = Counter()
    key_nulls: Counter[str] = Counter()
    key_empty_str: Counter[str] = Counter()
    key_types: Dict[str, Counter[str]] = defaultdict(Counter)

    rating_counts: Counter[float] = Counter()
    invalid_ratings = 0
    missing_user = 0
    missing_item = 0
    missing_rating = 0
    missing_ts = 0
    invalid_ts = 0
    ts_midnight_utc = 0
    review_time_mismatch = 0
    review_time_parse_fail = 0

    unmapped_users = 0
    unmapped_items = 0

    raw_rows = 0
    u_arr: List[int] = []
    i_arr: List[int] = []
    r_arr: List[float] = []
    ts_arr: List[int] = []

    # First pass tracks pair counts and detects duplicates cleanly
    pair_counts: Counter[Tuple[int, int]] = Counter()
    # We'll collect full details of duplicate pairs in a fast second pass over raw
    # (only if pair_counts max > 1, or keep first occurrence metadata minimally).
    # Actually, let's do a fast two-pass if duplicates exist, keeping pass 1 ultra-light!

    ts_min = None
    ts_max = None

    with gzip.open(RAW_REVIEWS, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw_rows += 1
            rec = json.loads(line)

            for k, v in rec.items():
                key_presence[k] += 1
                key_types[k][type(v).__name__] += 1
                if v is None:
                    key_nulls[k] += 1
                elif isinstance(v, str) and v.strip() == "":
                    key_empty_str[k] += 1

            uid = rec.get("reviewerID")
            iid = rec.get("asin")
            rating = rec.get("overall")
            ts = rec.get("unixReviewTime")
            rt_str = rec.get("reviewTime")

            if not uid or not isinstance(uid, str):
                missing_user += 1
            if not iid or not isinstance(iid, str):
                missing_item += 1

            if rating is None:
                missing_rating += 1
            else:
                try:
                    rf = float(rating)
                    if math.isnan(rf) or rf not in (1.0, 2.0, 3.0, 4.0, 5.0):
                        invalid_ratings += 1
                    rating_counts[rf] += 1
                except (TypeError, ValueError):
                    invalid_ratings += 1
                    rf = float("nan")

            if ts is None:
                missing_ts += 1
                ts_int = -1
            elif not isinstance(ts, int) or isinstance(ts, bool) or ts <= 0:
                invalid_ts += 1
                ts_int = -1
            else:
                ts_int = int(ts)
                if ts_min is None or ts_int < ts_min:
                    ts_min = ts_int
                if ts_max is None or ts_int > ts_max:
                    ts_max = ts_int
                if ts_int % 86400 == 0:
                    ts_midnight_utc += 1
                if isinstance(rt_str, str):
                    try:
                        # SNAP format: "06 13, 2014"
                        dt_rt = datetime.strptime(rt_str.strip(), "%m %d, %Y").replace(
                            tzinfo=timezone.utc
                        )
                        dt_ts = datetime.fromtimestamp(ts_int, tz=timezone.utc)
                        if dt_rt.date() != dt_ts.date():
                            review_time_mismatch += 1
                    except Exception:
                        review_time_parse_fail += 1

            u_idx = user_id_to_idx.get(uid, -1) if isinstance(uid, str) else -1
            i_idx = item_id_to_idx.get(iid, -1) if isinstance(iid, str) else -1
            if u_idx < 0:
                unmapped_users += 1
            if i_idx < 0:
                unmapped_items += 1

            u_arr.append(u_idx)
            i_arr.append(i_idx)
            r_arr.append(rf)
            ts_arr.append(ts_int)
            pair_counts[(u_idx, i_idx)] += 1

    u_np = np.array(u_arr, dtype=np.int32)
    i_np = np.array(i_arr, dtype=np.int32)
    r_np = np.array(r_arr, dtype=np.float64)
    ts_np = np.array(ts_arr, dtype=np.int64)

    # Save anonymized numeric indexed table
    pa_tbl = pa.table(
        {
            "user_idx": pa.array(u_np, type=pa.int32()),
            "item_idx": pa.array(i_np, type=pa.int32()),
            "rating": pa.array(r_np, type=pa.float64()),
            "unixReviewTime": pa.array(ts_np, type=pa.int64()),
        }
    )
    pq.write_table(pa_tbl, OUT_DIR / "raw_interactions_indexed.parquet")

    # 3. Analyze duplicate (user_idx, item_idx) pairs
    dup_pairs = {k for k, c in pair_counts.items() if c > 1}
    multiplicity_dist = Counter(pair_counts.values())
    total_dup_pairs = len(dup_pairs)
    total_rows_in_dup_pairs = sum(pair_counts[k] for k in dup_pairs)
    extra_dup_rows = total_rows_in_dup_pairs - total_dup_pairs

    dup_records: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
    if dup_pairs:
        with gzip.open(RAW_REVIEWS, "rt", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                u_idx = user_id_to_idx.get(rec.get("reviewerID", ""), -1)
                i_idx = item_id_to_idx.get(rec.get("asin", ""), -1)
                if (u_idx, i_idx) in dup_pairs:
                    dup_records[(u_idx, i_idx)].append(
                        {
                            "line_no": line_no,
                            "rating": float(rec["overall"]),
                            "ts": int(rec["unixReviewTime"]),
                            "helpful": tuple(rec.get("helpful") or []),
                            "text_hash": _sha256_str(rec.get("reviewText")),
                            "summary_hash": _sha256_str(rec.get("summary")),
                            "name_hash": _sha256_str(rec.get("reviewerName")),
                        }
                    )

    dup_category_counts: Counter[str] = Counter()
    dup_dt_days: List[float] = []
    dup_rating_abs_diff: List[float] = []
    dup_rating_signed_diff: List[float] = []
    dup_polarity_flip = 0
    dup_affected_users = len({u for u, _ in dup_pairs})
    dup_affected_items = len({i for _, i in dup_pairs})

    for pair, recs in dup_records.items():
        # Sort chronologically, breaking ties by line_no
        recs_sorted = sorted(recs, key=lambda x: (x["ts"], x["line_no"]))
        ratings = [x["rating"] for x in recs_sorted]
        timestamps = [x["ts"] for x in recs_sorted]
        text_hashes = [x["text_hash"] for x in recs_sorted]
        summary_hashes = [x["summary_hash"] for x in recs_sorted]
        helpfuls = [x["helpful"] for x in recs_sorted]

        span_sec = timestamps[-1] - timestamps[0]
        dup_dt_days.append(span_sec / 86400.0)
        dup_rating_abs_diff.append(abs(ratings[-1] - ratings[0]))
        dup_rating_signed_diff.append(ratings[-1] - ratings[0])

        pols = {r >= 4.0 for r in ratings}
        if len(pols) > 1:
            dup_polarity_flip += 1

        same_rating = len(set(ratings)) == 1
        same_ts = len(set(timestamps)) == 1
        same_text = len(set(text_hashes)) == 1 and len(set(summary_hashes)) == 1
        same_helpful = len(set(helpfuls)) == 1

        if same_rating and same_ts and same_text and same_helpful:
            dup_category_counts["exact_identical_all_fields"] += 1
        elif same_rating and same_ts and same_text and not same_helpful:
            dup_category_counts["identical_review_diff_helpful"] += 1
        elif same_rating and same_ts and not same_text:
            dup_category_counts["same_ts_same_rating_diff_text"] += 1
        elif not same_rating and same_ts:
            dup_category_counts["same_ts_diff_rating"] += 1
        elif same_rating and not same_ts and same_text:
            dup_category_counts["diff_ts_same_rating_same_text"] += 1
        elif same_rating and not same_ts and not same_text:
            dup_category_counts["diff_ts_same_rating_diff_text"] += 1
        else:
            dup_category_counts["diff_ts_diff_rating"] += 1

    # 4. Exact rating statistics
    rating_mean = float(np.mean(r_np))
    rating_std_pop = float(np.std(r_np, ddof=0))
    rating_std_sample = float(np.std(r_np, ddof=1))
    q_levels = [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0]
    q_vals = np.quantile(r_np, q_levels)
    rating_quantiles = {f"p{int(q*100):02d}": float(v) for q, v in zip(q_levels, q_vals)}
    ge4_count = int(np.sum(r_np >= 4.0))
    ge3_count = int(np.sum(r_np >= 3.0))

    # 5. Processed consistency checks
    proc_u = inter_tbl["user_idx"].to_numpy()
    proc_i = inter_tbl["item_idx"].to_numpy()
    proc_r = inter_tbl["rating"].to_numpy()

    # Compare multiset of (user_idx, item_idx, rating) sorted lexicographically
    raw_df = pd.DataFrame({"u": u_np, "i": i_np, "r": r_np}).sort_values(["u", "i", "r"]).reset_index(drop=True)
    proc_df = pd.DataFrame({"u": proc_u, "i": proc_i, "r": proc_r}).sort_values(["u", "i", "r"]).reset_index(drop=True)
    exact_multiset_match = bool(
        len(raw_df) == len(proc_df)
        and np.array_equal(raw_df["u"].to_numpy(), proc_df["u"].to_numpy())
        and np.array_equal(raw_df["i"].to_numpy(), proc_df["i"].to_numpy())
        and np.array_equal(raw_df["r"].to_numpy(), proc_df["r"].to_numpy())
    )

    # Check 5-core degrees on raw & processed
    user_deg = np.bincount(u_np)
    item_deg = np.bincount(i_np)

    # Check popular_items.parquet vs interactions.parquet
    pop_df = pop_tbl.to_pandas().sort_values("item_idx").reset_index(drop=True)
    raw_item_stats = (
        pd.DataFrame({"item_idx": i_np, "rating": r_np})
        .groupby("item_idx", as_index=False)
        .agg(count_ratings=("rating", "size"), avg_rating=("rating", "mean"))
        .sort_values("item_idx")
        .reset_index(drop=True)
    )
    pop_count_match = bool(np.array_equal(pop_df["count_ratings"].to_numpy(), raw_item_stats["count_ratings"].to_numpy()))
    pop_avg_max_diff = float(np.max(np.abs(pop_df["avg_rating"].to_numpy() - raw_item_stats["avg_rating"].to_numpy())))

    # Check StringIndexer frequencyDesc ordering in user_map and item_map
    user_map_ordered = user_map_tbl.to_pandas().sort_values("user_idx")
    user_deg_by_idx = user_deg[user_map_ordered["user_idx"].to_numpy()]
    user_idx_is_freq_desc = bool(np.all(user_deg_by_idx[:-1] >= user_deg_by_idx[1:]))

    item_map_ordered = item_map_tbl.to_pandas().sort_values("item_idx")
    item_deg_by_idx = item_deg[item_map_ordered["item_idx"].to_numpy()]
    item_idx_is_freq_desc = bool(np.all(item_deg_by_idx[:-1] >= item_deg_by_idx[1:]))

    # 6. Check meta_Electronics.json.gz coverage for the 63,001 review items
    meta_total_lines = 0
    meta_matched_items = 0
    meta_with_title = 0
    meta_with_brand = 0
    meta_with_price = 0
    meta_with_categories = 0
    if RAW_META.exists():
        item_set = set(item_id_to_idx.keys())
        seen_meta_asins = set()
        with gzip.open(RAW_META, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                meta_total_lines += 1
                obj = ast.literal_eval(line)
                asin = obj.get("asin")
                if asin in item_set and asin not in seen_meta_asins:
                    seen_meta_asins.add(asin)
                    meta_matched_items += 1
                    if obj.get("title"):
                        meta_with_title += 1
                    if obj.get("brand"):
                        meta_with_brand += 1
                    if obj.get("price") is not None:
                        meta_with_price += 1
                    if obj.get("categories") or obj.get("category"):
                        meta_with_categories += 1

    # Summarize results
    n_users = int(len(user_id_to_idx))
    n_items = int(len(item_id_to_idx))
    sparsity = 1.0 - (raw_rows / float(n_users * n_items))

    dt_arr = np.array(dup_dt_days, dtype=np.float64) if dup_dt_days else np.array([], dtype=np.float64)
    abs_diff_arr = np.array(dup_rating_abs_diff, dtype=np.float64) if dup_rating_abs_diff else np.array([], dtype=np.float64)
    sgn_diff_arr = np.array(dup_rating_signed_diff, dtype=np.float64) if dup_rating_signed_diff else np.array([], dtype=np.float64)

    summary: Dict[str, Any] = {
        "counts": {
            "raw_rows": raw_rows,
            "processed_interactions_rows": int(inter_tbl.num_rows),
            "unique_users_raw": int(len(np.unique(u_np))),
            "unique_items_raw": int(len(np.unique(i_np))),
            "user_map_rows": int(user_map_tbl.num_rows),
            "item_map_rows": int(item_map_tbl.num_rows),
            "popular_items_rows": int(pop_tbl.num_rows),
            "unmapped_users_in_raw": unmapped_users,
            "unmapped_items_in_raw": unmapped_items,
            "sparsity": sparsity,
            "density": 1.0 - sparsity,
            "min_user_degree": int(user_deg.min()),
            "min_item_degree": int(item_deg.min()),
            "is_strict_5_core": bool(user_deg.min() >= 5 and item_deg.min() >= 5),
        },
        "raw_schema": {
            k: {
                "present_count": int(key_presence[k]),
                "present_pct": float(key_presence[k] / raw_rows * 100.0),
                "null_count": int(key_nulls[k]),
                "empty_str_count": int(key_empty_str[k]),
                "python_types": dict(key_types[k]),
            }
            for k in sorted(key_presence.keys())
        },
        "processed_schemas": {
            "interactions": [(f.name, str(f.type)) for f in inter_tbl.schema],
            "user_map": [(f.name, str(f.type)) for f in user_map_tbl.schema],
            "item_map": [(f.name, str(f.type)) for f in item_map_tbl.schema],
            "popular_items": [(f.name, str(f.type)) for f in pop_tbl.schema],
        },
        "data_quality": {
            "missing_user": missing_user,
            "missing_item": missing_item,
            "missing_rating": missing_rating,
            "invalid_ratings": invalid_ratings,
            "missing_ts": missing_ts,
            "invalid_ts": invalid_ts,
            "ts_midnight_utc_count": ts_midnight_utc,
            "ts_midnight_utc_pct": float(ts_midnight_utc / raw_rows * 100.0),
            "review_time_mismatch_count": review_time_mismatch,
            "review_time_parse_fail_count": review_time_parse_fail,
            "ts_min_unix": int(ts_min) if ts_min is not None else None,
            "ts_max_unix": int(ts_max) if ts_max is not None else None,
            "ts_min_utc": datetime.fromtimestamp(ts_min, tz=timezone.utc).isoformat() if ts_min else None,
            "ts_max_utc": datetime.fromtimestamp(ts_max, tz=timezone.utc).isoformat() if ts_max else None,
        },
        "ratings": {
            "frequencies": {
                str(k): {"count": int(v), "pct": float(v / raw_rows * 100.0)}
                for k, v in sorted(rating_counts.items())
            },
            "mean": rating_mean,
            "std_pop": rating_std_pop,
            "std_sample": rating_std_sample,
            "quantiles": rating_quantiles,
            "ge_4_count": ge4_count,
            "ge_4_pct": float(ge4_count / raw_rows * 100.0),
            "ge_3_count": ge3_count,
            "ge_3_pct": float(ge3_count / raw_rows * 100.0),
        },
        "processed_consistency": {
            "exact_multiset_match_interactions": exact_multiset_match,
            "popular_items_count_exact_match": pop_count_match,
            "popular_items_avg_max_abs_diff": pop_avg_max_diff,
            "user_idx_sorted_frequency_desc": user_idx_is_freq_desc,
            "item_idx_sorted_frequency_desc": item_idx_is_freq_desc,
        },
        "metadata_coverage": {
            "meta_total_lines": meta_total_lines,
            "review_items_matched_in_meta": meta_matched_items,
            "review_items_matched_pct": float(meta_matched_items / n_items * 100.0),
            "matched_with_title": meta_with_title,
            "matched_with_brand": meta_with_brand,
            "matched_with_price": meta_with_price,
            "matched_with_categories": meta_with_categories,
        },
        "duplicates": {
            "unique_pairs_total": int(len(pair_counts)),
            "pair_multiplicity_distribution": {str(k): int(v) for k, v in sorted(multiplicity_dist.items())},
            "duplicate_pairs_count": total_dup_pairs,
            "duplicate_pairs_pct_of_unique_pairs": float(total_dup_pairs / len(pair_counts) * 100.0),
            "total_rows_in_duplicate_pairs": total_rows_in_dup_pairs,
            "extra_duplicate_rows": extra_dup_rows,
            "extra_duplicate_rows_pct_of_interactions": float(extra_dup_rows / raw_rows * 100.0),
            "affected_users": dup_affected_users,
            "affected_items": dup_affected_items,
            "categories": dict(dup_category_counts),
            "polarity_flips_across_ge4_boundary": dup_polarity_flip,
            "dt_days_summary": (
                {
                    "zero_dt_pairs": int(np.sum(dt_arr == 0)),
                    "gt_zero_dt_pairs": int(np.sum(dt_arr > 0)),
                    "min": float(np.min(dt_arr)),
                    "p25": float(np.quantile(dt_arr, 0.25)),
                    "median": float(np.median(dt_arr)),
                    "mean": float(np.mean(dt_arr)),
                    "p75": float(np.quantile(dt_arr, 0.75)),
                    "p90": float(np.quantile(dt_arr, 0.90)),
                    "max": float(np.max(dt_arr)),
                }
                if len(dt_arr) > 0
                else None
            ),
            "rating_change_summary": (
                {
                    "unchanged_rating_pairs": int(np.sum(abs_diff_arr == 0)),
                    "changed_rating_pairs": int(np.sum(abs_diff_arr > 0)),
                    "increased_rating_pairs": int(np.sum(sgn_diff_arr > 0)),
                    "decreased_rating_pairs": int(np.sum(sgn_diff_arr < 0)),
                    "mean_abs_diff": float(np.mean(abs_diff_arr)),
                    "mean_signed_diff_last_minus_first": float(np.mean(sgn_diff_arr)),
                    "abs_diff_distribution": {
                        str(k): int(v) for k, v in sorted(Counter(abs_diff_arr.tolist()).items())
                    },
                }
                if len(abs_diff_arr) > 0
                else None
            ),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    out_json = OUT_DIR / "integrity_and_duplicates.json"
    _refuse_overwrite(out_json, kind="file")
    out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
