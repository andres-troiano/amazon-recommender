#!/usr/bin/env python3
"""Stage A — Product metadata feasibility audit for Amazon Electronics (Protocol v1).

Strictly reads ONLY:
  - data/raw/meta_Electronics.json.gz
  - data/processed/item_map.parquet (for 63,001 canonical ASIN ID coverage only)
  - data/processed/protocol_v1/snapshots/dev_train_to_val/history/

Strictly blocks Validation evaluation/, Final/Test, and MovieLens via ReadGuard.
"""

from __future__ import annotations

import ast
import gzip
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/ "
            "(guidance only; alternate output roots are not implemented)."
        )

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib import (
    DEV_EVAL_DIR,
    DEV_HISTORY_DIR,
    RAW_META,
    REPO,
    RESULTS_DIR,
    SPLITS_DIR,
    guard_blocked_count,
    install_read_guard,
    peak_rss_bytes,
    sha256_file,
    write_json,
)
from src.evaluation.snapshots import load_history_artifacts


def _nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and len(val.strip()) > 0


def main() -> None:
    t0 = time.perf_counter()
    # Strictly forbid Validation evaluation and Test splits during Stage A!
    install_read_guard(
        extra_forbidden=[
            DEV_EVAL_DIR,
            SPLITS_DIR / "val.parquet",
            SPLITS_DIR / "train.parquet",
        ]
    )

    if not RAW_META.exists():
        raise FileNotFoundError(f"Expected local metadata not found: {RAW_META}")

    meta_stat = RAW_META.stat()
    meta_sha256 = sha256_file(RAW_META)

    # Load full 5-core canonical item_ids (IDs only, no interaction rows)
    full_item_tbl = pq.read_table(REPO / "data/processed/item_map.parquet", columns=["item_id"])
    full_asins = set(full_item_tbl.column("item_id").to_pylist())

    # Load Train history artifacts ONLY
    hist = load_history_artifacts(DEV_HISTORY_DIR)
    train_asins = hist.item_ids.tolist()
    train_asin_to_idx = {asin: idx for idx, asin in enumerate(train_asins)}
    train_asin_set = set(train_asins)

    # Load Train interaction counts per item (all ratings and positive ratings)
    item_pop_tbl = pq.read_table(
        DEV_HISTORY_DIR / "item_popularity.parquet",
        columns=["item_idx", "hist_total_count", "hist_pos_count", "recent_90d_pos_count"],
    ).to_pandas().sort_values("item_idx")
    item_hist_total = item_pop_tbl["hist_total_count"].to_numpy(dtype=np.int64)
    item_hist_pos = item_pop_tbl["hist_pos_count"].to_numpy(dtype=np.int64)
    total_train_interactions = int(item_hist_total.sum())
    total_train_positives = int(item_hist_pos.sum())

    # Scan meta_Electronics.json.gz line by line
    total_lines = 0
    empty_lines = 0
    parse_errors = 0
    parse_error_examples: List[str] = []
    non_dict_records = 0
    missing_asin_records = 0
    json_fallback_parsed = 0

    meta_key_counts: Counter[str] = Counter()
    asin_counts: Counter[str] = Counter()

    # Store metadata per unique ASIN for items in full_asins (and track duplicate conflicts across ALL meta)
    # To detect duplicates/conflicts across all 498k records cleanly without storing huge descriptions:
    all_meta_first_sig: Dict[str, Tuple[Any, str, str]] = {}
    dup_all_records = 0
    dup_conflict_categories = 0
    dup_conflict_title = 0
    dup_conflict_brand = 0

    # Keep full parsed records (only safe fields + presence flags) for full_asins (<= 63,001 items)
    catalog_records: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    with gzip.open(RAW_META, "rt", encoding="utf-8", errors="replace") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            total_lines += 1
            s = raw_line.strip()
            if not s:
                empty_lines += 1
                continue
            obj = None
            try:
                obj = ast.literal_eval(s)
            except Exception as exc:  # noqa: BLE001
                try:
                    obj = json.loads(s)
                    json_fallback_parsed += 1
                except Exception:  # noqa: BLE001
                    parse_errors += 1
                    if len(parse_error_examples) < 5:
                        parse_error_examples.append(f"line {line_no}: {type(exc).__name__}")
                    continue

            if not isinstance(obj, dict):
                non_dict_records += 1
                continue

            for k in obj.keys():
                meta_key_counts[str(k)] += 1

            asin = obj.get("asin")
            if not _nonempty_str(asin):
                missing_asin_records += 1
                continue
            asin = asin.strip()
            asin_counts[asin] += 1

            cats_raw = obj.get("categories")
            title_raw = obj.get("title")
            brand_raw = obj.get("brand")
            sig = (
                repr(cats_raw),
                str(title_raw) if title_raw is not None else "",
                str(brand_raw) if brand_raw is not None else "",
            )
            if asin in all_meta_first_sig:
                dup_all_records += 1
                prev = all_meta_first_sig[asin]
                if prev[0] != sig[0]:
                    dup_conflict_categories += 1
                if prev[1] != sig[1]:
                    dup_conflict_title += 1
                if prev[2] != sig[2]:
                    dup_conflict_brand += 1
            else:
                all_meta_first_sig[asin] = sig

            if asin in full_asins:
                catalog_records[asin].append(
                    {
                        "categories": cats_raw,
                        "category_alt": obj.get("category"),
                        "has_title": _nonempty_str(title_raw),
                        "has_brand": _nonempty_str(brand_raw),
                        "has_description": _nonempty_str(obj.get("description")),
                        "has_price": obj.get("price") is not None,
                        "has_salesRank": bool(obj.get("salesRank")),
                        "has_related": bool(obj.get("related")),
                        "related_keys": sorted(obj["related"].keys()) if isinstance(obj.get("related"), dict) else [],
                        "brand_val": brand_raw.strip() if _nonempty_str(brand_raw) else None,
                    }
                )

    unique_meta_asins = len(asin_counts)
    dup_asins_in_meta = sum(1 for c in asin_counts.values() if c > 1)

    # ASIN coverage
    full_covered = full_asins & set(asin_counts.keys())
    train_covered = train_asin_set & set(asin_counts.keys())
    train_missing = sorted(train_asin_set - set(asin_counts.keys()))
    dup_in_train_catalog = sum(1 for a in train_asins if asin_counts.get(a, 0) > 1)

    # Analyze categories structure on Train catalog (and full catalog)
    def inspect_catalog(asins: List[str], weights: Optional[np.ndarray] = None) -> Dict[str, Any]:
        n = len(asins)
        w_sum = int(weights.sum()) if weights is not None else n
        covered = 0
        w_covered = 0
        has_title = 0
        w_title = 0
        has_brand = 0
        w_brand = 0
        has_desc = 0
        w_desc = 0
        has_price = 0
        has_salesRank = 0
        has_related = 0
        related_subkeys: Counter[str] = Counter()
        brand_counter: Counter[str] = Counter()

        has_categories_field = 0
        valid_nonempty_paths = 0
        w_valid_paths = 0
        num_paths_dist: Counter[int] = Counter()
        path_depth_dist: Counter[int] = Counter()
        min_depth_per_item: Counter[int] = Counter()
        max_depth_per_item: Counter[int] = Counter()
        root_counts: Counter[str] = Counter()

        # Ambiguity / consistency across multiple paths for the same item
        multi_path_items = 0
        multi_path_w = 0
        multi_root_conflict = 0
        multi_l1_conflict = 0
        multi_l2_conflict = 0
        multi_l3_conflict = 0
        multi_l1_conflict_w = 0
        multi_l2_conflict_w = 0

        # Coverage at hierarchy depth d (0-based index in path: 0=root, 1=L1, 2=L2, 3=L3, 4=L4)
        # Using first path vs union vs unambiguous
        level_item_cov: Counter[int] = Counter()
        level_w_cov: Counter[int] = Counter()
        level_unique_cats_first: Dict[int, Counter[str]] = defaultdict(Counter)
        level_unique_cats_first_w: Dict[int, Counter[str]] = defaultdict(Counter)
        level_fullpath_cats_first: Dict[int, Counter[Tuple[str, ...]]] = defaultdict(Counter)
        level_fullpath_cats_first_w: Dict[int, Counter[Tuple[str, ...]]] = defaultdict(Counter)

        # Also inspect Electronics-rooted paths vs non-Electronics-rooted paths
        non_electronics_root_items = 0
        mixed_root_items = 0

        for idx, asin in enumerate(asins):
            w = int(weights[idx]) if weights is not None else 1
            recs = catalog_records.get(asin, [])
            if not recs:
                continue
            rec = recs[0]  # deterministic first record if duplicate
            covered += 1
            w_covered += w
            if rec["has_title"]:
                has_title += 1
                w_title += w
            if rec["has_brand"]:
                has_brand += 1
                w_brand += w
                if rec["brand_val"] is not None:
                    brand_counter[rec["brand_val"]] += w
            if rec["has_description"]:
                has_desc += 1
                w_desc += w
            if rec["has_price"]:
                has_price += 1
            if rec["has_salesRank"]:
                has_salesRank += 1
            if rec["has_related"]:
                has_related += 1
                for rk in rec["related_keys"]:
                    related_subkeys[rk] += 1

            cats = rec["categories"]
            if isinstance(cats, list):
                has_categories_field += 1
                # Filter valid non-empty string lists
                paths = [
                    [str(node).strip() for node in p if isinstance(node, str) and node.strip()]
                    for p in cats
                    if isinstance(p, list)
                ]
                paths = [p for p in paths if len(p) > 0]
            else:
                paths = []

            num_paths_dist[len(paths)] += 1
            if not paths:
                continue
            valid_nonempty_paths += 1
            w_valid_paths += w

            depths = [len(p) for p in paths]
            min_depth_per_item[min(depths)] += 1
            max_depth_per_item[max(depths)] += 1
            for p in paths:
                path_depth_dist[len(p)] += 1
                root_counts[p[0]] += 1

            roots = {p[0] for p in paths}
            if "Electronics" not in roots:
                non_electronics_root_items += 1
            elif len(roots) > 1:
                mixed_root_items += 1

            if len(paths) > 1:
                multi_path_items += 1
                multi_path_w += w
                if len({p[0] for p in paths}) > 1:
                    multi_root_conflict += 1
                l1s = {p[1] for p in paths if len(p) > 1}
                if len(l1s) > 1:
                    multi_l1_conflict += 1
                    multi_l1_conflict_w += w
                l2s = {tuple(p[:3]) for p in paths if len(p) > 2}
                if len(l2s) > 1:
                    multi_l2_conflict += 1
                    multi_l2_conflict_w += w
                l3s = {tuple(p[:4]) for p in paths if len(p) > 3}
                if len(l3s) > 1:
                    multi_l3_conflict += 1

            # Check level coverage (item has at least one path reaching level d)
            max_d = max(depths)
            for lvl in range(min(max_d, 7)):
                level_item_cov[lvl] += 1
                level_w_cov[lvl] += w

            # First path counts at each depth
            p0 = paths[0]
            for lvl in range(min(len(p0), 6)):
                level_unique_cats_first[lvl][p0[lvl]] += 1
                level_unique_cats_first_w[lvl][p0[lvl]] += w
                level_fullpath_cats_first[lvl][tuple(p0[: lvl + 1])] += 1
                level_fullpath_cats_first_w[lvl][tuple(p0[: lvl + 1])] += w

        level_summary = {}
        for lvl in range(6):
            # Also count using longest path or first path reaching lvl
            c_item = level_unique_cats_first[lvl]
            c_w = level_unique_cats_first_w[lvl]
            fp_item = level_fullpath_cats_first[lvl]
            fp_w = level_fullpath_cats_first_w[lvl]
            vals_item = np.array(list(fp_item.values()), dtype=np.int64) if fp_item else np.array([], dtype=np.int64)
            vals_w = np.array(list(fp_w.values()), dtype=np.int64) if fp_w else np.array([], dtype=np.int64)
            level_summary[f"level_{lvl}"] = {
                "items_with_any_path_at_level": int(level_item_cov[lvl]),
                "items_with_any_path_share": float(level_item_cov[lvl] / n),
                "weight_with_any_path": int(level_w_cov[lvl]),
                "weight_with_any_path_share": float(level_w_cov[lvl] / w_sum),
                "items_with_first_path_at_level": int(sum(fp_item.values())),
                "items_with_first_path_share": float(sum(fp_item.values()) / n),
                "weight_with_first_path_share": float(sum(fp_w.values()) / w_sum),
                "unique_node_labels_first_path": int(len(c_item)),
                "unique_prefix_paths_first_path": int(len(fp_item)),
                "top_10_prefix_paths_by_items": [
                    {"path": " > ".join(k), "items": int(v), "item_share": float(v / n), "weight": int(fp_w[k]), "weight_share": float(fp_w[k] / w_sum)}
                    for k, v in fp_item.most_common(10)
                ],
                "top_10_prefix_paths_by_weight": [
                    {"path": " > ".join(k), "weight": int(v), "weight_share": float(v / w_sum), "items": int(fp_item[k]), "item_share": float(fp_item[k] / n)}
                    for k, v in fp_w.most_common(10)
                ],
                "prefix_path_item_count_quantiles": {
                    "min": int(vals_item.min()) if vals_item.size else 0,
                    "p25": float(np.quantile(vals_item, 0.25)) if vals_item.size else 0.0,
                    "median": float(np.median(vals_item)) if vals_item.size else 0.0,
                    "p75": float(np.quantile(vals_item, 0.75)) if vals_item.size else 0.0,
                    "max": int(vals_item.max()) if vals_item.size else 0,
                    "count_lt_5_items": int(np.sum(vals_item < 5)) if vals_item.size else 0,
                    "count_lt_20_items": int(np.sum(vals_item < 20)) if vals_item.size else 0,
                },
                "prefix_path_weight_quantiles": {
                    "min": int(vals_w.min()) if vals_w.size else 0,
                    "median": float(np.median(vals_w)) if vals_w.size else 0.0,
                    "max": int(vals_w.max()) if vals_w.size else 0,
                    "count_lt_50_interactions": int(np.sum(vals_w < 50)) if vals_w.size else 0,
                    "count_lt_200_interactions": int(np.sum(vals_w < 200)) if vals_w.size else 0,
                },
            }

        return {
            "num_items": int(n),
            "total_weight": int(w_sum),
            "meta_covered_items": int(covered),
            "meta_covered_item_share": float(covered / n),
            "meta_covered_weight": int(w_covered),
            "meta_covered_weight_share": float(w_covered / w_sum),
            "fields": {
                "title_items": int(has_title),
                "title_item_share": float(has_title / n),
                "title_weight_share": float(w_title / w_sum),
                "brand_items": int(has_brand),
                "brand_item_share": float(has_brand / n),
                "brand_weight_share": float(w_brand / w_sum),
                "unique_nonempty_brands": int(len(brand_counter)),
                "top_10_brands_by_weight": [
                    {"brand": b, "weight": int(cnt), "weight_share": float(cnt / w_sum)}
                    for b, cnt in brand_counter.most_common(10)
                ],
                "description_items": int(has_desc),
                "description_item_share": float(has_desc / n),
                "description_weight_share": float(w_desc / w_sum),
                "price_items": int(has_price),
                "price_item_share": float(has_price / n),
                "salesRank_items": int(has_salesRank),
                "salesRank_item_share": float(has_salesRank / n),
                "related_items": int(has_related),
                "related_item_share": float(has_related / n),
                "related_subkeys": dict(related_subkeys),
            },
            "categories_structure": {
                "has_categories_field_items": int(has_categories_field),
                "valid_nonempty_paths_items": int(valid_nonempty_paths),
                "valid_nonempty_paths_item_share": float(valid_nonempty_paths / n),
                "valid_nonempty_paths_weight_share": float(w_valid_paths / w_sum),
                "num_paths_per_item_dist": {str(k): int(v) for k, v in sorted(num_paths_dist.items())},
                "path_depth_dist_all_paths": {str(k): int(v) for k, v in sorted(path_depth_dist.items())},
                "min_depth_per_item_dist": {str(k): int(v) for k, v in sorted(min_depth_per_item.items())},
                "max_depth_per_item_dist": {str(k): int(v) for k, v in sorted(max_depth_per_item.items())},
                "root_node_top10": root_counts.most_common(10),
                "non_electronics_root_items": int(non_electronics_root_items),
                "mixed_root_items": int(mixed_root_items),
                "multi_path_items": int(multi_path_items),
                "multi_path_item_share": float(multi_path_items / n),
                "multi_path_weight_share": float(multi_path_w / w_sum),
                "multi_root_conflict_items": int(multi_root_conflict),
                "multi_l1_conflict_items": int(multi_l1_conflict),
                "multi_l1_conflict_item_share": float(multi_l1_conflict / n),
                "multi_l1_conflict_weight_share": float(multi_l1_conflict_w / w_sum),
                "multi_l2_conflict_items": int(multi_l2_conflict),
                "multi_l2_conflict_item_share": float(multi_l2_conflict / n),
                "multi_l2_conflict_weight_share": float(multi_l2_conflict_w / w_sum),
                "multi_l3_conflict_items": int(multi_l3_conflict),
            },
            "hierarchy_levels": level_summary,
        }

    train_audit = inspect_catalog(train_asins, weights=item_hist_total)
    train_pos_audit = inspect_catalog(train_asins, weights=item_hist_pos)
    full_audit = inspect_catalog(sorted(full_asins), weights=None)

    # Also inspect Electronics-rooted path preference rule vs first-path rule on Train
    elect_first_diff_l1 = 0
    elect_first_diff_l2 = 0
    longest_vs_first_diff_l1 = 0
    longest_vs_first_diff_l2 = 0
    non_elect_l1_labels: Counter[str] = Counter()
    for idx, asin in enumerate(train_asins):
        recs = catalog_records.get(asin, [])
        if not recs:
            continue
        cats = recs[0]["categories"]
        if not isinstance(cats, list):
            continue
        paths = [
            [str(node).strip() for node in p if isinstance(node, str) and node.strip()]
            for p in cats
            if isinstance(p, list)
        ]
        paths = [p for p in paths if len(p) > 0]
        if not paths:
            continue
        p_first = paths[0]
        if p_first[0] != "Electronics":
            non_elect_l1_labels[p_first[0]] += 1
        elect_paths = [p for p in paths if p[0] == "Electronics"]
        p_elect = elect_paths[0] if elect_paths else p_first
        p_long = max(paths, key=lambda p: (len(p), 1 if p[0] == "Electronics" else 0))
        if (p_first[:2]) != (p_elect[:2]):
            elect_first_diff_l1 += 1
        if (p_first[:3]) != (p_elect[:3]):
            elect_first_diff_l2 += 1
        if (p_first[:2]) != (p_long[:2]):
            longest_vs_first_diff_l1 += 1
        if (p_first[:3]) != (p_long[:3]):
            longest_vs_first_diff_l2 += 1

    # Also check items with zero positives in Train (360 items)
    zero_pos_items = int(np.sum(item_hist_pos == 0))

    elapsed = round(time.perf_counter() - t0, 3)
    out: Dict[str, Any] = {
        "stage": "Stage A",
        "local_metadata": {
            "path": str(RAW_META.relative_to(REPO)),
            "exists": True,
            "size_bytes": int(meta_stat.st_size),
            "size_mib": round(meta_stat.st_size / (1024**2), 2),
            "sha256": meta_sha256,
            "format": "gzipped line-delimited Python dictionary literals (ast.literal_eval)",
            "official_source_note": "UCSD / Stanford SNAP Amazon Product Graph 2014 Electronics metadata (meta_Electronics.json.gz), McAuley et al. 2015 / He & McAuley 2016",
        },
        "raw_file_scan": {
            "total_lines": int(total_lines),
            "empty_lines": int(empty_lines),
            "parse_errors": int(parse_errors),
            "parse_error_examples": parse_error_examples,
            "json_fallback_parsed": int(json_fallback_parsed),
            "non_dict_records": int(non_dict_records),
            "missing_asin_records": int(missing_asin_records),
            "unique_meta_asins": int(unique_meta_asins),
            "duplicate_asin_rows_total": int(dup_all_records),
            "duplicate_asins_count": int(dup_asins_in_meta),
            "duplicate_conflicts_categories": int(dup_conflict_categories),
            "duplicate_conflicts_title": int(dup_conflict_title),
            "duplicate_conflicts_brand": int(dup_conflict_brand),
            "meta_key_presence_counts": dict(meta_key_counts.most_common()),
        },
        "catalog_coverage": {
            "full_5core_catalog_size": int(len(full_asins)),
            "full_5core_covered": int(len(full_covered)),
            "full_5core_coverage_share": float(len(full_covered) / len(full_asins)),
            "train_catalog_size": int(len(train_asins)),
            "train_covered": int(len(train_covered)),
            "train_coverage_share": float(len(train_covered) / len(train_asins)),
            "train_missing_count": int(len(train_missing)),
            "train_duplicate_asin_records": int(dup_in_train_catalog),
            "train_total_interactions": total_train_interactions,
            "train_positive_interactions": total_train_positives,
            "train_zero_positive_items": zero_pos_items,
        },
        "train_interaction_weighted_audit": train_audit,
        "train_positive_weighted_audit": train_pos_audit,
        "full_catalog_unweighted_audit": full_audit,
        "path_resolution_diagnostics_train": {
            "first_path_non_electronics_root_top10": non_elect_l1_labels.most_common(10),
            "electronics_first_vs_first_diff_l1_items": int(elect_first_diff_l1),
            "electronics_first_vs_first_diff_l2_items": int(elect_first_diff_l2),
            "longest_vs_first_diff_l1_items": int(longest_vs_first_diff_l1),
            "longest_vs_first_diff_l2_items": int(longest_vs_first_diff_l2),
        },
        "provenance_and_leakage_classification": {
            "strictly_historical_interaction_derived": [
                "Train review timestamps, counts, ratings (1..5), recent 90-day counts, user activity bins"
            ],
            "retrospective_plausible_attribute_stability": [
                "categories (product taxonomy paths, subject to post-cutoff catalog taxonomy edits/re-indexing)",
                "title (product name, subject to post-cutoff merchant edits)",
                "brand (manufacturer/brand string, missing for ~53% of items and unnormalized)",
                "description (product text, unstandardized)"
            ],
            "substantial_temporal_leakage_risk_excluded": [
                "related (also_bought, also_viewed, bought_together, buy_after_viewing — post-cutoff co-purchase/co-view graphs)",
                "salesRank (snapshot sales rank at July 2014 crawl time)",
                "price (snapshot price at July 2014 crawl time)",
                "imUrl (external image URL, unversioned)"
            ],
        },
        "guard_blocked_count": int(guard_blocked_count()),
        "elapsed_sec": elapsed,
        "peak_rss_bytes": int(peak_rss_bytes()),
    }

    out_path = RESULTS_DIR / "stage_a_metadata_audit.json"
    write_json(out_path, out, overwrite=False)
    print(f"Stage A metadata audit written to {out_path} in {elapsed:.2f}s (RSS {peak_rss_bytes()/1024**2:.1f} MiB)")
    print(json.dumps({
        "raw_lines": total_lines,
        "parse_errors": parse_errors,
        "dup_asins": dup_asins_in_meta,
        "full_cov": f"{len(full_covered)}/{len(full_asins)}",
        "train_cov": f"{len(train_covered)}/{len(train_asins)}",
        "train_multi_path_items": train_audit["categories_structure"]["multi_path_items"],
        "train_multi_l1_conflict": train_audit["categories_structure"]["multi_l1_conflict_items"],
        "train_multi_l2_conflict": train_audit["categories_structure"]["multi_l2_conflict_items"],
        "guard_blocked": guard_blocked_count(),
    }, indent=2))


if __name__ == "__main__":
    main()
