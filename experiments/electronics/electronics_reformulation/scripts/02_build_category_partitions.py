#!/usr/bin/env python3
"""Materialize deterministic, mutually exclusive, exhaustive Train-only category partitions.

Granularities (selected strictly from Stage A metadata structure & Train support):
  1. L1 (12 categories): first Electronics-rooted path node at depth 1.
  2. L2_pooled (67 categories): first Electronics-rooted path node at depth 2,
     with Train-only support pooling (>= 50 items, >= 200 Train interactions, >= 10 recent 90d positives)
     into `<L1> > Other/General` and `Electronics > Other/Low-Support`.

Strictly blocks Validation evaluation/ and Final/Test via ReadGuard.
"""

from __future__ import annotations

import ast
import gzip
import sys
import time
from collections import Counter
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

from typing import Any, Dict, List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib import (
    DEV_EVAL_DIR,
    DEV_HISTORY_DIR,
    RAW_META,
    RESULTS_DIR,
    SPLITS_DIR,
    guard_blocked_count,
    install_read_guard,
    sha256_file,
    write_json,
)
from src.evaluation.snapshots import load_history_artifacts

L2_MIN_ITEMS = 50
L2_MIN_TRAIN_INTER = 200
L2_MIN_RECENT90_POS = 10


def resolve_electronics_path(cats_raw: Any) -> Tuple[List[str], str]:
    """Deterministic path selection rule:
    1. Filter valid non-empty string lists.
    2. Prefer first path rooted at 'Electronics'.
    3. Fallback to first valid path if none starts with 'Electronics'.
    4. Empty list if missing/invalid.
    """
    if not isinstance(cats_raw, list):
        return [], "missing_categories"
    valid_paths = [
        [str(node).strip() for node in p if isinstance(node, str) and node.strip()]
        for p in cats_raw
        if isinstance(p, list)
    ]
    valid_paths = [p for p in valid_paths if len(p) > 0]
    if not valid_paths:
        return [], "empty_paths"
    elect_paths = [p for p in valid_paths if p[0] == "Electronics"]
    if elect_paths:
        return elect_paths[0], "electronics_first"
    return valid_paths[0], "non_electronics_fallback"


def main() -> None:
    t0 = time.perf_counter()
    install_read_guard(
        extra_forbidden=[
            DEV_EVAL_DIR,
            SPLITS_DIR / "val.parquet",
            SPLITS_DIR / "train.parquet",
        ]
    )

    hist = load_history_artifacts(DEV_HISTORY_DIR)
    item_ids = hist.item_ids.tolist()
    n_items = hist.num_items
    item_set = set(item_ids)

    item_pop = (
        pq.read_table(
            DEV_HISTORY_DIR / "item_popularity.parquet",
            columns=["item_idx", "hist_total_count", "hist_pos_count", "recent_90d_pos_count"],
        )
        .to_pandas()
        .sort_values("item_idx")
    )
    w_tot = item_pop["hist_total_count"].to_numpy(dtype=np.int64)
    w_pos = item_pop["hist_pos_count"].to_numpy(dtype=np.int64)
    w_rec = item_pop["recent_90d_pos_count"].to_numpy(dtype=np.int64)

    raw_cats: Dict[str, Any] = {}
    with gzip.open(RAW_META, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            obj = ast.literal_eval(line.strip())
            asin = str(obj.get("asin", "")).strip()
            if asin in item_set and asin not in raw_cats:
                raw_cats[asin] = obj.get("categories")

    if len(raw_cats) != n_items:
        raise RuntimeError(f"Expected {n_items} metadata items, got {len(raw_cats)}")

    resolution_modes: Counter[str] = Counter()
    l1_labels: List[str] = []
    l2_raw_labels: List[str] = []
    l2_is_explicit: List[bool] = []

    for asin in item_ids:
        path, mode = resolve_electronics_path(raw_cats.get(asin))
        resolution_modes[mode] += 1
        if len(path) >= 2 and path[0] == "Electronics":
            l1 = path[1]
        elif len(path) >= 1:
            l1 = f"NonElectronics > {path[0]}"
        else:
            l1 = "Unknown / Other"
        l1_labels.append(l1)

        if len(path) >= 3 and path[0] == "Electronics":
            l2_raw_labels.append(f"{l1} > {path[2]}")
            l2_is_explicit.append(True)
        elif len(path) >= 2 and path[0] == "Electronics":
            l2_raw_labels.append(f"{l1} > Other/General")
            l2_is_explicit.append(False)
        else:
            l2_raw_labels.append("Unknown / Other")
            l2_is_explicit.append(False)

    # Train-only pooling for L2_pooled
    raw_items_cnt = Counter(l2_raw_labels)
    raw_tot_cnt: Counter[str] = Counter()
    raw_rec_cnt: Counter[str] = Counter()
    for idx, lbl in enumerate(l2_raw_labels):
        raw_tot_cnt[lbl] += int(w_tot[idx])
        raw_rec_cnt[lbl] += int(w_rec[idx])

    kept_explicit = {
        lbl
        for lbl, exp_flag in zip(l2_raw_labels, l2_is_explicit)
        if exp_flag
        and raw_items_cnt[lbl] >= L2_MIN_ITEMS
        and raw_tot_cnt[lbl] >= L2_MIN_TRAIN_INTER
        and raw_rec_cnt[lbl] >= L2_MIN_RECENT90_POS
    }

    step1_labels = [
        lbl if lbl in kept_explicit else (f"{l1} > Other/General" if l1 != "Unknown / Other" else "Unknown / Other")
        for l1, lbl in zip(l1_labels, l2_raw_labels)
    ]
    s1_items = Counter(step1_labels)
    s1_tot: Counter[str] = Counter()
    s1_rec: Counter[str] = Counter()
    for idx, lbl in enumerate(step1_labels):
        s1_tot[lbl] += int(w_tot[idx])
        s1_rec[lbl] += int(w_rec[idx])

    kept_step1 = {
        lbl
        for lbl in s1_items
        if s1_items[lbl] >= L2_MIN_ITEMS
        and s1_tot[lbl] >= L2_MIN_TRAIN_INTER
        and s1_rec[lbl] >= L2_MIN_RECENT90_POS
    }
    l2_pooled_labels = [
        lbl if lbl in kept_step1 else "Electronics > Other/Low-Support"
        for lbl in step1_labels
    ]

    # Deterministic canonical label ordering (sorted UTF-8 ascending)
    l1_vocab = sorted(set(l1_labels))
    l2_vocab = sorted(set(l2_pooled_labels))
    l1_to_id = {lbl: idx for idx, lbl in enumerate(l1_vocab)}
    l2_to_id = {lbl: idx for idx, lbl in enumerate(l2_vocab)}

    l1_ids = np.array([l1_to_id[lbl] for lbl in l1_labels], dtype=np.int32)
    l2_ids = np.array([l2_to_id[lbl] for lbl in l2_pooled_labels], dtype=np.int32)

    # Save item -> category table
    out_parquet = RESULTS_DIR / "item_categories_dev.parquet"
    table = pa.table(
        {
            "item_idx": pa.array(np.arange(n_items, dtype=np.int32), type=pa.int32()),
            "item_id": pa.array(item_ids, type=pa.string()),
            "l1_id": pa.array(l1_ids, type=pa.int32()),
            "l1_label": pa.array(l1_labels, type=pa.string()),
            "l2_pooled_id": pa.array(l2_ids, type=pa.int32()),
            "l2_pooled_label": pa.array(l2_pooled_labels, type=pa.string()),
        }
    )
    pq.write_table(table, str(out_parquet), compression="snappy")

    def summarize_partition(ids: np.ndarray, vocab: List[str]) -> Dict[str, Any]:
        n_cats = len(vocab)
        item_cnts = np.bincount(ids, minlength=n_cats)
        tot_cnts = np.bincount(ids, weights=w_tot, minlength=n_cats).astype(np.int64)
        pos_cnts = np.bincount(ids, weights=w_pos, minlength=n_cats).astype(np.int64)
        rec_cnts = np.bincount(ids, weights=w_rec, minlength=n_cats).astype(np.int64)
        rows = []
        for c, lbl in enumerate(vocab):
            rows.append(
                {
                    "cat_id": int(c),
                    "label": lbl,
                    "items": int(item_cnts[c]),
                    "item_share": float(item_cnts[c] / n_items),
                    "train_total_interactions": int(tot_cnts[c]),
                    "train_total_share": float(tot_cnts[c] / w_tot.sum()),
                    "train_pos_interactions": int(pos_cnts[c]),
                    "train_pos_share": float(pos_cnts[c] / w_pos.sum()),
                    "train_recent90_pos": int(rec_cnts[c]),
                    "train_recent90_share": float(rec_cnts[c] / w_rec.sum()),
                    "train_pos_rate": float(pos_cnts[c] / tot_cnts[c]) if tot_cnts[c] > 0 else None,
                }
            )
        return {
            "num_categories": int(n_cats),
            "min_items": int(item_cnts.min()),
            "min_train_total": int(tot_cnts.min()),
            "min_train_pos": int(pos_cnts.min()),
            "min_train_recent90_pos": int(rec_cnts.min()),
            "zero_recent90_categories": int(np.sum(rec_cnts == 0)),
            "categories": sorted(rows, key=lambda r: -r["train_total_interactions"]),
        }

    meta_summary = {
        "snapshot_id": "dev_train_to_val",
        "mapping_version": hist.mapping_version,
        "num_items": int(n_items),
        "resolution_modes": dict(resolution_modes),
        "pooling_thresholds_train_only": {
            "min_items": L2_MIN_ITEMS,
            "min_train_total_interactions": L2_MIN_TRAIN_INTER,
            "min_recent90_pos_interactions": L2_MIN_RECENT90_POS,
        },
        "l2_raw_unique_count": int(len(raw_items_cnt)),
        "l2_explicit_kept_count": int(len(kept_explicit)),
        "l2_pooled_final_count": int(len(l2_vocab)),
        "item_categories_parquet": str(out_parquet),
        "item_categories_parquet_sha256": sha256_file(out_parquet),
        "l1_summary": summarize_partition(l1_ids, l1_vocab),
        "l2_pooled_summary": summarize_partition(l2_ids, l2_vocab),
        "guard_blocked_count": int(guard_blocked_count()),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    write_json(RESULTS_DIR / "category_partitions_summary.json", meta_summary, overwrite=False)
    print(f"Materialized L1 ({len(l1_vocab)}) & L2_pooled ({len(l2_vocab)}) in {meta_summary['elapsed_sec']}s | sha256={meta_summary['item_categories_parquet_sha256'][:12]}")


if __name__ == "__main__":
    main()
