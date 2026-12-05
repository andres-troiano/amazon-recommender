#!/usr/bin/env python3
"""Historical temporal robustness at predeclared Train-internal cutoffs.

Rebuilds snapshots under the local namespace without modifying protocol_v1 snapshots.
Category pooling is recomputed from history-only statistics at each cutoff.
"""

from __future__ import annotations

import ast
import gzip
import json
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
import pandas as pd
import pyarrow.parquet as pq

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from lib import (
    CANONICAL_INTERACTIONS,
    DECL_DIR,
    RAW_META,
    RESULTS_DIR,
    SNAPSHOTS_DIR,
    TRAIN_PARQUET,
    guard_blocked_count,
    install_read_guard,
    paired_bootstrap_ci,
    peak_rss_bytes,
    write_json,
)
from ranker import demand_item_order, rank_damped_category_affinity
from src.evaluation.metrics import _per_user_metrics, _validate_recommendations, evaluate_ranking
from src.evaluation.scoring import recommend_static_cohort, select_cohort
from src.evaluation.snapshots import build_snapshot, load_evaluation_snapshot

L2_MIN_ITEMS = 50
L2_MIN_TRAIN_INTER = 200
L2_MIN_RECENT90_POS = 10


def _per_user_ndcg10(snapshot, recs):
    cohort, hits = _validate_recommendations(snapshot, recs, (10,))
    rel = np.diff(cohort.target_indptr).astype(np.int64)
    return _per_user_metrics(hits, rel, (10,))["ndcg_at_10"]


def resolve_electronics_path(cats_raw: Any) -> Tuple[List[str], str]:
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


def build_l2_pooled_for_history(hist, meta_by_asin: Dict[str, Any]) -> Tuple[np.ndarray, int, Dict[str, Any]]:
    """Apply the same L2 pooling thresholds using only this history's popularity stats."""
    item_ids = hist.item_ids.tolist()
    n_items = hist.num_items
    item_pop = (
        pq.read_table(
            hist.history_dir / "item_popularity.parquet",
            columns=["item_idx", "hist_total_count", "hist_pos_count", "recent_90d_pos_count"],
        )
        .to_pandas()
        .sort_values("item_idx", kind="mergesort")
    )
    w_tot = item_pop["hist_total_count"].to_numpy(dtype=np.int64)
    w_rec = item_pop["recent_90d_pos_count"].to_numpy(dtype=np.int64)

    l1_labels: List[str] = []
    l2_raw: List[str] = []
    for asin in item_ids:
        path, _mode = resolve_electronics_path(meta_by_asin.get(asin))
        if len(path) >= 2 and path[0] == "Electronics":
            l1 = path[1]
            l2 = f"{path[1]} > {path[2]}" if len(path) >= 3 else f"{path[1]} > Other/General"
        elif len(path) >= 1:
            l1 = path[0]
            l2 = f"{path[0]} > Other/General" if len(path) == 1 else f"{path[0]} > {path[1]}"
        else:
            l1 = "Electronics"
            l2 = "Electronics > Other/Low-Support"
        l1_labels.append(l1)
        l2_raw.append(l2)

    # Support per raw L2
    raw_to_items: Dict[str, List[int]] = {}
    for i, lab in enumerate(l2_raw):
        raw_to_items.setdefault(lab, []).append(i)

    keep_explicit = set()
    for lab, idxs in raw_to_items.items():
        n_it = len(idxs)
        n_inter = int(w_tot[idxs].sum())
        n_rec = int(w_rec[idxs].sum())
        if n_it >= L2_MIN_ITEMS and n_inter >= L2_MIN_TRAIN_INTER and n_rec >= L2_MIN_RECENT90_POS:
            keep_explicit.add(lab)

    final_labels = []
    for i, lab in enumerate(l2_raw):
        if lab in keep_explicit:
            final_labels.append(lab)
        else:
            final_labels.append(f"{l1_labels[i]} > Other/General")

    # Deterministic category id assignment by sorted label
    uniq = sorted(set(final_labels))
    lab_to_id = {lab: i for i, lab in enumerate(uniq)}
    item_cat = np.array([lab_to_id[lab] for lab in final_labels], dtype=np.int32)
    meta = {
        "num_categories": len(uniq),
        "explicit_kept": len(keep_explicit),
        "labels": uniq,
        "thresholds": {
            "min_items": L2_MIN_ITEMS,
            "min_train_total_interactions": L2_MIN_TRAIN_INTER,
            "min_recent90_pos_interactions": L2_MIN_RECENT90_POS,
        },
    }
    return item_cat, len(uniq), meta


def compute_demands(hist) -> Dict[str, np.ndarray]:
    item_pop = (
        pq.read_table(
            hist.history_dir / "item_popularity.parquet",
            columns=["item_idx", "hist_pos_count", "recent_90d_pos_count"],
        )
        .to_pandas()
        .sort_values("item_idx", kind="mergesort")
    )
    hist_pos = item_pop["hist_pos_count"].to_numpy(dtype=np.int64)
    recent_90d = item_pop["recent_90d_pos_count"].to_numpy(dtype=np.float64)
    pos_df = pq.read_table(hist.history_positives_path, columns=["item_idx", "unix_timestamp"]).to_pandas()
    pos_i = pos_df["item_idx"].to_numpy(dtype=np.int32)
    pos_t = pos_df["unix_timestamp"].to_numpy(dtype=np.int64)
    cut30 = hist.cutoff_unix - 30 * 86400
    in_30d = (pos_t >= cut30) & (pos_t < hist.cutoff_unix)
    recent_30d = np.bincount(pos_i[in_30d], minlength=hist.num_items).astype(np.float64)
    age_days = (hist.cutoff_unix - pos_t).astype(np.float64) / 86400.0
    exp_hl30 = np.bincount(
        pos_i, weights=np.power(2.0, -age_days / 30.0), minlength=hist.num_items
    ).astype(np.float64)
    return {
        "recent_90d_pos": recent_90d,
        "recent_30d_pos": recent_30d,
        "exp_decay_hl30d_pos": exp_hl30,
        "hist_pos_count": hist_pos,
    }


def build_profiles(hist, item_cat, n_cats, profile: str) -> np.ndarray:
    tr = pq.read_table(hist.history_interactions_path, columns=["user_idx", "item_idx", "rating"]).to_pandas()
    u = tr["user_idx"].to_numpy(dtype=np.int32)
    i = tr["item_idx"].to_numpy(dtype=np.int32)
    r = tr["rating"].to_numpy(dtype=np.float64)
    cats = item_cat[i]
    out = np.zeros((hist.num_users, n_cats), dtype=np.float64)
    if profile == "pos_only":
        m = r >= 4.0
        np.add.at(out, (u[m], cats[m]), 1.0)
    else:
        np.add.at(out, (u, cats), 1.0)
    return out


def main() -> None:
    t0 = time.perf_counter()
    install_read_guard()

    decl = json.loads((DECL_DIR / "experimental_declaration.json").read_text())
    sel = json.loads((RESULTS_DIR / "selected_config.json").read_text())["full_config"]
    boot_n = int(decl["bootstrap"]["n_replicates"])
    boot_seed = int(decl["bootstrap"]["seed"])

    # Load Train partition only (no val/test). Canonical is also OK if timestamps < 2014-01-01.
    # Prefer train.parquet which is entirely pre-cutoff.
    print("Loading Train interactions for historical snapshots...")
    train_df = pq.read_table(TRAIN_PARQUET).to_pandas()

    # Preload metadata once
    print("Loading product metadata for category pooling...")
    meta_by_asin: Dict[str, Any] = {}
    with gzip.open(RAW_META, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            obj = ast.literal_eval(line.strip())
            asin = str(obj.get("asin", "")).strip()
            if asin and asin not in meta_by_asin:
                meta_by_asin[asin] = obj.get("categories")

    results: Dict[str, Any] = {
        "declaration_sha256": decl["declaration_sha256"],
        "selected_config_frozen": sel,
        "cutoffs": {},
        "feasibility": {"status": "ok", "notes": []},
    }

    for cidx, cut in enumerate(decl["historical_robustness"]["suggested_cutoffs"]):
        cutoff_unix = int(cut["cutoff_unix"])
        horizon = int(cut["eval_horizon_days"]) * 86400
        sid = cut["id"]
        print(f"\n=== Building snapshot {sid} cutoff={cut['cutoff_utc']} ===")

        hist_df = train_df[train_df["unix_timestamp"] < cutoff_unix].copy()
        eval_df = train_df[
            (train_df["unix_timestamp"] >= cutoff_unix)
            & (train_df["unix_timestamp"] < cutoff_unix + horizon)
        ].copy()
        if hist_df.empty or eval_df.empty:
            results["feasibility"]["status"] = "blocked"
            results["feasibility"]["notes"].append(f"{sid}: empty hist or eval")
            continue
        if int(eval_df["unix_timestamp"].max()) >= 1388534400:
            results["feasibility"]["status"] = "blocked"
            results["feasibility"]["notes"].append(f"{sid}: eval spills past Train end")
            continue

        snap_dir = SNAPSHOTS_DIR / sid
        build_snapshot(
            snapshot_id=sid,
            history_df=hist_df,
            eval_df=eval_df,
            cutoff_unix=cutoff_unix,
            snapshot_dir=snap_dir,
            force=True,
        )
        snapshot = load_evaluation_snapshot(snap_dir)
        hist = snapshot.history
        item_cat, n_cats, cat_meta = build_l2_pooled_for_history(hist, meta_by_asin)
        demands = compute_demands(hist)
        hist_pos = demands["hist_pos_count"]
        n_uc = build_profiles(hist, item_cat, n_cats, sel["profile"])

        rule_a = snapshot.cohorts["rule_a"]
        rule_b = snapshot.cohorts["rule_b"]
        cold_u = snapshot.cohorts["cold_users"]

        pop_chars = {
            "cutoff_utc": cut["cutoff_utc"],
            "cutoff_unix": cutoff_unix,
            "num_history_interactions": int(len(hist_df)),
            "num_eval_interactions": int(len(eval_df)),
            "num_users_H": int(hist.num_users),
            "num_items_H": int(hist.num_items),
            "rule_a_users": int(rule_a.user_indices.size),
            "rule_b_users": int(rule_b.user_indices.size),
            "cold_users": int(cold_u.user_indices.size),
            "l2_pooled_categories": n_cats,
            "category_pooling": cat_meta["thresholds"],
            "explicit_l2_kept": cat_meta["explicit_kept"],
            "metadata_caveat": (
                "Retrospective catalog metadata; pooling uses only pre-cutoff interaction support."
            ),
        }

        model_results = {}
        ndcg_vectors = {}

        # Standalone estimators
        for dname in ("recent_90d_pos", "recent_30d_pos", "exp_decay_hl30d_pos"):
            D = demands[dname]
            order = demand_item_order(D, hist_pos)
            recs_a = recommend_static_cohort(hist, sid, rule_a, order, dname, k=20)
            recs_b = select_cohort(recs_a, rule_b)
            recs_c = recommend_static_cohort(hist, sid, cold_u, order, dname, k=20)
            ev_b = evaluate_ranking(snapshot, recs_b)
            ev_a = evaluate_ranking(snapshot, recs_a)
            ev_c = evaluate_ranking(snapshot, recs_c)
            ndcg_vectors[dname] = _per_user_ndcg10(snapshot, recs_b)
            model_results[dname] = {
                "rule_b": ev_b,
                "rule_a": ev_a,
                "cold_users": ev_c,
            }
            print(f"  {dname}: RuleB NDCG@10={ev_b['metrics']['ndcg_at_10']:.6f}")

        # Frozen personalized config
        D_sel = demands[sel["demand"]]
        recs_a = rank_damped_category_affinity(
            hist, sid, rule_a, sel["id"], D_sel, item_cat, n_cats, n_uc,
            kappa=float(sel["kappa"]), beta=float(sel["beta"]), k=20,
            hist_pos_count=hist_pos, batch_size=512,
        )
        recs_b = select_cohort(recs_a, rule_b)
        recs_c = rank_damped_category_affinity(
            hist, sid, cold_u, sel["id"], D_sel, item_cat, n_cats, n_uc,
            kappa=float(sel["kappa"]), beta=float(sel["beta"]), k=20,
            hist_pos_count=hist_pos, batch_size=512,
        )
        ev_b = evaluate_ranking(snapshot, recs_b)
        ev_a = evaluate_ranking(snapshot, recs_a)
        ev_c = evaluate_ranking(snapshot, recs_c)
        nd_pers = _per_user_ndcg10(snapshot, recs_b)
        matched = sel["demand"]
        nd_matched = ndcg_vectors[matched]
        nd_r30 = ndcg_vectors["recent_30d_pos"]

        # Strongest global in this window (among the three standalones)
        standalone_scores = {
            d: model_results[d]["rule_b"]["metrics"]["ndcg_at_10"]
            for d in ("recent_90d_pos", "recent_30d_pos", "exp_decay_hl30d_pos")
        }
        strongest_name = max(standalone_scores, key=standalone_scores.get)
        nd_strong = ndcg_vectors[strongest_name]

        model_results[sel["id"]] = {
            "rule_b": ev_b,
            "rule_a": ev_a,
            "cold_users": ev_c,
            "paired_vs_matched_demand": paired_bootstrap_ci(
                nd_pers, nd_matched, boot_n, boot_seed + 1100 + cidx
            ),
            "paired_vs_recent_30d": paired_bootstrap_ci(
                nd_pers, nd_r30, boot_n, boot_seed + 1200 + cidx
            ),
            "descriptive_vs_window_strongest_global": {
                "strongest_name": strongest_name,
                "strongest_ndcg10": standalone_scores[strongest_name],
                "paired": paired_bootstrap_ci(nd_pers, nd_strong, boot_n, boot_seed + 1300 + cidx),
            },
        }
        print(f"  {sel['id']}: RuleB NDCG@10={ev_b['metrics']['ndcg_at_10']:.6f}")

        results["cutoffs"][sid] = {
            "population": pop_chars,
            "standalone_ndcg10": standalone_scores,
            "models": model_results,
        }

    results["runtime_sec"] = round(time.perf_counter() - t0, 3)
    results["peak_rss_mib"] = round(peak_rss_bytes() / (1024 * 1024), 2)
    results["guard_blocked_count"] = guard_blocked_count()
    results["note"] = (
        "Historical windows are retrospective robustness checks, not independent confirmatory holdouts. "
        "Do not pool user-level intervals across windows."
    )
    write_json(RESULTS_DIR / "historical_robustness.json", results, overwrite=False)
    print(f"\nHistorical robustness complete in {results['runtime_sec']}s")


if __name__ == "__main__":
    main()
