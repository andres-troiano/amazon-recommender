#!/usr/bin/env python3
"""M0.1 Step 3: Global temporal split feasibility & per-user temporal split comparison.

Reads:
  - experiments/electronics/m0_1/intermediate/raw_interactions_indexed.parquet

Outputs:
  - experiments/electronics/m0_1/intermediate/split_feasibility.json
  - experiments/electronics/m0_1/plots/04_split_feasibility_comparison.png
"""

from __future__ import annotations

import json
import os
import time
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
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[4]
INTER_DIR = REPO_ROOT / "experiments/electronics/m0_1/intermediate"
PLOT_DIR = REPO_ROOT / "experiments/electronics/m0_1/plots"

os.environ.setdefault("MPLCONFIGDIR", str(INTER_DIR / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _ts_utc(date_str: str) -> int:
    return int(pd.Timestamp(date_str, tz="UTC").timestamp())


def _fmt_date(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")


def _quantiles_int(arr: np.ndarray) -> Dict[str, float]:
    if len(arr) == 0:
        return {}
    qs = [0.0, 0.25, 0.50, 0.75, 0.90, 0.95, 1.0]
    vals = np.quantile(arr, qs)
    lbls = ["min", "p25", "median", "p75", "p90", "p95", "max"]
    out = {l: float(v) for l, v in zip(lbls, vals)}
    out["mean"] = float(np.mean(arr))
    return out


def _partition_stats(df_part: pd.DataFrame, name: str, t_start_rule: str, t_end_rule: str) -> Dict[str, Any]:
    n = len(df_part)
    ts_min = int(df_part["unixReviewTime"].min())
    ts_max = int(df_part["unixReviewTime"].max())
    r = df_part["rating"].to_numpy()
    pos = int(np.sum(r >= 4.0))
    freq = {str(float(s)): float(np.mean(r == s) * 100.0) for s in [1, 2, 3, 4, 5]}
    return {
        "partition": name,
        "boundary_rule": f"[{t_start_rule}, {t_end_rule})",
        "min_date_utc": _fmt_date(ts_min),
        "max_date_utc": _fmt_date(ts_max),
        "observed_span_days": int((ts_max - ts_min) // 86400 + 1),
        "interactions": int(n),
        "unique_users": int(df_part["user_idx"].nunique()),
        "unique_items": int(df_part["item_idx"].nunique()),
        "rating_mean": float(np.mean(r)),
        "rating_std": float(np.std(r, ddof=0)),
        "rating_pct_by_star": freq,
        "positive_interactions": pos,
        "positive_pct": float(pos / n * 100.0) if n > 0 else 0.0,
    }


def _evaluate_history_vs_eval(
    hist_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    total_catalog_items: int = 63_001,
) -> Dict[str, Any]:
    """Compute warm/cold breakdowns, ranking eligibility, seen-item overlap, and oracle P@K."""
    n_eval = len(eval_df)
    hist_users = set(hist_df["user_idx"].unique().tolist())
    hist_items = set(hist_df["item_idx"].unique().tolist())

    eval_u = eval_df["user_idx"].to_numpy()
    eval_i = eval_df["item_idx"].to_numpy()
    eval_r = eval_df["rating"].to_numpy()
    eval_pos = eval_r >= 4.0

    in_hu = eval_df["user_idx"].isin(hist_users).to_numpy()
    in_hi = eval_df["item_idx"].isin(hist_items).to_numpy()

    # 2x2 interaction breakdown
    ww = int(np.sum(in_hu & in_hi))
    wc = int(np.sum(in_hu & (~in_hi)))
    cw = int(np.sum((~in_hu) & in_hi))
    cc = int(np.sum((~in_hu) & (~in_hi)))

    # Seen-item overlap (check if any (u, i) in eval already appeared in hist)
    hist_pairs = set(zip(hist_df["user_idx"].to_numpy(), hist_df["item_idx"].to_numpy()))
    eval_pairs = list(zip(eval_u, eval_i))
    seen_mask = np.array([p in hist_pairs for p in eval_pairs], dtype=bool)
    seen_total = int(np.sum(seen_mask))
    seen_pos = int(np.sum(seen_mask & eval_pos))

    # User-level and item-level warm/cold in eval
    eval_unique_users = set(eval_df["user_idx"].unique().tolist())
    eval_unique_items = set(eval_df["item_idx"].unique().tolist())
    warm_users_in_eval = eval_unique_users & hist_users
    cold_users_in_eval = eval_unique_users - hist_users
    warm_items_in_eval = eval_unique_items & hist_items
    cold_items_in_eval = eval_unique_items - hist_items

    # Positive future interactions breakdown
    tot_pos_eval = int(np.sum(eval_pos))
    pos_in_cat_all = int(np.sum(eval_pos & in_hi))
    pos_warm_user_all = int(np.sum(eval_pos & in_hu))
    pos_warm_user_incat = int(np.sum(eval_pos & in_hu & in_hi))
    pos_warm_user_incat_unseen = int(np.sum(eval_pos & in_hu & in_hi & (~seen_mask)))

    # Per-user aggregation in eval for warm users
    eval_warm_df = eval_df[in_hu].copy()
    eval_warm_df["in_cat"] = in_hi[in_hu]
    eval_warm_df["unseen"] = (~seen_mask)[in_hu]
    eval_warm_df["is_pos"] = eval_pos[in_hu]
    eval_warm_df["rel_incat_unseen"] = (
        eval_warm_df["is_pos"] & eval_warm_df["in_cat"] & eval_warm_df["unseen"]
    )
    eval_warm_df["warm_item_any"] = eval_warm_df["in_cat"] & eval_warm_df["unseen"]

    per_u_eval = eval_warm_df.groupby("user_idx", sort=False).agg(
        eval_total=("item_idx", "size"),
        eval_warm_item=("warm_item_any", "sum"),
        eval_pos_any=("is_pos", "sum"),
        eval_rel_incat_unseen=("rel_incat_unseen", "sum"),
    )

    # Historical counts per user in hist_df
    hist_df_pos = (hist_df["rating"] >= 4.0).astype(np.int64)
    hist_with_pos = pd.DataFrame(
        {"user_idx": hist_df["user_idx"].to_numpy(), "is_pos": hist_df_pos.to_numpy()}
    )
    per_u_hist = hist_with_pos.groupby("user_idx", sort=False).agg(
        hist_total=("is_pos", "size"),
        hist_pos=("is_pos", "sum"),
    )

    joined_u = per_u_eval.join(per_u_hist, how="left")

    n_eval_users = len(eval_unique_users)
    n_warm_users = len(warm_users_in_eval)
    n_warm_with_warm_item = int((joined_u["eval_warm_item"] >= 1).sum())
    n_warm_with_any_pos = int((joined_u["eval_pos_any"] >= 1).sum())

    # Eligibility rules
    elig_A = joined_u[joined_u["eval_rel_incat_unseen"] >= 1]
    elig_B = joined_u[(joined_u["eval_rel_incat_unseen"] >= 1) & (joined_u["hist_pos"] >= 1)]
    elig_C = joined_u[(joined_u["eval_rel_incat_unseen"] >= 1) & (joined_u["hist_total"] >= 3)]
    elig_D = joined_u[(joined_u["eval_rel_incat_unseen"] >= 1) & (joined_u["hist_total"] >= 5)]
    elig_E = joined_u[(joined_u["eval_rel_incat_unseen"] >= 1) & (joined_u["hist_pos"] >= 3)]

    def _elig_summary(sub: pd.DataFrame, label: str) -> Dict[str, Any]:
        cnt = len(sub)
        rel = sub["eval_rel_incat_unseen"].to_numpy()
        ht = sub["hist_total"].to_numpy()
        hp = sub["hist_pos"].to_numpy()
        oracle_p = {
            f"oracle_p_at_{k}": float(np.mean(np.minimum(k, rel) / float(k))) if cnt > 0 else 0.0
            for k in (5, 10, 20)
        }
        oracle_r = {
            f"oracle_r_at_{k}": float(np.mean(np.minimum(k, rel) / rel)) if cnt > 0 else 0.0
            for k in (5, 10, 20)
        }
        # Expected random P@K over |I_H| - hist_total
        rand_p10 = float(np.mean(rel / np.maximum(1, len(hist_items) - ht))) if cnt > 0 else 0.0
        return {
            "rule": label,
            "evaluable_users": cnt,
            "pct_of_all_eval_users": float(cnt / n_eval_users * 100.0),
            "pct_of_warm_eval_users": float(cnt / n_warm_users * 100.0) if n_warm_users > 0 else 0.0,
            "excluded_from_all_eval_users": n_eval_users - cnt,
            "excluded_from_ruleA": len(elig_A) - cnt,
            "total_rel_items": int(rel.sum()) if cnt > 0 else 0,
            "rel_items_per_user": _quantiles_int(rel),
            "rel_items_dist": (
                {
                    "eq_1_pct": float(np.mean(rel == 1) * 100.0),
                    "eq_2_pct": float(np.mean(rel == 2) * 100.0),
                    "ge_3_pct": float(np.mean(rel >= 3) * 100.0),
                    "ge_5_pct": float(np.mean(rel >= 5) * 100.0),
                    "ge_10_pct": float(np.mean(rel >= 10) * 100.0),
                }
                if cnt > 0
                else {}
            ),
            "hist_total_quantiles": _quantiles_int(ht),
            "hist_pos_quantiles": _quantiles_int(hp),
            "hist_pos_zero_pct": float(np.mean(hp == 0) * 100.0) if cnt > 0 else 0.0,
            "hist_total_lt3_pct": float(np.mean(ht < 3) * 100.0) if cnt > 0 else 0.0,
            "hist_total_lt5_pct": float(np.mean(ht < 5) * 100.0) if cnt > 0 else 0.0,
            **oracle_p,
            **oracle_r,
            "random_expected_p_at_k": rand_p10,
        }

    return {
        "history_catalog_size": len(hist_items),
        "history_catalog_pct_of_full": float(len(hist_items) / total_catalog_items * 100.0),
        "history_users": len(hist_users),
        "eval_interactions": n_eval,
        "interaction_warm_cold_matrix": {
            "warm_user_warm_item": {"count": ww, "pct": float(ww / n_eval * 100.0)},
            "warm_user_cold_item": {"count": wc, "pct": float(wc / n_eval * 100.0)},
            "cold_user_warm_item": {"count": cw, "pct": float(cw / n_eval * 100.0)},
            "cold_user_cold_item": {"count": cc, "pct": float(cc / n_eval * 100.0)},
        },
        "user_level": {
            "eval_unique_users": n_eval_users,
            "warm_users": n_warm_users,
            "warm_users_pct": float(n_warm_users / n_eval_users * 100.0),
            "cold_users": len(cold_users_in_eval),
            "cold_users_pct": float(len(cold_users_in_eval) / n_eval_users * 100.0),
            "warm_users_with_warm_item_interaction": n_warm_with_warm_item,
            "warm_users_with_any_pos": n_warm_with_any_pos,
        },
        "item_level": {
            "eval_unique_items": len(eval_unique_items),
            "warm_items": len(warm_items_in_eval),
            "warm_items_pct": float(len(warm_items_in_eval) / len(eval_unique_items) * 100.0),
            "cold_items": len(cold_items_in_eval),
            "cold_items_pct": float(len(cold_items_in_eval) / len(eval_unique_items) * 100.0),
        },
        "positive_coverage": {
            "total_eval_positives": tot_pos_eval,
            "pos_in_train_catalog_all": pos_in_cat_all,
            "pos_in_train_catalog_all_pct": float(pos_in_cat_all / tot_pos_eval * 100.0) if tot_pos_eval else 0.0,
            "pos_warm_users_all": pos_warm_user_all,
            "pos_warm_users_in_catalog": pos_warm_user_incat,
            "pos_warm_users_in_catalog_pct": float(pos_warm_user_incat / pos_warm_user_all * 100.0)
            if pos_warm_user_all
            else 0.0,
            "pos_warm_users_in_catalog_unseen": pos_warm_user_incat_unseen,
            "seen_item_excluded_all": seen_total,
            "seen_item_excluded_positives": seen_pos,
            "seen_item_excluded_pos_pct": float(seen_pos / pos_warm_user_incat * 100.0)
            if pos_warm_user_incat
            else 0.0,
        },
        "eligibility_rules": {
            "RuleA_warm_ge1_rel_incat": _elig_summary(elig_A, "RuleA: warm (hist>=1) & future_rel_incat>=1"),
            "RuleB_hist_pos_ge1_rel_incat": _elig_summary(elig_B, "RuleB: hist_pos>=1 & future_rel_incat>=1"),
            "RuleC_hist_ge3_rel_incat": _elig_summary(elig_C, "RuleC: hist_total>=3 & future_rel_incat>=1"),
            "RuleD_hist_ge5_rel_incat": _elig_summary(elig_D, "RuleD: hist_total>=5 & future_rel_incat>=1"),
            "RuleE_hist_pos_ge3_rel_incat": _elig_summary(elig_E, "RuleE: hist_pos>=3 & future_rel_incat>=1"),
        },
    }


def _evaluate_per_user_split(df: pd.DataFrame) -> Dict[str, Any]:
    """Evaluate a canonical per-user chronological 80/10/10 split (min 1 val, min 1 test)."""
    df_s = df.sort_values(["user_idx", "unixReviewTime", "item_idx"], kind="mergesort").reset_index(drop=True)
    u_arr = df_s["user_idx"].to_numpy()
    ts_arr = df_s["unixReviewTime"].to_numpy()

    # Compute within-user rank and group length vectorized
    _, first_idx, counts = np.unique(u_arr, return_index=True, return_counts=True)
    n_rows = len(df_s)
    pos_in_u = np.arange(n_rows) - np.repeat(first_idx, counts)
    u_len = np.repeat(counts, counts)

    n_test = np.maximum(1, np.rint(0.10 * u_len).astype(np.int32))
    n_val = np.maximum(1, np.rint(0.10 * u_len).astype(np.int32))
    n_train = u_len - n_val - n_test

    # Ensure >= 3 train items (guaranteed since min u_len == 5 and round(0.1*5)=0 -> max(1)=1)
    assert np.all(n_train >= 3)

    is_train = pos_in_u < n_train
    is_val = (pos_in_u >= n_train) & (pos_in_u < (n_train + n_val))
    is_test = pos_in_u >= (n_train + n_val)

    train_df = df_s[is_train]
    val_df = df_s[is_val]
    test_df = df_s[is_test]
    train_val_df = df_s[is_train | is_val]

    # Boundary tie analysis: users whose max(train_ts) == min(val_ts) or max(val_ts) == min(test_ts)
    train_max_ts = train_df.groupby("user_idx", sort=False)["unixReviewTime"].max()
    val_min_ts = val_df.groupby("user_idx", sort=False)["unixReviewTime"].min()
    val_max_ts = val_df.groupby("user_idx", sort=False)["unixReviewTime"].max()
    test_min_ts = test_df.groupby("user_idx", sort=False)["unixReviewTime"].min()
    trainval_max_ts = train_val_df.groupby("user_idx", sort=False)["unixReviewTime"].max()

    same_day_train_val_users = int((train_max_ts == val_min_ts).sum())
    same_day_val_test_users = int((val_max_ts == test_min_ts).sum())
    same_day_trainval_test_users = int((trainval_max_ts == test_min_ts).sum())

    # Cross-user future leakage quantification on Test vs Train+Val:
    # For each item i in Train+Val, find max timestamp of i in Train+Val.
    # For each Test interaction (u, i, t_test), check if item i has interactions in Train+Val from OTHER users with t > t_test!
    tv_item_max_ts = train_val_df.groupby("item_idx", sort=False)["unixReviewTime"].max()
    tv_item_min_ts = train_val_df.groupby("item_idx", sort=False)["unixReviewTime"].min()
    test_i_arr = test_df["item_idx"].to_numpy()
    test_ts_arr = test_df["unixReviewTime"].to_numpy()

    tv_max_for_test_i = tv_item_max_ts.reindex(test_i_arr).to_numpy()
    tv_min_for_test_i = tv_item_min_ts.reindex(test_i_arr).to_numpy()

    item_seen_in_tv = ~np.isnan(tv_max_for_test_i)
    leaked_future_item_pop = item_seen_in_tv & (tv_max_for_test_i > test_ts_arr)
    item_only_appears_after_test_in_tv = item_seen_in_tv & (tv_min_for_test_i > test_ts_arr)

    # Global clock inversion: fraction of test interactions occurring BEFORE the median/90th/max train timestamp
    tv_max_global = int(train_val_df["unixReviewTime"].max())
    tv_p50_global = int(train_val_df["unixReviewTime"].median())
    test_before_tv_max = int(np.sum(test_ts_arr < tv_max_global))
    test_before_tv_p50 = int(np.sum(test_ts_arr < tv_p50_global))

    n_users_total = len(first_idx)
    return {
        "scheme": "Per-user chronological 80/10/10 (min 1 val, min 1 test; sorted by unixReviewTime, item_idx)",
        "partitions": {
            "train": _partition_stats(train_df, "train", "per-user start", "per-user 80%"),
            "val": _partition_stats(val_df, "val", "per-user 80%", "per-user 90%"),
            "test": _partition_stats(test_df, "test", "per-user 90%", "per-user end"),
        },
        "frozen_train_val": _evaluate_history_vs_eval(train_df, val_df),
        "frozen_train_test": _evaluate_history_vs_eval(train_df, test_df),
        "retrained_train_val_test": _evaluate_history_vs_eval(train_val_df, test_df),
        "temporal_anomalies_and_leakage": {
            "same_day_train_val_boundary_users": same_day_train_val_users,
            "same_day_train_val_boundary_pct": float(same_day_train_val_users / n_users_total * 100.0),
            "same_day_val_test_boundary_users": same_day_val_test_users,
            "same_day_val_test_boundary_pct": float(same_day_val_test_users / n_users_total * 100.0),
            "same_day_trainval_test_boundary_users": same_day_trainval_test_users,
            "same_day_trainval_test_boundary_pct": float(same_day_trainval_test_users / n_users_total * 100.0),
            "test_interactions_total": int(len(test_df)),
            "test_before_trainval_max_ts_count": test_before_tv_max,
            "test_before_trainval_max_ts_pct": float(test_before_tv_max / len(test_df) * 100.0),
            "test_before_trainval_median_ts_count": test_before_tv_p50,
            "test_before_trainval_median_ts_pct": float(test_before_tv_p50 / len(test_df) * 100.0),
            "test_items_with_future_trainval_interactions_pct": float(
                np.mean(leaked_future_item_pop) * 100.0
            ),
            "test_items_only_in_trainval_after_test_ts_pct": float(
                np.mean(item_only_appears_after_test_in_tv) * 100.0
            ),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    INTER_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    df = pq.read_table(INTER_DIR / "raw_interactions_indexed.parquet").to_pandas()
    n_total = len(df)

    candidates = [
        ("G1_cal_80_10_10", "2014-01-01", "2014-04-01", "Calendar Q1/Q2 2014 (~80/10/10)"),
        ("G2_prop_70_15_15", "2013-09-25", "2014-02-12", "Target ~70/15/15 day-boundary"),
        ("G3_cal_q4_val", "2013-10-01", "2014-03-01", "Calendar Q4+Jan/Feb Val (~70/16/13)"),
        ("G4_cal_h2_2013", "2013-07-01", "2014-01-01", "Calendar H2-2013 Val / 2014 Test (~63/17/20)"),
        ("G5_recent_84_9_7", "2014-02-01", "2014-05-01", "Post-Jan-peak Val / Late-Spring Test (~84/9/7)"),
    ]

    global_results: List[Dict[str, Any]] = []
    for key, d1, d2, desc in candidates:
        t1 = _ts_utc(d1)
        t2 = _ts_utc(d2)
        ts = df["unixReviewTime"]
        tr = df[ts < t1]
        va = df[(ts >= t1) & (ts < t2)]
        te = df[ts >= t2]
        tr_va = df[ts < t2]

        entry = {
            "id": key,
            "description": desc,
            "cutoffs": {
                "T1_date_utc": d1,
                "T1_unix": t1,
                "T2_date_utc": d2,
                "T2_unix": t2,
                "rule": "Train: ts < T1 | Val: T1 <= ts < T2 | Test: ts >= T2",
            },
            "proportions_pct": {
                "train": float(len(tr) / n_total * 100.0),
                "val": float(len(va) / n_total * 100.0),
                "test": float(len(te) / n_total * 100.0),
            },
            "partitions": {
                "train": _partition_stats(tr, "train", "1999-06-13", d1),
                "val": _partition_stats(va, "val", d1, d2),
                "test": _partition_stats(te, "test", d2, "2014-07-24"),
            },
            "frozen_train_val": _evaluate_history_vs_eval(tr, va),
            "frozen_train_test": _evaluate_history_vs_eval(tr, te),
            "retrained_train_val_test": _evaluate_history_vs_eval(tr_va, te),
        }
        global_results.append(entry)

    per_user_result = _evaluate_per_user_split(df)

    # --- PLOT 4: Split Feasibility Comparison ---
    plt.rcParams.update({"figure.dpi": 150, "font.size": 9.5})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    labels = [
        "G4\n13-07/14-01\n(63/17/20)",
        "G2\n13-09/14-02\n(70/15/15)",
        "G3\n13-10/14-03\n(70/16/13)",
        "G1\n14-01/14-04\n(80/10/10)",
        "G5\n14-02/14-05\n(84/9/7)",
    ]
    # Reorder chronologically by T1 for plotting
    order_keys = ["G4_cal_h2_2013", "G2_prop_70_15_15", "G3_cal_q4_val", "G1_cal_80_10_10", "G5_recent_84_9_7"]
    by_id = {g["id"]: g for g in global_results}
    ordered = [by_id[k] for k in order_keys]
    x = np.arange(len(ordered))

    # 4a: Interaction 2x2 warm/cold breakdown on Retrained Test
    ww = [g["retrained_train_val_test"]["interaction_warm_cold_matrix"]["warm_user_warm_item"]["pct"] for g in ordered]
    wc = [g["retrained_train_val_test"]["interaction_warm_cold_matrix"]["warm_user_cold_item"]["pct"] for g in ordered]
    cw = [g["retrained_train_val_test"]["interaction_warm_cold_matrix"]["cold_user_warm_item"]["pct"] for g in ordered]
    cc = [g["retrained_train_val_test"]["interaction_warm_cold_matrix"]["cold_user_cold_item"]["pct"] for g in ordered]

    axes[0].bar(x, ww, label="Warm User / Warm Item", color="#2e7d32")
    axes[0].bar(x, wc, bottom=ww, label="Warm User / Cold Item", color="#81c784")
    b2 = np.array(ww) + np.array(wc)
    axes[0].bar(x, cw, bottom=b2, label="Cold User / Warm Item", color="#ffb74d")
    b3 = b2 + np.array(cw)
    axes[0].bar(x, cc, bottom=b3, label="Cold User / Cold Item", color="#e57373")
    for xp, wval in zip(x, ww):
        axes[0].text(xp, wval / 2, f"{wval:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("Share of Test Interactions (%)")
    axes[0].set_title("Test Warm/Cold Breakdown (Retrained Train+Val)")
    axes[0].set_ylim(0, 105)
    axes[0].legend(fontsize=7.5, loc="upper right")

    # 4b: Evaluable users (Rule A) across Val, Frozen Test, Retrained Test (thousands)
    val_u = [g["frozen_train_val"]["eligibility_rules"]["RuleA_warm_ge1_rel_incat"]["evaluable_users"] / 1000.0 for g in ordered]
    f_te_u = [g["frozen_train_test"]["eligibility_rules"]["RuleA_warm_ge1_rel_incat"]["evaluable_users"] / 1000.0 for g in ordered]
    r_te_u = [g["retrained_train_val_test"]["eligibility_rules"]["RuleA_warm_ge1_rel_incat"]["evaluable_users"] / 1000.0 for g in ordered]
    w = 0.26
    axes[1].bar(x - w, val_u, w, label="Val (vs Train)", color="#4c72b0")
    axes[1].bar(x, f_te_u, w, label="Test (Frozen Train)", color="#dd8452")
    axes[1].bar(x + w, r_te_u, w, label="Test (Retrained Train+Val)", color="#55a868")
    for xp, vu, ftu, rtu in zip(x, val_u, f_te_u, r_te_u):
        axes[1].text(xp - w, vu + 1.0, f"{vu:.1f}k", ha="center", va="bottom", fontsize=7)
        axes[1].text(xp, ftu + 1.0, f"{ftu:.1f}k", ha="center", va="bottom", fontsize=7)
        axes[1].text(xp + w, rtu + 1.0, f"{rtu:.1f}k", ha="center", va="bottom", fontsize=7)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("Evaluable Warm Users (Thousands)")
    axes[1].set_title("Evaluable Users (Rule A: >=1 Future In-Catalog Pos)")
    axes[1].set_ylim(0, max(max(val_u), max(r_te_u)) * 1.18)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    # 4c: Oracle Precision@K (K=5, 10, 20) on Retrained Test + Per-User Split reference
    p5 = [g["retrained_train_val_test"]["eligibility_rules"]["RuleA_warm_ge1_rel_incat"]["oracle_p_at_5"] for g in ordered]
    p10 = [g["retrained_train_val_test"]["eligibility_rules"]["RuleA_warm_ge1_rel_incat"]["oracle_p_at_10"] for g in ordered]
    p20 = [g["retrained_train_val_test"]["eligibility_rules"]["RuleA_warm_ge1_rel_incat"]["oracle_p_at_20"] for g in ordered]
    pu_p10 = per_user_result["retrained_train_val_test"]["eligibility_rules"]["RuleA_warm_ge1_rel_incat"]["oracle_p_at_10"]

    axes[2].plot(x, p5, marker="o", lw=2, label="Oracle Precision@5")
    axes[2].plot(x, p10, marker="s", lw=2, label="Oracle Precision@10")
    axes[2].plot(x, p20, marker="^", lw=2, label="Oracle Precision@20")
    axes[2].axhline(pu_p10, color="#d62728", ls="--", lw=1.2, label=f"Per-User 80/10/10 Oracle P@10 ({pu_p10:.3f})")
    for xp, val10 in zip(x, p10):
        axes[2].text(xp, val10 + 0.012, f"{val10:.3f}", ha="center", va="bottom", fontsize=7.5)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=8)
    axes[2].set_ylabel("Theoretical Upper Bound (Oracle Precision@K)")
    axes[2].set_title("Oracle Precision@K Upper Bounds (Retrained Test, Rule A)")
    axes[2].set_ylim(0, 0.50)
    axes[2].legend(fontsize=7.5, loc="upper right")
    axes[2].grid(True, alpha=0.25)

    fig.tight_layout()
    _refuse_overwrite(PLOT_DIR / "04_split_feasibility_comparison.png", kind="figure")
    fig.savefig(PLOT_DIR / "04_split_feasibility_comparison.png", bbox_inches="tight")
    plt.close(fig)

    payload = {
        "global_splits": global_results,
        "per_user_split": per_user_result,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    _refuse_overwrite((INTER_DIR / "split_feasibility.json"), kind="file")
    (INTER_DIR / "split_feasibility.json").write_text(json.dumps(payload, indent=2))
    print(f"Completed split feasibility diagnostics in {payload['elapsed_sec']}s")


if __name__ == "__main__":
    main()
