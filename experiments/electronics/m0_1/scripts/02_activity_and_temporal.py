#!/usr/bin/env python3
"""M0.1 Step 2: User/item activity distributions and temporal structure diagnostics.

Reads:
  - experiments/electronics/m0_1/intermediate/raw_interactions_indexed.parquet

Outputs:
  - experiments/electronics/m0_1/intermediate/activity_and_temporal.json
  - experiments/electronics/m0_1/intermediate/monthly_stats.csv
  - experiments/electronics/m0_1/intermediate/yearly_stats.csv
  - experiments/electronics/m0_1/plots/01_rating_and_activity_distributions.png
  - experiments/electronics/m0_1/plots/02_user_activity_vs_positives.png
  - experiments/electronics/m0_1/plots/03_temporal_dynamics.png
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/."
        )

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[4]
INTER_DIR = REPO_ROOT / "experiments/electronics/m0_1/intermediate"
PLOT_DIR = REPO_ROOT / "experiments/electronics/m0_1/plots"

# Avoid matplotlib font-cache permission issues in sandboxed home dirs
os.environ.setdefault("MPLCONFIGDIR", str(INTER_DIR / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def _gini(arr: np.ndarray) -> float:
    x = np.sort(arr.astype(np.float64))
    n = len(x)
    if n == 0 or np.sum(x) == 0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * x) / (n * np.sum(x))) - (n + 1.0) / n)


def _quantiles(arr: np.ndarray) -> Dict[str, float]:
    qs = [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999, 1.0]
    vals = np.quantile(arr, qs)
    labels = ["min", "p10", "p25", "median", "p75", "p90", "p95", "p99", "p99_9", "max"]
    out = {lbl: float(v) for lbl, v in zip(labels, vals)}
    out["mean"] = float(np.mean(arr))
    out["std"] = float(np.std(arr, ddof=0))
    return out


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = pd.Series(x).rank(method="average").to_numpy()
    ry = pd.Series(y).rank(method="average").to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> None:
    t0 = time.perf_counter()
    INTER_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    df = pq.read_table(INTER_DIR / "raw_interactions_indexed.parquet").to_pandas()
    n_rows = len(df)
    u = df["user_idx"].to_numpy()
    i = df["item_idx"].to_numpy()
    r = df["rating"].to_numpy()
    ts = df["unixReviewTime"].to_numpy()
    is_pos = (r >= 4.0).astype(np.int64)

    n_users = int(u.max()) + 1
    n_items = int(i.max()) + 1

    # --- SECTION 3: USER AND ITEM ACTIVITY ---
    user_total = np.bincount(u, minlength=n_users)
    user_pos = np.bincount(u, weights=is_pos, minlength=n_users).astype(np.int64)
    user_pos_rate = user_pos / user_total

    item_total = np.bincount(i, minlength=n_items)
    item_pos = np.bincount(i, weights=is_pos, minlength=n_items).astype(np.int64)
    item_pos_rate = item_pos / item_total

    # User activity segments
    seg_bins = [
        ("5", 5, 5),
        ("6-9", 6, 9),
        ("10-19", 10, 19),
        ("20-49", 20, 49),
        ("50-99", 50, 99),
        ("100+", 100, 10**9),
    ]
    user_segments: List[Dict[str, Any]] = []
    for label, lo, hi in seg_bins:
        m = (user_total >= lo) & (user_total <= hi)
        cnt_u = int(np.sum(m))
        tot_int = int(np.sum(user_total[m]))
        tot_pos = int(np.sum(user_pos[m]))
        zero_pos = int(np.sum(user_pos[m] == 0))
        lt2_pos = int(np.sum(user_pos[m] < 2))
        user_segments.append(
            {
                "segment": label,
                "users": cnt_u,
                "users_pct": float(cnt_u / n_users * 100.0),
                "interactions": tot_int,
                "interactions_pct": float(tot_int / n_rows * 100.0),
                "positives": tot_pos,
                "positives_pct_of_all_pos": float(tot_pos / int(is_pos.sum()) * 100.0),
                "mean_pos_rate": float(tot_pos / tot_int) if tot_int > 0 else 0.0,
                "mean_pos_per_user": float(np.mean(user_pos[m])) if cnt_u > 0 else 0.0,
                "median_pos_per_user": float(np.median(user_pos[m])) if cnt_u > 0 else 0.0,
                "users_with_0_pos": zero_pos,
                "users_with_0_pos_pct": float(zero_pos / cnt_u * 100.0) if cnt_u > 0 else 0.0,
                "users_with_lt2_pos_pct": float(lt2_pos / cnt_u * 100.0) if cnt_u > 0 else 0.0,
            }
        )

    # Positive counts breakdown across users and items
    user_pos_buckets = {}
    for b_lbl, lo, hi in [
        ("0", 0, 0),
        ("1", 1, 1),
        ("2", 2, 2),
        ("3", 3, 3),
        ("4", 4, 4),
        ("5", 5, 5),
        ("6-9", 6, 9),
        ("10+", 10, 10**9),
    ]:
        c = int(np.sum((user_pos >= lo) & (user_pos <= hi)))
        user_pos_buckets[b_lbl] = {"count": c, "pct": float(c / n_users * 100.0)}

    item_pos_buckets = {}
    for b_lbl, lo, hi in [
        ("0", 0, 0),
        ("1", 1, 1),
        ("2", 2, 2),
        ("3", 3, 3),
        ("4", 4, 4),
        ("5-9", 5, 9),
        ("10-49", 10, 49),
        ("50+", 50, 10**9),
    ]:
        c = int(np.sum((item_pos >= lo) & (item_pos <= hi)))
        item_pos_buckets[b_lbl] = {"count": c, "pct": float(c / n_items * 100.0)}

    # Item popularity concentration (sorted descending)
    order_item = np.argsort(-item_total)
    item_total_sorted = item_total[order_item]
    item_pos_sorted = item_pos[order_item]
    total_pos_all = int(is_pos.sum())

    conc_pcts = [0.001, 0.01, 0.05, 0.10, 0.20, 0.50]
    item_concentration_pct: List[Dict[str, Any]] = []
    for p in conc_pcts:
        k_items = max(1, int(round(p * n_items)))
        int_share = float(np.sum(item_total_sorted[:k_items]) / n_rows * 100.0)
        pos_share = float(np.sum(item_pos_sorted[:k_items]) / total_pos_all * 100.0)
        item_concentration_pct.append(
            {
                "top_pct_items": float(p * 100.0),
                "n_items": k_items,
                "min_interactions_in_tier": int(item_total_sorted[k_items - 1]),
                "interactions_share_pct": int_share,
                "positives_share_pct": pos_share,
            }
        )

    item_concentration_abs = []
    for k_items in [10, 100, 1000, 5000]:
        item_concentration_abs.append(
            {
                "top_n_items": k_items,
                "pct_of_catalog": float(k_items / n_items * 100.0),
                "interactions_share_pct": float(np.sum(item_total_sorted[:k_items]) / n_rows * 100.0),
                "positives_share_pct": float(np.sum(item_pos_sorted[:k_items]) / total_pos_all * 100.0),
            }
        )

    # Head / Mid-tail / Long-tail by rank share AND by count thresholds
    k1 = max(1, int(round(0.01 * n_items)))
    k20 = max(1, int(round(0.20 * n_items)))
    head_mid_tail_rank = {
        "head_top_1pct": {
            "n_items": k1,
            "min_deg": int(item_total_sorted[k1 - 1]),
            "max_deg": int(item_total_sorted[0]),
            "interactions_share_pct": float(np.sum(item_total_sorted[:k1]) / n_rows * 100.0),
        },
        "mid_tail_1_to_20pct": {
            "n_items": k20 - k1,
            "min_deg": int(item_total_sorted[k20 - 1]),
            "max_deg": int(item_total_sorted[k1]),
            "interactions_share_pct": float(np.sum(item_total_sorted[k1:k20]) / n_rows * 100.0),
        },
        "long_tail_bottom_80pct": {
            "n_items": n_items - k20,
            "min_deg": int(item_total_sorted[-1]),
            "max_deg": int(item_total_sorted[k20]),
            "interactions_share_pct": float(np.sum(item_total_sorted[k20:]) / n_rows * 100.0),
        },
    }

    head_mid_tail_deg = []
    for lbl, lo, hi in [
        ("head (>=100)", 100, 10**9),
        ("mid_tail (20-99)", 20, 99),
        ("long_tail (5-19)", 5, 19),
    ]:
        m = (item_total >= lo) & (item_total <= hi)
        cnt_i = int(np.sum(m))
        tot_int = int(np.sum(item_total[m]))
        tot_pos = int(np.sum(item_pos[m]))
        head_mid_tail_deg.append(
            {
                "tier": lbl,
                "items": cnt_i,
                "items_pct": float(cnt_i / n_items * 100.0),
                "interactions": tot_int,
                "interactions_pct": float(tot_int / n_rows * 100.0),
                "mean_pos_rate": float(tot_pos / tot_int) if tot_int > 0 else 0.0,
            }
        )

    activity_corr = {
        "user_total_vs_pos_pearson": float(np.corrcoef(user_total, user_pos)[0, 1]),
        "user_total_vs_pos_spearman": _spearman(user_total, user_pos),
        "user_total_vs_pos_rate_pearson": float(np.corrcoef(user_total, user_pos_rate)[0, 1]),
        "user_total_vs_pos_rate_spearman": _spearman(user_total, user_pos_rate),
        "item_total_vs_pos_rate_pearson": float(np.corrcoef(item_total, item_pos_rate)[0, 1]),
        "item_total_vs_pos_rate_spearman": _spearman(item_total, item_pos_rate),
    }

    # --- SECTION 4: TEMPORAL STRUCTURE ---
    dt_utc = pd.to_datetime(ts, unit="s", utc=True)
    df["year"] = dt_utc.year.astype(np.int32)
    df["ym"] = dt_utc.strftime("%Y-%m")
    df["is_pos"] = is_pos

    # First & last observed timestamps per user and per item
    user_ts_agg = df.groupby("user_idx", sort=False)["unixReviewTime"].agg(["min", "max"])
    item_ts_agg = df.groupby("item_idx", sort=False)["unixReviewTime"].agg(["min", "max"])

    user_first_year = pd.to_datetime(user_ts_agg["min"], unit="s", utc=True).dt.year
    user_last_year = pd.to_datetime(user_ts_agg["max"], unit="s", utc=True).dt.year
    item_first_year = pd.to_datetime(item_ts_agg["min"], unit="s", utc=True).dt.year
    item_last_year = pd.to_datetime(item_ts_agg["max"], unit="s", utc=True).dt.year

    user_span_days = (user_ts_agg["max"].to_numpy() - user_ts_agg["min"].to_numpy()) / 86400.0
    item_span_days = (item_ts_agg["max"].to_numpy() - item_ts_agg["min"].to_numpy()) / 86400.0

    # Within-user inter-interaction gaps
    df_sorted = df.sort_values(["user_idx", "unixReviewTime", "item_idx"], kind="mergesort")
    u_s = df_sorted["user_idx"].to_numpy()
    ts_s = df_sorted["unixReviewTime"].to_numpy()
    same_u = u_s[1:] == u_s[:-1]
    inter_gaps_days = (ts_s[1:][same_u] - ts_s[:-1][same_u]) / 86400.0

    # Yearly stats & catalog turnover
    df["user_first_ym"] = df["user_idx"].map(
        pd.to_datetime(user_ts_agg["min"], unit="s", utc=True).dt.strftime("%Y-%m")
    )
    df["item_first_ym"] = df["item_idx"].map(
        pd.to_datetime(item_ts_agg["min"], unit="s", utc=True).dt.strftime("%Y-%m")
    )
    df["user_first_year"] = df["user_idx"].map(user_first_year)
    df["item_first_year"] = df["item_idx"].map(item_first_year)
    df["is_new_user_year"] = df["year"] == df["user_first_year"]
    df["is_new_item_year"] = df["year"] == df["item_first_year"]
    df["is_new_user_ym"] = df["ym"] == df["user_first_ym"]
    df["is_new_item_ym"] = df["ym"] == df["item_first_ym"]

    yearly_rows: List[Dict[str, Any]] = []
    prev_item_counts: pd.Series | None = None
    prev_item_set: set | None = None
    prev_top100: set | None = None
    prev_top1000: set | None = None
    cum_interactions = 0

    for yr, g in df.groupby("year", sort=True):
        cnt = len(g)
        cum_interactions += cnt
        act_u = int(g["user_idx"].nunique())
        act_i = int(g["item_idx"].nunique())
        new_u = int(g.loc[g["is_new_user_year"], "user_idx"].nunique())
        new_i = int(g.loc[g["is_new_item_year"], "item_idx"].nunique())
        int_from_prior_items = int((~g["is_new_item_year"]).sum())

        ic = g["item_idx"].value_counts()
        cur_item_set = set(ic.index.tolist())
        cur_top100 = set(ic.head(100).index.tolist())
        cur_top1000 = set(ic.head(1000).index.tolist())

        if prev_item_set is not None and prev_item_counts is not None:
            jaccard_all = len(cur_item_set & prev_item_set) / float(len(cur_item_set | prev_item_set))
            jaccard_top100 = len(cur_top100 & prev_top100) / float(len(cur_top100 | prev_top100))
            jaccard_top1000 = len(cur_top1000 & prev_top1000) / float(len(cur_top1000 | prev_top1000))
            common = ic.index.intersection(prev_item_counts.index)
            if len(common) >= 10:
                pop_spearman = _spearman(ic.loc[common].to_numpy(), prev_item_counts.loc[common].to_numpy())
            else:
                pop_spearman = None
        else:
            jaccard_all = None
            jaccard_top100 = None
            jaccard_top1000 = None
            pop_spearman = None

        yearly_rows.append(
            {
                "year": int(yr),
                "interactions": int(cnt),
                "interactions_pct": float(cnt / n_rows * 100.0),
                "cumulative_pct": float(cum_interactions / n_rows * 100.0),
                "active_users": act_u,
                "new_users": new_u,
                "returning_users": act_u - new_u,
                "active_items": act_i,
                "new_items": new_i,
                "returning_items": act_i - new_i,
                "interactions_on_prior_items_pct": float(int_from_prior_items / cnt * 100.0),
                "mean_rating": float(g["rating"].mean()),
                "std_rating": float(g["rating"].std(ddof=0)),
                "pct_ge_4": float(g["is_pos"].mean() * 100.0),
                "pct_star_5": float((g["rating"] == 5.0).mean() * 100.0),
                "pct_star_1": float((g["rating"] == 1.0).mean() * 100.0),
                "item_jaccard_vs_prev_year": jaccard_all,
                "top100_jaccard_vs_prev_year": jaccard_top100,
                "top1000_jaccard_vs_prev_year": jaccard_top1000,
                "common_items_pop_spearman_vs_prev_year": pop_spearman,
            }
        )
        prev_item_counts = ic
        prev_item_set = cur_item_set
        prev_top100 = cur_top100
        prev_top1000 = cur_top1000

    yearly_df = pd.DataFrame(yearly_rows)
    yearly_df.to_csv(INTER_DIR / "yearly_stats.csv", index=False)

    # Monthly stats
    monthly_rows: List[Dict[str, Any]] = []
    cum_m = 0
    for ym, g in df.groupby("ym", sort=True):
        cnt = len(g)
        cum_m += cnt
        act_u = int(g["user_idx"].nunique())
        act_i = int(g["item_idx"].nunique())
        new_u = int(g.loc[g["is_new_user_ym"], "user_idx"].nunique())
        new_i = int(g.loc[g["is_new_item_ym"], "item_idx"].nunique())
        monthly_rows.append(
            {
                "ym": ym,
                "interactions": int(cnt),
                "interactions_pct": float(cnt / n_rows * 100.0),
                "cumulative_interactions": int(cum_m),
                "cumulative_pct": float(cum_m / n_rows * 100.0),
                "active_users": act_u,
                "new_users": new_u,
                "returning_users": act_u - new_u,
                "active_items": act_i,
                "new_items": new_i,
                "returning_items": act_i - new_i,
                "mean_rating": float(g["rating"].mean()),
                "pct_ge_4": float(g["is_pos"].mean() * 100.0),
            }
        )
    monthly_df = pd.DataFrame(monthly_rows)
    monthly_df.to_csv(INTER_DIR / "monthly_stats.csv", index=False)

    # First & last observed year distributions
    first_last_dist = {
        "user_first_year": {str(int(k)): int(v) for k, v in user_first_year.value_counts().sort_index().items()},
        "user_last_year": {str(int(k)): int(v) for k, v in user_last_year.value_counts().sort_index().items()},
        "item_first_year": {str(int(k)): int(v) for k, v in item_first_year.value_counts().sort_index().items()},
        "item_last_year": {str(int(k)): int(v) for k, v in item_last_year.value_counts().sort_index().items()},
    }

    # --- PLOTS ---
    plt.rcParams.update({"figure.dpi": 150, "font.size": 10})

    # Plot 1: Rating distribution, Degree CCDF, Item Lorenz curve
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # 1a: Ratings
    stars = [1, 2, 3, 4, 5]
    star_counts = [int(np.sum(r == s)) for s in stars]
    star_pcts = [c / n_rows * 100.0 for c in star_counts]
    colors = ["#d9534f", "#f0ad4e", "#b0b0b0", "#5bc0de", "#2e7d32"]
    bars = axes[0].bar(stars, star_pcts, color=colors, edgecolor="black", linewidth=0.5)
    for b, p in zip(bars, star_pcts):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{p:.1f}%", ha="center", va="bottom", fontsize=9)
    axes[0].set_title("Rating Distribution (N = 1,689,188)")
    axes[0].set_xlabel("Star Rating (overall)")
    axes[0].set_ylabel("Share of Interactions (%)")
    axes[0].set_ylim(0, 70)
    axes[0].set_xticks(stars)
    axes[0].text(
        0.04,
        0.86,
        f"Mean = {np.mean(r):.2f}, Std = {np.std(r):.2f}\nRating >= 4: {np.mean(is_pos)*100:.2f}%",
        transform=axes[0].transAxes,
        fontsize=8.5,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor="#ccc"),
    )

    # 1b: Log-log CCDF of user & item degrees
    u_sorted = np.sort(user_total)[::-1]
    i_sorted = np.sort(item_total)[::-1]
    u_x, u_c = np.unique(user_total, return_counts=True)
    u_ccdf = 1.0 - (np.cumsum(u_c) - u_c) / n_users
    i_x, i_c = np.unique(item_total, return_counts=True)
    i_ccdf = 1.0 - (np.cumsum(i_c) - i_c) / n_items
    axes[1].loglog(u_x, u_ccdf, label=f"Users (n={n_users:,}, max={u_sorted[0]})", lw=2)
    axes[1].loglog(i_x, i_ccdf, label=f"Items (n={n_items:,}, max={i_sorted[0]:,})", lw=2)
    axes[1].axvline(5, color="gray", ls="--", lw=1, label="5-core floor (deg=5)")
    axes[1].set_title("Activity Tail CCDF P(Degree >= x)")
    axes[1].set_xlabel("Interactions per Entity (log scale)")
    axes[1].set_ylabel("Fraction >= x (log scale)")
    axes[1].legend(fontsize=8, loc="lower left")
    axes[1].grid(True, which="both", alpha=0.25)

    # 1c: Item popularity Lorenz curve (top % items vs cumulative interaction share)
    cum_item_frac = np.arange(1, n_items + 1) / n_items * 100.0
    cum_int_frac = np.cumsum(item_total_sorted) / n_rows * 100.0
    axes[2].plot(cum_item_frac, cum_int_frac, color="#1f77b4", lw=2, label=f"Items (Gini={_gini(item_total):.3f})")
    axes[2].plot([0, 100], [0, 100], color="gray", ls="--", lw=1, label="Uniform equality")
    for pct_m, idx_m in [(1.0, k1 - 1), (10.0, max(0, int(round(0.10 * n_items)) - 1))]:
        axes[2].scatter([pct_m], [cum_int_frac[idx_m]], color="#d62728", zorder=5, s=28)
        axes[2].annotate(
            f"Top {pct_m:.0f}% -> {cum_int_frac[idx_m]:.1f}%",
            xy=(pct_m, cum_int_frac[idx_m]),
            xytext=(pct_m + 10, cum_int_frac[idx_m] - 8),
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.8),
            fontsize=8.5,
        )
    axes[2].set_title("Item Popularity Concentration")
    axes[2].set_xlabel("Top % of Items (ranked by popularity)")
    axes[2].set_ylabel("Cumulative Share of Interactions (%)")
    axes[2].legend(fontsize=8.5, loc="lower right")
    axes[2].grid(True, alpha=0.25)

    fig.tight_layout()
    _refuse_overwrite(PLOT_DIR / "01_rating_and_activity_distributions.png", kind="figure")
    fig.savefig(PLOT_DIR / "01_rating_and_activity_distributions.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 2: User activity segments & positive preference availability
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    seg_names = [s["segment"] for s in user_segments]
    x_pos = np.arange(len(seg_names))
    w = 0.36
    u_pcts = [s["users_pct"] for s in user_segments]
    i_pcts = [s["interactions_pct"] for s in user_segments]
    axes[0].bar(x_pos - w / 2, u_pcts, w, label="% of Users", color="#4c72b0")
    axes[0].bar(x_pos + w / 2, i_pcts, w, label="% of Interactions", color="#dd8452")
    for xp, up, ip in zip(x_pos, u_pcts, i_pcts):
        axes[0].text(xp - w / 2, up + 0.7, f"{up:.1f}%", ha="center", va="bottom", fontsize=7.5)
        axes[0].text(xp + w / 2, ip + 0.7, f"{ip:.1f}%", ha="center", va="bottom", fontsize=7.5)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(seg_names)
    axes[0].set_xlabel("Total Interactions per User")
    axes[0].set_ylabel("Share (%)")
    axes[0].set_title("User Count vs. Interaction Volume by Activity Segment")
    axes[0].set_ylim(0, max(max(u_pcts), max(i_pcts)) * 1.18)
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.25)

    # 2b: Mean positive rate & % users with 0 positive reviews by activity segment
    pos_rates = [s["mean_pos_rate"] * 100.0 for s in user_segments]
    zero_pos_pcts = [s["users_with_0_pos_pct"] for s in user_segments]
    med_pos = [s["median_pos_per_user"] for s in user_segments]
    ax2 = axes[1]
    ax2_r = ax2.twinx()
    l1 = ax2.plot(x_pos, pos_rates, marker="o", lw=2, color="#2e7d32", label="Mean Positive Rate (% >= 4)")
    l2 = ax2.plot(x_pos, zero_pos_pcts, marker="s", lw=2, ls="--", color="#d62728", label="% Users w/ 0 Positives")
    l3 = ax2_r.bar(x_pos, med_pos, width=0.45, alpha=0.25, color="#1f77b4", label="Median # Positives/User (right)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(seg_names)
    ax2.set_xlabel("Total Interactions per User")
    ax2.set_ylabel("Percentage (%)")
    ax2_r.set_ylabel("Median Positive Interactions")
    ax2.set_title("Preference Signal Availability by User Activity")
    ax2.set_ylim(0, 95)
    lines = l1 + l2 + [l3]
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, fontsize=8, loc="center right")
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    _refuse_overwrite(PLOT_DIR / "02_user_activity_vs_positives.png", kind="figure")
    fig.savefig(PLOT_DIR / "02_user_activity_vs_positives.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Temporal dynamics (focusing 2005-01 onwards for clarity while noting earlier sparse years)
    m_plot = monthly_df[monthly_df["ym"] >= "2005-01"].copy()
    m_dates = pd.to_datetime(m_plot["ym"] + "-01")

    fig, axes = plt.subplots(3, 1, figsize=(13, 10.5), sharex=True)

    # 3a: Monthly interactions & cumulative %
    ax_a = axes[0]
    ax_a_r = ax_a.twinx()
    ax_a.bar(m_dates, m_plot["interactions"], width=25, color="#4c72b0", alpha=0.8, label="Monthly Interactions")
    ax_a_r.plot(m_dates, m_plot["cumulative_pct"], color="#d62728", lw=2, label="Cumulative % (full 1999–2014)")
    for pct_line in [70, 80, 85, 90]:
        ax_a_r.axhline(pct_line, color="gray", ls=":", lw=0.9)
    ax_a.set_ylabel("Interactions / Month")
    ax_a_r.set_ylabel("Cumulative %")
    ax_a_r.set_ylim(0, 105)
    ax_a.set_title("Monthly Interaction Volume and Cumulative Share (2005–2014 shown; 1999–2004 = <2% total)")
    h1, lb1 = ax_a.get_legend_handles_labels()
    h2, lb2 = ax_a_r.get_legend_handles_labels()
    ax_a.legend(h1 + h2, lb1 + lb2, loc="upper left", fontsize=8.5)
    ax_a.grid(True, alpha=0.25)

    # 3b: Monthly new vs returning users & items
    ax_b = axes[1]
    ax_b.plot(m_dates, m_plot["active_users"], color="#1f77b4", lw=1.8, label="Active Users / mo")
    ax_b.plot(m_dates, m_plot["new_users"], color="#1f77b4", lw=1.3, ls="--", label="First-Observed Users / mo")
    ax_b.plot(m_dates, m_plot["active_items"], color="#ff7f0e", lw=1.8, label="Active Items / mo")
    ax_b.plot(m_dates, m_plot["new_items"], color="#ff7f0e", lw=1.3, ls="--", label="First-Observed Items / mo")
    ax_b.set_ylabel("Unique Entities / Month")
    ax_b.set_title("Monthly Active vs. First-Observed Users and Items")
    ax_b.legend(loc="upper left", fontsize=8.5, ncol=2)
    ax_b.grid(True, alpha=0.25)

    # 3c: Monthly mean rating & % >= 4
    ax_c = axes[2]
    ax_c_r = ax_c.twinx()
    ax_c.plot(m_dates, m_plot["mean_rating"], color="#2e7d32", lw=1.8, label="Mean Rating (left)")
    ax_c_r.plot(m_dates, m_plot["pct_ge_4"], color="#9467bd", lw=1.5, ls="-.", label="% Rating >= 4 (right)")
    ax_c.set_ylabel("Mean Rating (1–5)")
    ax_c_r.set_ylabel("% Positive (>= 4)")
    ax_c.set_ylim(3.6, 4.6)
    ax_c_r.set_ylim(65, 90)
    ax_c.set_title("Rating Distribution Stability Over Time")
    h1, lb1 = ax_c.get_legend_handles_labels()
    h2, lb2 = ax_c_r.get_legend_handles_labels()
    ax_c.legend(h1 + h2, lb1 + lb2, loc="lower left", fontsize=8.5)
    ax_c.grid(True, alpha=0.25)
    ax_c.xaxis.set_major_locator(mdates.YearLocator())
    ax_c.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    _refuse_overwrite(PLOT_DIR / "03_temporal_dynamics.png", kind="figure")
    fig.savefig(PLOT_DIR / "03_temporal_dynamics.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "user_activity": {
            "total_interactions_quantiles": _quantiles(user_total),
            "positive_interactions_quantiles": _quantiles(user_pos),
            "positive_rate_quantiles": _quantiles(user_pos_rate),
            "user_gini_interactions": _gini(user_total),
            "positive_count_buckets": user_pos_buckets,
            "segments": user_segments,
        },
        "item_activity": {
            "total_interactions_quantiles": _quantiles(item_total),
            "positive_interactions_quantiles": _quantiles(item_pos),
            "positive_rate_quantiles": _quantiles(item_pos_rate),
            "item_gini_interactions": _gini(item_total),
            "positive_count_buckets": item_pos_buckets,
            "concentration_by_top_pct": item_concentration_pct,
            "concentration_by_top_n": item_concentration_abs,
            "head_mid_tail_by_rank": head_mid_tail_rank,
            "head_mid_tail_by_degree": head_mid_tail_deg,
        },
        "activity_correlations": activity_corr,
        "temporal": {
            "user_span_days_quantiles": _quantiles(user_span_days),
            "user_span_breakdown": {
                "zero_days_same_day_all_reviews": int(np.sum(user_span_days == 0)),
                "zero_days_pct": float(np.mean(user_span_days == 0) * 100.0),
                "le_7_days_pct": float(np.mean(user_span_days <= 7.0) * 100.0),
                "le_30_days_pct": float(np.mean(user_span_days <= 30.0) * 100.0),
                "le_365_days_pct": float(np.mean(user_span_days <= 365.0) * 100.0),
                "gt_365_days_pct": float(np.mean(user_span_days > 365.0) * 100.0),
            },
            "item_span_days_quantiles": _quantiles(item_span_days),
            "inter_interaction_gap_days_quantiles": _quantiles(inter_gaps_days),
            "inter_interaction_gap_breakdown": {
                "total_consecutive_pairs": int(len(inter_gaps_days)),
                "zero_day_ties_count": int(np.sum(inter_gaps_days == 0)),
                "zero_day_ties_pct": float(np.mean(inter_gaps_days == 0) * 100.0),
                "gt_zero_days_pct": float(np.mean(inter_gaps_days > 0) * 100.0),
                "le_7_days_pct": float(np.mean(inter_gaps_days <= 7.0) * 100.0),
                "le_30_days_pct": float(np.mean(inter_gaps_days <= 30.0) * 100.0),
            },
            "first_last_years": first_last_dist,
            "yearly_summary": yearly_rows,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    _refuse_overwrite((INTER_DIR / "activity_and_temporal.json"), kind="file")
    (INTER_DIR / "activity_and_temporal.json").write_text(json.dumps(summary, indent=2))
    print(f"Completed activity & temporal audit in {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
