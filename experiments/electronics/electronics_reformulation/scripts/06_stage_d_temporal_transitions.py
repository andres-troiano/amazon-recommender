#!/usr/bin/env python3
"""Stage D: Temporal and directional category relationships (Train-only structure + Val check)."""

from __future__ import annotations

import json
import sys
import time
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

from typing import Any, Dict, List

import numpy as np
import pyarrow.parquet as pq

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from lib import (
    DECL_DIR,
    DEV_SNAPSHOT_DIR,
    RESULTS_DIR,
    guard_blocked_count,
    install_read_guard,
    paired_bootstrap_ci,
    peak_rss_bytes,
    sha256_file,
    write_json,
)
from src.evaluation.snapshots import ACTIVITY_BINS, load_evaluation_snapshot


def _smooth_probs(p: np.ndarray, eps: float) -> np.ndarray:
    c = p.shape[-1]
    out = (1.0 - eps) * p + (eps / float(c))
    return out / out.sum(axis=-1, keepdims=True)


def _cat_eval(
    probs: np.ndarray,
    prior_tie: np.ndarray,
    tgt_cat: np.ndarray,
    ptr: np.ndarray,
    ks: List[int],
    eps: float,
) -> Dict[str, Any]:
    p_s = _smooth_probs(probs, eps)
    n_u, n_c = p_s.shape
    counts = np.diff(ptr).astype(np.int64)
    u_rep = np.repeat(np.arange(n_u, dtype=np.int64), counts)
    tp = p_s[u_rep, tgt_cat]
    tlp = np.log(tp)
    u_p = np.bincount(u_rep, weights=tp, minlength=n_u) / counts
    u_lp = np.bincount(u_rep, weights=tlp, minlength=n_u) / counts

    base_order = np.lexsort((np.arange(n_c, dtype=np.int64), -prior_tie))
    rank_ord = np.argsort(-p_s[:, base_order], axis=1, kind="mergesort")
    ranked = base_order[rank_ord]
    max_k = max(ks)
    top = ranked[:, :max_k]

    tgt_mat = np.zeros((n_u, n_c), dtype=bool)
    tgt_mat[u_rep, tgt_cat] = True
    n_rel = tgt_mat.sum(axis=1).astype(np.float64)
    hits = tgt_mat[np.arange(n_u)[:, None], top]
    discount = 1.0 / np.log2(np.arange(2, max_k + 2, dtype=np.float64))
    ideal_cum = np.cumsum(discount)

    cat_rank = {}
    for k in ks:
        hk = hits[:, :k]
        nh = hk.sum(axis=1).astype(np.float64)
        dcg = (hk * discount[:k]).sum(axis=1)
        idcg = ideal_cum[np.minimum(k, n_rel.astype(np.int64)) - 1]
        cat_rank[f"cat_hit_at_{k}"] = (nh >= 1.0).astype(np.float64)
        cat_rank[f"cat_recall_at_{k}"] = nh / n_rel
        cat_rank[f"cat_ndcg_at_{k}"] = dcg / idcg

    return {
        "per_user": {"prob": u_p, "logprob": u_lp, **cat_rank},
        "summary": {
            "num_users": int(n_u),
            "num_targets": int(tgt_cat.size),
            "prob_macro": float(u_p.mean()),
            "prob_target": float(tp.mean()),
            "logprob_macro": float(u_lp.mean()),
            "logprob_target": float(tlp.mean()),
            **{k: float(v.mean()) for k, v in cat_rank.items()},
        },
    }


def _compute_train_transitions(
    u_sorted: np.ndarray,
    cat_sorted: np.ndarray,
    is_pos_sorted: np.ndarray,
    day_sorted: np.ndarray,
    n_cats: int,
    min_day_ts: int | None = None,
) -> Dict[str, Any]:
    """Compute Train-only strictly cross-day category transitions and same-day co-occurrences.

    Data MUST be sorted by (u_sorted, day_sorted). Within each user, interactions on the
    exact same UTC date `d_k` form an unordered day-bag; transitions are ONLY taken across
    consecutive distinct active UTC dates `d_k -> d_{k+1}` with fractional weight `1 / (m_k * m_{k+1})`.
    """
    if min_day_ts is not None:
        keep = day_sorted >= min_day_ts
        u = u_sorted[keep]
        c = cat_sorted[keep]
        p = is_pos_sorted[keep]
        d = day_sorted[keep]
    else:
        u, c, p, d = u_sorted, cat_sorted, is_pos_sorted, day_sorted

    # All-to-pos consecutive day-step matrix M_all_to_pos[a, b] and all-to-all M_all_to_all[a, b]
    m_all_pos = np.zeros((n_cats, n_cats), dtype=np.float64)
    m_all_all = np.zeros((n_cats, n_cats), dtype=np.float64)
    m_pos_pos = np.zeros((n_cats, n_cats), dtype=np.float64)
    raw_pairs_all_pos = np.zeros((n_cats, n_cats), dtype=np.float64)

    # Gap bins: 1-7d, 8-30d, 31-90d, 91-365d, >365d
    gap_labels = ("1-7d", "8-30d", "31-90d", "91-365d", ">365d")
    gap_steps = np.zeros(len(gap_labels), dtype=np.float64)
    gap_same = np.zeros(len(gap_labels), dtype=np.float64)
    gap_expected_same = np.zeros(len(gap_labels), dtype=np.float64)
    gap_dest_mat = np.zeros((len(gap_labels), n_cats), dtype=np.float64)
    gap_src_mat = np.zeros((len(gap_labels), n_cats), dtype=np.float64)

    # Same-day undirected co-occurrence (all interactions on multi-item days)
    same_day_pair_frac = np.zeros((n_cats, n_cats), dtype=np.float64)
    same_day_bags_ge2 = 0
    same_day_items_ge2 = 0

    n_users_total = 0
    n_users_ge2_days = 0
    n_total_day_bags = 0
    n_cross_day_steps_all_all = 0
    n_cross_day_steps_all_pos = 0
    n_cross_day_steps_pos_pos = 0

    # Group boundaries by (user, day)
    n = len(u)
    if n == 0:
        raise RuntimeError("Empty array passed to transition builder")

    # Find boundaries where user or day changes
    change_ud = np.empty(n, dtype=bool)
    change_ud[0] = True
    change_ud[1:] = (u[1:] != u[:-1]) | (d[1:] != d[:-1])
    bag_starts = np.flatnonzero(change_ud)
    bag_ends = np.empty_like(bag_starts)
    bag_ends[:-1] = bag_starts[1:]
    bag_ends[-1] = n

    bag_u = u[bag_starts]
    bag_d = d[bag_starts]
    n_bags = len(bag_starts)
    n_total_day_bags = int(n_bags)

    # Precompute bag distributions: (n_bags, n_cats)
    bag_all_cnt = np.zeros((n_bags, n_cats), dtype=np.float64)
    bag_pos_cnt = np.zeros((n_bags, n_cats), dtype=np.float64)
    bag_idx_of_row = np.repeat(np.arange(n_bags, dtype=np.int64), bag_ends - bag_starts)
    np.add.at(bag_all_cnt, (bag_idx_of_row, c), 1.0)
    pos_rows = np.flatnonzero(p)
    np.add.at(bag_pos_cnt, (bag_idx_of_row[pos_rows], c[pos_rows]), 1.0)

    bag_all_sum = bag_all_cnt.sum(axis=1)
    bag_pos_sum = bag_pos_cnt.sum(axis=1)

    # Same-day co-occurrence (bags with >= 2 interactions; pair weights 1 / C(m, 2))
    ge2_bags = np.flatnonzero(bag_all_sum >= 2)
    same_day_bags_ge2 = int(ge2_bags.size)
    same_day_items_ge2 = int(bag_all_sum[ge2_bags].sum())
    for b_i in ge2_bags:
        v = bag_all_cnt[b_i]
        m = bag_all_sum[b_i]
        # Ordered pairs without self-pairs: v*v^T - diag(v), normalized by m*(m-1)
        mat = (np.outer(v, v) - np.diag(v)) / (m * (m - 1.0))
        same_day_pair_frac += mat

    # Cross-day consecutive bags for the same user
    same_user_next = bag_u[1:] == bag_u[:-1]
    idx_prev = np.flatnonzero(same_user_next)
    idx_next = idx_prev + 1

    # Number of unique users and users with >= 2 days
    u_change = np.empty(n_bags, dtype=bool)
    u_change[0] = True
    u_change[1:] = bag_u[1:] != bag_u[:-1]
    n_users_total = int(u_change.sum())
    n_users_ge2_days = int(np.unique(bag_u[idx_prev]).size)

    # All -> All consecutive day steps (always valid since every bag has m >= 1)
    p_prev_all = bag_all_cnt[idx_prev] / bag_all_sum[idx_prev, None]
    p_next_all = bag_all_cnt[idx_next] / bag_all_sum[idx_next, None]
    n_cross_day_steps_all_all = int(idx_prev.size)
    m_all_all = p_prev_all.T @ p_next_all

    # All -> Pos consecutive day steps (where next day has >= 1 positive interaction)
    has_next_pos = bag_pos_sum[idx_next] > 0
    ip_ap = idx_prev[has_next_pos]
    in_ap = idx_next[has_next_pos]
    n_cross_day_steps_all_pos = int(ip_ap.size)
    p_prev_ap = bag_all_cnt[ip_ap] / bag_all_sum[ip_ap, None]
    p_next_ap = bag_pos_cnt[in_ap] / bag_pos_sum[in_ap, None]
    m_all_pos = p_prev_ap.T @ p_next_ap
    raw_pairs_all_pos = bag_all_cnt[ip_ap].T @ bag_pos_cnt[in_ap]

    # Pos -> Pos consecutive day steps (both prev and next have >= 1 positive)
    has_both_pos = (bag_pos_sum[idx_prev] > 0) & (bag_pos_sum[idx_next] > 0)
    ip_pp = idx_prev[has_both_pos]
    in_pp = idx_next[has_both_pos]
    n_cross_day_steps_pos_pos = int(ip_pp.size)
    p_prev_pp = bag_pos_cnt[ip_pp] / bag_pos_sum[ip_pp, None]
    p_next_pp = bag_pos_cnt[in_pp] / bag_pos_sum[in_pp, None]
    m_pos_pos = p_prev_pp.T @ p_next_pp

    # Elapsed time gap analysis on All -> Pos consecutive steps
    dt_days = bag_d[in_ap] - bag_d[ip_ap]
    same_prob_per_step = (p_prev_ap * p_next_ap).sum(axis=1)
    gap_bins = [
        (dt_days >= 1) & (dt_days <= 7),
        (dt_days >= 8) & (dt_days <= 30),
        (dt_days >= 31) & (dt_days <= 90),
        (dt_days >= 91) & (dt_days <= 365),
        dt_days > 365,
    ]
    gap_summary = {}
    for gi, (glbl, gm) in enumerate(zip(gap_labels, gap_bins)):
        cnt_g = int(gm.sum())
        gap_steps[gi] = float(cnt_g)
        if cnt_g > 0:
            src_m = p_prev_ap[gm].mean(axis=0)
            dst_m = p_next_ap[gm].mean(axis=0)
            exp_same = float((src_m * dst_m).sum())
            obs_same = float(same_prob_per_step[gm].mean())
            gap_summary[glbl] = {
                "steps": cnt_g,
                "share_of_steps": float(cnt_g / max(1, n_cross_day_steps_all_pos)),
                "observed_same_cat_rate": obs_same,
                "marginal_expected_same_cat_rate": exp_same,
                "recurrence_lift": float(obs_same / exp_same) if exp_same > 0 else None,
            }
        else:
            gap_summary[glbl] = {"steps": 0}

    return {
        "n_interactions": int(n),
        "n_users_active": n_users_total,
        "n_users_ge2_distinct_days": n_users_ge2_days,
        "n_total_day_bags": n_total_day_bags,
        "same_day_bags_ge2": same_day_bags_ge2,
        "same_day_interactions_in_ge2_bags": same_day_items_ge2,
        "same_day_pair_frac": same_day_pair_frac,
        "n_cross_day_steps_all_all": n_cross_day_steps_all_all,
        "n_cross_day_steps_all_pos": n_cross_day_steps_all_pos,
        "n_cross_day_steps_pos_pos": n_cross_day_steps_pos_pos,
        "m_all_all": m_all_all,
        "m_all_pos": m_all_pos,
        "m_pos_pos": m_pos_pos,
        "raw_pairs_all_pos": raw_pairs_all_pos,
        "dt_days_quantiles": {
            "min": float(dt_days.min()) if dt_days.size else None,
            "p25": float(np.quantile(dt_days, 0.25)) if dt_days.size else None,
            "median": float(np.median(dt_days)) if dt_days.size else None,
            "mean": float(dt_days.mean()) if dt_days.size else None,
            "p75": float(np.quantile(dt_days, 0.75)) if dt_days.size else None,
            "p90": float(np.quantile(dt_days, 0.90)) if dt_days.size else None,
            "max": float(dt_days.max()) if dt_days.size else None,
        },
        "gap_summary": gap_summary,
    }


def _summarize_transition_matrix(
    M: np.ndarray,
    labels: List[str],
    min_support_ab: float = 50.0,
    min_support_both_dir: float = 50.0,
) -> Dict[str, Any]:
    tot = float(M.sum())
    row_sums = M.sum(axis=1)
    col_sums = M.sum(axis=0)
    p_prev = row_sums / tot
    p_next = col_sums / tot
    p_joint = M / tot
    expected = np.outer(p_prev, p_next)
    with np.errstate(divide="ignore", invalid="ignore"):
        lift = np.where(expected > 0, p_joint / expected, np.nan)
        pmi = np.where(p_joint > 0, np.log(lift), np.nan)

    diag_sum = float(np.trace(M))
    exp_diag_sum = float(tot * np.sum(p_prev * p_next))
    recurrence = {
        "total_day_steps": tot,
        "same_category_rate": float(diag_sum / tot),
        "marginal_expected_same_category_rate": float(exp_diag_sum / tot),
        "overall_recurrence_lift": float(diag_sum / exp_diag_sum) if exp_diag_sum > 0 else None,
        "excess_same_category_rate": float((diag_sum - exp_diag_sum) / tot),
    }

    # Cross-category pairs (a != b) sorted by lift (with min support)
    cross_pairs = []
    asym_pairs = []
    n_c = len(labels)
    for a in range(n_c):
        for b in range(n_c):
            if a == b:
                continue
            if M[a, b] >= min_support_ab:
                cross_pairs.append(
                    {
                        "src_id": a,
                        "src": labels[a],
                        "dst_id": b,
                        "dst": labels[b],
                        "steps": float(M[a, b]),
                        "p_dst_given_src": float(M[a, b] / row_sums[a]),
                        "p_dst_marginal": float(p_next[b]),
                        "lift": float(lift[a, b]),
                        "pmi": float(pmi[a, b]),
                    }
                )
            if a < b and M[a, b] >= min_support_both_dir and M[b, a] >= min_support_both_dir:
                # Directional asymmetry controlled by marginals: log(Lift(a->b) / Lift(b->a))
                log_asym = float(np.log(lift[a, b] / lift[b, a]))
                asym_pairs.append(
                    {
                        "a_id": a,
                        "a": labels[a],
                        "b_id": b,
                        "b": labels[b],
                        "steps_a_to_b": float(M[a, b]),
                        "steps_b_to_a": float(M[b, a]),
                        "lift_a_to_b": float(lift[a, b]),
                        "lift_b_to_a": float(lift[b, a]),
                        "log_lift_ratio_ab_over_ba": log_asym,
                        "stronger_direction": f"{labels[a]} -> {labels[b]}" if log_asym > 0 else f"{labels[b]} -> {labels[a]}",
                        "abs_log_lift_ratio": abs(log_asym),
                    }
                )

    cross_pairs_by_lift = sorted(cross_pairs, key=lambda x: -x["lift"])
    cross_pairs_by_steps = sorted(cross_pairs, key=lambda x: -x["steps"])
    asym_pairs_sorted = sorted(asym_pairs, key=lambda x: -x["abs_log_lift_ratio"])

    per_cat_recurrence = []
    for a, lbl in enumerate(labels):
        per_cat_recurrence.append(
            {
                "cat_id": a,
                "label": lbl,
                "src_steps": float(row_sums[a]),
                "self_steps": float(M[a, a]),
                "p_self_given_src": float(M[a, a] / row_sums[a]) if row_sums[a] > 0 else None,
                "p_next_marginal": float(p_next[a]),
                "self_lift": float(lift[a, a]) if np.isfinite(lift[a, a]) else None,
            }
        )

    return {
        "recurrence": recurrence,
        "per_category_recurrence": per_cat_recurrence,
        "top_cross_pairs_by_lift": cross_pairs_by_lift[:20],
        "top_cross_pairs_by_steps": cross_pairs_by_steps[:15],
        "top_directional_asymmetry": asym_pairs_sorted[:20],
        "matrix_steps": M.tolist(),
        "lift_matrix": [[None if not np.isfinite(x) else float(x) for x in row] for row in lift],
    }


def main() -> None:
    t0 = time.perf_counter()
    install_read_guard()

    decl = json.loads((DECL_DIR / "stages_bcde_declaration.json").read_text())
    cat_parquet = RESULTS_DIR / "item_categories_dev.parquet"
    if sha256_file(cat_parquet) != decl["item_categories_parquet_sha256"]:
        raise RuntimeError("item_categories_dev.parquet SHA-256 mismatch with declaration")

    snapshot = load_evaluation_snapshot(DEV_SNAPSHOT_DIR)
    hist = snapshot.history

    cat_df = pq.read_table(cat_parquet).to_pandas().sort_values("item_idx", kind="mergesort")
    l1_cat = cat_df["l1_id"].to_numpy(dtype=np.int32)
    n_l1 = int(l1_cat.max()) + 1
    l1_lbl_map = dict(zip(l1_cat.tolist(), cat_df["l1_label"].astype(str).tolist()))
    l1_labels = [l1_lbl_map[c] for c in range(n_l1)]

    l2_cat = cat_df["l2_pooled_id"].to_numpy(dtype=np.int32)
    n_l2 = int(l2_cat.max()) + 1
    l2_lbl_map = dict(zip(l2_cat.tolist(), cat_df["l2_pooled_label"].astype(str).tolist()))
    l2_labels = [l2_lbl_map[c] for c in range(n_l2)]

    # Load all Train interactions and sort by (user_idx, unix_timestamp, item_idx)
    tr_df = pq.read_table(
        hist.history_interactions_path,
        columns=["user_idx", "item_idx", "rating", "unix_timestamp"],
    ).to_pandas()
    u_raw = tr_df["user_idx"].to_numpy(dtype=np.int32)
    i_raw = tr_df["item_idx"].to_numpy(dtype=np.int32)
    ts_raw = tr_df["unix_timestamp"].to_numpy(dtype=np.int64)
    pos_raw = tr_df["rating"].to_numpy(dtype=np.float64) >= 4.0

    # Check timestamp resolution
    mod_86400 = ts_raw % 86400
    midnight_share = float((mod_86400 == 0).mean())
    day_raw = ts_raw // 86400

    order = np.lexsort((i_raw, ts_raw, u_raw))
    u_s = u_raw[order]
    i_s = i_raw[order]
    ts_s = ts_raw[order]
    day_s = day_raw[order]
    pos_s = pos_raw[order]

    # Train-only transitions for L1 (full history and recent 180d) and L2_pooled (full history)
    cutoff_day = hist.cutoff_unix // 86400
    tr_l1_full = _compute_train_transitions(u_s, l1_cat[i_s], pos_s, day_s, n_l1, min_day_ts=None)
    tr_l1_rec180 = _compute_train_transitions(u_s, l1_cat[i_s], pos_s, day_s, n_l1, min_day_ts=cutoff_day - 180)
    tr_l2_full = _compute_train_transitions(u_s, l2_cat[i_s], pos_s, day_s, n_l2, min_day_ts=None)

    # Same-day undirected co-occurrence summary on L1
    sd_mat = tr_l1_full["same_day_pair_frac"]
    sd_tot = float(sd_mat.sum())
    sd_diag = float(np.trace(sd_mat))
    sd_marg = sd_mat.sum(axis=1) / sd_tot
    sd_exp_diag = float(np.sum(sd_marg ** 2))
    same_day_l1 = {
        "bags_ge2": tr_l1_full["same_day_bags_ge2"],
        "interactions_in_ge2_bags": tr_l1_full["same_day_interactions_in_ge2_bags"],
        "same_l1_cooccurrence_rate": float(sd_diag / sd_tot) if sd_tot > 0 else None,
        "marginal_expected_same_l1": sd_exp_diag,
        "same_l1_cooccurrence_lift": float((sd_diag / sd_tot) / sd_exp_diag) if sd_tot > 0 else None,
    }
    # Same-day L2 co-occurrence
    sd2_mat = tr_l2_full["same_day_pair_frac"]
    sd2_tot = float(sd2_mat.sum())
    sd2_diag = float(np.trace(sd2_mat))
    sd2_marg = sd2_mat.sum(axis=1) / sd2_tot
    sd2_exp_diag = float(np.sum(sd2_marg ** 2))
    same_day_l2 = {
        "same_l2_cooccurrence_rate": float(sd2_diag / sd2_tot) if sd2_tot > 0 else None,
        "marginal_expected_same_l2": sd2_exp_diag,
        "same_l2_cooccurrence_lift": float((sd2_diag / sd2_tot) / sd2_exp_diag) if sd2_tot > 0 else None,
    }

    # Summarize cross-day matrices
    l1_all_pos_summary = _summarize_transition_matrix(tr_l1_full["m_all_pos"], l1_labels, min_support_ab=50.0, min_support_both_dir=50.0)
    l1_pos_pos_summary = _summarize_transition_matrix(tr_l1_full["m_pos_pos"], l1_labels, min_support_ab=50.0, min_support_both_dir=50.0)
    l1_rec180_summary = _summarize_transition_matrix(tr_l1_rec180["m_all_pos"], l1_labels, min_support_ab=20.0, min_support_both_dir=20.0)
    l2_all_pos_summary = _summarize_transition_matrix(tr_l2_full["m_all_pos"], l2_labels, min_support_ab=50.0, min_support_both_dir=50.0)

    # Build L1 predictors for Validation check
    # 1. Static user_all_profile (L1, kappa=10.0) & recent global prior
    recent_start = int(hist.manifest["recent_window_start_unix"])
    recent_pos_mask = pos_s & (ts_s >= recent_start) & (ts_s < hist.cutoff_unix)
    c_l1_s = l1_cat[i_s]
    recent_pos_l1 = np.bincount(c_l1_s[recent_pos_mask], minlength=n_l1).astype(np.float64)
    p_recent_l1 = recent_pos_l1 / recent_pos_l1.sum()

    u_l1_all = np.zeros((hist.num_users, n_l1), dtype=np.float64)
    np.add.at(u_l1_all, (u_s, c_l1_s), 1.0)
    n_u_all = u_l1_all.sum(axis=1, keepdims=True)

    kap_static = float(decl["stage_d"]["transition_diagnostic_estimator"]["static_kappa"])
    p_static_all = (u_l1_all + kap_static * p_recent_l1[None, :]) / (n_u_all + kap_static)

    # 2. Recency-weighted profile (half-life = 180d, kappa=10.0)
    hl_days = float(decl["stage_d"]["recency_comparison_profile"]["half_life_days"])
    weights_hl180 = np.power(2.0, -((hist.cutoff_unix - ts_s).astype(np.float64) / (hl_days * 86400.0)))
    u_l1_hl180 = np.zeros((hist.num_users, n_l1), dtype=np.float64)
    np.add.at(u_l1_hl180, (u_s, c_l1_s), weights_hl180)
    n_u_hl180 = u_l1_hl180.sum(axis=1, keepdims=True)
    p_rec180_all = (u_l1_hl180 + kap_static * p_recent_l1[None, :]) / (n_u_hl180 + kap_static)

    # 3. Last-active-date distribution q_last(u) + regularized transition matrix T_hat(b|a)
    # Find each user's max active day
    user_last_day = np.full(hist.num_users, -1, dtype=np.int64)
    # Since u_s, day_s is sorted ascending, the last occurrence per user has max day!
    is_last_user_row = np.empty(len(u_s), dtype=bool)
    is_last_user_row[:-1] = u_s[1:] != u_s[:-1]
    is_last_user_row[-1] = True
    user_last_day[u_s[is_last_user_row]] = day_s[is_last_user_row]
    in_last_day = day_s == user_last_day[u_s]

    u_l1_last_day = np.zeros((hist.num_users, n_l1), dtype=np.float64)
    np.add.at(u_l1_last_day, (u_s[in_last_day], c_l1_s[in_last_day]), 1.0)
    q_last = u_l1_last_day / u_l1_last_day.sum(axis=1, keepdims=True)

    # T_hat(b|a) = (M_all_pos[a, b] + alpha * p_next[b]) / (row_sum[a] + alpha)
    alpha_t = float(decl["stage_d"]["transition_diagnostic_estimator"]["row_smoothing_alpha"])
    M = tr_l1_full["m_all_pos"]
    p_next = M.sum(axis=0) / M.sum()
    row_m = M.sum(axis=1, keepdims=True)
    T_hat = (M + alpha_t * p_next[None, :]) / (row_m + alpha_t)

    p_trans_only = q_last @ T_hat
    w_t = float(decl["stage_d"]["transition_diagnostic_estimator"]["static_blend_weight_trans"])
    p_blend_trans = (1.0 - w_t) * p_static_all + w_t * p_trans_only

    # Diagnostic recency-only control matching the same 25% weight on smoothed q_last
    # (isolates pure cross-category transition lift vs mere last-day category recency!)
    q_last_smoothed = (u_l1_last_day + kap_static * p_recent_l1[None, :]) / (
        u_l1_last_day.sum(axis=1, keepdims=True) + kap_static
    )
    p_blend_last_day_recency = (1.0 - w_t) * p_static_all + w_t * q_last_smoothed

    eps = float(decl["stage_b"]["smoothing_eps"])
    n_boot = int(decl["stage_b"]["bootstrap"]["n_replicates"])
    boot_seed = int(decl["stage_b"]["bootstrap"]["seed"])

    val_results: Dict[str, Any] = {}
    for cname in ("rule_b", "rule_a"):
        cohort = snapshot.cohorts[cname]
        u_idx = cohort.user_indices
        tgt_l1 = l1_cat[cohort.target_item_indices]
        ptr = cohort.target_indptr
        ks = [1, 3]

        p_rec_global_mat = np.broadcast_to(p_recent_l1[None, :], (u_idx.size, n_l1)).copy()
        ev_rec_glob = _cat_eval(p_rec_global_mat, recent_pos_l1, tgt_l1, ptr, ks, eps)
        ev_static = _cat_eval(p_static_all[u_idx], recent_pos_l1, tgt_l1, ptr, ks, eps)
        ev_hl180 = _cat_eval(p_rec180_all[u_idx], recent_pos_l1, tgt_l1, ptr, ks, eps)
        ev_trans_only = _cat_eval(p_trans_only[u_idx], recent_pos_l1, tgt_l1, ptr, ks, eps)
        ev_blend = _cat_eval(p_blend_trans[u_idx], recent_pos_l1, tgt_l1, ptr, ks, eps)
        ev_last_rec = _cat_eval(p_blend_last_day_recency[u_idx], recent_pos_l1, tgt_l1, ptr, ks, eps)

        # Also segment by elapsed gap between user's last Train day and cutoff (<=90d, 91-365d, >365d)
        gap_to_cutoff = cutoff_day - user_last_day[u_idx]
        gap_seg = {}
        for glbl, gm in (
            ("<=90d", gap_to_cutoff <= 90),
            ("91-365d", (gap_to_cutoff > 90) & (gap_to_cutoff <= 365)),
            (">365d", gap_to_cutoff > 365),
        ):
            counts_t = np.diff(ptr).astype(np.int64)
            u_rep = np.repeat(np.arange(u_idx.size, dtype=np.int64), counts_t)
            # Same-L1 rate between last active Train day and Val target
            same_as_last = q_last[u_idx[u_rep], tgt_l1]  # prob target matches last day L1
            u_same_last = np.bincount(u_rep, weights=same_as_last, minlength=u_idx.size) / counts_t
            gap_seg[glbl] = {
                "num_users": int(gm.sum()),
                "static_logprob_macro": float(ev_static["per_user"]["logprob"][gm].mean()),
                "hl180_logprob_macro": float(ev_hl180["per_user"]["logprob"][gm].mean()),
                "blend_trans_logprob_macro": float(ev_blend["per_user"]["logprob"][gm].mean()),
                "same_l1_as_last_day_macro": float(u_same_last[gm].mean()),
            }

        val_results[cname] = {
            "models": {
                "recent_global_pos": ev_rec_glob["summary"],
                "static_all_k10": ev_static["summary"],
                "recency_hl180_all_k10": ev_hl180["summary"],
                "pure_transition_only": ev_trans_only["summary"],
                "blend_static75_trans25": ev_blend["summary"],
                "control_blend_static75_lastday25": ev_last_rec["summary"],
            },
            "paired_vs_static_all_k10": {
                "blend_trans_logprob_macro": paired_bootstrap_ci(
                    ev_blend["per_user"]["logprob"], ev_static["per_user"]["logprob"], n_boot, boot_seed
                ),
                "blend_trans_prob_macro": paired_bootstrap_ci(
                    ev_blend["per_user"]["prob"], ev_static["per_user"]["prob"], n_boot, boot_seed + 1
                ),
                "blend_trans_cat_ndcg_at_3": paired_bootstrap_ci(
                    ev_blend["per_user"]["cat_ndcg_at_3"], ev_static["per_user"]["cat_ndcg_at_3"], n_boot, boot_seed + 2
                ),
                "hl180_logprob_macro": paired_bootstrap_ci(
                    ev_hl180["per_user"]["logprob"], ev_static["per_user"]["logprob"], n_boot, boot_seed + 3
                ),
                "blend_trans_vs_lastday_recency_logprob_macro": paired_bootstrap_ci(
                    ev_blend["per_user"]["logprob"], ev_last_rec["per_user"]["logprob"], n_boot, boot_seed + 4
                ),
                "blend_trans_vs_recent_global_logprob_macro": paired_bootstrap_ci(
                    ev_blend["per_user"]["logprob"], ev_rec_glob["per_user"]["logprob"], n_boot, boot_seed + 5
                ),
            },
            "by_recency_gap_to_cutoff": gap_seg,
        }

    out_obj = {
        "declaration_sha256": decl["declaration_sha256"],
        "timestamp_resolution": {
            "midnight_utc_share": midnight_share,
            "total_train_interactions": int(len(u_s)),
            "unique_users": tr_l1_full["n_users_active"],
            "users_with_ge2_distinct_days": tr_l1_full["n_users_ge2_distinct_days"],
            "share_users_ge2_distinct_days": float(tr_l1_full["n_users_ge2_distinct_days"] / tr_l1_full["n_users_active"]),
            "total_user_day_bags": tr_l1_full["n_total_day_bags"],
            "cross_day_steps_all_to_all": tr_l1_full["n_cross_day_steps_all_all"],
            "cross_day_steps_all_to_pos": tr_l1_full["n_cross_day_steps_all_pos"],
            "cross_day_steps_pos_to_pos": tr_l1_full["n_cross_day_steps_pos_pos"],
            "dt_days_quantiles_all_to_pos": tr_l1_full["dt_days_quantiles"],
        },
        "same_day_cooccurrence": {"L1": same_day_l1, "L2_pooled": same_day_l2},
        "train_transitions": {
            "L1_full_all_to_pos": l1_all_pos_summary,
            "L1_full_pos_to_pos": l1_pos_pos_summary,
            "L1_recent180d_all_to_pos": l1_rec180_summary,
            "L1_gap_recurrence": tr_l1_full["gap_summary"],
            "L2_pooled_full_all_to_pos": l2_all_pos_summary,
            "L2_pooled_gap_recurrence": tr_l2_full["gap_summary"],
        },
        "validation_diagnostic_L1": val_results,
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "peak_rss_mib": round(peak_rss_bytes() / (1024 * 1024), 2),
        "guard_blocked_count": guard_blocked_count(),
    }

    out = RESULTS_DIR / "stage_d_temporal_transitions.json"
    write_json(out, out_obj, overwrite=False)
    print(f"Stage D complete in {out_obj['runtime_sec']}s | peak_rss={out_obj['peak_rss_mib']} MiB | guard_blocked={out_obj['guard_blocked_count']}")


if __name__ == "__main__":
    main()
