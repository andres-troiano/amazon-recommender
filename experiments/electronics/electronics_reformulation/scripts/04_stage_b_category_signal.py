#!/usr/bin/env python3
"""Stage B: Category-level predictive signal, descriptive profiles, controls & feedback semantics."""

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

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from lib import (
    DECL_DIR,
    DEV_HISTORY_DIR,
    DEV_SNAPSHOT_DIR,
    RESULTS_DIR,
    derangement_within_strata,
    guard_blocked_count,
    install_read_guard,
    paired_bootstrap_ci,
    peak_rss_bytes,
    sha256_file,
    write_json,
)
from src.evaluation.snapshots import ACTIVITY_BINS, EvaluationSnapshot, load_evaluation_snapshot


def _smooth_probs(p: np.ndarray, eps: float) -> np.ndarray:
    c = p.shape[-1]
    out = (1.0 - eps) * p + (eps / float(c))
    # Re-normalize defensively
    return out / out.sum(axis=-1, keepdims=True)


def _category_ranking_metrics_for_probs(
    probs: np.ndarray,  # (N, C)
    prior_tie_order_scores: np.ndarray,  # (C,) = D_c
    tgt_cat_flat: np.ndarray,
    tgt_user_ptr: np.ndarray,
    ks: Sequence[int],
) -> Dict[str, np.ndarray]:
    """Compute per-user CatHit@K, CatRecall@K, CatNDCG@K for unique target categories C_u."""
    n_users, n_cats = probs.shape
    c_idx = np.arange(n_cats, dtype=np.int64)
    # Deterministic tie-break: (-prob, -D_c, c_idx)
    # Use lexsort on each row? Since C <= 67, broadcasting or small loop/argsort is instant.
    # Let's build exact integer tie-break via lexsort or per-row fast vectorized sort:
    # Actually C <= 67 -> 51086 * 67 is 3.4M items!
    # Even simpler: sort columns once in (-D_c, c_idx) order! Then np.argsort(-probs_ordered, kind='mergesort')
    # breaks all equal-prob ties by ascending ordered column == (-D_c, c_idx)!
    base_order = np.lexsort((c_idx, -prior_tie_order_scores))  # (C,)
    probs_ord = probs[:, base_order]
    rank_ord = np.argsort(-probs_ord, axis=1, kind="mergesort")
    ranked_cats = base_order[rank_ord]  # (N, C)

    max_k = max(ks)
    top_cats = ranked_cats[:, :max_k]  # (N, max_k)

    # Build boolean matrix of unique target categories per user: (N, C)
    tgt_mat = np.zeros((n_users, n_cats), dtype=bool)
    counts = np.diff(tgt_user_ptr)
    u_rep = np.repeat(np.arange(n_users, dtype=np.int64), counts)
    tgt_mat[u_rep, tgt_cat_flat] = True
    n_unique_rel = tgt_mat.sum(axis=1).astype(np.float64)  # >= 1

    # Hit matrix (N, max_k)
    hits = tgt_mat[np.arange(n_users)[:, None], top_cats]
    discount = 1.0 / np.log2(np.arange(2, max_k + 2, dtype=np.float64))
    ideal_cum = np.cumsum(discount)

    out: Dict[str, np.ndarray] = {}
    for k in ks:
        hk = hits[:, :k]
        nh = hk.sum(axis=1).astype(np.float64)
        dcg = (hk * discount[:k]).sum(axis=1)
        idcg = ideal_cum[np.minimum(k, n_unique_rel.astype(np.int64)) - 1]
        out[f"cat_hit_at_{k}"] = (nh >= 1.0).astype(np.float64)
        out[f"cat_recall_at_{k}"] = nh / n_unique_rel
        out[f"cat_ndcg_at_{k}"] = dcg / idcg
    return out


def _eval_prob_predictions(
    probs: np.ndarray,  # (N, C)
    prior_tie: np.ndarray,
    tgt_cat_flat: np.ndarray,
    tgt_user_ptr: np.ndarray,
    ks: Sequence[int],
    eps: float,
) -> Dict[str, Any]:
    """Compute per-user & target-weighted probability/log-probability and Cat ranking metrics."""
    p_s = _smooth_probs(probs, eps)
    n_users = p_s.shape[0]
    counts = np.diff(tgt_user_ptr).astype(np.int64)
    u_rep = np.repeat(np.arange(n_users, dtype=np.int64), counts)

    target_probs = p_s[u_rep, tgt_cat_flat]
    target_logprobs = np.log(target_probs)

    # Per-user averages over user's target multiset R_u
    user_prob = np.bincount(u_rep, weights=target_probs, minlength=n_users) / counts
    user_logprob = np.bincount(u_rep, weights=target_logprobs, minlength=n_users) / counts

    cat_rank = _category_ranking_metrics_for_probs(p_s, prior_tie, tgt_cat_flat, tgt_user_ptr, ks)

    return {
        "per_user": {
            "prob": user_prob,
            "logprob": user_logprob,
            **cat_rank,
        },
        "summary": {
            "num_users": int(n_users),
            "num_targets": int(tgt_cat_flat.size),
            "prob_macro": float(user_prob.mean()),
            "prob_target": float(target_probs.mean()),
            "logprob_macro": float(user_logprobs_mean(user_logprob)),
            "logprob_target": float(target_logprobs.mean()),
            **{k: float(v.mean()) for k, v in cat_rank.items()},
        },
    }


def user_logprobs_mean(arr: np.ndarray) -> float:
    return float(arr.mean())


def _b1_descriptive(
    u_hist_cat_all: np.ndarray,  # (U_H, C)
    u_hist_cat_pos: np.ndarray,  # (U_H, C)
    item_cat: np.ndarray,  # (I_H,)
    cat_labels: List[str],
    snapshot: EvaluationSnapshot,
    gran_name: str,
) -> Dict[str, Any]:
    """B1: Descriptive characterization over U_H and Rule B / Rule A + activity bins."""
    hist = snapshot.history
    n_cats = len(cat_labels)

    def _profile_stats(counts: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
        c_sub = counts[mask]
        n_tot = c_sub.sum(axis=1).astype(np.float64)
        valid = n_tot > 0
        c_v = c_sub[valid]
        n_v = n_tot[valid]
        n_distinct = (c_v > 0).sum(axis=1).astype(np.float64)
        shares = c_v / n_v[:, None]
        max_share = shares.max(axis=1)
        hhi = (shares ** 2).sum(axis=1)
        # Entropy (nats): -sum_{p>0} p ln p
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = -np.where(shares > 0, shares * np.log(shares), 0.0).sum(axis=1)
        ge2 = n_v >= 2
        return {
            "num_users_total": int(c_sub.shape[0]),
            "num_users_nonempty": int(valid.sum()),
            "distinct_categories_mean": float(n_distinct.mean()),
            "distinct_categories_median": float(np.median(n_distinct)),
            "distinct_categories_p90": float(np.quantile(n_distinct, 0.90)),
            "single_category_user_share": float((n_distinct == 1).mean()),
            "max_category_share_mean": float(max_share.mean()),
            "hhi_mean": float(hhi.mean()),
            "entropy_nats_mean": float(ent.mean()),
            "ge2_users_count": int(ge2.sum()),
            "ge2_distinct_categories_mean": float(n_distinct[ge2].mean()) if ge2.any() else None,
            "ge2_single_category_user_share": float((n_distinct[ge2] == 1).mean()) if ge2.any() else None,
            "ge2_max_category_share_mean": float(max_share[ge2].mean()) if ge2.any() else None,
            "ge2_hhi_mean": float(hhi[ge2].mean()) if ge2.any() else None,
            "ge2_entropy_nats_mean": float(ent[ge2].mean()) if ge2.any() else None,
            "ge2_normalized_entropy_mean": float((ent[ge2] / np.log(n_cats)).mean()) if (ge2.any() and n_cats > 1) else None,
        }

    all_uh = np.ones(hist.num_users, dtype=bool)
    out: Dict[str, Any] = {
        "granularity": gran_name,
        "num_categories": n_cats,
        "all_train_users_all_reviews": _profile_stats(u_hist_cat_all, all_uh),
        "all_train_users_pos_reviews": _profile_stats(u_hist_cat_pos, all_uh),
        "all_train_users_by_activity_bin_all_reviews": {
            b: _profile_stats(u_hist_cat_all, hist.user_activity_bins == b) for b in ACTIVITY_BINS
        },
        "cohorts": {},
    }

    # Historical vs Validation target overlap & category distributions
    for cname in ("rule_b", "rule_a"):
        cohort = snapshot.cohorts[cname]
        u_idx = cohort.user_indices
        n_u = u_idx.size
        counts = np.diff(cohort.target_indptr)
        u_rep = np.repeat(np.arange(n_u, dtype=np.int64), counts)
        tgt_cats = item_cat[cohort.target_item_indices]

        # Profile stats on cohort
        c_all_u = u_hist_cat_all[u_idx]
        c_pos_u = u_hist_cat_pos[u_idx]

        # Target belongs to previously seen category (all reviews / pos reviews)
        hit_all_tgt = c_all_u[u_rep, tgt_cats] > 0
        hit_pos_tgt = c_pos_u[u_rep, tgt_cats] > 0

        # Per-user: at least one target in seen category / mean target fraction
        u_hit_all_any = np.bincount(u_rep, weights=hit_all_tgt.astype(np.float64), minlength=n_u) > 0
        u_hit_pos_any = np.bincount(u_rep, weights=hit_pos_tgt.astype(np.float64), minlength=n_u) > 0
        u_hit_all_frac = np.bincount(u_rep, weights=hit_all_tgt.astype(np.float64), minlength=n_u) / counts
        u_hit_pos_frac = np.bincount(u_rep, weights=hit_pos_tgt.astype(np.float64), minlength=n_u) / counts

        # Expected overlap under global positive share p_all_cat_hist (if user picked independently)
        # Wait: exact expected overlap given user's seen category set S_u and marginal Val target dist q_val(c):
        # E[match] = sum_{c in S_u} q_val(c)
        val_cat_counts = np.bincount(tgt_cats, minlength=n_cats).astype(np.float64)
        q_val = val_cat_counts / val_cat_counts.sum()
        seen_mask_all = c_all_u > 0
        seen_mask_pos = c_pos_u > 0
        exp_overlap_all = (seen_mask_all.astype(np.float64) * q_val[None, :]).sum(axis=1)
        exp_overlap_pos = (seen_mask_pos.astype(np.float64) * q_val[None, :]).sum(axis=1)

        by_bin = {}
        for b in ACTIVITY_BINS:
            bm = cohort.activity_bins == b
            bm_t = bm[u_rep]
            by_bin[b] = {
                "num_users": int(bm.sum()),
                "num_targets": int(bm_t.sum()),
                "distinct_cats_all_mean": float((c_all_u[bm] > 0).sum(axis=1).mean()),
                "distinct_cats_pos_mean": float((c_pos_u[bm] > 0).sum(axis=1).mean()),
                "hhi_all_mean": float(((c_all_u[bm] / c_all_u[bm].sum(axis=1, keepdims=True)) ** 2).sum(axis=1).mean()),
                "target_in_seen_cat_all_target_share": float(hit_all_tgt[bm_t].mean()),
                "target_in_seen_cat_all_user_macro": float(u_hit_all_frac[bm].mean()),
                "target_in_seen_cat_all_any_user_share": float(u_hit_all_any[bm].mean()),
                "target_in_seen_cat_all_expected_marginal": float(exp_overlap_all[bm].mean()),
                "target_in_seen_cat_pos_target_share": float(hit_pos_tgt[bm_t].mean()),
                "target_in_seen_cat_pos_user_macro": float(u_hit_pos_frac[bm].mean()),
                "target_in_seen_cat_pos_expected_marginal": float(exp_overlap_pos[bm].mean()),
            }

        # Category distribution comparison (Train all, Train pos, Train 90d pos, Val targets)
        tr_all_dist = u_hist_cat_all.sum(axis=0).astype(np.float64)
        tr_all_dist /= tr_all_dist.sum()
        tr_pos_dist = u_hist_cat_pos.sum(axis=0).astype(np.float64)
        tr_pos_dist /= tr_pos_dist.sum()
        cat_rows = []
        for cid, lbl in enumerate(cat_labels):
            cat_rows.append(
                {
                    "cat_id": cid,
                    "label": lbl,
                    "train_all_share": float(tr_all_dist[cid]),
                    "train_pos_share": float(tr_pos_dist[cid]),
                    "val_target_count": int(val_cat_counts[cid]),
                    "val_target_share": float(q_val[cid]),
                }
            )
        cat_rows.sort(key=lambda r: -r["val_target_count"])

        out["cohorts"][cname] = {
            "num_users": int(n_u),
            "num_targets": int(tgt_cats.size),
            "profile_all_reviews": _profile_stats(u_hist_cat_all, u_idx),
            "profile_pos_reviews": _profile_stats(u_hist_cat_pos, u_idx),
            "overlap_all_reviews": {
                "target_weighted": float(hit_all_tgt.mean()),
                "user_macro_frac": float(u_hit_all_frac.mean()),
                "user_any_hit": float(u_hit_all_any.mean()),
                "expected_under_marginal_val_dist": float(exp_overlap_all.mean()),
                "excess_over_marginal": float(u_hit_all_frac.mean() - exp_overlap_all.mean()),
            },
            "overlap_pos_reviews": {
                "target_weighted": float(hit_pos_tgt.mean()),
                "user_macro_frac": float(u_hit_pos_frac.mean()),
                "user_any_hit": float(u_hit_pos_any.mean()),
                "expected_under_marginal_val_dist": float(exp_overlap_pos.mean()),
                "excess_over_marginal": float(u_hit_pos_frac.mean() - exp_overlap_pos.mean()),
            },
            "by_activity_bin": by_bin,
            "val_vs_train_category_distribution": cat_rows,
        }

    return out


def _residual_activity_diag(
    perm_idx: np.ndarray,
    hist_total: np.ndarray,
    hist_pos: np.ndarray,
) -> Dict[str, Any]:
    diff_tot = np.abs(hist_total[perm_idx] - hist_total).astype(np.float64)
    diff_pos = np.abs(hist_pos[perm_idx] - hist_pos).astype(np.float64)
    return {
        "mean_abs_diff_hist_total": float(diff_tot.mean()),
        "p95_abs_diff_hist_total": float(np.quantile(diff_tot, 0.95)),
        "exact_hist_total_match_share": float((diff_tot == 0).mean()),
        "mean_abs_diff_hist_pos": float(diff_pos.mean()),
        "p95_abs_diff_hist_pos": float(np.quantile(diff_pos, 0.95)),
        "corr_recipient_vs_donor_hist_total": float(np.corrcoef(hist_total, hist_total[perm_idx])[0, 1]),
    }


def _subcohort_metrics(
    res_all: Dict[str, Any],
    res_pos: Dict[str, Any],
    res_rec: Dict[str, Any],
    mask: np.ndarray,
    boot_seed: int,
    n_boot: int,
) -> Dict[str, Any]:
    n = int(mask.sum())
    if n == 0:
        return {"num_users": 0}
    pa = res_all["per_user"]
    pp = res_pos["per_user"]
    pr = res_rec["per_user"]
    return {
        "num_users": n,
        "all_reviews_logprob_macro": float(pa["logprob"][mask].mean()),
        "pos_only_logprob_macro": float(pp["logprob"][mask].mean()),
        "recent_global_logprob_macro": float(pr["logprob"][mask].mean()),
        "all_reviews_prob_macro": float(pa["prob"][mask].mean()),
        "pos_only_prob_macro": float(pp["prob"][mask].mean()),
        "recent_global_prob_macro": float(pr["prob"][mask].mean()),
        "all_minus_pos_logprob": paired_bootstrap_ci(pa["logprob"][mask], pp["logprob"][mask], n_boot, boot_seed),
        "all_minus_pos_prob": paired_bootstrap_ci(pa["prob"][mask], pp["prob"][mask], n_boot, boot_seed + 1),
        "all_minus_recent_logprob": paired_bootstrap_ci(pa["logprob"][mask], pr["logprob"][mask], n_boot, boot_seed + 2),
        "pos_minus_recent_logprob": paired_bootstrap_ci(pp["logprob"][mask], pr["logprob"][mask], n_boot, boot_seed + 3),
    }


def main() -> None:
    t0 = time.perf_counter()
    install_read_guard()

    decl_path = DECL_DIR / "stages_bcde_declaration.json"
    decl = json.loads(decl_path.read_text())
    cat_parquet = RESULTS_DIR / "item_categories_dev.parquet"
    if sha256_file(cat_parquet) != decl["item_categories_parquet_sha256"]:
        raise RuntimeError("item_categories_dev.parquet SHA-256 mismatch with declaration")

    # Load history + validation snapshot (Rule A / Rule B; Test & MovieLens blocked by ReadGuard)
    snapshot = load_evaluation_snapshot(DEV_SNAPSHOT_DIR)
    hist = snapshot.history

    cat_df = pq.read_table(cat_parquet).to_pandas().sort_values("item_idx", kind="mergesort")
    if not np.array_equal(cat_df["item_idx"].to_numpy(dtype=np.int32), np.arange(hist.num_items, dtype=np.int32)):
        raise RuntimeError("item_categories_dev.parquet misaligned with snapshot items")

    # Build category label arrays
    gran_specs = {}
    for gname, id_col, lbl_col in (
        ("L1", "l1_id", "l1_label"),
        ("L2_pooled", "l2_pooled_id", "l2_pooled_label"),
    ):
        ids = cat_df[id_col].to_numpy(dtype=np.int32)
        n_cats = int(ids.max()) + 1
        lbl_map = dict(zip(ids.tolist(), cat_df[lbl_col].astype(str).tolist()))
        labels = [lbl_map[c] for c in range(n_cats)]
        gran_specs[gname] = (ids, n_cats, labels)

    # Load Train interactions (all ratings 1..5, timestamps)
    tr_df = pq.read_table(
        hist.history_interactions_path,
        columns=["user_idx", "item_idx", "rating", "unix_timestamp"],
    ).to_pandas()
    u_tr = tr_df["user_idx"].to_numpy(dtype=np.int32)
    i_tr = tr_df["item_idx"].to_numpy(dtype=np.int32)
    r_tr = tr_df["rating"].to_numpy(dtype=np.float64)
    ts_tr = tr_df["unix_timestamp"].to_numpy(dtype=np.int64)

    is_pos = r_tr >= 4.0
    is_nonpos = ~is_pos
    recent_start = int(hist.manifest["recent_window_start_unix"])
    is_recent_pos = is_pos & (ts_tr >= recent_start) & (ts_tr < hist.cutoff_unix)

    stage_b_cfg = decl["stage_b"]
    kappas = [float(k) for k in stage_b_cfg["prior_strengths_kappa"]]
    seeds = [int(s) for s in stage_b_cfg["permutation_control"]["seeds"]]
    eps = float(stage_b_cfg["smoothing_eps"])
    n_boot = int(stage_b_cfg["bootstrap"]["n_replicates"])
    boot_seed = int(stage_b_cfg["bootstrap"]["seed"])

    results: Dict[str, Any] = {
        "declaration_sha256": decl["declaration_sha256"],
        "snapshot_id": snapshot.snapshot_id,
        "b1_descriptive": {},
        "b2_predictive_controls": {},
        "b3_feedback_semantics": {},
    }

    for gname, (item_cat, n_cats, labels) in gran_specs.items():
        # Per-user category counts over U_H
        tr_cat = item_cat[i_tr]
        u_cat_all = np.zeros((hist.num_users, n_cats), dtype=np.float64)
        np.add.at(u_cat_all, (u_tr, tr_cat), 1.0)
        u_cat_pos = np.zeros((hist.num_users, n_cats), dtype=np.float64)
        np.add.at(u_cat_pos, (u_tr[is_pos], tr_cat[is_pos]), 1.0)
        u_cat_nonpos = u_cat_all - u_cat_pos

        # Global positive distributions from Train
        hist_pos_cat = np.bincount(tr_cat[is_pos], minlength=n_cats).astype(np.float64)
        p_hist_global = hist_pos_cat / hist_pos_cat.sum()
        recent_pos_cat = np.bincount(tr_cat[is_recent_pos], minlength=n_cats).astype(np.float64)
        p_recent_global = recent_pos_cat / recent_pos_cat.sum()

        # B1 Descriptive
        results["b1_descriptive"][gname] = _b1_descriptive(
            u_cat_all, u_cat_pos, item_cat, labels, snapshot, gname
        )

        # B3 Descriptive non-positive review breakdown across categories
        pos_cat_cnt = np.bincount(tr_cat[is_pos], minlength=n_cats).astype(np.int64)
        nonpos_cat_cnt = np.bincount(tr_cat[is_nonpos], minlength=n_cats).astype(np.int64)
        tot_cat_cnt = pos_cat_cnt + nonpos_cat_cnt
        cat_nonpos_rows = []
        for cid, lbl in enumerate(labels):
            cat_nonpos_rows.append(
                {
                    "cat_id": cid,
                    "label": lbl,
                    "train_total": int(tot_cat_cnt[cid]),
                    "train_pos": int(pos_cat_cnt[cid]),
                    "train_nonpos": int(nonpos_cat_cnt[cid]),
                    "nonpos_rate": float(nonpos_cat_cnt[cid] / tot_cat_cnt[cid]) if tot_cat_cnt[cid] else 0.0,
                    "share_of_all_nonpos": float(nonpos_cat_cnt[cid] / nonpos_cat_cnt.sum()),
                    "share_of_all_pos": float(pos_cat_cnt[cid] / pos_cat_cnt.sum()),
                }
            )
        cat_nonpos_rows.sort(key=lambda r: -r["nonpos_rate"])

        # B2 & B3 Cohort evaluations
        ks = [int(k) for k in stage_b_cfg["category_ranking_ks"][gname]]
        g_b2: Dict[str, Any] = {}
        g_b3: Dict[str, Any] = {"category_nonpositive_rates": cat_nonpos_rows}

        for cname in ("rule_b", "rule_a"):
            cohort = snapshot.cohorts[cname]
            u_idx = cohort.user_indices
            n_u = u_idx.size
            tgt_cats = item_cat[cohort.target_item_indices]
            ptr = cohort.target_indptr

            # 1 & 2. Global baselines
            p_hist_mat = np.broadcast_to(p_hist_global[None, :], (n_u, n_cats)).copy()
            p_rec_mat = np.broadcast_to(p_recent_global[None, :], (n_u, n_cats)).copy()

            res_hist = _eval_prob_predictions(p_hist_mat, recent_pos_cat, tgt_cats, ptr, ks, eps)
            res_rec = _eval_prob_predictions(p_rec_mat, recent_pos_cat, tgt_cats, ptr, ks, eps)

            c_pos_u = u_cat_pos[u_idx]
            c_all_u = u_cat_all[u_idx]
            n_pos_u = c_pos_u.sum(axis=1, keepdims=True)
            n_all_u = c_all_u.sum(axis=1, keepdims=True)

            # Generate 3 deterministic within-activity-bin derangements for this cohort
            perms = []
            perm_diags = []
            cohort_hist_tot = hist.user_hist_total[u_idx]
            cohort_hist_pos = cohort.hist_pos_counts
            for s in seeds:
                p_idx, p_info = derangement_within_strata(cohort.activity_bins, s)
                p_info["residual_activity"] = _residual_activity_diag(p_idx, cohort_hist_tot, cohort_hist_pos)
                perms.append(p_idx)
                perm_diags.append(p_info)

            kappa_runs: Dict[str, Any] = {}
            b3_kappa: Dict[str, Any] = {}

            # Cache kappa=10 per-user arrays for activity breakdown & B3 sub-cohorts
            for kap in kappas:
                p_user_pos = (c_pos_u + kap * p_recent_global[None, :]) / (n_pos_u + kap)
                p_user_all = (c_all_u + kap * p_recent_global[None, :]) / (n_all_u + kap)

                res_pos = _eval_prob_predictions(p_user_pos, recent_pos_cat, tgt_cats, ptr, ks, eps)
                res_all = _eval_prob_predictions(p_user_all, recent_pos_cat, tgt_cats, ptr, ks, eps)

                # Shuffled controls (3 seeds)
                shuf_pos_summaries = []
                shuf_all_summaries = []
                shuf_pos_logprobs = np.zeros(n_u, dtype=np.float64)
                shuf_all_logprobs = np.zeros(n_u, dtype=np.float64)
                shuf_pos_probs = np.zeros(n_u, dtype=np.float64)
                shuf_all_probs = np.zeros(n_u, dtype=np.float64)
                for p_idx in perms:
                    rp = _eval_prob_predictions(p_user_pos[p_idx], recent_pos_cat, tgt_cats, ptr, ks, eps)
                    ra = _eval_prob_predictions(p_user_all[p_idx], recent_pos_cat, tgt_cats, ptr, ks, eps)
                    shuf_pos_summaries.append(rp["summary"])
                    shuf_all_summaries.append(ra["summary"])
                    shuf_pos_logprobs += rp["per_user"]["logprob"] / len(perms)
                    shuf_all_logprobs += ra["per_user"]["logprob"] / len(perms)
                    shuf_pos_probs += rp["per_user"]["prob"] / len(perms)
                    shuf_all_probs += ra["per_user"]["prob"] / len(perms)

                def _agg_shuf(lst: List[Dict[str, Any]]) -> Dict[str, float]:
                    keys = [k for k, v in lst[0].items() if isinstance(v, float)]
                    return {k: float(np.mean([d[k] for d in lst])) for k in keys}

                # Paired bootstrap CIs vs recent_global and vs mean shuffled control
                boot_pos_vs_rec_lp = paired_bootstrap_ci(
                    res_pos["per_user"]["logprob"], res_rec["per_user"]["logprob"], n_boot, boot_seed
                )
                boot_all_vs_rec_lp = paired_bootstrap_ci(
                    res_all["per_user"]["logprob"], res_rec["per_user"]["logprob"], n_boot, boot_seed + 10
                )
                boot_pos_vs_rec_p = paired_bootstrap_ci(
                    res_pos["per_user"]["prob"], res_rec["per_user"]["prob"], n_boot, boot_seed + 20
                )
                boot_all_vs_rec_p = paired_bootstrap_ci(
                    res_all["per_user"]["prob"], res_rec["per_user"]["prob"], n_boot, boot_seed + 30
                )
                boot_pos_vs_shuf_lp = paired_bootstrap_ci(
                    res_pos["per_user"]["logprob"], shuf_pos_logprobs, n_boot, boot_seed + 40
                )
                boot_all_vs_shuf_lp = paired_bootstrap_ci(
                    res_all["per_user"]["logprob"], shuf_all_logprobs, n_boot, boot_seed + 50
                )
                boot_pos_vs_rec_ndcg3 = paired_bootstrap_ci(
                    res_pos["per_user"]["cat_ndcg_at_3"], res_rec["per_user"]["cat_ndcg_at_3"], n_boot, boot_seed + 60
                )
                boot_all_vs_rec_ndcg3 = paired_bootstrap_ci(
                    res_all["per_user"]["cat_ndcg_at_3"], res_rec["per_user"]["cat_ndcg_at_3"], n_boot, boot_seed + 70
                )

                # Activity-bin breakdown
                by_bin = {}
                for b in ACTIVITY_BINS:
                    bm = cohort.activity_bins == b
                    by_bin[b] = {
                        "num_users": int(bm.sum()),
                        "recent_global_logprob_macro": float(res_rec["per_user"]["logprob"][bm].mean()),
                        "user_pos_logprob_macro": float(res_pos["per_user"]["logprob"][bm].mean()),
                        "user_all_logprob_macro": float(res_all["per_user"]["logprob"][bm].mean()),
                        "shuffled_pos_logprob_macro": float(shuf_pos_logprobs[bm].mean()),
                        "shuffled_all_logprob_macro": float(shuf_all_logprobs[bm].mean()),
                        "user_pos_prob_macro": float(res_pos["per_user"]["prob"][bm].mean()),
                        "user_all_prob_macro": float(res_all["per_user"]["prob"][bm].mean()),
                        "recent_global_prob_macro": float(res_rec["per_user"]["prob"][bm].mean()),
                        "user_pos_cat_ndcg_at_3": float(res_pos["per_user"]["cat_ndcg_at_3"][bm].mean()),
                        "user_all_cat_ndcg_at_3": float(res_all["per_user"]["cat_ndcg_at_3"][bm].mean()),
                        "recent_global_cat_ndcg_at_3": float(res_rec["per_user"]["cat_ndcg_at_3"][bm].mean()),
                    }

                kappa_runs[str(kap)] = {
                    "kappa": kap,
                    "user_pos_profile": res_pos["summary"],
                    "user_all_profile": res_all["summary"],
                    "shuffled_pos_mean": _agg_shuf(shuf_pos_summaries),
                    "shuffled_pos_per_seed": shuf_pos_summaries,
                    "shuffled_all_mean": _agg_shuf(shuf_all_summaries),
                    "shuffled_all_per_seed": shuf_all_summaries,
                    "paired_vs_recent_global": {
                        "pos_logprob_macro": boot_pos_vs_rec_lp,
                        "all_logprob_macro": boot_all_vs_rec_lp,
                        "pos_prob_macro": boot_pos_vs_rec_p,
                        "all_prob_macro": boot_all_vs_rec_p,
                        "pos_cat_ndcg_at_3": boot_pos_vs_rec_ndcg3,
                        "all_cat_ndcg_at_3": boot_all_vs_rec_ndcg3,
                    },
                    "paired_vs_shuffled": {
                        "pos_logprob_macro": boot_pos_vs_shuf_lp,
                        "all_logprob_macro": boot_all_vs_shuf_lp,
                    },
                    "by_activity_bin": by_bin,
                }

                # B3 comparisons on full cohort + mixed-history + zero-positive sub-cohorts
                has_nonpos_u = (u_cat_nonpos[u_idx].sum(axis=1) > 0)
                zero_pos_u = cohort.hist_pos_counts == 0
                mixed_rule_b = (~zero_pos_u) & has_nonpos_u

                b3_entry: Dict[str, Any] = {
                    "full_cohort": _subcohort_metrics(
                        res_all, res_pos, res_rec, np.ones(n_u, dtype=bool), boot_seed + 100, n_boot
                    ),
                    "users_with_ge1_nonpos": _subcohort_metrics(
                        res_all, res_pos, res_rec, has_nonpos_u, boot_seed + 110, n_boot
                    ),
                }
                if cname == "rule_b":
                    b3_entry["rule_b_with_ge1_nonpos"] = _subcohort_metrics(
                        res_all, res_pos, res_rec, mixed_rule_b, boot_seed + 120, n_boot
                    )
                if cname == "rule_a" and zero_pos_u.any():
                    zp_res = _subcohort_metrics(
                        res_all, res_pos, res_rec, zero_pos_u, boot_seed + 130, n_boot
                    )
                    # Also compare zero-positive users' user_all_profile vs shuffled_all_profile!
                    zp_res["all_minus_shuffled_logprob"] = paired_bootstrap_ci(
                        res_all["per_user"]["logprob"][zero_pos_u],
                        shuf_all_logprobs[zero_pos_u],
                        n_boot,
                        boot_seed + 140,
                    )
                    zp_res["all_cat_ndcg_at_3"] = float(res_all["per_user"]["cat_ndcg_at_3"][zero_pos_u].mean())
                    zp_res["recent_global_cat_ndcg_at_3"] = float(res_rec["per_user"]["cat_ndcg_at_3"][zero_pos_u].mean())
                    b3_entry["zero_positive_history_users"] = zp_res

                b3_kappa[str(kap)] = b3_entry

            g_b2[cname] = {
                "hist_global_pos": res_hist["summary"],
                "recent_global_pos": res_rec["summary"],
                "permutation_diagnostics": perm_diags,
                "by_kappa": kappa_runs,
            }
            g_b3[cname] = b3_kappa

            # Extra B3 descriptive check: for users with both >=1 pos and >=1 nonpos in Rule B,
            # what fraction of future positive targets match a historically POS category vs a historically NONPOS category?
            if cname == "rule_b":
                c_np_u = u_cat_nonpos[u_idx]
                counts_t = np.diff(ptr)
                u_rep = np.repeat(np.arange(n_u, dtype=np.int64), counts_t)
                mixed_mask = (c_np_u.sum(axis=1) > 0)
                mixed_t = mixed_mask[u_rep]
                match_pos_seen = c_pos_u[u_rep[mixed_t], tgt_cats[mixed_t]] > 0
                match_nonpos_seen = c_np_u[u_rep[mixed_t], tgt_cats[mixed_t]] > 0
                # Also nonpos-only categories (seen in nonpos, NOT seen in pos)
                nonpos_only_cat = (c_np_u > 0) & (c_pos_u == 0)
                match_nonpos_only = nonpos_only_cat[u_rep[mixed_t], tgt_cats[mixed_t]]
                g_b3["rule_b_mixed_overlap_check"] = {
                    "num_mixed_users": int(mixed_mask.sum()),
                    "num_mixed_targets": int(mixed_t.sum()),
                    "target_in_pos_seen_cat_share": float(match_pos_seen.mean()),
                    "target_in_nonpos_seen_cat_share": float(match_nonpos_seen.mean()),
                    "target_in_nonpos_only_cat_share": float(match_nonpos_only.mean()),
                }

        results["b2_predictive_controls"][gname] = g_b2
        results["b3_feedback_semantics"][gname] = g_b3

    results["runtime_sec"] = round(time.perf_counter() - t0, 3)
    results["peak_rss_mib"] = round(peak_rss_bytes() / (1024 * 1024), 2)
    results["guard_blocked_count"] = guard_blocked_count()

    out = RESULTS_DIR / "stage_b_category_signal.json"
    write_json(out, results, overwrite=False)
    print(f"Stage B complete in {results['runtime_sec']}s | peak_rss={results['peak_rss_mib']} MiB | guard_blocked={results['guard_blocked_count']}")


if __name__ == "__main__":
    main()
