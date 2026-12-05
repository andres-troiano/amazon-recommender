"""Load demand estimators, category profiles, and shared evaluation helpers."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pyarrow.parquet as pq

from lib import DEV_SNAPSHOT_DIR, ITEM_CATEGORIES_PARQUET
from src.evaluation.metrics import _per_user_metrics, _validate_recommendations, evaluate_ranking
from src.evaluation.scoring import Recommendations
from src.evaluation.snapshots import EvaluationSnapshot, HistoryArtifacts, load_evaluation_snapshot


def load_dev_snapshot() -> EvaluationSnapshot:
    return load_evaluation_snapshot(DEV_SNAPSHOT_DIR)


def load_hist_pos_and_recent90(hist: HistoryArtifacts) -> Tuple[np.ndarray, np.ndarray]:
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
    return hist_pos, recent_90d


def compute_demand_scores(hist: HistoryArtifacts) -> Dict[str, np.ndarray]:
    """Build recent_90d / recent_30d / exp_decay_hl30d demand from history positives only."""
    hist_pos, recent_90d = load_hist_pos_and_recent90(hist)
    pos_df = pq.read_table(
        hist.history_positives_path, columns=["item_idx", "unix_timestamp"]
    ).to_pandas()
    pos_i = pos_df["item_idx"].to_numpy(dtype=np.int32)
    pos_t = pos_df["unix_timestamp"].to_numpy(dtype=np.int64)
    if int(pos_t.max()) >= hist.cutoff_unix:
        raise RuntimeError("Train timestamp >= cutoff")

    cut30 = hist.cutoff_unix - 30 * 86400
    in_30d = (pos_t >= cut30) & (pos_t < hist.cutoff_unix)
    recent_30d = np.bincount(pos_i[in_30d], minlength=hist.num_items).astype(np.float64)

    age_days = (hist.cutoff_unix - pos_t).astype(np.float64) / 86400.0
    w_hl30 = np.power(2.0, -age_days / 30.0)
    exp_hl30 = np.bincount(pos_i, weights=w_hl30, minlength=hist.num_items).astype(np.float64)

    return {
        "recent_90d_pos": recent_90d,
        "recent_30d_pos": recent_30d,
        "exp_decay_hl30d_pos": exp_hl30,
        "hist_pos_count": hist_pos.astype(np.float64),
    }


def load_l2_categories(hist: HistoryArtifacts) -> Tuple[np.ndarray, int]:
    cat_df = (
        pq.read_table(ITEM_CATEGORIES_PARQUET, columns=["item_idx", "l2_pooled_id"])
        .to_pandas()
        .sort_values("item_idx", kind="mergesort")
    )
    if len(cat_df) != hist.num_items:
        raise RuntimeError("Category parquet length mismatch with history catalog")
    item_cat = cat_df["l2_pooled_id"].to_numpy(dtype=np.int32)
    if not np.array_equal(cat_df["item_idx"].to_numpy(), np.arange(hist.num_items)):
        raise RuntimeError("Category parquet item_idx not contiguous")
    n_cats = int(item_cat.max()) + 1
    if n_cats != 67:
        raise RuntimeError(f"Expected 67 L2_pooled categories, got {n_cats}")
    if (item_cat < 0).any():
        raise RuntimeError("Negative category ids")
    # Exhaustive & mutually exclusive: every item has exactly one id in [0, C)
    return item_cat, n_cats


def build_user_category_profiles(
    hist: HistoryArtifacts,
    item_cat: np.ndarray,
    n_cats: int,
) -> Dict[str, np.ndarray]:
    tr_df = pq.read_table(
        hist.history_interactions_path, columns=["user_idx", "item_idx", "rating"]
    ).to_pandas()
    u_tr = tr_df["user_idx"].to_numpy(dtype=np.int32)
    i_tr = tr_df["item_idx"].to_numpy(dtype=np.int32)
    is_pos = tr_df["rating"].to_numpy(dtype=np.float64) >= 4.0
    tr_cat = item_cat[i_tr]

    u_all = np.zeros((hist.num_users, n_cats), dtype=np.float64)
    np.add.at(u_all, (u_tr, tr_cat), 1.0)
    u_pos = np.zeros((hist.num_users, n_cats), dtype=np.float64)
    np.add.at(u_pos, (u_tr[is_pos], tr_cat[is_pos]), 1.0)
    return {"pos_only": u_pos, "all_interactions": u_all}


def per_user_ndcg10(snapshot: EvaluationSnapshot, recs: Recommendations) -> np.ndarray:
    cohort, hits = _validate_recommendations(snapshot, recs, (10,))
    rel = np.diff(cohort.target_indptr).astype(np.int64)
    return _per_user_metrics(hits, rel, (10,))["ndcg_at_10"]


def per_user_hits_at_k(snapshot: EvaluationSnapshot, recs: Recommendations, k: int = 10) -> np.ndarray:
    """Return boolean hit matrix of shape (n_users, k)."""
    _cohort, hits = _validate_recommendations(snapshot, recs, (k,))
    return hits[:, :k]


def topk_overlap_stats(items_a: np.ndarray, items_b: np.ndarray, k: int = 10) -> Dict[str, Any]:
    a = items_a[:, :k]
    b = items_b[:, :k]
    identical_lists = float(np.mean(np.all(a == b, axis=1)))
    identical_sets = []
    jaccards = []
    overlaps = []
    top1 = float(np.mean(a[:, 0] == b[:, 0]))
    for row_a, row_b in zip(a, b):
        sa = set(int(x) for x in row_a.tolist() if x >= 0)
        sb = set(int(x) for x in row_b.tolist() if x >= 0)
        inter = len(sa & sb)
        union = len(sa | sb)
        identical_sets.append(sa == sb)
        overlaps.append(inter / k)
        jaccards.append(inter / union if union else 1.0)
    return {
        "identical_list_share": identical_lists,
        "identical_set_share": float(np.mean(identical_sets)),
        "mean_topk_overlap": float(np.mean(overlaps)),
        "mean_jaccard": float(np.mean(jaccards)),
        "top1_agreement": top1,
        "n_users": int(a.shape[0]),
    }


def evaluate_all_cohorts(snapshot: EvaluationSnapshot, recs_a: Recommendations) -> Dict[str, Any]:
    from src.evaluation.scoring import select_cohort

    rule_b = snapshot.cohorts["rule_b"]
    cold = snapshot.cohorts["cold_users"]
    recs_b = select_cohort(recs_a, rule_b)
    # Cold users must be scored separately (not a subset of Rule A)
    return {
        "rule_a": evaluate_ranking(snapshot, recs_a),
        "rule_b": evaluate_ranking(snapshot, recs_b),
        "recs_b": recs_b,
    }
