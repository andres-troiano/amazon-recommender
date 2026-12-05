"""Observed-item preference discrimination (Task B).

Macro mean of per-user pairwise AUC among observed positives (4–5) and negatives (1–2);
neutrals (3) excluded. Tie φ = 0.5.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

POSITIVE_LO = 4.0
NEGATIVE_HI = 2.0


def pairwise_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact Mann-Whitney / ROC AUC with average ranks for ties (φ=0.5)."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    n_pos, n_neg = pos.size, neg.size
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    if not np.isfinite(pos).all() or not np.isfinite(neg).all():
        return float("nan")
    comb = np.concatenate([pos, neg])
    order = np.argsort(comb, kind="mergesort")
    sorted_vals = comb[order]
    n_tot = comb.size
    ranks_sorted = np.empty(n_tot, dtype=np.float64)
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and sorted_vals[j] == sorted_vals[i]:
            j += 1
        ranks_sorted[i:j] = 0.5 * ((i + 1) + j)
        i = j
    ranks = np.empty(n_tot, dtype=np.float64)
    ranks[order] = ranks_sorted
    u_stat = ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (float(n_pos) * float(n_neg)))


def build_pos_neg_by_user(
    user_idx: np.ndarray,
    item_idx: np.ndarray,
    rating: np.ndarray,
) -> Dict[int, Dict[str, List[int]]]:
    by: Dict[int, Dict[str, List[int]]] = defaultdict(lambda: {"pos": [], "neg": [], "neu": []})
    for u, i, r in zip(
        np.asarray(user_idx, dtype=np.int64).tolist(),
        np.asarray(item_idx, dtype=np.int64).tolist(),
        np.asarray(rating, dtype=np.float64).tolist(),
    ):
        if r >= POSITIVE_LO:
            by[u]["pos"].append(int(i))
        elif r <= NEGATIVE_HI:
            by[u]["neg"].append(int(i))
        else:
            by[u]["neu"].append(int(i))
    return by


def eligible_users(by_user: Mapping[int, Mapping[str, Sequence[int]]]) -> List[int]:
    return sorted(u for u, d in by_user.items() if d["pos"] and d["neg"])


def macro_preference_auc(
    by_user: Mapping[int, Mapping[str, Sequence[int]]],
    users: Sequence[int],
    score_fn,
) -> Dict[str, Any]:
    """score_fn(user_idx, item_indices) -> float array aligned with items; NaN if unavailable."""
    aucs: List[float] = []
    skipped = 0
    per_user: Dict[str, float] = {}
    for u in users:
        pos_i = list(by_user[u]["pos"])
        neg_i = list(by_user[u]["neg"])
        ps = np.asarray(score_fn(u, pos_i), dtype=np.float64)
        ns = np.asarray(score_fn(u, neg_i), dtype=np.float64)
        if ps.size != len(pos_i) or ns.size != len(neg_i) or not np.isfinite(ps).all() or not np.isfinite(ns).all():
            skipped += 1
            continue
        a = pairwise_auc(ps, ns)
        if not np.isfinite(a):
            skipped += 1
            continue
        aucs.append(a)
        per_user[str(u)] = a
    arr = np.asarray(aucs, dtype=np.float64)
    return {
        "n_requested": int(len(users)),
        "n_scored": int(arr.size),
        "n_skipped": int(skipped),
        "macro_auc": float(arr.mean()) if arr.size else None,
        "auc_mean": float(arr.mean()) if arr.size else None,
        "auc_std": float(arr.std(ddof=0)) if arr.size else None,
        "per_user_auc": per_user,
    }


def freeze_common_cohort(
    by_user: Mapping[int, Mapping[str, Sequence[int]]],
    users: Sequence[int],
    score_fn,
) -> Dict[str, Any]:
    """Users for whom score_fn returns finite scores on all pos/neg items."""
    kept: List[int] = []
    pairs: Dict[str, Dict[str, List[int]]] = {}
    for u in users:
        pos_i = list(by_user[u]["pos"])
        neg_i = list(by_user[u]["neg"])
        ps = np.asarray(score_fn(u, pos_i), dtype=np.float64)
        ns = np.asarray(score_fn(u, neg_i), dtype=np.float64)
        if ps.size != len(pos_i) or ns.size != len(neg_i):
            continue
        if not np.isfinite(ps).all() or not np.isfinite(ns).all():
            continue
        kept.append(int(u))
        pairs[str(u)] = {"pos": pos_i, "neg": neg_i}
    return {
        "user_indices": kept,
        "n_users": len(kept),
        "pairs": pairs,
        "n_pos_obs": int(sum(len(p["pos"]) for p in pairs.values())),
        "n_neg_obs": int(sum(len(p["neg"]) for p in pairs.values())),
        "n_pos_neg_pairs": int(sum(len(p["pos"]) * len(p["neg"]) for p in pairs.values())),
    }


__all__ = [
    "POSITIVE_LO",
    "NEGATIVE_HI",
    "pairwise_auc",
    "build_pos_neg_by_user",
    "eligible_users",
    "macro_preference_auc",
    "freeze_common_cohort",
]
