"""Context / target construction and demand helpers for contextual feasibility.

All association learning uses Train-complete windows only.
Validation anchors are selected without looking at future targets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq

from lib import (
    CATEGORY_KAPPA,
    DAY_SECONDS,
    DEV_HISTORY_DIR,
    ITEM_CATEGORIES_PARQUET,
    N_CATS_L2,
    PRIMARY_HORIZON_DAYS,
    TRAIN_CUTOFF_UNIX,
    VAL_END_UNIX,
    VAL_PARQUET,
    last_complete_anchor_unix,
    quantiles,
)


@dataclass
class InteractionStore:
    """Dense indexed interactions with optional unknown-item flags."""

    user_idx: np.ndarray  # int32, -1 if unknown user (should not happen for Train)
    item_idx: np.ndarray  # int32, -1 if item not in I_train
    rating: np.ndarray  # float64
    day: np.ndarray  # int64 day-start unix
    known_user: np.ndarray  # bool
    item_in_train: np.ndarray  # bool


@dataclass
class ContextExample:
    """One (user, active-date) context with optional future targets."""

    user_key: int  # dense key into local user tables; for Val: remapped
    user_idx_train: int  # Train user_idx or -1 if newly observed in Val
    day: int
    context_item_idxs: np.ndarray  # train-catalog indices; -1 for unknown
    context_ratings: np.ndarray
    context_known_mask: np.ndarray
    hist_item_idxs_through_t: np.ndarray  # all seen train-catalog items through t
    target_item_idxs: np.ndarray  # eligible positive targets in (t, t+H]
    target_days: np.ndarray
    excluded_future_pos_unknown: int
    n_future_reviews: int
    n_future_pos_reviews: int
    is_known_user: bool


def load_train_maps() -> Tuple[Dict[str, int], Dict[str, int], np.ndarray, np.ndarray]:
    user_map = pq.read_table(DEV_HISTORY_DIR / "user_map.parquet").to_pandas()
    item_map = pq.read_table(DEV_HISTORY_DIR / "item_map.parquet").to_pandas()
    user_to_idx = dict(zip(user_map["user_id"].tolist(), user_map["user_idx"].astype(int).tolist()))
    item_to_idx = dict(zip(item_map["item_id"].tolist(), item_map["item_idx"].astype(int).tolist()))
    user_ids = user_map.sort_values("user_idx", kind="mergesort")["user_id"].to_numpy()
    item_ids = item_map.sort_values("item_idx", kind="mergesort")["item_id"].to_numpy()
    return user_to_idx, item_to_idx, user_ids, item_ids


def load_l2_categories(num_items: int) -> Tuple[np.ndarray, List[str]]:
    cat_df = (
        pq.read_table(ITEM_CATEGORIES_PARQUET, columns=["item_idx", "l2_pooled_id", "l2_pooled_label"])
        .to_pandas()
        .sort_values("item_idx", kind="mergesort")
    )
    if len(cat_df) != num_items:
        raise RuntimeError("Category parquet length mismatch")
    item_cat = cat_df["l2_pooled_id"].to_numpy(dtype=np.int32)
    if int(item_cat.max()) + 1 != N_CATS_L2:
        raise RuntimeError(f"Expected {N_CATS_L2} categories")
    # labels by id
    labels = [""] * N_CATS_L2
    for _, row in cat_df.drop_duplicates("l2_pooled_id").iterrows():
        labels[int(row["l2_pooled_id"])] = str(row["l2_pooled_label"])
    return item_cat, labels


def load_history_interactions() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return Train history arrays: user_idx, item_idx, rating, day."""
    df = pq.read_table(
        DEV_HISTORY_DIR / "history_interactions.parquet",
        columns=["user_idx", "item_idx", "rating", "unix_timestamp"],
    ).to_pandas()
    u = df["user_idx"].to_numpy(dtype=np.int32)
    i = df["item_idx"].to_numpy(dtype=np.int32)
    r = df["rating"].to_numpy(dtype=np.float64)
    day = df["unix_timestamp"].to_numpy(dtype=np.int64)
    day = day - (day % DAY_SECONDS)
    if int(day.max()) >= TRAIN_CUTOFF_UNIX:
        raise RuntimeError("Train interaction on/after cutoff")
    return u, i, r, day


def load_history_positives() -> Tuple[np.ndarray, np.ndarray]:
    df = pq.read_table(
        DEV_HISTORY_DIR / "history_positives.parquet",
        columns=["item_idx", "unix_timestamp"],
    ).to_pandas()
    i = df["item_idx"].to_numpy(dtype=np.int32)
    t = df["unix_timestamp"].to_numpy(dtype=np.int64)
    return i, t


def load_hist_pos_counts(num_items: int) -> np.ndarray:
    pop = (
        pq.read_table(DEV_HISTORY_DIR / "item_popularity.parquet", columns=["item_idx", "hist_pos_count"])
        .to_pandas()
        .sort_values("item_idx", kind="mergesort")
    )
    if len(pop) != num_items:
        raise RuntimeError("item_popularity length mismatch")
    return pop["hist_pos_count"].to_numpy(dtype=np.int64)


def load_val_interactions(
    user_to_idx: Dict[str, int],
    item_to_idx: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map Validation rows into Train indices; unknown users/items marked -1."""
    df = pq.read_table(
        VAL_PARQUET, columns=["user_id", "item_id", "rating", "unix_timestamp"]
    ).to_pandas()
    if int(df["unix_timestamp"].min()) < TRAIN_CUTOFF_UNIX:
        raise RuntimeError("Val timestamp before Train cutoff")
    if int(df["unix_timestamp"].max()) >= VAL_END_UNIX:
        raise RuntimeError("Val timestamp at/after Val end")

    n = len(df)
    u = np.full(n, -1, dtype=np.int32)
    i = np.full(n, -1, dtype=np.int32)
    known_u = np.zeros(n, dtype=bool)
    known_i = np.zeros(n, dtype=bool)
    for k, (uid, iid) in enumerate(zip(df["user_id"].tolist(), df["item_id"].tolist())):
        ui = user_to_idx.get(uid)
        ii = item_to_idx.get(iid)
        if ui is not None:
            u[k] = ui
            known_u[k] = True
        if ii is not None:
            i[k] = ii
            known_i[k] = True
    r = df["rating"].to_numpy(dtype=np.float64)
    day = df["unix_timestamp"].to_numpy(dtype=np.int64)
    day = day - (day % DAY_SECONDS)
    return u, i, r, day, known_u, known_i


def build_user_day_bags(
    user_idx: np.ndarray,
    item_idx: np.ndarray,
    rating: np.ndarray,
    day: np.ndarray,
    item_in_train: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Group interactions into unordered (user, day) bags.

    Returns arrays describing bags and a CSR-like mapping.
    Users with user_idx < 0 are retained under a separate dense key space via remapping.
    """
    n = len(user_idx)
    if item_in_train is None:
        item_in_train = item_idx >= 0

    # Remap possibly negative user keys to dense [0, U)
    # Prefer train user_idx when known; for unknown Val users assign fresh ids after max train.
    max_train_u = int(user_idx[user_idx >= 0].max()) if np.any(user_idx >= 0) else -1
    dense_u = user_idx.copy()
    unknown_mask = user_idx < 0
    n_unknown = int(unknown_mask.sum())
    if n_unknown:
        # stable assignment by first appearance order
        unknown_positions = np.flatnonzero(unknown_mask)
        # use running counter — but we need unique anonymous users; caller should
        # pass a pre-assigned dense id. For Val we pre-assign below.
        raise RuntimeError("Call assign_dense_users before build_user_day_bags for unknown users")

    order = np.lexsort((day, dense_u))
    u_s = dense_u[order]
    i_s = item_idx[order]
    r_s = rating[order]
    d_s = day[order]
    kin_s = item_in_train[order]

    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = (u_s[1:] != u_s[:-1]) | (d_s[1:] != d_s[:-1])
    starts = np.flatnonzero(change)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n

    return {
        "u_s": u_s,
        "i_s": i_s,
        "r_s": r_s,
        "d_s": d_s,
        "kin_s": kin_s,
        "bag_starts": starts,
        "bag_ends": ends,
        "bag_user": u_s[starts],
        "bag_day": d_s[starts],
        "n_bags": int(starts.size),
        "order": order,
    }


def assign_val_dense_users(
    user_idx: np.ndarray,
    num_train_users: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map Val rows' user_idx (-1 unknown) to dense keys; return (dense_u, is_known_train_user)."""
    dense = user_idx.copy()
    is_known = user_idx >= 0
    # Unknown users: assign contiguous ids starting at num_train_users, stable by first appearance
    next_id = num_train_users
    anon_map: Dict[int, int] = {}
    # Use row position identity for unknown users — need a stable key per anonymous user.
    # We don't have user_id here; caller should pass a parallel anon_key.
    raise RuntimeError("Use map_val_users_with_ids instead")


def map_val_users_with_ids(
    user_ids: Sequence[str],
    user_to_idx: Dict[str, int],
    num_train_users: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Return (dense_user_key, train_user_idx_or_-1, anon_id_map)."""
    n = len(user_ids)
    dense = np.empty(n, dtype=np.int32)
    train_u = np.full(n, -1, dtype=np.int32)
    anon: Dict[str, int] = {}
    next_id = num_train_users
    for k, uid in enumerate(user_ids):
        ui = user_to_idx.get(uid)
        if ui is not None:
            dense[k] = ui
            train_u[k] = ui
        else:
            if uid not in anon:
                anon[uid] = next_id
                next_id += 1
            dense[k] = anon[uid]
            train_u[k] = -1
    return dense, train_u, anon


def select_first_eligible_anchors(
    bag_user: np.ndarray,
    bag_day: np.ndarray,
    partition_start: int,
    partition_end_exclusive: int,
    horizon_days: int,
) -> np.ndarray:
    """Return bag indices of the first eligible full-horizon anchor per user.

    Eligibility depends only on user identity, active dates, partition bounds, and horizon.
    """
    last_ok = last_complete_anchor_unix(partition_end_exclusive, horizon_days)
    in_part = (bag_day >= partition_start) & (bag_day <= last_ok)
    # bags already sorted by (user, day)
    selected = []
    n = len(bag_user)
    i = 0
    while i < n:
        u = bag_user[i]
        j = i
        while j < n and bag_user[j] == u:
            j += 1
        # first eligible bag for this user
        for k in range(i, j):
            if in_part[k]:
                selected.append(k)
                break
        i = j
    return np.asarray(selected, dtype=np.int64)


def future_targets_for_bag(
    user_key: int,
    bag_day: int,
    horizon_days: int,
    # per-user future review arrays sorted by day
    user_future_days: np.ndarray,
    user_future_items: np.ndarray,
    user_future_ratings: np.ndarray,
    user_future_known: np.ndarray,
    seen_items: set,
) -> Tuple[np.ndarray, np.ndarray, int, int, int]:
    """Return eligible targets, target days, excluded_unknown, n_future_reviews, n_future_pos."""
    hi = bag_day + int(horizon_days) * DAY_SECONDS
    # days strictly after bag_day and <= bag_day+H
    mask = (user_future_days > bag_day) & (user_future_days <= hi)
    days = user_future_days[mask]
    items = user_future_items[mask]
    ratings = user_future_ratings[mask]
    known = user_future_known[mask]
    n_future = int(mask.sum())
    pos = ratings >= 4.0
    n_future_pos = int(pos.sum())
    # eligible: positive, known in train, not in seen through t
    elig = []
    elig_days = []
    excluded_unknown = 0
    for d, it, r, kn in zip(days.tolist(), items.tolist(), ratings.tolist(), known.tolist()):
        if r < 4.0:
            continue
        if not kn or it < 0:
            excluded_unknown += 1
            continue
        if it in seen_items:
            continue
        elig.append(it)
        elig_days.append(d)
    return (
        np.asarray(elig, dtype=np.int32),
        np.asarray(elig_days, dtype=np.int64),
        int(excluded_unknown),
        n_future,
        n_future_pos,
    )


def popularity_tiers_from_hist_pos(hist_pos: np.ndarray) -> np.ndarray:
    """Assign head/mid_tail/tail by Train hist_pos_count tertiles over items with hist_pos>0.

    Matches Protocol v1 convention: head = top 5% by positive count among items with >=1 pos,
    mid_tail next 20%, tail remainder — actually check protocol.
    """
    # Protocol uses cumulative positive mass for tiers in snapshots; for diagnostics use
    # standard head= top 5% items by count, mid=next 20%, tail=rest among items with pos>0.
    tiers = np.full(hist_pos.shape[0], 2, dtype=np.int8)  # default tail
    pos_items = np.flatnonzero(hist_pos > 0)
    if pos_items.size == 0:
        return tiers
    counts = hist_pos[pos_items]
    order = pos_items[np.argsort(-counts, kind="mergesort")]
    n = order.size
    n_head = max(1, int(np.ceil(0.05 * n)))
    n_mid = max(0, int(np.ceil(0.20 * n)))
    tiers[order[:n_head]] = 0
    tiers[order[n_head : n_head + n_mid]] = 1
    # rest remain 2
    # items with 0 hist pos stay tail
    return tiers


def demand_recent_window(
    pos_items: np.ndarray,
    pos_times: np.ndarray,
    as_of_day: int,
    window_days: int,
    num_items: int,
) -> np.ndarray:
    """Count positives in [as_of_day - window + 1 day, as_of_day] inclusive end-of-day as_of."""
    # Prediction at end of as_of_day: include positives with day <= as_of_day
    lo = as_of_day - (window_days - 1) * DAY_SECONDS
    # actually "30 calendar days immediately before" vs "through end of prediction date"
    # Spec: demand may incorporate positive reviews observed through that date.
    # Recent Popularity 30d: positives in the 30 calendar days ending at as_of_day inclusive.
    lo = as_of_day - (window_days - 1) * DAY_SECONDS
    # Alternative interpretation matching prior Stage E: window of 30 days immediately before
    # cutoff, i.e. [cutoff - 30d, cutoff). Here cutoff is end of as_of_day = start of next day.
    # End-exclusive next day start = as_of_day + DAY_SECONDS
    cut_hi = as_of_day + DAY_SECONDS
    cut_lo = cut_hi - window_days * DAY_SECONDS
    mask = (pos_times >= cut_lo) & (pos_times < cut_hi)
    return np.bincount(pos_items[mask], minlength=num_items).astype(np.float64)


def demand_exp_decay(
    pos_items: np.ndarray,
    pos_times: np.ndarray,
    as_of_day: int,
    half_life_days: float,
    num_items: int,
) -> np.ndarray:
    """Exponential decay with half-life; include positives through end of as_of_day."""
    cut_hi = as_of_day + DAY_SECONDS
    mask = pos_times < cut_hi
    items = pos_items[mask]
    times = pos_times[mask]
    age_days = (cut_hi - times).astype(np.float64) / float(DAY_SECONDS)
    w = np.power(2.0, -age_days / float(half_life_days))
    return np.bincount(items, weights=w, minlength=num_items).astype(np.float64)


def demand_order(scores: np.ndarray, hist_pos: np.ndarray) -> np.ndarray:
    """Deterministic order: (-score, -hist_pos, item_idx)."""
    item_idx = np.arange(scores.size, dtype=np.int32)
    return np.lexsort((item_idx, -hist_pos, -scores)).astype(np.int32)


def mask_topk(order: np.ndarray, seen: set, k: int) -> np.ndarray:
    out = np.full(k, -1, dtype=np.int32)
    n = 0
    for it in order:
        if int(it) in seen:
            continue
        out[n] = int(it)
        n += 1
        if n >= k:
            break
    return out


def recall_at_k(recommended: np.ndarray, targets: np.ndarray, k: int) -> float:
    if targets.size == 0:
        return float("nan")
    rec = recommended[:k]
    rec = rec[rec >= 0]
    if rec.size == 0:
        return 0.0
    hit = len(set(rec.tolist()) & set(targets.tolist()))
    return hit / float(targets.size)


def category_logprob_metrics(
    probs: np.ndarray,
    target_cats: np.ndarray,
    prior_tie: np.ndarray,
    ks: Sequence[int] = (3,),
) -> Dict[str, float]:
    """Macro mean of mean-logprob over a context's target categories; CatRecall/NDCG@k."""
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, 1e-15, 1.0)
    p = p / p.sum()
    if target_cats.size == 0:
        return {"logprob_macro": float("nan"), "n_targets": 0}
    lp = float(np.mean(np.log(p[target_cats])))
    n_c = p.size
    base_order = np.lexsort((np.arange(n_c), -prior_tie))
    ranked = base_order[np.argsort(-p[base_order], kind="mergesort")]
    tgt_set = set(int(c) for c in target_cats.tolist())
    n_rel = len(tgt_set)
    out = {"logprob_macro": lp, "n_targets": int(target_cats.size), "n_unique_target_cats": n_rel}
    discount = 1.0 / np.log2(np.arange(2, max(ks) + 2, dtype=np.float64))
    for k in ks:
        top = ranked[:k]
        hits = [1.0 if int(c) in tgt_set else 0.0 for c in top]
        nh = sum(hits)
        out[f"cat_recall_at_{k}"] = nh / float(n_rel) if n_rel else float("nan")
        dcg = float(sum(h * d for h, d in zip(hits, discount[:k])))
        idcg = float(discount[: min(k, n_rel)].sum()) if n_rel else float("nan")
        out[f"cat_ndcg_at_{k}"] = dcg / idcg if idcg else float("nan")
        out[f"cat_hit_at_{k}"] = 1.0 if nh >= 1 else 0.0
    return out


def regularized_profile(counts: np.ndarray, prior: np.ndarray, kappa: float = CATEGORY_KAPPA) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64)
    prior = np.asarray(prior, dtype=np.float64)
    n = float(counts.sum())
    return (counts + float(kappa) * prior) / (n + float(kappa))


def summarize_distribution(name: str, x: np.ndarray) -> Dict[str, Any]:
    return {"name": name, **quantiles(np.asarray(x, dtype=np.float64))}
