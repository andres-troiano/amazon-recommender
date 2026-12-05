"""Train-only temporal category and item association estimators."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import sparse

from lib import CATEGORY_KAPPA, DAY_SECONDS, N_CATS_L2, PRIMARY_HORIZON_DAYS, TRAIN_CUTOFF_UNIX


def _bag_boundaries(user: np.ndarray, day: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = len(user)
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = (user[1:] != user[:-1]) | (day[1:] != day[:-1])
    starts = np.flatnonzero(change)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    return starts, ends


def estimate_train_associations(
    user: np.ndarray,
    item: np.ndarray,
    rating: np.ndarray,
    day: np.ndarray,
    item_cat: np.ndarray,
    num_items: int,
    horizon_days: int = PRIMARY_HORIZON_DAYS,
    partition_end: int = TRAIN_CUTOFF_UNIX,
) -> Dict[str, Any]:
    """Estimate directional category and item associations from complete Train windows.

    Data must be sortable by (user, day). Same-day bags are unordered.
    Targets are positive reviews on subsequent days within horizon, excluding items
    already in H_u(t) (all ratings through t).
    """
    order = np.lexsort((day, user))
    u = user[order]
    i = item[order]
    r = rating[order]
    d = day[order]
    starts, ends = _bag_boundaries(u, d)
    bag_user = u[starts]
    bag_day = d[starts]
    n_bags = len(starts)
    last_ok = partition_end - int(horizon_days) * DAY_SECONDS
    complete = bag_day <= last_ok

    # Per-user bag index ranges
    u_change = np.empty(n_bags, dtype=bool)
    u_change[0] = True
    u_change[1:] = bag_user[1:] != bag_user[:-1]
    user_starts = np.flatnonzero(u_change)
    user_ends = np.empty_like(user_starts)
    user_ends[:-1] = user_starts[1:]
    user_ends[-1] = n_bags

    cat_trans = np.zeros((N_CATS_L2, N_CATS_L2), dtype=np.float64)
    dest_marg = np.zeros(N_CATS_L2, dtype=np.float64)
    src_marg = np.zeros(N_CATS_L2, dtype=np.float64)

    # Item associations as dict accumulators then COO
    # event mass and distinct users
    pair_event: Dict[Tuple[int, int], float] = {}
    pair_users: Dict[Tuple[int, int], set] = {}

    n_complete = 0
    n_complete_with_targets = 0
    n_assoc_events = 0
    total_target_mass = 0.0
    src_item_event_mass = np.zeros(num_items, dtype=np.float64)
    dst_item_event_mass = np.zeros(num_items, dtype=np.float64)
    contexts_per_user = []

    for us, ue in zip(user_starts.tolist(), user_ends.tolist()):
        seen: set = set()
        user_complete = 0
        # Precompute all interactions for this user for future scanning
        # Walk bags chronologically
        bag_items: List[np.ndarray] = []
        bag_ratings: List[np.ndarray] = []
        bag_days_u: List[int] = []
        bag_complete_flags: List[bool] = []
        for b in range(us, ue):
            a, e = int(starts[b]), int(ends[b])
            bag_items.append(i[a:e])
            bag_ratings.append(r[a:e])
            bag_days_u.append(int(bag_day[b]))
            bag_complete_flags.append(bool(complete[b]))

        # Build flat future arrays
        all_items = i[int(starts[us]) : int(ends[ue - 1])]
        all_ratings = r[int(starts[us]) : int(ends[ue - 1])]
        all_days = d[int(starts[us]) : int(ends[ue - 1])]

        # Prefix indices into flat arrays matching bags
        # Easier: for each complete bag, scan later bags within horizon
        seen = set()
        for bi in range(len(bag_items)):
            b_items = bag_items[bi]
            b_day = bag_days_u[bi]
            # update seen with this bag after collecting targets? Spec: H_u(t) includes
            # reviews on date t, so targets exclude items in bag and earlier.
            # First compute targets with seen BEFORE adding bag? 
            # H_u(t) = all reviews with dates <= t, so includes the context bag.
            for it in b_items.tolist():
                seen.add(int(it))
            if not bag_complete_flags[bi]:
                continue
            n_complete += 1
            user_complete += 1
            hi = b_day + int(horizon_days) * DAY_SECONDS
            # collect future positives from later bags
            fut_items = []
            fut_cats = []
            for bj in range(bi + 1, len(bag_items)):
                if bag_days_u[bj] > hi:
                    break
                # bag_days_u[bj] > b_day automatically since later bags
                for it, rt in zip(bag_items[bj].tolist(), bag_ratings[bj].tolist()):
                    it = int(it)
                    if rt < 4.0:
                        continue
                    if it in seen:
                        continue
                    fut_items.append(it)
                    fut_cats.append(int(item_cat[it]))
            if not fut_items:
                continue
            n_complete_with_targets += 1
            B = b_items
            m = len(B)
            R = fut_items
            nR = len(R)
            w = 1.0 / float(m * nR)

            # category distributions
            src_counts = np.zeros(N_CATS_L2, dtype=np.float64)
            for it in B.tolist():
                src_counts[int(item_cat[int(it)])] += 1.0
            src_dist = src_counts / float(m)
            dst_counts = np.zeros(N_CATS_L2, dtype=np.float64)
            for c in fut_cats:
                dst_counts[c] += 1.0
            dst_dist = dst_counts / float(nR)
            cat_trans += np.outer(src_dist, dst_dist)
            dest_marg += dst_dist
            src_marg += src_dist
            total_target_mass += 1.0

            this_user = int(bag_user[us])

            for si in B.tolist():
                si = int(si)
                src_item_event_mass[si] += 1.0 / float(m)
                for tj in R:
                    if si == tj:
                        continue
                    key = (si, tj)
                    pair_event[key] = pair_event.get(key, 0.0) + w
                    s = pair_users.get(key)
                    if s is None:
                        pair_users[key] = {this_user}
                    else:
                        s.add(this_user)
                    n_assoc_events += 1
                    dst_item_event_mass[tj] += w
        contexts_per_user.append(user_complete)

    # Build sparse matrices from distinct-user support
    rows, cols, data_users, data_events = [], [], [], []
    for (si, tj), userset in pair_users.items():
        rows.append(si)
        cols.append(tj)
        data_users.append(float(len(userset)))
        data_events.append(float(pair_event[(si, tj)]))
    user_mat = sparse.csr_matrix(
        (np.asarray(data_users, dtype=np.float64), (np.asarray(rows), np.asarray(cols))),
        shape=(num_items, num_items),
    )
    event_mat = sparse.csr_matrix(
        (np.asarray(data_events, dtype=np.float64), (np.asarray(rows), np.asarray(cols))),
        shape=(num_items, num_items),
    )

    # Row-normalize user support for scoring
    row_sum = np.asarray(user_mat.sum(axis=1)).ravel()
    # Avoid division by zero: leave zeros
    norm_data = []
    norm_rows = []
    norm_cols = []
    user_mat_coo = user_mat.tocoo()
    for r_, c_, v_ in zip(user_mat_coo.row, user_mat_coo.col, user_mat_coo.data):
        rs = row_sum[r_]
        if rs > 0:
            norm_rows.append(r_)
            norm_cols.append(c_)
            norm_data.append(v_ / rs)
    norm_mat = sparse.csr_matrix(
        (np.asarray(norm_data), (np.asarray(norm_rows), np.asarray(norm_cols))),
        shape=(num_items, num_items),
    )

    # Category transition with regularization
    if total_target_mass > 0:
        p0 = dest_marg / total_target_mass
    else:
        p0 = np.ones(N_CATS_L2) / float(N_CATS_L2)
    src_totals = cat_trans.sum(axis=1, keepdims=True)
    kappa = float(CATEGORY_KAPPA)
    cat_prob = (cat_trans + kappa * p0.reshape(1, -1)) / (src_totals + kappa)

    # Same-category recurrence mass
    same_cat_mass = float(np.trace(cat_trans))
    total_mass = float(cat_trans.sum())

    return {
        "n_complete_contexts": int(n_complete),
        "n_complete_with_targets": int(n_complete_with_targets),
        "n_directional_pairs": int(user_mat.nnz),
        "n_assoc_pair_instances": int(n_assoc_events),
        "cat_trans_raw": cat_trans,
        "cat_prob_regularized": cat_prob,
        "cat_dest_prior": p0,
        "cat_src_marg": src_marg / max(total_target_mass, 1.0),
        "same_category_mass_share": same_cat_mass / total_mass if total_mass else None,
        "user_support_mat": user_mat,
        "event_mass_mat": event_mat,
        "norm_user_mat": norm_mat,
        "row_sum_users": row_sum,
        "src_item_event_mass": src_item_event_mass,
        "dst_item_event_mass": dst_item_event_mass,
        "contexts_per_user": np.asarray(contexts_per_user, dtype=np.int32),
        "horizon_days": int(horizon_days),
        "partition_end": int(partition_end),
        "last_ok_anchor": int(last_ok),
    }


def association_support_report(
    user_mat: sparse.csr_matrix,
    item_cat: np.ndarray,
    hist_pos: np.ndarray,
    interaction_freq: np.ndarray,
) -> Dict[str, Any]:
    """Descriptive support diagnostics for the item association graph."""
    coo = user_mat.tocoo()
    supports = coo.data
    n_pairs = int(supports.size)
    if n_pairs == 0:
        return {"n_pairs": 0}

    same_cat = item_cat[coo.row] == item_cat[coo.col]
    # Directional asymmetry: pairs with reverse also present
    # Build set of reverse
    pair_set = set(zip(coo.row.tolist(), coo.col.tolist()))
    both_dir = sum(1 for a, b in pair_set if (b, a) in pair_set)
    only_dir = n_pairs - both_dir

    row_nnz = np.diff(user_mat.indptr)
    sources_with_nbr = int(np.sum(row_nnz > 0))
    # coverage weighted by interaction frequency
    freq = interaction_freq.astype(np.float64)
    covered_freq = float(freq[row_nnz > 0].sum())
    total_freq = float(freq.sum()) if freq.sum() else 1.0

    # destination popularity concentration
    dst_counts = np.bincount(coo.col, minlength=user_mat.shape[0])
    top_dst = int(np.argsort(-dst_counts)[0]) if dst_counts.size else -1

    def frac_ge(th: int) -> float:
        return float(np.mean(supports >= th))

    # high-support examples
    top_idx = np.argsort(-supports)[:20]
    examples = []
    for idx in top_idx.tolist():
        examples.append(
            {
                "src": int(coo.row[idx]),
                "dst": int(coo.col[idx]),
                "n_users": float(supports[idx]),
                "same_category": bool(same_cat[idx]),
                "src_hist_pos": int(hist_pos[coo.row[idx]]),
                "dst_hist_pos": int(hist_pos[coo.col[idx]]),
            }
        )

    return {
        "n_pairs": n_pairs,
        "support_quantiles": {
            "mean": float(supports.mean()),
            "median": float(np.median(supports)),
            "p90": float(np.quantile(supports, 0.9)),
            "p99": float(np.quantile(supports, 0.99)),
            "max": float(supports.max()),
        },
        "frac_support_ge_1": frac_ge(1),
        "frac_support_ge_2": frac_ge(2),
        "frac_support_ge_5": frac_ge(5),
        "frac_support_ge_10": frac_ge(10),
        "n_source_items_with_neighbors": sources_with_nbr,
        "source_catalog_coverage": sources_with_nbr / float(user_mat.shape[0]),
        "source_coverage_weighted_by_train_interactions": covered_freq / total_freq,
        "neighbor_count_quantiles": {
            "mean": float(row_nnz.mean()),
            "median": float(np.median(row_nnz)),
            "p90": float(np.quantile(row_nnz, 0.9)),
            "p99": float(np.quantile(row_nnz, 0.99)),
            "max": float(row_nnz.max()),
            "among_sources_with_neighbors_mean": float(row_nnz[row_nnz > 0].mean())
            if sources_with_nbr
            else None,
        },
        "same_category_pair_share": float(np.mean(same_cat)),
        "cross_category_pair_share": float(1.0 - np.mean(same_cat)),
        "symmetric_pair_instances": int(both_dir),
        "asymmetric_pair_instances": int(only_dir),
        "destination_unique_items": int(np.sum(dst_counts > 0)),
        "destination_top_item_idx": top_dst,
        "destination_top_item_pair_count": int(dst_counts[top_dst]) if top_dst >= 0 else 0,
        "high_support_examples": examples,
    }
