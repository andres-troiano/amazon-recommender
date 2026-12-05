"""Stage A — global vs within-category target rank decomposition."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.evaluation.snapshots import EvaluationSnapshot, HistoryArtifacts, POP_TIER_ORDER


def build_demand_orders(
    item_demand: np.ndarray,
    hist_pos_count: np.ndarray,
    item_cat: np.ndarray,
    n_cats: int,
) -> Dict[str, Any]:
    """Build global demand order and per-category filtered orders with inverse maps."""
    from ranker import demand_item_order

    D_i = np.asarray(item_demand, dtype=np.float64)
    hist_pos = np.asarray(hist_pos_count, dtype=np.int64)
    cat = np.asarray(item_cat, dtype=np.int32)
    n_items = D_i.size

    global_order = demand_item_order(D_i, hist_pos)
    inv_global = np.empty(n_items, dtype=np.int32)
    inv_global[global_order] = np.arange(n_items, dtype=np.int32)

    cat_orders: List[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in range(n_cats)]
    buckets: List[List[int]] = [[] for _ in range(n_cats)]
    for item in global_order.tolist():
        buckets[int(cat[item])].append(int(item))
    cat_size = np.zeros(n_cats, dtype=np.int32)
    inv_cat = np.full(n_items, -1, dtype=np.int32)
    for c in range(n_cats):
        arr = np.asarray(buckets[c], dtype=np.int32)
        cat_orders[c] = arr
        cat_size[c] = arr.size
        inv_cat[arr] = np.arange(arr.size, dtype=np.int32)

    D_c = np.bincount(cat, weights=D_i, minlength=n_cats).astype(np.float64)
    # Within-category demand concentration (HHI on positive-demand items)
    hhi = np.zeros(n_cats, dtype=np.float64)
    for c in range(n_cats):
        items = cat_orders[c]
        if items.size == 0 or D_c[c] <= 0:
            hhi[c] = 0.0
            continue
        shares = D_i[items] / D_c[c]
        hhi[c] = float(np.sum(shares * shares))

    return {
        "global_order": global_order,
        "inv_global": inv_global,
        "cat_orders": cat_orders,
        "inv_cat": inv_cat,
        "cat_size": cat_size,
        "D_c": D_c,
        "hhi": hhi,
    }


def compute_target_ranks(
    snapshot: EvaluationSnapshot,
    cohort_name: str,
    orders: Dict[str, Any],
    item_cat: np.ndarray,
) -> Dict[str, np.ndarray]:
    """One-based global and within-category ranks for every eligible target after seen masking."""
    hist = snapshot.history
    cohort = snapshot.cohorts[cohort_name]
    inv_g = orders["inv_global"]
    inv_c = orders["inv_cat"]
    cat_size = orders["cat_size"]
    cat = np.asarray(item_cat, dtype=np.int32)

    n_targets = int(cohort.target_item_indices.size)
    r_g = np.empty(n_targets, dtype=np.int32)
    r_c = np.empty(n_targets, dtype=np.int32)
    n_elig_g = np.empty(n_targets, dtype=np.int32)
    n_elig_c = np.empty(n_targets, dtype=np.int32)
    target_cat = np.empty(n_targets, dtype=np.int32)
    user_row = np.empty(n_targets, dtype=np.int32)

    for ui in range(cohort.user_indices.size):
        u = int(cohort.user_indices[ui])
        a = int(cohort.target_indptr[ui])
        b = int(cohort.target_indptr[ui + 1])
        if a == b:
            continue
        if u < 0:
            seen = np.empty(0, dtype=np.int32)
        else:
            seen = hist.seen_indices[hist.seen_indptr[u] : hist.seen_indptr[u + 1]]
        n_seen = int(seen.size)
        n_cand = hist.num_items - n_seen
        seen_inv = inv_g[seen]
        seen_inv_sorted = np.sort(seen_inv)

        # per-category seen counts / before-counts prepared lazily
        seen_by_cat: Dict[int, np.ndarray] = {}

        tgts = cohort.target_item_indices[a:b]
        for j, item in enumerate(tgts.tolist()):
            item = int(item)
            idx = a + j
            p = int(inv_g[item])
            n_seen_before = int(np.searchsorted(seen_inv_sorted, p, side="left"))
            r_g[idx] = p + 1 - n_seen_before
            n_elig_g[idx] = n_cand

            c = int(cat[item])
            target_cat[idx] = c
            user_row[idx] = ui
            pc = int(inv_c[item])
            if c not in seen_by_cat:
                if seen.size:
                    mask = cat[seen] == c
                    seen_by_cat[c] = np.sort(inv_c[seen[mask]])
                else:
                    seen_by_cat[c] = np.empty(0, dtype=np.int32)
            sc = seen_by_cat[c]
            n_seen_cat_before = int(np.searchsorted(sc, pc, side="left"))
            n_seen_cat = int(sc.size)
            r_c[idx] = pc + 1 - n_seen_cat_before
            n_elig_c[idx] = int(cat_size[c]) - n_seen_cat

    return {
        "r_global": r_g,
        "r_within_cat": r_c,
        "n_eligible_global": n_elig_g,
        "n_eligible_cat": n_elig_c,
        "target_cat": target_cat,
        "user_row": user_row,
        "target_items": cohort.target_item_indices.copy(),
    }


def feasibility_groups(
    r_g: np.ndarray,
    r_c: np.ndarray,
    K: int,
) -> Dict[str, Any]:
    """Mutually exclusive Groups 1/2/3 at budget K."""
    g1 = r_g <= K
    g2 = (r_c <= K) & (r_g > K)
    g3 = r_c > K
    n = int(r_g.size)
    return {
        "K": int(K),
        "n_targets": n,
        "group1_already_global": {
            "count": int(g1.sum()),
            "fraction": float(g1.mean()) if n else 0.0,
            "definition": "r_g <= K",
        },
        "group2_category_selection": {
            "count": int(g2.sum()),
            "fraction": float(g2.mean()) if n else 0.0,
            "definition": "r_c <= K < r_g",
            "note": "Individual target-level feasibility; not simultaneous attainability",
        },
        "group3_needs_within_cat": {
            "count": int(g3.sum()),
            "fraction": float(g3.mean()) if n else 0.0,
            "definition": "r_c > K",
        },
        "conserved": bool(int(g1.sum()) + int(g2.sum()) + int(g3.sum()) == n),
        "masks": {"g1": g1, "g2": g2, "g3": g3},
    }


def rank_distribution_summary(ranks: np.ndarray, eligible: np.ndarray, ks: Sequence[int]) -> Dict[str, Any]:
    pct = ranks.astype(np.float64) / np.maximum(eligible.astype(np.float64), 1.0)
    from lib import quantiles

    out: Dict[str, Any] = {
        "rank": quantiles(ranks.astype(np.float64)),
        "percentile": quantiles(pct),
        "fraction_rank_le_K": {str(k): float(np.mean(ranks <= k)) for k in ks},
    }
    return out


def verify_rank_invariants(
    ranks: Dict[str, np.ndarray],
    snapshot: EvaluationSnapshot,
    cohort_name: str,
    global_order: np.ndarray,
    K_check: int = 10,
) -> Dict[str, Any]:
    """Numerical verification of rank invariants and Top-K reproduction."""
    from src.evaluation.scoring import recommend_static_cohort

    r_g = ranks["r_global"]
    r_c = ranks["r_within_cat"]
    cohort = snapshot.cohorts[cohort_name]
    checks: Dict[str, Any] = {}

    checks["rc_le_rg"] = bool(np.all(r_c <= r_g))
    checks["ranks_positive"] = bool(np.all(r_g >= 1) and np.all(r_c >= 1))
    checks["ranks_within_eligible"] = bool(
        np.all(r_g <= ranks["n_eligible_global"]) and np.all(r_c <= ranks["n_eligible_cat"])
    )

    # Reproduce standalone demand Top-K hits via r_g <= K
    recs = recommend_static_cohort(
        snapshot.history,
        snapshot.snapshot_id,
        cohort,
        global_order,
        model_name="demand_verify",
        k=K_check,
    )
    # For each target with r_g <= K, it must appear in the user's Top-K list
    items = recs.items[:, :K_check]
    mismatches = 0
    checked = 0
    for ui in range(cohort.user_indices.size):
        a = int(cohort.target_indptr[ui])
        b = int(cohort.target_indptr[ui + 1])
        top = set(int(x) for x in items[ui].tolist() if x >= 0)
        for j in range(a, b):
            item = int(ranks["target_items"][j])
            in_top_by_rank = bool(r_g[j] <= K_check)
            in_top_by_list = item in top
            checked += 1
            if in_top_by_rank != in_top_by_list:
                mismatches += 1
    checks["topk_reproduction"] = {
        "K": K_check,
        "checked_targets": checked,
        "mismatches": mismatches,
        "ok": mismatches == 0,
    }

    # Seen-mask consistency: eligible counts match cohort.num_unseen_candidates
    elig_ok = True
    for ui in range(cohort.user_indices.size):
        a = int(cohort.target_indptr[ui])
        b = int(cohort.target_indptr[ui + 1])
        if a == b:
            continue
        expected = int(cohort.num_unseen_candidates[ui])
        if not np.all(ranks["n_eligible_global"][a:b] == expected):
            elig_ok = False
            break
    checks["eligible_matches_cohort"] = elig_ok
    checks["all_ok"] = bool(
        checks["rc_le_rg"]
        and checks["ranks_positive"]
        and checks["ranks_within_eligible"]
        and checks["topk_reproduction"]["ok"]
        and checks["eligible_matches_cohort"]
    )
    return checks


def segment_target_stats(
    ranks: Dict[str, np.ndarray],
    snapshot: EvaluationSnapshot,
    cohort_name: str,
    orders: Dict[str, Any],
    user_hist_cats: Optional[np.ndarray],
    K: int = 10,
) -> Dict[str, Any]:
    """Segment Group fractions by activity, popularity tier, category size, HHI, familiarity."""
    cohort = snapshot.cohorts[cohort_name]
    hist = snapshot.history
    r_g = ranks["r_global"]
    r_c = ranks["r_within_cat"]
    t_cat = ranks["target_cat"]
    user_row = ranks["user_row"]
    items = ranks["target_items"]

    activity = cohort.activity_bins[user_row]
    tier_ids = hist.item_pop_tier_ids[items]
    cat_size = orders["cat_size"][t_cat]
    hhi = orders["hhi"][t_cat]

    # Category size terciles over target categories' catalog sizes
    size_q = np.quantile(orders["cat_size"].astype(np.float64), [1 / 3, 2 / 3])
    size_bin = np.where(cat_size <= size_q[0], "small", np.where(cat_size <= size_q[1], "medium", "large"))

    hhi_q = np.quantile(orders["hhi"][orders["hhi"] > 0], [1 / 3, 2 / 3]) if np.any(orders["hhi"] > 0) else np.array([0.0, 1.0])
    hhi_bin = np.where(hhi <= hhi_q[0], "low_conc", np.where(hhi <= hhi_q[1], "mid_conc", "high_conc"))

    familiar = None
    if user_hist_cats is not None:
        familiar = np.array(
            [bool(user_hist_cats[int(cohort.user_indices[int(ur)]), int(c)] > 0) for ur, c in zip(user_row, t_cat)],
            dtype=bool,
        )

    def _group_frac(mask: np.ndarray) -> Dict[str, Any]:
        if mask.sum() == 0:
            return {"n": 0}
        rg = r_g[mask]
        rc = r_c[mask]
        return {
            "n": int(mask.sum()),
            "group1_frac": float(np.mean(rg <= K)),
            "group2_frac": float(np.mean((rc <= K) & (rg > K))),
            "group3_frac": float(np.mean(rc > K)),
            "median_r_global": float(np.median(rg)),
            "median_r_within": float(np.median(rc)),
            "frac_rc_le_K": float(np.mean(rc <= K)),
        }

    out: Dict[str, Any] = {"K": K, "by_activity": {}, "by_pop_tier": {}, "by_cat_size": {}, "by_demand_concentration": {}}
    for b in sorted(set(activity.tolist())):
        out["by_activity"][b] = _group_frac(activity == b)
    for t, name in enumerate(POP_TIER_ORDER):
        out["by_pop_tier"][name] = _group_frac(tier_ids == t)
    for name in ("small", "medium", "large"):
        out["by_cat_size"][name] = _group_frac(size_bin == name)
    for name in ("low_conc", "mid_conc", "high_conc"):
        out["by_demand_concentration"][name] = _group_frac(hhi_bin == name)
    if familiar is not None:
        out["by_category_familiarity"] = {
            "familiar": _group_frac(familiar),
            "novel": _group_frac(~familiar),
        }
    out["cat_size_tercile_edges"] = [float(size_q[0]), float(size_q[1])]
    out["hhi_tercile_edges"] = [float(hhi_q[0]), float(hhi_q[1])]
    return out


def user_macro_rank_le_k(
    ranks: Dict[str, np.ndarray],
    snapshot: EvaluationSnapshot,
    cohort_name: str,
    K: int,
    which: str = "global",
) -> Dict[str, float]:
    """Macro mean of per-user fraction of targets with rank <= K (distinct from target-weighted)."""
    cohort = snapshot.cohorts[cohort_name]
    r = ranks["r_global"] if which == "global" else ranks["r_within_cat"]
    vals = []
    for ui in range(cohort.user_indices.size):
        a = int(cohort.target_indptr[ui])
        b = int(cohort.target_indptr[ui + 1])
        if a == b:
            continue
        vals.append(float(np.mean(r[a:b] <= K)))
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "macro_mean_frac_rank_le_K": float(arr.mean()) if arr.size else 0.0,
        "target_weighted_frac_rank_le_K": float(np.mean(r <= K)),
        "n_users": int(arr.size),
        "n_targets": int(r.size),
        "K": int(K),
        "which": which,
    }
