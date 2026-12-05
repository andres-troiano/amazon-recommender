#!/usr/bin/env python3
"""Stage A: Train-internal horizon characterization + Validation contextual cohort."""

from __future__ import annotations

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

from typing import Any, Dict, List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from context_ops import (
    build_user_day_bags,
    load_history_interactions,
    load_l2_categories,
    load_train_maps,
    map_val_users_with_ids,
    popularity_tiers_from_hist_pos,
    select_first_eligible_anchors,
    summarize_distribution,
    load_hist_pos_counts,
)
from lib import (
    DAY_SECONDS,
    HORIZON_COMPARISON_DAYS,
    PRIMARY_HORIZON_DAYS,
    RESULTS_DIR,
    TRAIN_CUTOFF_UNIX,
    VAL_END_UNIX,
    VAL_PARQUET,
    guard_blocked_count,
    install_read_guard,
    last_complete_anchor_unix,
    peak_rss_bytes,
    write_json,
)


def _horizon_stats_for_bags(
    bag_user: np.ndarray,
    bag_day: np.ndarray,
    bag_starts: np.ndarray,
    bag_ends: np.ndarray,
    i_s: np.ndarray,
    r_s: np.ndarray,
    item_cat: np.ndarray,
    complete_mask: np.ndarray,
    horizon_days: int,
) -> Dict[str, Any]:
    """Characterize contexts with complete observation windows for a horizon."""
    n_bags = len(bag_user)
    # user bag ranges
    u_change = np.empty(n_bags, dtype=bool)
    u_change[0] = True
    u_change[1:] = bag_user[1:] != bag_user[:-1]
    user_starts = np.flatnonzero(u_change)
    user_ends = np.empty_like(user_starts)
    user_ends[:-1] = user_starts[1:]
    user_ends[-1] = n_bags

    rows = []
    for us, ue in zip(user_starts.tolist(), user_ends.tolist()):
        seen: set = set()
        # previous active day for gap
        prev_day = None
        for b in range(us, ue):
            a, e = int(bag_starts[b]), int(bag_ends[b])
            items = i_s[a:e]
            ratings = r_s[a:e]
            day = int(bag_day[b])
            bag_size = int(e - a)
            hist_before = len(seen)
            gap = None if prev_day is None else (day - prev_day) // DAY_SECONDS
            for it in items.tolist():
                seen.add(int(it))
            if not bool(complete_mask[b]):
                prev_day = day
                continue
            hi = day + int(horizon_days) * DAY_SECONDS
            n_fut = 0
            n_fut_pos = 0
            elig = []
            elig_days = []
            first_pos_delay = None
            ctx_cats = set(int(item_cat[int(it)]) for it in items.tolist())
            for bj in range(b + 1, ue):
                d2 = int(bag_day[bj])
                if d2 > hi:
                    break
                a2, e2 = int(bag_starts[bj]), int(bag_ends[bj])
                for it, rt in zip(i_s[a2:e2].tolist(), r_s[a2:e2].tolist()):
                    n_fut += 1
                    if rt >= 4.0:
                        n_fut_pos += 1
                        delay = (d2 - day) // DAY_SECONDS
                        if first_pos_delay is None:
                            first_pos_delay = delay
                        it = int(it)
                        if it not in seen:
                            elig.append(it)
                            elig_days.append(d2)
            tgt_cats = [int(item_cat[it]) for it in elig]
            novel = sum(1 for c in tgt_cats if c not in ctx_cats)
            familiar = len(tgt_cats) - novel
            same_cat = sum(
                1 for it in elig if int(item_cat[it]) in ctx_cats
            )
            rows.append(
                {
                    "bag_size": bag_size,
                    "hist_before": hist_before,
                    "gap_days": gap,
                    "n_future_reviews": n_fut,
                    "n_future_pos": n_fut_pos,
                    "n_elig_targets": len(elig),
                    "has_future": n_fut > 0,
                    "has_future_pos": n_fut_pos > 0,
                    "has_elig": len(elig) > 0,
                    "first_pos_delay": first_pos_delay,
                    "novel_cat_targets": novel,
                    "familiar_cat_targets": familiar,
                    "same_ctx_cat_targets": same_cat,
                    "user": int(bag_user[b]),
                }
            )
            prev_day = day

    if not rows:
        return {"n_contexts": 0}

    bag_size = np.asarray([r["bag_size"] for r in rows], dtype=np.float64)
    hist = np.asarray([r["hist_before"] for r in rows], dtype=np.float64)
    gaps = np.asarray([r["gap_days"] for r in rows if r["gap_days"] is not None], dtype=np.float64)
    n_elig = np.asarray([r["n_elig_targets"] for r in rows], dtype=np.float64)
    delays = np.asarray(
        [r["first_pos_delay"] for r in rows if r["first_pos_delay"] is not None], dtype=np.float64
    )
    users = np.unique([r["user"] for r in rows])
    n_ctx = len(rows)
    n_with_elig = sum(1 for r in rows if r["has_elig"])
    total_targets = int(n_elig.sum())
    novel = sum(r["novel_cat_targets"] for r in rows)
    familiar = sum(r["familiar_cat_targets"] for r in rows)
    same_c = sum(r["same_ctx_cat_targets"] for r in rows)

    return {
        "horizon_days": int(horizon_days),
        "n_contexts": n_ctx,
        "n_distinct_users": int(users.size),
        "frac_followed_by_any_review": float(np.mean([r["has_future"] for r in rows])),
        "frac_followed_by_positive_review": float(np.mean([r["has_future_pos"] for r in rows])),
        "frac_followed_by_eligible_positive_target": float(np.mean([r["has_elig"] for r in rows])),
        "n_contexts_with_eligible_targets": n_with_elig,
        "n_eligible_targets": total_targets,
        "targets_per_context_mean": float(n_elig.mean()),
        "targets_per_context_among_positive_mean": float(n_elig[n_elig > 0].mean())
        if n_with_elig
        else None,
        "time_to_first_subsequent_positive_days": summarize_distribution("delay", delays),
        "context_bag_size": summarize_distribution("bag_size", bag_size),
        "historical_activity_before_anchor": summarize_distribution("hist", hist),
        "historical_gap_days_preceding_anchor": summarize_distribution("gap", gaps),
        "category_recurrence": {
            "eligible_targets_in_context_categories": int(same_c),
            "share_of_eligible_targets": float(same_c / total_targets) if total_targets else None,
        },
        "cross_category_novelty": {
            "eligible_targets_novel_vs_context_categories": int(novel),
            "eligible_targets_familiar_vs_context_categories": int(familiar),
            "novel_share": float(novel / total_targets) if total_targets else None,
        },
        "multi_item_context_share": float(np.mean(bag_size >= 2)),
    }


def build_validation_cohort(
    item_cat: np.ndarray,
    hist_pos: np.ndarray,
    num_train_users: int,
    num_items: int,
    user_to_idx: Dict[str, int],
    item_to_idx: Dict[str, int],
    train_u: np.ndarray,
    train_i: np.ndarray,
    train_r: np.ndarray,
    train_d: np.ndarray,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Select Validation anchors and build conditional ranking cohort artifacts."""
    val_df = pq.read_table(
        VAL_PARQUET, columns=["user_id", "item_id", "rating", "unix_timestamp"]
    ).to_pandas()
    user_ids = val_df["user_id"].tolist()
    dense_u, train_user_idx, anon = map_val_users_with_ids(user_ids, user_to_idx, num_train_users)
    item_ids = val_df["item_id"].tolist()
    item_idx = np.full(len(item_ids), -1, dtype=np.int32)
    item_known = np.zeros(len(item_ids), dtype=bool)
    for k, iid in enumerate(item_ids):
        ii = item_to_idx.get(iid)
        if ii is not None:
            item_idx[k] = ii
            item_known[k] = True
    rating = val_df["rating"].to_numpy(dtype=np.float64)
    day = val_df["unix_timestamp"].to_numpy(dtype=np.int64)
    day = day - (day % DAY_SECONDS)

    # Build Val bags
    order = np.lexsort((day, dense_u))
    u_s = dense_u[order]
    i_s = item_idx[order]
    r_s = rating[order]
    d_s = day[order]
    kin_s = item_known[order]
    tu_s = train_user_idx[order]

    n = len(u_s)
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = (u_s[1:] != u_s[:-1]) | (d_s[1:] != d_s[:-1])
    starts = np.flatnonzero(change)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    bag_user = u_s[starts]
    bag_day = d_s[starts]
    bag_train_u = tu_s[starts]
    n_bags = len(starts)

    users_active = int(np.unique(bag_user).size)
    selected = select_first_eligible_anchors(
        bag_user, bag_day, TRAIN_CUTOFF_UNIX, VAL_END_UNIX, PRIMARY_HORIZON_DAYS
    )
    last_ok = last_complete_anchor_unix(VAL_END_UNIX, PRIMARY_HORIZON_DAYS)

    # Precompute Train seen sets per train user (all Train items)
    train_seen: Dict[int, set] = {}
    for uu, ii in zip(train_u.tolist(), train_i.tolist()):
        train_seen.setdefault(int(uu), set()).add(int(ii))

    # For each selected bag, build context record
    # Also need Val history before/on anchor for each user
    # Index bags by user
    u_change = np.empty(n_bags, dtype=bool)
    u_change[0] = True
    u_change[1:] = bag_user[1:] != bag_user[:-1]
    user_bag_starts = np.flatnonzero(u_change)
    user_bag_ends = np.empty_like(user_bag_starts)
    user_bag_ends[:-1] = user_bag_starts[1:]
    user_bag_ends[-1] = n_bags
    # map dense user -> (us, ue)
    user_range = {}
    for us, ue in zip(user_bag_starts.tolist(), user_bag_ends.tolist()):
        user_range[int(bag_user[us])] = (us, ue)

    pop_tier = popularity_tiers_from_hist_pos(hist_pos)

    records = []
    for b in selected.tolist():
        u = int(bag_user[b])
        t_u = int(bag_train_u[b])
        day_b = int(bag_day[b])
        a, e = int(starts[b]), int(ends[b])
        ctx_items = i_s[a:e].copy()
        ctx_ratings = r_s[a:e].copy()
        ctx_known = kin_s[a:e].copy()
        us, ue = user_range[u]

        # seen through t: train history + val bags up to and including this bag
        seen = set(train_seen.get(t_u, set())) if t_u >= 0 else set()
        prev_day = None
        for bb in range(us, b + 1):
            aa, ee = int(starts[bb]), int(ends[bb])
            for it, kn in zip(i_s[aa:ee].tolist(), kin_s[aa:ee].tolist()):
                if kn and it >= 0:
                    seen.add(int(it))
            if bb < b:
                prev_day = int(bag_day[bb])
        # immediately preceding active date gap
        if b > us:
            prev_day = int(bag_day[b - 1])
            gap = (day_b - prev_day) // DAY_SECONDS
        else:
            # gap from last Train activity if known
            gap = None
            if t_u >= 0:
                # last train day for user
                mask_u = train_u == t_u
                if np.any(mask_u):
                    last_tr = int(train_d[mask_u].max())
                    gap = (day_b - last_tr) // DAY_SECONDS

        hi = day_b + PRIMARY_HORIZON_DAYS * DAY_SECONDS
        n_fut = 0
        n_fut_pos = 0
        elig = []
        elig_days = []
        excluded_unknown = 0
        for bj in range(b + 1, ue):
            d2 = int(bag_day[bj])
            if d2 > hi:
                break
            aa, ee = int(starts[bj]), int(ends[bj])
            for it, rt, kn in zip(i_s[aa:ee].tolist(), r_s[aa:ee].tolist(), kin_s[aa:ee].tolist()):
                n_fut += 1
                if rt >= 4.0:
                    n_fut_pos += 1
                    if not kn or it < 0:
                        excluded_unknown += 1
                        continue
                    it = int(it)
                    if it in seen:
                        continue
                    elig.append(it)
                    elig_days.append(d2)

        ctx_cats = [int(item_cat[int(it)]) for it, kn in zip(ctx_items.tolist(), ctx_known.tolist()) if kn]
        tgt_cats = [int(item_cat[it]) for it in elig]
        familiar_hist_cats = set()
        # historical categories through t from seen items
        for it in seen:
            familiar_hist_cats.add(int(item_cat[it]))
        novel_vs_hist = sum(1 for c in tgt_cats if c not in familiar_hist_cats)
        novel_vs_ctx = sum(1 for c in tgt_cats if c not in set(ctx_cats))

        pos_ctx = int(np.sum(ctx_ratings >= 4.0))
        nonpos_ctx = int(np.sum(ctx_ratings < 4.0))
        if pos_ctx > 0 and nonpos_ctx > 0:
            bag_rating_type = "mixed"
        elif pos_ctx > 0:
            bag_rating_type = "positive_only"
        else:
            bag_rating_type = "nonpositive_only"

        records.append(
            {
                "dense_user": u,
                "train_user_idx": t_u,
                "is_known_user": t_u >= 0,
                "anchor_day": day_b,
                "bag_size": int(e - a),
                "n_context_known": int(ctx_known.sum()),
                "n_context_unknown": int((~ctx_known).sum()),
                "context_items": ctx_items.tolist(),
                "context_ratings": ctx_ratings.tolist(),
                "context_known": ctx_known.tolist(),
                "n_seen_through_t": len(seen),
                "seen_items": sorted(seen),
                "gap_days": gap,
                "n_future_reviews": n_fut,
                "n_future_pos": n_fut_pos,
                "n_elig_targets": len(elig),
                "elig_targets": elig,
                "elig_days": elig_days,
                "excluded_future_pos_unknown": excluded_unknown,
                "bag_rating_type": bag_rating_type,
                "hist_activity_through_t": len(seen),
                "target_pop_tiers": [int(pop_tier[it]) for it in elig],
                "novel_target_cats_vs_history": novel_vs_hist,
                "novel_target_cats_vs_context": novel_vs_ctx,
                "context_cats": ctx_cats,
                "target_cats": tgt_cats,
                "unsupported_context": int(ctx_known.sum()) == 0,
            }
        )

    n_selected = len(records)
    n_fut_rev = sum(1 for r in records if r["n_future_reviews"] > 0)
    n_fut_pos = sum(1 for r in records if r["n_future_pos"] > 0)
    n_elig = sum(1 for r in records if r["n_elig_targets"] > 0)
    ranking = [r for r in records if r["n_elig_targets"] > 0]

    funnel = {
        "users_active_during_validation": users_active,
        "users_with_valid_full_horizon_context": n_selected,
        "selected_first_eligible_anchors": n_selected,
        "last_eligible_anchor_unix": int(last_ok),
        "contexts_followed_by_future_reviews": n_fut_rev,
        "contexts_followed_by_positive_reviews": n_fut_pos,
        "contexts_with_at_least_one_eligible_positive_target": n_elig,
        "conditional_ranking_cohort_size": n_elig,
    }

    def _summ(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not rows:
            return {"n": 0}
        bag_sizes = np.asarray([r["bag_size"] for r in rows], dtype=np.float64)
        gaps = np.asarray([r["gap_days"] for r in rows if r["gap_days"] is not None], dtype=np.float64)
        hist = np.asarray([r["hist_activity_through_t"] for r in rows], dtype=np.float64)
        n_tgt = np.asarray([r["n_elig_targets"] for r in rows], dtype=np.float64)
        known_u = sum(1 for r in rows if r["is_known_user"])
        ctx_unknown = sum(r["n_context_unknown"] for r in rows)
        ctx_known = sum(r["n_context_known"] for r in rows)
        rating_types = {
            k: sum(1 for r in rows if r["bag_rating_type"] == k)
            for k in ("positive_only", "mixed", "nonpositive_only")
        }
        tiers = [t for r in rows for t in r["target_pop_tiers"]]
        tier_counts = {
            "head": tiers.count(0),
            "mid_tail": tiers.count(1),
            "tail": tiers.count(2),
        }
        return {
            "n": len(rows),
            "unique_users": len({r["dense_user"] for r in rows}),
            "known_users": known_u,
            "new_users": len(rows) - known_u,
            "context_products_known": ctx_known,
            "context_products_unknown": ctx_unknown,
            "eligible_target_products": int(sum(r["n_elig_targets"] for r in rows)),
            "unique_eligible_target_products": len({t for r in rows for t in r["elig_targets"]}),
            "bag_size": summarize_distribution("bag_size", bag_sizes),
            "single_item_context_share": float(np.mean(bag_sizes == 1)),
            "multi_item_context_share": float(np.mean(bag_sizes >= 2)),
            "gap_days": summarize_distribution("gap", gaps),
            "historical_activity_through_t": summarize_distribution("hist", hist),
            "targets_per_context": summarize_distribution("targets", n_tgt),
            "bag_rating_types": rating_types,
            "target_popularity_tiers": tier_counts,
            "novel_vs_history_target_cats": int(sum(r["novel_target_cats_vs_history"] for r in rows)),
            "novel_vs_context_target_cats": int(sum(r["novel_target_cats_vs_context"] for r in rows)),
            "unsupported_contexts_all_unknown_products": sum(1 for r in rows if r["unsupported_context"]),
            "mean_candidate_catalog_after_mask": float(
                np.mean([num_items - r["n_seen_through_t"] for r in rows])
            ),
        }

    characterization = {
        "all_selected_anchors": _summ(records),
        "conditional_ranking_cohort": _summ(ranking),
        "funnel": funnel,
    }

    # Persist ranking cohort compactly
    artifact = {
        "records": ranking,
        "all_selected_n": n_selected,
        "num_items": num_items,
        "num_train_users": num_train_users,
        "horizon_days": PRIMARY_HORIZON_DAYS,
        "anon_new_users": len(anon),
    }
    return characterization, artifact


def main() -> None:
    t0 = time.time()
    install_read_guard()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    user_to_idx, item_to_idx, user_ids, item_ids = load_train_maps()
    num_users = len(user_ids)
    num_items = len(item_ids)
    item_cat, cat_labels = load_l2_categories(num_items)
    hist_pos = load_hist_pos_counts(num_items)
    train_u, train_i, train_r, train_d = load_history_interactions()

    bags = build_user_day_bags(train_u, train_i, train_r, train_d)
    # Common-anchor population: complete 90-day windows
    last_ok_90 = last_complete_anchor_unix(TRAIN_CUTOFF_UNIX, 90)
    complete_90 = bags["bag_day"] <= last_ok_90

    horizon_common = {}
    for H in HORIZON_COMPARISON_DAYS:
        # On common anchors (complete 90d), evaluate each horizon's outcomes
        horizon_common[str(H)] = _horizon_stats_for_bags(
            bags["bag_user"],
            bags["bag_day"],
            bags["bag_starts"],
            bags["bag_ends"],
            bags["i_s"],
            bags["r_s"],
            item_cat,
            complete_90,
            H,
        )

    # Broader horizon-specific populations
    horizon_specific = {}
    for H in HORIZON_COMPARISON_DAYS:
        last_ok = last_complete_anchor_unix(TRAIN_CUTOFF_UNIX, H)
        complete = bags["bag_day"] <= last_ok
        horizon_specific[str(H)] = _horizon_stats_for_bags(
            bags["bag_user"],
            bags["bag_day"],
            bags["bag_starts"],
            bags["bag_ends"],
            bags["i_s"],
            bags["r_s"],
            item_cat,
            complete,
            H,
        )

    characterization, artifact = build_validation_cohort(
        item_cat,
        hist_pos,
        num_users,
        num_items,
        user_to_idx,
        item_to_idx,
        train_u,
        train_i,
        train_r,
        train_d,
    )

    # Save cohort artifact as parquet-friendly flattened table + sidecar json
    rows = []
    for r in artifact["records"]:
        rows.append(
            {
                "dense_user": r["dense_user"],
                "train_user_idx": r["train_user_idx"],
                "is_known_user": r["is_known_user"],
                "anchor_day": r["anchor_day"],
                "bag_size": r["bag_size"],
                "n_context_known": r["n_context_known"],
                "n_context_unknown": r["n_context_unknown"],
                "n_seen_through_t": r["n_seen_through_t"],
                "gap_days": r["gap_days"],
                "n_future_reviews": r["n_future_reviews"],
                "n_future_pos": r["n_future_pos"],
                "n_elig_targets": r["n_elig_targets"],
                "excluded_future_pos_unknown": r["excluded_future_pos_unknown"],
                "bag_rating_type": r["bag_rating_type"],
                "unsupported_context": r["unsupported_context"],
                "context_items_json": str(r["context_items"]),
                "context_ratings_json": str(r["context_ratings"]),
                "context_known_json": str(r["context_known"]),
                "seen_items_json": str(r["seen_items"]),
                "elig_targets_json": str(r["elig_targets"]),
                "elig_days_json": str(r["elig_days"]),
                "context_cats_json": str(r["context_cats"]),
                "target_cats_json": str(r["target_cats"]),
                "target_pop_tiers_json": str(r["target_pop_tiers"]),
                "novel_target_cats_vs_history": r["novel_target_cats_vs_history"],
                "novel_target_cats_vs_context": r["novel_target_cats_vs_context"],
            }
        )
    if rows:
        pq.write_table(pa.Table.from_pylist(rows), RESULTS_DIR / "validation_ranking_cohort.parquet")
    # Full artifact with lists for downstream stages
    np.savez_compressed(
        RESULTS_DIR / "validation_ranking_cohort_arrays.npz",
        allow_pickle=True,
        records=np.array(artifact["records"], dtype=object),
        num_items=num_items,
        num_train_users=num_users,
    )

    out = {
        "stage": "A",
        "runtime_sec": time.time() - t0,
        "peak_rss_bytes": peak_rss_bytes(),
        "guard_blocked_count": guard_blocked_count(),
        "train_internal_horizon_common_anchor_90d_complete": horizon_common,
        "train_internal_horizon_specific_populations": horizon_specific,
        "validation_cohort": characterization,
        "population_sufficient": characterization["funnel"]["conditional_ranking_cohort_size"] >= 500,
    }
    write_json(RESULTS_DIR / "stage_a_horizon_cohort.json", out)
    print(
        json_summary := {
            "common_30d_contexts": horizon_common["30"]["n_contexts"],
            "val_funnel": characterization["funnel"],
            "runtime_sec": out["runtime_sec"],
            "rss_gb": out["peak_rss_bytes"] / (1024**3),
        }
    )
    import json as _json

    print(_json.dumps(json_summary, indent=2))


if __name__ == "__main__":
    main()
