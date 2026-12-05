#!/usr/bin/env python3
"""Shuffled-profile ablation + ranking-behavior diagnostics for the selected config."""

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

from typing import Any, Dict, List, Tuple

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from data_ops import (
    build_user_category_profiles,
    compute_demand_scores,
    load_dev_snapshot,
    load_l2_categories,
    per_user_hits_at_k,
    per_user_ndcg10,
    topk_overlap_stats,
)
from lib import (
    DECL_DIR,
    RESULTS_DIR,
    derangement_within_strata,
    guard_blocked_count,
    install_read_guard,
    paired_bootstrap_ci,
    peak_rss_bytes,
    quantiles,
    write_json,
)
from ranker import category_affinity, category_demand_prior, damped_multipliers, rank_damped_category_affinity
from src.evaluation.metrics import evaluate_ranking
from src.evaluation.snapshots import ACTIVITY_BINS, POP_TIER_ORDER


def _build_shuffled_profiles(
    n_uc: np.ndarray,
    recipient_user_indices: np.ndarray,
    activity_bins: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Permute normalized category profiles within activity strata; retain recipient n_u.

    n'_uc = n_u * q_v(c) for donor v. Fractional counts allowed.
    Empty applicable profiles stay empty. Singleton strata: identity with documentation.
    """
    n_users, n_cats = n_uc.shape
    out = n_uc.copy()
    info: Dict[str, Any] = {"seed": int(seed), "strata": {}, "singleton_identity": [], "empty_recipients": 0}

    # Only permute among recipients with non-empty profiles; empty stay empty
    n_u_all = n_uc.sum(axis=1)
    recip_n_u = n_u_all[recipient_user_indices]
    nonempty_mask = recip_n_u > 0.0
    info["empty_recipients"] = int((~nonempty_mask).sum())

    # Process each activity stratum among recipients
    for b in sorted(set(activity_bins.tolist())):
        rows_local = np.flatnonzero(activity_bins == b)
        # Among these, only nonempty
        nonempty_local = rows_local[nonempty_mask[rows_local]]
        m = nonempty_local.size
        if m == 0:
            info["strata"][b] = {"size_nonempty": 0, "action": "none"}
            continue
        if m == 1:
            # Singleton: keep identity; document
            info["singleton_identity"].append(
                {"activity_bin": b, "recipient_row": int(nonempty_local[0])}
            )
            info["strata"][b] = {"size_nonempty": 1, "action": "identity"}
            continue
        # Build derangement on local nonempty rows
        strata_arr = np.array([b] * m, dtype=object)
        # derangement_within_strata needs distinct indices 0..m-1 with same stratum label
        perm_local, pinfo = derangement_within_strata(strata_arr, seed + hash(b) % 10_000)
        info["strata"][b] = {"size_nonempty": m, "action": "derangement", "perm_info": pinfo}

        donor_rows = nonempty_local[perm_local]
        for r_i, d_i in zip(nonempty_local.tolist(), donor_rows.tolist()):
            u_r = int(recipient_user_indices[r_i])
            u_d = int(recipient_user_indices[d_i])
            n_u = float(n_u_all[u_r])
            donor_counts = n_uc[u_d]
            donor_sum = float(donor_counts.sum())
            if donor_sum <= 0:
                raise RuntimeError("Donor selected with empty profile")
            q = donor_counts / donor_sum
            out[u_r] = n_u * q

    # Recipients with empty profiles: leave zeros
    return out, info


def _affinity_diagnostics(
    n_uc: np.ndarray,
    p0: np.ndarray,
    kappa: float,
    betas: List[float],
    user_indices: np.ndarray,
    activity_bins: np.ndarray,
    rec_items: np.ndarray,
    item_cat: np.ndarray,
    D_c: np.ndarray,
) -> Dict[str, Any]:
    # Sample user-category pairs from recipients with n_u > 0
    n_u = n_uc.sum(axis=1)
    active_u = user_indices[n_u[user_indices] > 0]
    # Cap for memory: up to 20k users
    rng = np.random.default_rng(42)
    if active_u.size > 20000:
        active_u = rng.choice(active_u, size=20000, replace=False)

    _, A = category_affinity(n_uc[active_u], p0, kappa)
    finite = np.isfinite(A)
    A_flat = A[finite]
    # Rare categories: bottom 20% by p0 among p0>0
    pos_p0 = p0 > 0
    rare_thresh = np.quantile(p0[pos_p0], 0.2)
    rare_mask = (p0 <= rare_thresh) & pos_p0
    common_mask = (p0 >= np.quantile(p0[pos_p0], 0.8)) & pos_p0

    out: Dict[str, Any] = {
        "n_users_sampled": int(active_u.size),
        "raw_affinity": quantiles(A_flat),
        "raw_affinity_rare_categories": quantiles(A[:, rare_mask][np.isfinite(A[:, rare_mask])]),
        "raw_affinity_common_categories": quantiles(A[:, common_mask][np.isfinite(A[:, common_mask])]),
        "by_beta": {},
        "by_activity": {},
    }

    # Activity-bin affinity means (raw)
    # Map active_u back to activity via a dict from full cohort — approximate using hist bins
    for beta in betas:
        M = damped_multipliers(A, beta)
        M_flat = M[np.isfinite(M)]
        out["by_beta"][str(beta)] = {
            "multiplier": quantiles(M_flat),
            "share_gt_1": float(np.mean(M_flat > 1.0)),
            "share_gt_2": float(np.mean(M_flat > 2.0)),
            "share_gt_5": float(np.mean(M_flat > 5.0)),
            "max": float(M_flat.max()) if M_flat.size else None,
        }

    # Multipliers on actual recommended slots (Rule B Top-10)
    slot_stats = {}
    for beta in betas:
        # Recompute A for all Rule B users with profile — use recipient rows from rec_items shape
        # Here rec_items is for selected beta only; still report selected beta multipliers on slots
        pass

    # Recommended-slot multipliers for the selected beta (last in list used by caller)
    return out


def _recommended_slot_multipliers(
    n_uc: np.ndarray,
    p0: np.ndarray,
    kappa: float,
    beta: float,
    user_indices: np.ndarray,
    items: np.ndarray,
    item_cat: np.ndarray,
    k: int = 10,
) -> Dict[str, Any]:
    n_u = n_uc.sum(axis=1)
    vals = []
    for r, u in enumerate(user_indices.tolist()):
        if u < 0 or n_u[u] <= 0:
            continue
        _, A = category_affinity(n_uc[u], p0, kappa)
        M = damped_multipliers(A, beta)
        for i in items[r, :k].tolist():
            if i < 0:
                continue
            c = int(item_cat[i])
            if np.isfinite(M[c]):
                vals.append(float(M[c]))
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n_slots": int(arr.size),
        "multiplier": quantiles(arr),
        "share_gt_1": float(np.mean(arr > 1.0)) if arr.size else None,
        "share_gt_2": float(np.mean(arr > 2.0)) if arr.size else None,
    }


def _gained_lost_hits(
    snapshot,
    recs_model,
    recs_base,
    item_cat: np.ndarray,
    n_uc: np.ndarray,
    k: int = 10,
) -> Dict[str, Any]:
    cohort = snapshot.cohorts[recs_model.cohort_name]
    hits_m = per_user_hits_at_k(snapshot, recs_model, k)
    hits_b = per_user_hits_at_k(snapshot, recs_base, k)
    items_m = recs_model.items[:, :k]
    items_b = recs_base.items[:, :k]

    # Per-user target sets
    both = 0
    only_m = 0
    only_b = 0
    shared_rank_deltas = []
    gained_by_activity = {b: {"gained": 0, "lost": 0} for b in ACTIVITY_BINS}
    gained_by_tier = {t: {"gained": 0, "lost": 0} for t in POP_TIER_ORDER}
    gained_in_profile = {"in_profile": 0, "not_in_profile": 0}
    lost_in_profile = {"in_profile": 0, "not_in_profile": 0}
    target_count_bins = {"1": {"gained": 0, "lost": 0}, "2-3": {"gained": 0, "lost": 0}, "4+": {"gained": 0, "lost": 0}}

    tier_ids = snapshot.history.item_pop_tier_ids
    tier_name = {0: "head", 1: "mid_tail", 2: "tail"}
    n_u = n_uc.sum(axis=1)

    for r in range(cohort.user_indices.size):
        u = int(cohort.user_indices[r])
        start = int(cohort.target_indptr[r])
        end = int(cohort.target_indptr[r + 1])
        targets = cohort.target_item_indices[start:end]
        tset = set(int(x) for x in targets.tolist())
        set_m = set(int(x) for x in items_m[r].tolist() if x >= 0) & tset
        set_b = set(int(x) for x in items_b[r].tolist() if x >= 0) & tset
        both += len(set_m & set_b)
        only_m += len(set_m - set_b)
        only_b += len(set_b - set_m)

        # Rank changes for shared hits
        pos_m = {int(items_m[r, j]): j for j in range(k) if items_m[r, j] >= 0}
        pos_b = {int(items_b[r, j]): j for j in range(k) if items_b[r, j] >= 0}
        for t in set_m & set_b:
            shared_rank_deltas.append(pos_b[t] - pos_m[t])  # positive => improved (lower rank index)

        n_targets = end - start
        tc_key = "1" if n_targets == 1 else ("2-3" if n_targets <= 3 else "4+")
        ab = cohort.activity_bins[r]

        for t in set_m - set_b:
            gained_by_activity[ab]["gained"] += 1
            gained_by_tier[tier_name[int(tier_ids[t])]]["gained"] += 1
            target_count_bins[tc_key]["gained"] += 1
            c = int(item_cat[t])
            in_prof = u >= 0 and n_uc[u, c] > 0
            gained_in_profile["in_profile" if in_prof else "not_in_profile"] += 1
        for t in set_b - set_m:
            gained_by_activity[ab]["lost"] += 1
            gained_by_tier[tier_name[int(tier_ids[t])]]["lost"] += 1
            target_count_bins[tc_key]["lost"] += 1
            c = int(item_cat[t])
            in_prof = u >= 0 and n_uc[u, c] > 0
            lost_in_profile["in_profile" if in_prof else "not_in_profile"] += 1

    ndcg_m = per_user_ndcg10(snapshot, recs_model)
    ndcg_b = per_user_ndcg10(snapshot, recs_base)
    d = ndcg_m - ndcg_b

    # New hits vs rank improvements among users who improve
    improve_mask = d > 0
    new_hit_improve = 0
    rank_only_improve = 0
    for r in np.flatnonzero(improve_mask):
        start = int(cohort.target_indptr[r])
        end = int(cohort.target_indptr[r + 1])
        tset = set(int(x) for x in cohort.target_item_indices[start:end].tolist())
        set_m = set(int(x) for x in items_m[r].tolist() if x >= 0) & tset
        set_b = set(int(x) for x in items_b[r].tolist() if x >= 0) & tset
        if len(set_m - set_b) > 0:
            new_hit_improve += 1
        elif len(set_m & set_b) > 0:
            rank_only_improve += 1

    return {
        "targets_retrieved_both": int(both),
        "targets_retrieved_only_model": int(only_m),
        "targets_retrieved_only_baseline": int(only_b),
        "net_hit_targets": int(only_m - only_b),
        "shared_hit_mean_rank_improvement": float(np.mean(shared_rank_deltas)) if shared_rank_deltas else None,
        "shared_hit_median_rank_improvement": float(np.median(shared_rank_deltas)) if shared_rank_deltas else None,
        "ndcg_movement": {
            "improved": int((d > 0).sum()),
            "worsened": int((d < 0).sum()),
            "unchanged": int((d == 0).sum()),
            "share_improved": float((d > 0).mean()),
            "share_worsened": float((d < 0).mean()),
            "share_unchanged": float((d == 0).mean()),
        },
        "improvers_with_new_hits": int(new_hit_improve),
        "improvers_rank_only": int(rank_only_improve),
        "gained_lost_by_activity": gained_by_activity,
        "gained_lost_by_pop_tier": gained_by_tier,
        "gained_by_profile_familiarity": gained_in_profile,
        "lost_by_profile_familiarity": lost_in_profile,
        "gained_lost_by_target_count": target_count_bins,
        "mean_hits_model": float(hits_m.sum(axis=1).mean()),
        "mean_hits_baseline": float(hits_b.sum(axis=1).mean()),
    }


def _category_translation(
    snapshot,
    recs_model,
    recs_base,
    item_cat: np.ndarray,
    n_uc: np.ndarray,
    D_i: np.ndarray,
    D_c: np.ndarray,
    k: int = 10,
) -> Dict[str, Any]:
    cohort = snapshot.cohorts[recs_model.cohort_name]
    items_m = recs_model.items[:, :k]
    items_b = recs_base.items[:, :k]
    cat_size = np.bincount(item_cat, minlength=D_c.size)
    # Within-category demand HHI
    hhi = np.zeros(D_c.size, dtype=np.float64)
    for c in range(D_c.size):
        if D_c[c] <= 0:
            continue
        mask = item_cat == c
        shares = D_i[mask] / D_c[c]
        hhi[c] = float((shares ** 2).sum())

    gained_cats = []
    lost_cats = []
    for r in range(cohort.user_indices.size):
        u = int(cohort.user_indices[r])
        start = int(cohort.target_indptr[r])
        end = int(cohort.target_indptr[r + 1])
        tset = set(int(x) for x in cohort.target_item_indices[start:end].tolist())
        set_m = set(int(x) for x in items_m[r].tolist() if x >= 0) & tset
        set_b = set(int(x) for x in items_b[r].tolist() if x >= 0) & tset
        for t in set_m - set_b:
            c = int(item_cat[t])
            gained_cats.append(
                {
                    "cat": c,
                    "cat_size": int(cat_size[c]),
                    "cat_demand": float(D_c[c]),
                    "within_hhi": float(hhi[c]),
                    "user_familiar": bool(u >= 0 and n_uc[u, c] > 0),
                }
            )
        for t in set_b - set_m:
            c = int(item_cat[t])
            lost_cats.append(
                {
                    "cat": c,
                    "cat_size": int(cat_size[c]),
                    "cat_demand": float(D_c[c]),
                    "within_hhi": float(hhi[c]),
                    "user_familiar": bool(u >= 0 and n_uc[u, c] > 0),
                }
            )

    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not rows:
            return {"n": 0}
        sizes = np.array([r["cat_size"] for r in rows], dtype=np.float64)
        dem = np.array([r["cat_demand"] for r in rows], dtype=np.float64)
        hh = np.array([r["within_hhi"] for r in rows], dtype=np.float64)
        fam = np.array([r["user_familiar"] for r in rows], dtype=bool)
        return {
            "n": len(rows),
            "median_cat_size": float(np.median(sizes)),
            "median_cat_demand": float(np.median(dem)),
            "median_within_hhi": float(np.median(hh)),
            "familiar_share": float(fam.mean()),
            "mean_cat_size": float(sizes.mean()),
            "mean_cat_demand": float(dem.mean()),
        }

    return {
        "gained_hits": _agg(gained_cats),
        "lost_hits": _agg(lost_cats),
        "interpretation_hints": {
            "higher_hhi_means_more_concentrated_within_category_demand": True,
            "compare_gained_vs_lost_familiar_share_and_demand": True,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    install_read_guard()

    decl = json.loads((DECL_DIR / "experimental_declaration.json").read_text())
    bench = json.loads((RESULTS_DIR / "benchmark_results.json").read_text())
    selected = bench["selected_config"]
    cfg = next(c["config"] for c in bench["configurations"] if c["config"]["id"] == selected["id"])
    # Prefer full config from selected_config.json
    sel_full = json.loads((RESULTS_DIR / "selected_config.json").read_text())["full_config"]

    snapshot = load_dev_snapshot()
    hist = snapshot.history
    demands = compute_demand_scores(hist)
    hist_pos = demands["hist_pos_count"].astype(np.int64)
    item_cat, n_cats = load_l2_categories(hist)
    profiles = build_user_category_profiles(hist, item_cat, n_cats)

    dname = sel_full["demand"]
    prof = sel_full["profile"]
    kappa = float(sel_full["kappa"])
    beta = float(sel_full["beta"])
    D = demands[dname]
    n_uc = profiles[prof]
    D_c, p0, D_tot = category_demand_prior(D, item_cat, n_cats)

    rule_b = snapshot.cohorts["rule_b"]
    rule_a = snapshot.cohorts["rule_a"]
    boot_n = int(decl["bootstrap"]["n_replicates"])
    boot_seed = int(decl["bootstrap"]["seed"])

    # Load saved recs
    sel_npz = np.load(RESULTS_DIR / "selected_recs.npz", allow_pickle=True)
    ctrl_npz = np.load(RESULTS_DIR / "control_recs_matched.npz", allow_pickle=True)

    from src.evaluation.scoring import Recommendations, SOURCE_MODEL, SOURCE_PAD

    def _recs_from(items, eval_ids, user_idx, name, cohort_name):
        sources = np.where(items >= 0, SOURCE_MODEL, SOURCE_PAD).astype(np.int8)
        return Recommendations(
            snapshot_id=snapshot.snapshot_id,
            mapping_version=hist.mapping_version,
            cohort_name=cohort_name,
            model_name=name,
            k=items.shape[1],
            eval_user_ids=eval_ids,
            user_indices=user_idx,
            items=items,
            sources=sources,
        )

    recs_b = _recs_from(
        sel_npz["items_b"], sel_npz["eval_user_ids_b"], rule_b.user_indices, selected["id"], "rule_b"
    )
    # Fix eval ids type
    recs_b = _recs_from(
        sel_npz["items_b"],
        np.asarray(sel_npz["eval_user_ids_b"]),
        rule_b.user_indices,
        selected["id"],
        "rule_b",
    )
    base_b = _recs_from(
        ctrl_npz["items_b"],
        rule_b.eval_user_ids,
        rule_b.user_indices,
        f"standalone_{dname}",
        "rule_b",
    )
    orig_ndcg_b = per_user_ndcg10(snapshot, recs_b)
    base_ndcg_b = per_user_ndcg10(snapshot, base_b)

    # ---- Ablation: 3 shuffled realizations ----
    seeds = list(decl["ablation"]["seeds"])
    shuf_results = []
    shuf_ndcgs = []
    for s_i, seed in enumerate(seeds):
        n_uc_shuf, shuf_info = _build_shuffled_profiles(
            n_uc, rule_b.user_indices, rule_b.activity_bins, seed
        )
        # Zero out non-recipient users for safety (ranking only uses recipients)
        recs_shuf = rank_damped_category_affinity(
            hist, snapshot.snapshot_id, rule_b, f"{selected['id']}_shuf_{seed}",
            D, item_cat, n_cats, n_uc_shuf, kappa=kappa, beta=beta, k=20,
            hist_pos_count=hist_pos, batch_size=512,
        )
        ev = evaluate_ranking(snapshot, recs_shuf)
        nd = per_user_ndcg10(snapshot, recs_shuf)
        shuf_ndcgs.append(nd)
        shuf_results.append(
            {
                "seed": seed,
                "permutation_info": shuf_info,
                "rule_b": ev,
                "paired_original_vs_shuffled_ndcg10": paired_bootstrap_ci(
                    orig_ndcg_b, nd, boot_n, boot_seed + 900 + s_i
                ),
                "paired_shuffled_vs_standalone_ndcg10": paired_bootstrap_ci(
                    nd, base_ndcg_b, boot_n, boot_seed + 950 + s_i
                ),
            }
        )
        print(f"Shuffled seed={seed}: NDCG@10={ev['metrics']['ndcg_at_10']:.6f}")

    shuf_ndcg10_vals = [r["rule_b"]["metrics"]["ndcg_at_10"] for r in shuf_results]
    mean_shuf = float(np.mean(shuf_ndcg10_vals))
    # Mean shuffled per-user vector for aggregate paired comparison
    mean_shuf_ndcg = np.mean(np.stack(shuf_ndcgs, axis=0), axis=0)

    ablation = {
        "selected_config": sel_full,
        "original_ndcg10": float(orig_ndcg_b.mean()),
        "standalone_ndcg10": float(base_ndcg_b.mean()),
        "shuffled_realizations": shuf_results,
        "shuffled_ndcg10_mean": mean_shuf,
        "shuffled_ndcg10_range": [float(min(shuf_ndcg10_vals)), float(max(shuf_ndcg10_vals))],
        "paired_original_vs_mean_shuffled_ndcg10": paired_bootstrap_ci(
            orig_ndcg_b, mean_shuf_ndcg, boot_n, boot_seed + 999
        ),
        "paired_original_vs_standalone_ndcg10": paired_bootstrap_ci(
            orig_ndcg_b, base_ndcg_b, boot_n, boot_seed + 998
        ),
        "note": (
            "Gain over shuffled alone is not sufficient evidence; compare also to standalone demand. "
            "Intervals are exploratory, individual, unadjusted."
        ),
    }

    # ---- Affinity diagnostics ----
    aff = _affinity_diagnostics(
        n_uc, p0, kappa, [0.10, 0.25, 1.0], rule_b.user_indices, rule_b.activity_bins,
        recs_b.items, item_cat, D_c,
    )
    aff["recommended_slots_selected_beta"] = _recommended_slot_multipliers(
        n_uc, p0, kappa, beta, rule_b.user_indices, recs_b.items, item_cat, k=10
    )
    # Undamped Stage C style multipliers (beta=1) on same profiles/prior for comparison
    aff["recommended_slots_undamped_beta1"] = _recommended_slot_multipliers(
        n_uc, p0, kappa, 1.0, rule_b.user_indices, recs_b.items, item_cat, k=10
    )

    # ---- List change diagnostics ----
    overlap = topk_overlap_stats(recs_b.items, base_b.items, k=10)
    # Category composition of Top-10
    def _cat_share(items):
        cats = item_cat[items[:, :10][items[:, :10] >= 0]]
        bc = np.bincount(cats, minlength=n_cats).astype(np.float64)
        return (bc / bc.sum()).tolist()

    list_changes = {
        "vs_matched_standalone": overlap,
        "distinct_items_model": int(np.unique(recs_b.items[:, :10][recs_b.items[:, :10] >= 0]).size),
        "distinct_items_baseline": int(np.unique(base_b.items[:, :10][base_b.items[:, :10] >= 0]).size),
        "category_share_model_top10": _cat_share(recs_b.items),
        "category_share_baseline_top10": _cat_share(base_b.items),
        "l1_tv_distance_category_shares": float(
            0.5 * np.abs(np.asarray(_cat_share(recs_b.items)) - np.asarray(_cat_share(base_b.items))).sum()
        ),
    }

    # Rank changes among shared recommended items
    rank_deltas = []
    for r in range(rule_b.user_indices.size):
        pos_m = {int(recs_b.items[r, j]): j for j in range(10) if recs_b.items[r, j] >= 0}
        pos_b = {int(base_b.items[r, j]): j for j in range(10) if base_b.items[r, j] >= 0}
        for i in set(pos_m) & set(pos_b):
            rank_deltas.append(pos_b[i] - pos_m[i])
    list_changes["shared_rec_mean_rank_delta"] = float(np.mean(rank_deltas)) if rank_deltas else None
    list_changes["n_shared_rec_pairs"] = len(rank_deltas)

    gained_lost = _gained_lost_hits(snapshot, recs_b, base_b, item_cat, n_uc, k=10)
    translation = _category_translation(snapshot, recs_b, base_b, item_cat, n_uc, D, D_c, k=10)

    # Lightweight affinity by activity (raw A mean on positive counts)
    by_act = {}
    for b in ACTIVITY_BINS:
        rows = np.flatnonzero(rule_b.activity_bins == b)
        us = rule_b.user_indices[rows]
        us = us[n_uc[us].sum(axis=1) > 0]
        if us.size == 0:
            continue
        sample = us if us.size <= 5000 else us[:5000]
        _, A = category_affinity(n_uc[sample], p0, kappa)
        M = damped_multipliers(A, beta)
        by_act[b] = {
            "n_users": int(sample.size),
            "raw_A": quantiles(A[np.isfinite(A)]),
            "damped_M": quantiles(M[np.isfinite(M)]),
        }
    aff["by_activity_selected_beta"] = by_act

    out = {
        "declaration_sha256": decl["declaration_sha256"],
        "selected_config": sel_full,
        "ablation": ablation,
        "affinity_diagnostics": aff,
        "recommendation_list_changes": list_changes,
        "gained_lost_hits": gained_lost,
        "category_to_item_translation": translation,
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "peak_rss_mib": round(peak_rss_bytes() / (1024 * 1024), 2),
        "guard_blocked_count": guard_blocked_count(),
    }
    write_json(RESULTS_DIR / "ablation_diagnostics.json", out, overwrite=False)
    print(f"Ablation/diagnostics complete in {out['runtime_sec']}s")


if __name__ == "__main__":
    main()
