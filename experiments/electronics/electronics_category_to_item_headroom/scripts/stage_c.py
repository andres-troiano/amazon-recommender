"""Stage C — optimal category-allocation recall ceiling from target ranks."""

from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np

from allocation import optimistic_ndcg_upper, optimal_allocation_hits_from_ranks
from src.evaluation.snapshots import EvaluationSnapshot


def compute_allocation_ceilings(
    snapshot: EvaluationSnapshot,
    cohort_name: str,
    ranks: Dict[str, np.ndarray],
    Ks: Sequence[int],
) -> Dict[str, Any]:
    """Per-user and aggregate ceilings for policies preserving within-category demand order."""
    cohort = snapshot.cohorts[cohort_name]
    r_c = ranks["r_within_cat"]
    n_elig_c = ranks["n_eligible_cat"]
    t_cat = ranks["target_cat"]
    n_users = cohort.user_indices.size
    max_K = int(max(Ks))

    # Per-user arrays
    H_star = {int(K): np.zeros(n_users, dtype=np.int32) for K in Ks}
    H_indiv = {int(K): np.zeros(n_users, dtype=np.int32) for K in Ks}
    H_unrest = {int(K): np.zeros(n_users, dtype=np.int32) for K in Ks}
    H_global = {int(K): np.zeros(n_users, dtype=np.int32) for K in Ks}
    n_rel = np.zeros(n_users, dtype=np.int32)
    ndcg_relax = {int(K): np.zeros(n_users, dtype=np.float64) for K in Ks}

    r_g = ranks["r_global"]

    for ui in range(n_users):
        a = int(cohort.target_indptr[ui])
        b = int(cohort.target_indptr[ui + 1])
        n_rel[ui] = b - a
        if a == b:
            continue
        cats = t_cat[a:b]
        ranks_c = r_c[a:b]
        elig = n_elig_c[a:b]
        ranks_g = r_g[a:b]

        by_cat: Dict[int, list] = {}
        elig_by_cat: Dict[int, int] = {}
        for cat, rc, ec in zip(cats.tolist(), ranks_c.tolist(), elig.tolist()):
            cat = int(cat)
            by_cat.setdefault(cat, []).append(int(rc))
            # eligible size is the same for all targets in the category for this user
            elig_by_cat[cat] = int(ec)

        for K in Ks:
            Ki = int(K)
            H_star[Ki][ui] = optimal_allocation_hits_from_ranks(by_cat, elig_by_cat, Ki)
            H_indiv[Ki][ui] = int(np.sum(ranks_c <= Ki))
            H_unrest[Ki][ui] = int(min(Ki, b - a))
            H_global[Ki][ui] = int(np.sum(ranks_g <= Ki))
            ndcg_relax[Ki][ui] = optimistic_ndcg_upper(int(H_star[Ki][ui]), int(b - a), Ki)

    out: Dict[str, Any] = {"n_users": int(n_users), "total_targets": int(n_rel.sum()), "by_K": {}}
    for K in Ks:
        Ki = int(K)
        hs = H_star[Ki]
        hi = H_indiv[Ki]
        hu = H_unrest[Ki]
        hg = H_global[Ki]
        # Macro recall = mean(hits / |R_u|)
        with np.errstate(divide="ignore", invalid="ignore"):
            macro_star = float(np.mean(np.where(n_rel > 0, hs / n_rel, 0.0)))
            macro_indiv = float(np.mean(np.where(n_rel > 0, hi / n_rel, 0.0)))
            macro_unrest = float(np.mean(np.where(n_rel > 0, hu / n_rel, 0.0)))
            macro_global = float(np.mean(np.where(n_rel > 0, hg / n_rel, 0.0)))
        tw_star = float(hs.sum() / n_rel.sum()) if n_rel.sum() else 0.0
        tw_indiv = float(hi.sum() / n_rel.sum()) if n_rel.sum() else 0.0
        tw_global = float(hg.sum() / n_rel.sum()) if n_rel.sum() else 0.0

        out["by_K"][str(Ki)] = {
            "mean_max_hits": float(hs.mean()),
            "macro_recall_ceiling": macro_star,
            "target_weighted_recall_ceiling": tw_star,
            "frac_users_at_least_one": float(np.mean(hs > 0)),
            "frac_users_all_targets": float(np.mean(hs >= n_rel)),
            "individual_feasibility_macro_recall": macro_indiv,
            "individual_feasibility_target_weighted": tw_indiv,
            "unrestricted_item_oracle_macro_recall": macro_unrest,
            "global_demand_macro_recall": macro_global,
            "global_demand_target_weighted_recall": tw_global,
            "ceiling_minus_global_macro": macro_star - macro_global,
            "optimistic_ndcg_relaxation_mean": float(ndcg_relax[Ki].mean()),
            "optimistic_ndcg_note": (
                "Relaxed upper bound placing H*(K) hits in the first positions; "
                "not necessarily achievable under within-category ordering."
            ),
        }
    # Store per-user for inequality checks / oracle comparisons
    out["_per_user"] = {
        "n_rel": n_rel,
        "H_star": H_star,
        "H_indiv": H_indiv,
        "H_unrest": H_unrest,
        "H_global": H_global,
        "ndcg_relax": ndcg_relax,
    }
    return out


def verify_ceiling_inequalities(
    ceilings: Dict[str, Any],
    oracle_hits: Dict[str, Dict[int, np.ndarray]],
    Ks: Sequence[int],
) -> Dict[str, Any]:
    """Confirm global/oracle <= H* <= individual <= unrestricted for every user and K."""
    n_rel = ceilings["_per_user"]["n_rel"]
    report: Dict[str, Any] = {"all_ok": True, "by_K": {}}
    for K in Ks:
        Ki = int(K)
        hs = ceilings["_per_user"]["H_star"][Ki]
        hi = ceilings["_per_user"]["H_indiv"][Ki]
        hu = ceilings["_per_user"]["H_unrest"][Ki]
        hg = ceilings["_per_user"]["H_global"][Ki]
        # Required inequalities (spec §6):
        #   global <= H* <= individual_feasibility
        #   H* <= unrestricted
        #   oracle <= H* when the oracle preserves within-category demand order
        # Individual feasibility may exceed unrestricted min(K,|R_u|) because it
        # counts per-target retrievability, not simultaneous attainability.
        viol = {
            "global_gt_star": int(np.sum(hg > hs)),
            "star_gt_indiv": int(np.sum(hs > hi)),
            "star_gt_unrest": int(np.sum(hs > hu)),
            "indiv_gt_unrest_expected_ok": int(np.sum(hi > hu)),
        }
        oracle_viol = {}
        for name, hits_by_k in oracle_hits.items():
            ho = hits_by_k[Ki]
            oracle_viol[name] = {
                "oracle_gt_star": int(np.sum(ho > hs)),
                "mean_oracle_hits": float(ho.mean()),
                "mean_star_hits": float(hs.mean()),
            }
            if oracle_viol[name]["oracle_gt_star"] > 0:
                report["all_ok"] = False
        required_viol = viol["global_gt_star"] + viol["star_gt_indiv"] + viol["star_gt_unrest"]
        if required_viol > 0:
            report["all_ok"] = False
        report["by_K"][str(Ki)] = {
            "violations": viol,
            "oracle_violations": oracle_viol,
            "n_users": int(n_rel.size),
            "required_inequalities_ok": required_viol == 0,
        }
    return report


def per_user_hits_from_recs(
    snapshot: EvaluationSnapshot,
    recs,
    Ks: Sequence[int],
) -> Dict[int, np.ndarray]:
    """Count relevant hits per user at each K from recommendation lists."""
    cohort = snapshot.cohorts[recs.cohort_name]
    n_users = cohort.user_indices.size
    out: Dict[int, np.ndarray] = {int(K): np.zeros(n_users, dtype=np.int32) for K in Ks}
    for ui in range(n_users):
        a = int(cohort.target_indptr[ui])
        b = int(cohort.target_indptr[ui + 1])
        if a == b:
            continue
        tgts = set(int(x) for x in cohort.target_item_indices[a:b].tolist())
        for K in Ks:
            Ki = int(K)
            top = recs.items[ui, :Ki]
            out[Ki][ui] = sum(1 for x in top.tolist() if int(x) in tgts)
    return out
