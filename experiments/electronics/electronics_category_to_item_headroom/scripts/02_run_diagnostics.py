#!/usr/bin/env python3
"""Run Stages A–D headroom diagnostics on the frozen Validation snapshot.

Oracle policies deliberately use future Validation target information.
"""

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

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib import (  # noqa: E402  — adds demand-aware scripts to sys.path
    DECL_DIR,
    DEMAND_NAMES,
    DEMAND_RESULTS,
    DEMAND_SCRIPTS,
    K_EVAL,
    K_RANK,
    PRIMARY_DEMAND,
    PRIMARY_K,
    REF_L2_POOLED_CATS,
    REF_RULE_B_TARGETS,
    REF_RULE_B_USERS,
    RESULTS_DIR,
    SECONDARY_K,
    canonical_json_hash,
    git_status_summary,
    guard_blocked_count,
    install_read_guard,
    peak_rss_bytes,
    quantiles,
    write_json,
)

if str(DEMAND_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(DEMAND_SCRIPTS))

from data_ops import (  # noqa: E402
    build_user_category_profiles,
    compute_demand_scores,
    load_dev_snapshot,
    load_l2_categories,
)
from oracles import (
    exclusive_shared_hits,
    recommend_category_frequency_oracle,
    recommend_category_membership_oracle,
)
from ranks import (
    build_demand_orders,
    compute_target_ranks,
    feasibility_groups,
    rank_distribution_summary,
    segment_target_stats,
    user_macro_rank_le_k,
    verify_rank_invariants,
)
from stage_c import (
    compute_allocation_ceilings,
    per_user_hits_from_recs,
    verify_ceiling_inequalities,
)
from src.evaluation.metrics import evaluate_ranking
from src.evaluation.scoring import Recommendations, recommend_static_cohort


def _metric_slice(ev: Dict[str, Any]) -> Dict[str, Any]:
    m = ev["metrics"]
    keys = []
    for K in K_EVAL:
        keys.extend([f"precision_at_{K}", f"recall_at_{K}", f"ndcg_at_{K}"])
    keys.append("catalog_coverage_at_10")
    out = {k: m[k] for k in keys}
    out["support"] = ev["support"]
    if ev.get("user_activity_segments"):
        out["user_activity_segments"] = {}
        for b, seg in ev["user_activity_segments"].items():
            metrics = seg.get("metrics") or {}
            out["user_activity_segments"][b] = {
                "num_users": seg.get("num_users"),
                "user_share": seg.get("user_share"),
                "ndcg_at_10": metrics.get("ndcg_at_10"),
                "recall_at_10": metrics.get("recall_at_10"),
                "precision_at_10": metrics.get("precision_at_10"),
            }
    if ev.get("item_popularity_tiers"):
        out["item_popularity_tiers"] = ev["item_popularity_tiers"]
    return out


def _diffs(a: Dict[str, float], b: Dict[str, float], keys: List[str]) -> Dict[str, Any]:
    out = {}
    for k in keys:
        if k not in a or k not in b:
            continue
        da = float(a[k]) - float(b[k])
        rel = da / float(b[k]) if float(b[k]) != 0 else None
        out[k] = {"abs": da, "rel": rel, "a": float(a[k]), "b": float(b[k])}
    return out


def _load_stored_recs(path: Path, cohort, snapshot_id: str, mapping_version: str, model_name: str) -> Recommendations:
    data = np.load(path)
    key = "items_b" if "items_b" in data.files else "items"
    items = data[key]
    if items.shape[0] != cohort.user_indices.size:
        raise RuntimeError(f"Stored recs rows {items.shape[0]} != cohort {cohort.user_indices.size}")
    sources = np.where(items >= 0, 0, -1).astype(np.int8)
    return Recommendations(
        snapshot_id=snapshot_id,
        mapping_version=mapping_version,
        cohort_name=cohort.cohort_name,
        model_name=model_name,
        k=items.shape[1],
        eval_user_ids=cohort.eval_user_ids.copy(),
        user_indices=cohort.user_indices.copy(),
        items=items.astype(np.int32),
        sources=sources,
    )


def main() -> None:
    t0 = time.perf_counter()
    install_read_guard()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    decl_path = DECL_DIR / "diagnostic_declaration.json"
    decl = json.loads(decl_path.read_text())
    if decl.get("declaration_sha256") != canonical_json_hash(decl):
        raise RuntimeError("Declaration hash mismatch")
    if not decl.get("frozen_before_diagnostics"):
        raise RuntimeError("Declaration not frozen")

    snapshot = load_dev_snapshot()
    hist = snapshot.history
    cohort = snapshot.cohorts["rule_b"]
    if cohort.user_indices.size != REF_RULE_B_USERS:
        raise RuntimeError(f"Rule B users {cohort.user_indices.size} != {REF_RULE_B_USERS}")
    if cohort.target_item_indices.size != REF_RULE_B_TARGETS:
        raise RuntimeError(f"Rule B targets {cohort.target_item_indices.size} != {REF_RULE_B_TARGETS}")

    demands = compute_demand_scores(hist)
    hist_pos = demands["hist_pos_count"].astype(np.int64)
    item_cat, n_cats = load_l2_categories(hist)
    if n_cats != REF_L2_POOLED_CATS:
        raise RuntimeError(f"Expected {REF_L2_POOLED_CATS} cats, got {n_cats}")
    profiles = build_user_category_profiles(hist, item_cat, n_cats)
    n_uc_all = profiles["all_interactions"]

    runtime: Dict[str, float] = {}
    stage_a: Dict[str, Any] = {"demand_estimators": {}}
    stage_b: Dict[str, Any] = {"warning": "All Stage B results are deliberately future-informed oracle diagnostics.", "by_demand": {}}
    stage_c: Dict[str, Any] = {"by_demand": {}}
    stage_d: Dict[str, Any] = {"by_demand": {}}
    verifications: Dict[str, Any] = {}

    # Standalone demand + stored P4 for comparisons
    demand_recs: Dict[str, Recommendations] = {}
    demand_metrics: Dict[str, Any] = {}
    for dname in DEMAND_NAMES:
        orders = build_demand_orders(demands[dname], hist_pos, item_cat, n_cats)
        recs = recommend_static_cohort(
            hist, snapshot.snapshot_id, cohort, orders["global_order"], f"ORACLE_BASELINE_{dname}", k=100
        )
        demand_recs[dname] = recs
        demand_metrics[dname] = _metric_slice(evaluate_ranking(snapshot, recs))

    p4_path = DEMAND_RESULTS / "selected_recs.npz"
    p4_recs = _load_stored_recs(p4_path, cohort, snapshot.snapshot_id, hist.mapping_version, "P4_stored")
    p4_metrics = _metric_slice(evaluate_ranking(snapshot, p4_recs))

    for dname in DEMAND_NAMES:
        print(f"=== Demand estimator: {dname} ===")
        t_a = time.perf_counter()
        orders = build_demand_orders(demands[dname], hist_pos, item_cat, n_cats)
        ranks = compute_target_ranks(snapshot, "rule_b", orders, item_cat)
        vfy = verify_rank_invariants(ranks, snapshot, "rule_b", orders["global_order"], K_check=PRIMARY_K)
        # Also verify Top-20
        vfy20 = verify_rank_invariants(ranks, snapshot, "rule_b", orders["global_order"], K_check=SECONDARY_K)
        groups10 = feasibility_groups(ranks["r_global"], ranks["r_within_cat"], PRIMARY_K)
        groups20 = feasibility_groups(ranks["r_global"], ranks["r_within_cat"], SECONDARY_K)
        # Drop masks from JSON
        g10_json = {k: v for k, v in groups10.items() if k != "masks"}
        g20_json = {k: v for k, v in groups20.items() if k != "masks"}

        dist = {
            "global": rank_distribution_summary(ranks["r_global"], ranks["n_eligible_global"], K_RANK),
            "within_category": rank_distribution_summary(ranks["r_within_cat"], ranks["n_eligible_cat"], K_RANK),
        }
        macro = {
            str(K): {
                "global": user_macro_rank_le_k(ranks, snapshot, "rule_b", K, "global"),
                "within_category": user_macro_rank_le_k(ranks, snapshot, "rule_b", K, "within"),
            }
            for K in K_RANK
        }
        segments = segment_target_stats(
            ranks, snapshot, "rule_b", orders, n_uc_all, K=PRIMARY_K
        )
        segments20 = segment_target_stats(
            ranks, snapshot, "rule_b", orders, n_uc_all, K=SECONDARY_K
        )
        runtime[f"stage_a_{dname}"] = time.perf_counter() - t_a

        stage_a["demand_estimators"][dname] = {
            "rank_distributions": dist,
            "user_macro_vs_target_weighted": macro,
            "feasibility_groups": {"K10": g10_json, "K20": g20_json},
            "segments_K10": segments,
            "segments_K20": segments20,
            "zero_demand_items": int((demands[dname] == 0).sum()),
            "category_hhi_summary": quantiles(orders["hhi"]),
            "cat_size_summary": quantiles(orders["cat_size"].astype(np.float64)),
        }
        verifications[f"ranks_{dname}"] = {"K10": vfy, "K20": {k: v for k, v in vfy20.items()}}
        print(f"  Stage A done in {runtime[f'stage_a_{dname}']:.2f}s; verify_ok={vfy['all_ok']}")

        # Persist sparse rank arrays for primary demand
        if dname == PRIMARY_DEMAND:
            np.savez_compressed(
                RESULTS_DIR / "target_ranks_recent30.npz",
                r_global=ranks["r_global"],
                r_within_cat=ranks["r_within_cat"],
                n_eligible_global=ranks["n_eligible_global"],
                n_eligible_cat=ranks["n_eligible_cat"],
                target_cat=ranks["target_cat"],
                user_row=ranks["user_row"],
                target_items=ranks["target_items"],
            )

        # ---- Stage B oracles ----
        t_b = time.perf_counter()
        recs_b1, meta_b1 = recommend_category_membership_oracle(
            hist,
            snapshot.snapshot_id,
            cohort,
            orders["global_order"],
            item_cat,
            model_name=f"ORACLE_B1_membership_{dname}",
            k=100,
        )
        recs_b2, meta_b2 = recommend_category_frequency_oracle(
            hist,
            snapshot.snapshot_id,
            cohort,
            demands[dname],
            hist_pos,
            item_cat,
            n_cats,
            model_name=f"ORACLE_B2_frequency_{dname}",
            k=100,
        )
        metrics_b1 = _metric_slice(evaluate_ranking(snapshot, recs_b1))
        metrics_b2 = _metric_slice(evaluate_ranking(snapshot, recs_b2))
        base_m = demand_metrics[dname]

        excl_b1 = exclusive_shared_hits(snapshot, recs_b1, demand_recs[dname], k=PRIMARY_K)
        excl_b2 = exclusive_shared_hits(snapshot, recs_b2, demand_recs[dname], k=PRIMARY_K)
        excl_b1_p4 = exclusive_shared_hits(snapshot, recs_b1, p4_recs, k=PRIMARY_K) if dname == PRIMARY_DEMAND else None
        excl_b2_p4 = exclusive_shared_hits(snapshot, recs_b2, p4_recs, k=PRIMARY_K) if dname == PRIMARY_DEMAND else None

        cmp_keys = [f"ndcg_at_{K}" for K in K_EVAL] + [f"recall_at_{K}" for K in K_EVAL] + [f"precision_at_{K}" for K in K_EVAL]

        b_entry: Dict[str, Any] = {
            "B1_perfect_category_membership": {
                "meta": meta_b1,
                "metrics": metrics_b1,
                "vs_standalone_demand": _diffs(metrics_b1, base_m, cmp_keys),
                "vs_P4": _diffs(metrics_b1, p4_metrics, cmp_keys) if dname == PRIMARY_DEMAND else None,
                "exclusive_hits_vs_demand_K10": excl_b1,
                "exclusive_hits_vs_P4_K10": excl_b1_p4,
            },
            "B2_perfect_category_frequency": {
                "meta": meta_b2,
                "metrics": metrics_b2,
                "vs_standalone_demand": _diffs(metrics_b2, base_m, cmp_keys),
                "vs_P4": _diffs(metrics_b2, p4_metrics, cmp_keys) if dname == PRIMARY_DEMAND else None,
                "exclusive_hits_vs_demand_K10": excl_b2,
                "exclusive_hits_vs_P4_K10": excl_b2_p4,
            },
            "standalone_demand_metrics": base_m,
        }

        if dname == PRIMARY_DEMAND:
            recs_fam, meta_fam = recommend_category_membership_oracle(
                hist,
                snapshot.snapshot_id,
                cohort,
                orders["global_order"],
                item_cat,
                model_name="ORACLE_B1_membership_familiar_recent30",
                k=100,
                restrict_to_hist_profile=n_uc_all,
                require_oracle_and_hist=True,
            )
            metrics_fam = _metric_slice(evaluate_ranking(snapshot, recs_fam))
            b_entry["B1_membership_familiar_only"] = {
                "meta": meta_fam,
                "metrics": metrics_fam,
                "vs_standalone_demand": _diffs(metrics_fam, base_m, cmp_keys),
                "vs_full_membership_oracle": _diffs(metrics_fam, metrics_b1, cmp_keys),
                "note": "Future-informed but restricted to historically observed categories (C_u* ∩ C_hist)",
            }
            # Save oracle recs (first 20 for inspection)
            np.savez_compressed(
                RESULTS_DIR / "oracle_recs_recent30.npz",
                b1_items=recs_b1.items[:, :20],
                b2_items=recs_b2.items[:, :20],
                fam_items=recs_fam.items[:, :20],
                demand_items=demand_recs[dname].items[:, :20],
            )

        runtime[f"stage_b_{dname}"] = time.perf_counter() - t_b
        stage_b["by_demand"][dname] = b_entry
        print(f"  Stage B done in {runtime[f'stage_b_{dname}']:.2f}s")

        # ---- Stage C ceilings ----
        t_c = time.perf_counter()
        ceilings = compute_allocation_ceilings(snapshot, "rule_b", ranks, K_RANK)
        oracle_hits = {
            "B1": per_user_hits_from_recs(snapshot, recs_b1, K_RANK),
            "B2": per_user_hits_from_recs(snapshot, recs_b2, K_RANK),
        }
        ineq = verify_ceiling_inequalities(ceilings, oracle_hits, K_RANK)

        # Attach oracle macro recalls into ceiling comparison tables
        by_K_out = {}
        for K in K_RANK:
            Ki = int(K)
            entry = dict(ceilings["by_K"][str(Ki)])
            for name, hits in oracle_hits.items():
                ho = hits[Ki]
                n_rel = ceilings["_per_user"]["n_rel"]
                entry[f"{name}_macro_recall"] = float(np.mean(np.where(n_rel > 0, ho / n_rel, 0.0)))
                entry[f"{name}_mean_hits"] = float(ho.mean())
                entry[f"ceiling_minus_{name}_macro"] = entry["macro_recall_ceiling"] - entry[f"{name}_macro_recall"]
            # P4 only has k=20 stored
            if dname == PRIMARY_DEMAND and Ki <= p4_recs.k:
                p4_hits = per_user_hits_from_recs(snapshot, p4_recs, [Ki])[Ki]
                n_rel = ceilings["_per_user"]["n_rel"]
                entry["P4_macro_recall"] = float(np.mean(np.where(n_rel > 0, p4_hits / n_rel, 0.0)))
                entry["ceiling_minus_P4_macro"] = entry["macro_recall_ceiling"] - entry["P4_macro_recall"]
            by_K_out[str(Ki)] = entry

        runtime[f"stage_c_{dname}"] = time.perf_counter() - t_c
        stage_c["by_demand"][dname] = {
            "ceilings_by_K": by_K_out,
            "inequality_verification": ineq,
            "method": "exact_DP_over_category_hit_curves",
            "objective": "maximize_hit_count_not_ndcg",
        }
        verifications[f"ceilings_{dname}"] = ineq
        print(f"  Stage C done in {runtime[f'stage_c_{dname}']:.2f}s; inequalities_ok={ineq['all_ok']}")

        # ---- Stage D characterization ----
        g1 = groups10["masks"]["g1"]
        g2 = groups10["masks"]["g2"]
        g3 = groups10["masks"]["g3"]
        familiar = np.array(
            [
                bool(n_uc_all[int(cohort.user_indices[int(ur)]), int(c)] > 0)
                for ur, c in zip(ranks["user_row"], ranks["target_cat"])
            ],
            dtype=bool,
        )
        stage_d["by_demand"][dname] = {
            "between_category": {
                "K": PRIMARY_K,
                "globally_missed_but_within_cat_retrievable_group2": int(g2.sum()),
                "group2_fraction_of_targets": float(g2.mean()),
                "group2_familiar_share": float(familiar[g2].mean()) if g2.any() else None,
                "group2_novel_share": float((~familiar)[g2].mean()) if g2.any() else None,
                "membership_oracle_ndcg10": metrics_b1["ndcg_at_10"],
                "frequency_oracle_ndcg10": metrics_b2["ndcg_at_10"],
                "standalone_ndcg10": base_m["ndcg_at_10"],
                "allocation_ceiling_macro_recall10": by_K_out["10"]["macro_recall_ceiling"],
                "membership_oracle_macro_recall10": by_K_out["10"]["B1_macro_recall"],
                "headroom_ceiling_minus_membership": by_K_out["10"]["ceiling_minus_B1_macro"],
                "headroom_ceiling_minus_demand": by_K_out["10"]["ceiling_minus_global_macro"],
                "interpretation_note": (
                    "Future-informed recoverability does not establish that category "
                    "allocation can be predicted from historical profiles."
                ),
            },
            "within_category": {
                "K": PRIMARY_K,
                "requires_better_within_cat_group3": int(g3.sum()),
                "group3_fraction_of_targets": float(g3.mean()),
                "median_within_cat_rank_all": float(np.median(ranks["r_within_cat"])),
                "median_within_cat_rank_group3": float(np.median(ranks["r_within_cat"][g3])) if g3.any() else None,
                "frac_rc_le_50": float(np.mean(ranks["r_within_cat"] <= 50)),
                "frac_rc_le_100": float(np.mean(ranks["r_within_cat"] <= 100)),
                "segments_point_to_large_cats": segments["by_cat_size"],
                "caution": (
                    "Targets outside the within-category ceiling identify a limitation of "
                    "the current demand ordering, not evidence that content/CF/LTR would recover them."
                ),
            },
            "candidate_budget_sensitivity": {
                str(K): {
                    "global_demand_macro_recall": by_K_out[str(K)]["global_demand_macro_recall"],
                    "B1_membership_oracle_macro_recall": by_K_out[str(K)]["B1_macro_recall"],
                    "allocation_ceiling_macro_recall": by_K_out[str(K)]["macro_recall_ceiling"],
                    "unrestricted_item_oracle_macro_recall": by_K_out[str(K)]["unrestricted_item_oracle_macro_recall"],
                    "individual_feasibility_macro_recall": by_K_out[str(K)]["individual_feasibility_macro_recall"],
                }
                for K in (10, 20, 50, 100)
            },
        }

        # Free large per-user arrays from ceilings before next demand
        ceilings.pop("_per_user", None)

    # Decision framework sketch (filled more completely in the report)
    primary = stage_d["by_demand"][PRIMARY_DEMAND]
    decision = {
        "framework": ["A_category_allocation_headroom", "B_within_category_bottleneck", "C_retrieval_budget_headroom", "D_no_actionable_direction"],
        "observed": {
            "group3_frac_K10": primary["within_category"]["group3_fraction_of_targets"],
            "group2_frac_K10": primary["between_category"]["group2_fraction_of_targets"],
            "ceiling_macro_recall10": primary["between_category"]["allocation_ceiling_macro_recall10"],
            "demand_macro_recall10": stage_c["by_demand"][PRIMARY_DEMAND]["ceilings_by_K"]["10"]["global_demand_macro_recall"],
            "membership_oracle_ndcg10": primary["between_category"]["membership_oracle_ndcg10"],
            "ceiling_recall100": primary["candidate_budget_sensitivity"]["100"]["allocation_ceiling_macro_recall"],
        },
        "note": "Final prioritized recommendation is written in the report after reviewing effect sizes.",
    }

    payload = {
        "declaration_sha256": decl["declaration_sha256"],
        "git": git_status_summary(),
        "snapshot_id": snapshot.snapshot_id,
        "cohort": "rule_b",
        "n_users": int(cohort.user_indices.size),
        "n_targets": int(cohort.target_item_indices.size),
        "nature": "oracle_and_diagnostic_not_benchmark",
        "P4_reference_metrics": p4_metrics,
        "stage_a_rank_decomposition": stage_a,
        "stage_b_future_informed_oracles": stage_b,
        "stage_c_allocation_ceilings": stage_c,
        "stage_d_bottlenecks": stage_d,
        "verifications": verifications,
        "decision_framework_inputs": decision,
        "runtime_sec": runtime,
        "total_runtime_sec": time.perf_counter() - t0,
        "peak_rss_mib": peak_rss_bytes() / (1024 * 1024),
        "guard_blocked_count": guard_blocked_count(),
    }
    write_json(RESULTS_DIR / "headroom_results.json", payload)
    print(f"Wrote {RESULTS_DIR / 'headroom_results.json'}")
    print(f"Total runtime {payload['total_runtime_sec']:.1f}s peak_rss_mib={payload['peak_rss_mib']:.1f}")


if __name__ == "__main__":
    main()
