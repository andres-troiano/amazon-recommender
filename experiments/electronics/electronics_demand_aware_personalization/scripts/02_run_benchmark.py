#!/usr/bin/env python3
"""Primary 8-configuration ranking benchmark + mandatory demand controls.

Must be run only AFTER experimental_declaration.json is frozen.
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

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from data_ops import (
    build_user_category_profiles,
    compute_demand_scores,
    evaluate_all_cohorts,
    load_dev_snapshot,
    load_l2_categories,
    per_user_ndcg10,
    topk_overlap_stats,
)
from lib import (
    DECL_DIR,
    RESULTS_DIR,
    canonical_json_hash,
    git_status_summary,
    guard_blocked_count,
    install_read_guard,
    paired_bootstrap_ci,
    peak_rss_bytes,
    select_strongest_personalized,
    sha256_file,
    write_json,
)
from ranker import demand_item_order, rank_damped_category_affinity
from src.evaluation.metrics import evaluate_ranking
from src.evaluation.scoring import recommend_static_cohort, select_cohort


def _activity_diffs(ndcg_a: np.ndarray, ndcg_b: np.ndarray, bins: np.ndarray) -> Dict[str, Any]:
    out = {}
    for b in sorted(set(bins.tolist())):
        m = bins == b
        d = ndcg_a[m] - ndcg_b[m]
        out[b] = {
            "num_users": int(m.sum()),
            "model_ndcg10": float(ndcg_a[m].mean()),
            "baseline_ndcg10": float(ndcg_b[m].mean()),
            "mean_diff": float(d.mean()),
            "se_diff": float(d.std(ddof=1) / np.sqrt(m.sum())) if m.sum() > 1 else None,
            "better_share": float((d > 0).mean()),
            "worse_share": float((d < 0).mean()),
            "tied_share": float((d == 0).mean()),
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    install_read_guard()

    decl_path = DECL_DIR / "experimental_declaration.json"
    decl = json.loads(decl_path.read_text())
    expected_hash = decl.get("declaration_sha256")
    recomputed = canonical_json_hash(decl)
    if expected_hash != recomputed:
        raise RuntimeError("Declaration hash mismatch — refuse to score")
    if not decl.get("frozen_before_scoring"):
        raise RuntimeError("Declaration not marked frozen_before_scoring")

    snapshot = load_dev_snapshot()
    hist = snapshot.history
    demands = compute_demand_scores(hist)
    hist_pos = demands["hist_pos_count"].astype(np.int64)
    item_cat, n_cats = load_l2_categories(hist)
    profiles = build_user_category_profiles(hist, item_cat, n_cats)

    # Edge-case inventory (before scoring personalized configs)
    edge = {}
    for dname in ("recent_30d_pos", "exp_decay_hl30d_pos", "recent_90d_pos"):
        D = demands[dname]
        D_c = np.bincount(item_cat, weights=D, minlength=n_cats)
        edge[dname] = {
            "zero_demand_items": int((D == 0).sum()),
            "zero_demand_item_share": float((D == 0).mean()),
            "min_positive_demand": float(D[D > 0].min()) if (D > 0).any() else None,
            "zero_demand_categories": int((D_c == 0).sum()),
            "zero_demand_category_ids": [int(i) for i in np.flatnonzero(D_c == 0)],
            "demand_sum": float(D.sum()),
            "finite": bool(np.isfinite(D).all()),
        }
    n_u_pos = profiles["pos_only"].sum(axis=1)
    n_u_all = profiles["all_interactions"].sum(axis=1)
    edge["users"] = {
        "num_users": int(hist.num_users),
        "zero_pos_profile": int((n_u_pos == 0).sum()),
        "zero_all_profile": int((n_u_all == 0).sum()),
        "rule_a_zero_pos_hist": int((snapshot.cohorts["rule_a"].hist_pos_counts == 0).sum()),
        "cold_users": int(snapshot.cohorts["cold_users"].user_indices.size),
    }

    rule_a = snapshot.cohorts["rule_a"]
    rule_b = snapshot.cohorts["rule_b"]
    cold_u = snapshot.cohorts["cold_users"]
    boot_n = int(decl["bootstrap"]["n_replicates"])
    boot_seed = int(decl["bootstrap"]["seed"])

    # ---- Controls: standalone demand estimators ----
    control_results: Dict[str, Any] = {}
    control_ndcg_b: Dict[str, np.ndarray] = {}
    control_ndcg_a: Dict[str, np.ndarray] = {}
    control_recs_b: Dict[str, Any] = {}
    control_recs_a: Dict[str, Any] = {}

    for cidx, ctrl in enumerate(decl["controls"]):
        cid = ctrl["id"]
        dname = ctrl["demand"]
        D = demands[dname]
        order = demand_item_order(D, hist_pos)
        t_c = time.perf_counter()
        recs_a = recommend_static_cohort(hist, snapshot.snapshot_id, rule_a, order, cid, k=20)
        recs_b = select_cohort(recs_a, rule_b)
        recs_c = recommend_static_cohort(hist, snapshot.snapshot_id, cold_u, order, cid, k=20)
        ev_a = evaluate_ranking(snapshot, recs_a)
        ev_b = evaluate_ranking(snapshot, recs_b)
        ev_c = evaluate_ranking(snapshot, recs_c)
        ndcg_b = per_user_ndcg10(snapshot, recs_b)
        ndcg_a = per_user_ndcg10(snapshot, recs_a)
        control_ndcg_b[dname] = ndcg_b
        control_ndcg_a[dname] = ndcg_a
        control_recs_b[dname] = recs_b
        control_recs_a[dname] = recs_a
        control_results[cid] = {
            "demand": dname,
            "elapsed_sec": round(time.perf_counter() - t_c, 3),
            "rule_b": ev_b,
            "rule_a": ev_a,
            "cold_users": ev_c,
            "zero_positive_history_rule_a": ev_a.get("zero_positive_history_segment"),
        }
        print(f"Control {cid}: RuleB NDCG@10={ev_b['metrics']['ndcg_at_10']:.6f}")

    # Reproduce Stage E reference numbers within tight tolerance
    ref = decl["reference_validation_rule_b_ndcg10"]
    for dname, key in (
        ("recent_30d_pos", "recent_30d_pos"),
        ("exp_decay_hl30d_pos", "exp_decay_hl30d_pos"),
        ("recent_90d_pos", "recent_90d_pos"),
    ):
        got = control_results[
            {"recent_30d_pos": "C_recent_30d", "exp_decay_hl30d_pos": "C_exp_hl30d", "recent_90d_pos": "C_recent_90d"}[dname]
        ]["rule_b"]["metrics"]["ndcg_at_10"]
        exp = ref[key]
        if abs(got - exp) > 1e-12:
            raise RuntimeError(f"Control {dname} NDCG@10 {got} != reference {exp}")

    # beta=0 invariance on full Rule B for both demand estimators (bit-exact Top-20)
    inv = {}
    for dname in ("recent_30d_pos", "exp_decay_hl30d_pos"):
        D = demands[dname]
        recs_b0 = rank_damped_category_affinity(
            hist, snapshot.snapshot_id, rule_b, f"beta0_{dname}", D, item_cat, n_cats,
            profiles["pos_only"], kappa=50.0, beta=0.0, k=20,
            hist_pos_count=hist_pos, batch_size=512,
        )
        inv[dname] = {
            "rule_b_items_bit_exact_vs_standalone": bool(
                np.array_equal(recs_b0.items, control_recs_b[dname].items)
            )
        }
        if not inv[dname]["rule_b_items_bit_exact_vs_standalone"]:
            raise RuntimeError(f"beta=0 invariance failed for {dname}")
    print("beta=0 full Rule B invariance: PASS")

    # ---- Personalized configurations ----
    cfg_results: List[Dict[str, Any]] = []
    selection_rows: List[Dict[str, Any]] = []
    strongest_pack: Dict[str, Any] | None = None

    for idx, cfg in enumerate(decl["configurations"]):
        cid = cfg["id"]
        dname = cfg["demand"]
        prof = cfg["profile"]
        kappa = float(cfg["kappa"])
        beta = float(cfg["beta"])
        D = demands[dname]
        n_uc = profiles[prof]
        t_cfg = time.perf_counter()

        recs_a = rank_damped_category_affinity(
            hist, snapshot.snapshot_id, rule_a, cid, D, item_cat, n_cats, n_uc,
            kappa=kappa, beta=beta, k=20, hist_pos_count=hist_pos, batch_size=512,
        )
        recs_b = select_cohort(recs_a, rule_b)
        recs_c = rank_damped_category_affinity(
            hist, snapshot.snapshot_id, cold_u, cid, D, item_cat, n_cats, n_uc,
            kappa=kappa, beta=beta, k=20, hist_pos_count=hist_pos, batch_size=512,
        )
        # Cold users have no history mapping => must match standalone for same demand
        cold_ref = recommend_static_cohort(
            hist, snapshot.snapshot_id, cold_u, demand_item_order(D, hist_pos), f"cold_{dname}", k=20
        )
        if not np.array_equal(recs_c.items, cold_ref.items):
            raise RuntimeError(f"{cid}: cold-user recommendations differ from standalone demand")

        ev_a = evaluate_ranking(snapshot, recs_a)
        ev_b = evaluate_ranking(snapshot, recs_b)
        ev_c = evaluate_ranking(snapshot, recs_c)

        ndcg_b = per_user_ndcg10(snapshot, recs_b)
        ndcg_a = per_user_ndcg10(snapshot, recs_a)
        base_ndcg_b = control_ndcg_b[dname]
        base_ndcg_a = control_ndcg_a[dname]
        strong_ndcg_b = control_ndcg_b["recent_30d_pos"]
        strong_ndcg_a = control_ndcg_a["recent_30d_pos"]
        r90_ndcg_b = control_ndcg_b["recent_90d_pos"]

        boot_vs_matched = paired_bootstrap_ci(ndcg_b, base_ndcg_b, boot_n, boot_seed + idx)
        boot_vs_strong = paired_bootstrap_ci(ndcg_b, strong_ndcg_b, boot_n, boot_seed + 100 + idx)
        boot_vs_r90 = paired_bootstrap_ci(ndcg_b, r90_ndcg_b, boot_n, boot_seed + 200 + idx)
        boot_vs_matched_a = paired_bootstrap_ci(ndcg_a, base_ndcg_a, boot_n, boot_seed + 300 + idx)

        zp_mask = rule_a.hist_pos_counts == 0
        boot_zp = paired_bootstrap_ci(
            ndcg_a[zp_mask], base_ndcg_a[zp_mask], boot_n, boot_seed + 400 + idx
        )

        overlap = topk_overlap_stats(recs_b.items, control_recs_b[dname].items, k=10)
        # Distinct recommended products @10
        distinct_model = int(np.unique(recs_b.items[:, :10][recs_b.items[:, :10] >= 0]).size)
        distinct_base = int(
            np.unique(control_recs_b[dname].items[:, :10][control_recs_b[dname].items[:, :10] >= 0]).size
        )

        # Gained/lost hit summary at k=10
        from data_ops import per_user_hits_at_k

        hits_m = per_user_hits_at_k(snapshot, recs_b, 10)
        hits_b = per_user_hits_at_k(snapshot, control_recs_b[dname], 10)
        # hits arrays are boolean (n_users, k) of whether each slot is a hit? Check metrics API
        # Actually _validate_recommendations returns hits as dict[k] -> (n_users, k) bool
        # Count users with hit-set changes via NDCG movement as primary; detailed in diagnostics
        ndcg_diff = ndcg_b - base_ndcg_b
        hit_summary = {
            "users_ndcg_improved": int((ndcg_diff > 0).sum()),
            "users_ndcg_worsened": int((ndcg_diff < 0).sum()),
            "users_ndcg_unchanged": int((ndcg_diff == 0).sum()),
            "share_improved": float((ndcg_diff > 0).mean()),
            "share_worsened": float((ndcg_diff < 0).mean()),
            "share_unchanged": float((ndcg_diff == 0).mean()),
            "mean_hits_model": float(hits_m.sum(axis=1).mean()),
            "mean_hits_baseline": float(hits_b.sum(axis=1).mean()),
            "net_mean_hit_delta": float((hits_m.sum(axis=1) - hits_b.sum(axis=1)).mean()),
        }

        entry = {
            "config": cfg,
            "elapsed_sec": round(time.perf_counter() - t_cfg, 3),
            "rule_b": ev_b,
            "rule_a": ev_a,
            "cold_users": ev_c,
            "incremental_vs_matched_demand": {
                "matched_demand": dname,
                "paired_ndcg10_rule_b": boot_vs_matched,
                "paired_ndcg10_rule_a": boot_vs_matched_a,
                "paired_ndcg10_zero_pos_rule_a": boot_zp,
                "by_activity_rule_b": _activity_diffs(ndcg_b, base_ndcg_b, rule_b.activity_bins),
                "topk_overlap_vs_matched": overlap,
                "distinct_items_recommended_at_10": {
                    "model": distinct_model,
                    "matched_baseline": distinct_base,
                },
                "ndcg_movement": hit_summary,
            },
            "overall_vs_strongest_global": {
                "baseline": "recent_30d_pos",
                "paired_ndcg10_rule_b": boot_vs_strong,
            },
            "overall_vs_recent_90d": {
                "baseline": "recent_90d_pos",
                "paired_ndcg10_rule_b": boot_vs_r90,
            },
        }
        cfg_results.append(entry)
        selection_rows.append(
            {
                "id": cid,
                "beta": beta,
                "rule_b_ndcg_at_10": ev_b["metrics"]["ndcg_at_10"],
                "demand": dname,
                "profile": prof,
            }
        )
        print(
            f"{cid}: RuleB NDCG@10={ev_b['metrics']['ndcg_at_10']:.6f} "
            f"Δmatched={boot_vs_matched['obs_diff']:+.6f} "
            f"Δstrong={boot_vs_strong['obs_diff']:+.6f}"
        )

        if strongest_pack is None or select_strongest_personalized(selection_rows)["id"] == cid:
            strongest_pack = {
                "config": cfg,
                "recs_a": recs_a,
                "recs_b": recs_b,
                "ndcg_b": ndcg_b,
                "ndcg_a": ndcg_a,
                "entry": entry,
            }

    selected = select_strongest_personalized(selection_rows)
    assert strongest_pack is not None and strongest_pack["config"]["id"] == selected["id"]

    # Positive-only vs all-interaction matched pairs
    profile_pairs = []
    for beta in (0.10, 0.25):
        for demand in ("recent_30d_pos", "exp_decay_hl30d_pos"):
            pos_cfg = next(
                c for c in cfg_results
                if c["config"]["demand"] == demand
                and c["config"]["profile"] == "pos_only"
                and c["config"]["beta"] == beta
            )
            all_cfg = next(
                c for c in cfg_results
                if c["config"]["demand"] == demand
                and c["config"]["profile"] == "all_interactions"
                and c["config"]["beta"] == beta
            )
            # Need per-user arrays — recompute quickly via stored metrics only for means;
            # for paired CI, re-score is expensive; instead store during loop.
            profile_pairs.append(
                {
                    "demand": demand,
                    "beta": beta,
                    "pos_only_id": pos_cfg["config"]["id"],
                    "all_interactions_id": all_cfg["config"]["id"],
                    "pos_only_ndcg10": pos_cfg["rule_b"]["metrics"]["ndcg_at_10"],
                    "all_interactions_ndcg10": all_cfg["rule_b"]["metrics"]["ndcg_at_10"],
                    "abs_diff_all_minus_pos": (
                        all_cfg["rule_b"]["metrics"]["ndcg_at_10"]
                        - pos_cfg["rule_b"]["metrics"]["ndcg_at_10"]
                    ),
                }
            )

    # Recompute paired pos vs all for the four matched pairs
    paired_profile_comps = []
    for beta in (0.10, 0.25):
        for di, demand in enumerate(("recent_30d_pos", "exp_decay_hl30d_pos")):
            pos_id = next(
                c["config"]["id"] for c in cfg_results
                if c["config"]["demand"] == demand and c["config"]["profile"] == "pos_only" and c["config"]["beta"] == beta
            )
            all_id = next(
                c["config"]["id"] for c in cfg_results
                if c["config"]["demand"] == demand and c["config"]["profile"] == "all_interactions" and c["config"]["beta"] == beta
            )
            # Re-rank both on Rule B only for paired vectors
            D = demands[demand]
            recs_pos = rank_damped_category_affinity(
                hist, snapshot.snapshot_id, rule_b, pos_id, D, item_cat, n_cats,
                profiles["pos_only"], kappa=50.0, beta=beta, k=20, hist_pos_count=hist_pos,
            )
            recs_all = rank_damped_category_affinity(
                hist, snapshot.snapshot_id, rule_b, all_id, D, item_cat, n_cats,
                profiles["all_interactions"], kappa=50.0, beta=beta, k=20, hist_pos_count=hist_pos,
            )
            nd_pos = per_user_ndcg10(snapshot, recs_pos)
            nd_all = per_user_ndcg10(snapshot, recs_all)
            paired_profile_comps.append(
                {
                    "demand": demand,
                    "beta": beta,
                    "pos_only_id": pos_id,
                    "all_interactions_id": all_id,
                    "paired_all_minus_pos_ndcg10": paired_bootstrap_ci(
                        nd_all, nd_pos, boot_n, boot_seed + 800 + di * 2 + int(beta * 100)
                    ),
                }
            )

    # Persist selected config recs for downstream ablation/diagnostics
    np.savez_compressed(
        RESULTS_DIR / "selected_recs.npz",
        items_a=strongest_pack["recs_a"].items,
        items_b=strongest_pack["recs_b"].items,
        eval_user_ids_a=strongest_pack["recs_a"].eval_user_ids,
        eval_user_ids_b=strongest_pack["recs_b"].eval_user_ids,
        ndcg_b=strongest_pack["ndcg_b"],
        ndcg_a=strongest_pack["ndcg_a"],
    )
    # Also save control recs for matched demand of selected
    sel_demand = strongest_pack["config"]["demand"]
    np.savez_compressed(
        RESULTS_DIR / "control_recs_matched.npz",
        items_b=control_recs_b[sel_demand].items,
        items_a=control_recs_a[sel_demand].items,
        ndcg_b=control_ndcg_b[sel_demand],
        ndcg_a=control_ndcg_a[sel_demand],
        demand=np.array([sel_demand]),
    )
    np.savez_compressed(
        RESULTS_DIR / "control_recs_recent30.npz",
        items_b=control_recs_b["recent_30d_pos"].items,
        ndcg_b=control_ndcg_b["recent_30d_pos"],
    )

    thr = ref["decision_threshold_absolute_approx"]
    sel_ndcg = selected["rule_b_ndcg_at_10"]
    decision_preview = {
        "selected_id": selected["id"],
        "selected_ndcg10": sel_ndcg,
        "strongest_global_ndcg10": control_results["C_recent_30d"]["rule_b"]["metrics"]["ndcg_at_10"],
        "relative_vs_strongest": sel_ndcg / control_results["C_recent_30d"]["rule_b"]["metrics"]["ndcg_at_10"] - 1.0,
        "meets_plus2pct_threshold": sel_ndcg >= thr,
        "threshold_abs": thr,
    }

    out_obj = {
        "declaration_sha256": expected_hash,
        "snapshot_id": snapshot.snapshot_id,
        "git": git_status_summary(),
        "edge_case_inventory": edge,
        "invariance_checks": inv,
        "controls": control_results,
        "configurations": cfg_results,
        "selected_config": selected,
        "selection_rule_applied": decl["selection_rule"],
        "profile_comparisons_summary": profile_pairs,
        "profile_comparisons_paired": paired_profile_comps,
        "decision_preview": decision_preview,
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "peak_rss_mib": round(peak_rss_bytes() / (1024 * 1024), 2),
        "guard_blocked_count": guard_blocked_count(),
        "item_categories_sha256": sha256_file(
            Path(__file__).resolve().parents[2]
            / "electronics_reformulation"
            / "results"
            / "item_categories_dev.parquet"
        ),
    }
    write_json(RESULTS_DIR / "benchmark_results.json", out_obj, overwrite=False)
    write_json(RESULTS_DIR / "selected_config.json", {"selected": selected, "full_config": strongest_pack["config"]}, overwrite=False)
    print(
        f"Benchmark complete in {out_obj['runtime_sec']}s | selected={selected['id']} "
        f"NDCG@10={sel_ndcg:.6f} | peak_rss={out_obj['peak_rss_mib']} MiB"
    )


if __name__ == "__main__":
    main()
