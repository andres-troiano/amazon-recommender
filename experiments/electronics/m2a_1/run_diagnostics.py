"""M2a.1 comprehensive read-only diagnostic runner (Validation only, dev_train_to_val).

Usage: PYTHONPATH=. uv run python experiments/electronics/m2a_1/run_diagnostics.py
Writes all machine-readable outputs under experiments/electronics/m2a_1/results/.
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/."
        )

from typing import Any, Dict, List, Optional

import numpy as np
import pyarrow.parquet as pq

M2A1_DIR = Path(__file__).resolve().parent
if str(M2A1_DIR) not in sys.path:
    sys.path.insert(0, str(M2A1_DIR))

from diag_lib import (  # noqa: E402
    BEST_IMPLICIT_CONFIG_ID,
    CANONICAL_BASELINE_SUMMARY_ID,
    CANONICAL_M2A_BENCHMARK_ID,
    DEV_SNAPSHOT_ID,
    DIAGNOSTIC_ID,
    build_pair_populations,
    build_popularity_matched_controls,
    compute_objective_decomposition,
    evaluate_rule_b_with_per_user,
    histogram_overlap_and_ks,
    implicit_config_ids,
    norm_quantiles,
    paired_bootstrap_ci,
    pearson_and_spearman,
    permute_user_factors_within_bins,
    roc_auc_from_scores,
    score_summary_stats,
    summarize_paired_diffs,
    top10_overlap_stats,
    two_way_anova_grid,
    verify_code_and_artifacts,
)
from src.evaluation.als_benchmark import load_baseline_references  # noqa: E402
from src.evaluation.scoring import score_pairs, validate_factors  # noqa: E402
from src.evaluation.snapshots import ACTIVITY_BINS, POP_TIER_ORDER, load_evaluation_snapshot  # noqa: E402
from src.models.als_protocol import FAMILY_IMPLICIT, config_by_id, factor_row_lookup, load_factors, read_training_arrays  # noqa: E402

REPO_ROOT = M2A1_DIR.parents[2]
RESULTS_DIR = M2A1_DIR / "results"


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _refuse_overwrite(path, kind="file")
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _max_abs_diff_dict(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    m = 0.0
    for k, va in a.items():
        if k not in b:
            continue
        vb = b[k]
        if isinstance(va, dict) and isinstance(vb, dict):
            m = max(m, _max_abs_diff_dict(va, vb))
        elif isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            m = max(m, abs(float(va) - float(vb)))
    return m


def run_provenance_and_snapshot() -> tuple[Dict[str, Any], Any, Dict[str, Any]]:
    t0 = time.perf_counter()
    prov = verify_code_and_artifacts(REPO_ROOT)
    snap = load_evaluation_snapshot(REPO_ROOT / "data/processed/protocol_v1/snapshots" / DEV_SNAPSHOT_ID)
    refs = load_baseline_references(
        REPO_ROOT / "artifacts/protocol_v1/runs", DEV_SNAPSHOT_ID, CANONICAL_BASELINE_SUMMARY_ID
    )
    prov["diagnostic_id"] = DIAGNOSTIC_ID
    prov["baseline_references_full_precision"] = {
        "recent_popularity_rule_b_ndcg_at_10": refs["recent_popularity"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"],
        "historical_popularity_rule_b_ndcg_at_10": refs["historical_popularity"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"],
        "recent_popularity_rule_b_metrics": refs["recent_popularity"]["cohorts"]["rule_b"]["metrics"],
        "historical_popularity_rule_b_metrics": refs["historical_popularity"]["cohorts"]["rule_b"]["metrics"],
        "recent_popularity_segments": {
            b: refs["recent_popularity"]["cohorts"]["rule_b"]["user_activity_segments"][b]["metrics"]["ndcg_at_10"]
            for b in ACTIVITY_BINS
        },
        "historical_popularity_segments": {
            b: refs["historical_popularity"]["cohorts"]["rule_b"]["user_activity_segments"][b]["metrics"]["ndcg_at_10"]
            for b in ACTIVITY_BINS
        },
    }
    prov["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    _write_json(RESULTS_DIR / "provenance.json", prov)
    return prov, snap, refs


def run_experiment_a(prov: Dict[str, Any], snap: Any, refs: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    art_info = prov["implicit_artifacts"][BEST_IMPLICIT_CONFIG_ID]
    orig_factors = load_factors(Path(art_info["factors_dir"]) / "factors.npz", art_info["factors_sha256"])
    canonical_rk = json.loads((Path(art_info["run_dir"]) / "ranking_metrics.json").read_text())
    canon_rb = canonical_rk["cohorts"]["rule_b"]

    orig_eval = evaluate_rule_b_with_per_user(snap, orig_factors, f"{DIAGNOSTIC_ID}_orig")
    orig_rb = orig_eval["ranking_result"]

    # Verify exact match to canonical stored M2a Rule B metrics, segments, and tiers
    recon_checks = {
        "metrics_max_abs_diff": _max_abs_diff_dict(orig_rb["metrics"], canon_rb["metrics"]),
        "segments_max_abs_diff": _max_abs_diff_dict(orig_rb["user_activity_segments"], canon_rb["user_activity_segments"]),
        "tiers_max_abs_diff": _max_abs_diff_dict(orig_rb["item_popularity_tiers"], canon_rb["item_popularity_tiers"]),
    }
    if max(recon_checks.values()) > 1e-12:
        raise AssertionError(f"Reconstructed Rule B disagrees with canonical stored M2a: {recon_checks}")

    seeds = [42, 43, 44]
    shuf_runs: Dict[str, Any] = {}
    shuf_per_user_ndcg10 = []
    rb_cohort = snap.cohorts["rule_b"]
    orig_ndcg10 = orig_eval["per_user_ndcg_at_10"]

    for s in seeds:
        perm_fac, perm_meta = permute_user_factors_within_bins(orig_factors, rb_cohort, snap.history, seed=s)
        ev = evaluate_rule_b_with_per_user(snap, perm_fac, f"{DIAGNOSTIC_ID}_shuf_{s}")
        res = ev["ranking_result"]
        nd = ev["per_user_ndcg_at_10"]
        shuf_per_user_ndcg10.append(nd)

        paired = summarize_paired_diffs(orig_ndcg10, nd)
        paired_by_seg = {}
        for b in ACTIVITY_BINS:
            m = rb_cohort.activity_bins == b
            paired_by_seg[b] = summarize_paired_diffs(orig_ndcg10[m], nd[m])

        # Changes relative to original
        abs_rel_metrics = {}
        for k, v_orig in orig_rb["metrics"].items():
            v_shuf = res["metrics"][k]
            abs_rel_metrics[k] = {
                "shuf": v_shuf,
                "orig": v_orig,
                "abs_change_shuf_minus_orig": v_shuf - v_orig,
                "rel_change": (v_shuf - v_orig) / v_orig if v_orig else None,
            }

        shuf_runs[str(s)] = {
            "seed": s,
            "permutation_meta": perm_meta,
            "ranking_result": res,
            "changes_vs_orig": abs_rel_metrics,
            "paired_ndcg10_orig_minus_shuf": paired,
            "paired_ndcg10_by_segment": paired_by_seg,
            "top10_overlap_with_orig": top10_overlap_stats(orig_eval["top10_items"], ev["top10_items"]),
            "fp_warning_count": ev["stats"]["fp_warning_count"],
        }

    # Mean & range across the 3 shuffled assignments
    metric_keys = list(orig_rb["metrics"].keys())
    shuf_summary = {}
    for k in metric_keys:
        vals = [shuf_runs[str(s)]["ranking_result"]["metrics"][k] for s in seeds]
        v_orig = orig_rb["metrics"][k]
        mean_v = float(np.mean(vals))
        shuf_summary[k] = {
            "orig": v_orig,
            "shuf_mean": mean_v,
            "shuf_min": float(np.min(vals)),
            "shuf_max": float(np.max(vals)),
            "abs_diff_orig_minus_shuf_mean": float(v_orig - mean_v),
            "rel_change_shuf_mean_vs_orig": float((mean_v - v_orig) / v_orig) if v_orig else None,
            "personalization_share_of_orig": float((v_orig - mean_v) / v_orig) if v_orig else None,
        }

    seg_summary = {}
    for b in ACTIVITY_BINS:
        v_orig = orig_rb["user_activity_segments"][b]["metrics"]["ndcg_at_10"]
        vals = [shuf_runs[str(s)]["ranking_result"]["user_activity_segments"][b]["metrics"]["ndcg_at_10"] for s in seeds]
        mean_v = float(np.mean(vals))
        seg_summary[b] = {
            "num_users": orig_rb["user_activity_segments"][b]["num_users"],
            "orig_ndcg10": v_orig,
            "shuf_mean_ndcg10": mean_v,
            "shuf_min_ndcg10": float(np.min(vals)),
            "shuf_max_ndcg10": float(np.max(vals)),
            "abs_diff_orig_minus_shuf_mean": float(v_orig - mean_v),
            "rel_change_shuf_mean_vs_orig": float((mean_v - v_orig) / v_orig) if v_orig else None,
            "hist_pop_ndcg10": refs["historical_popularity"]["cohorts"]["rule_b"]["user_activity_segments"][b]["metrics"]["ndcg_at_10"],
            "recent_pop_ndcg10": refs["recent_popularity"]["cohorts"]["rule_b"]["user_activity_segments"][b]["metrics"]["ndcg_at_10"],
        }

    tier_summary = {}
    for t in POP_TIER_ORDER:
        t_orig = orig_rb["item_popularity_tiers"]["tiers"][t]
        recalls = [shuf_runs[str(s)]["ranking_result"]["item_popularity_tiers"]["tiers"][t]["target_level_recall"] for s in seeds]
        shares = [shuf_runs[str(s)]["ranking_result"]["item_popularity_tiers"]["tiers"][t]["recommended_slot_share"] for s in seeds]
        tier_summary[t] = {
            "relevant_targets": t_orig["relevant_targets"],
            "orig_recall": t_orig["target_level_recall"],
            "shuf_mean_recall": float(np.mean(recalls)),
            "shuf_min_recall": float(np.min(recalls)),
            "shuf_max_recall": float(np.max(recalls)),
            "orig_slot_share": t_orig["recommended_slot_share"],
            "shuf_mean_slot_share": float(np.mean(shares)),
            "shuf_min_slot_share": float(np.min(shares)),
            "shuf_max_slot_share": float(np.max(shares)),
        }

    # Paired per-user difference against mean of 3 shuffled runs + deterministic paired bootstrap CI
    mean_shuf_per_user = np.mean(np.stack(shuf_per_user_ndcg10, axis=0), axis=0)
    diff_vs_mean_shuf = orig_ndcg10 - mean_shuf_per_user
    boot_overall = paired_bootstrap_ci(diff_vs_mean_shuf, n_boot=2000, seed=20261204)
    boot_by_seg = {}
    for b in ACTIVITY_BINS:
        m = rb_cohort.activity_bins == b
        boot_by_seg[b] = paired_bootstrap_ci(diff_vs_mean_shuf[m], n_boot=2000, seed=20261204)

    exp_a = {
        "diagnostic_id": DIAGNOSTIC_ID,
        "model_config_id": BEST_IMPLICIT_CONFIG_ID,
        "reconstruction_verification": recon_checks,
        "original": {
            "ranking_result": orig_rb,
            "fp_warning_count": orig_eval["stats"]["fp_warning_count"],
        },
        "shuffled_runs": shuf_runs,
        "summary_metrics": shuf_summary,
        "summary_segments_ndcg10": seg_summary,
        "summary_tiers_k10": tier_summary,
        "paired_vs_mean_3_shuffled": summarize_paired_diffs(orig_ndcg10, mean_shuf_per_user),
        "exploratory_paired_bootstrap_overall": boot_overall,
        "exploratory_paired_bootstrap_by_segment": boot_by_seg,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    _write_json(RESULTS_DIR / "experiment_a.json", exp_a)
    return exp_a


def run_experiment_b(prov: Dict[str, Any], snap: Any) -> Dict[str, Any]:
    t0 = time.perf_counter()
    train_arrays = read_training_arrays(snap.history, FAMILY_IMPLICIT)
    pos_u = train_arrays["user_idx"]
    pos_i = train_arrays["item_idx"]
    pos_w = train_arrays["value"]

    rows: List[Dict[str, Any]] = []
    for cid in implicit_config_ids():
        cfg = config_by_id(cid)
        art_info = prov["implicit_artifacts"][cid]
        factors = load_factors(Path(art_info["factors_dir"]) / "factors.npz", art_info["factors_sha256"])
        rk = json.loads((Path(art_info["run_dir"]) / "ranking_metrics.json").read_text())
        rb = rk["cohorts"]["rule_b"]
        dec = compute_objective_decomposition(
            factors,
            pos_u,
            pos_i,
            pos_w,
            snap.history.num_users,
            snap.history.num_items,
            cfg.reg_param,
            cfg.alpha,
        )
        rows.append(
            {
                "config_id": cid,
                "rank": cfg.rank,
                "reg_param": cfg.reg_param,
                "alpha": cfg.alpha,
                "rule_b_ndcg_at_10": rb["metrics"]["ndcg_at_10"],
                "rule_b_cov_at_10": rb["metrics"]["catalog_coverage_at_10"],
                "relevant_target_factor_coverage": rb["factor_coverage"]["relevant_target_factor_coverage"],
                "item_factor_coverage": rb["factor_coverage"]["item_factor_coverage"],
                "user_factor_coverage_history": art_info["num_user_factors"] / snap.history.num_users,
                **dec,
            }
        )

    exp_b = {
        "diagnostic_id": DIAGNOSTIC_ID,
        "configs": rows,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    _write_json(RESULTS_DIR / "experiment_b.json", exp_b)
    return exp_b


def _within_user_matched_sep(
    users: np.ndarray, scores_a: np.ndarray, users_b: np.ndarray, scores_b: np.ndarray
) -> Dict[str, Any]:
    """For users present in both A and B, compute mean score diff and fraction where user mean(A) > user mean(B)."""
    def _per_u(u_arr: np.ndarray, s_arr: np.ndarray) -> Dict[int, float]:
        ord_ = np.argsort(u_arr, kind="stable")
        us = u_arr[ord_]
        ss = s_arr[ord_]
        uniq, starts = np.unique(us, return_index=True)
        sums = np.add.reduceat(ss, starts)
        cnts = np.diff(np.append(starts, us.size))
        return {int(u): float(val / c) for u, val, c in zip(uniq.tolist(), sums.tolist(), cnts.tolist())}

    ma = _per_u(users, scores_a)
    mb = _per_u(users_b, scores_b)
    common = sorted(set(ma) & set(mb))
    if not common:
        return {"n_common_users": 0}
    da = np.array([ma[u] for u in common], dtype=np.float64)
    db = np.array([mb[u] for u in common], dtype=np.float64)
    diff = da - db
    return {
        "n_common_users": len(common),
        "mean_a": float(da.mean()),
        "mean_b": float(db.mean()),
        "mean_diff": float(diff.mean()),
        "median_diff": float(np.median(diff)),
        "frac_a_gt_b": float((diff > 0).mean()),
    }


def run_experiment_c(prov: Dict[str, Any], snap: Any) -> Dict[str, Any]:
    t0 = time.perf_counter()
    h = snap.history
    rb = snap.cohorts["rule_b"]

    # All 8 implicit models share the exact same set of factor-backed items (items with >= 1 positive in H)
    best_info = prov["implicit_artifacts"][BEST_IMPLICIT_CONFIG_ID]
    best_factors = load_factors(Path(best_info["factors_dir"]) / "factors.npz", best_info["factors_sha256"])
    fb_items = np.sort(best_factors.item_indices)
    for cid in implicit_config_ids():
        ai = prov["implicit_artifacts"][cid]
        f = load_factors(Path(ai["factors_dir"]) / "factors.npz", ai["factors_sha256"])
        if not np.array_equal(np.sort(f.item_indices), fb_items):
            raise AssertionError(f"Factor-backed items differ for {cid}")

    pops = build_pair_populations(snap, fb_items, m_per_d=5, m_per_user=5, seed_matched_d=101, seed_uniform_rb=102)
    pop_match = build_popularity_matched_controls(
        snap, fb_items, pops["D"]["user_idx"], pops["D"]["item_idx"], rel_tol=0.10, seed=103
    )

    ipop = pq.read_table(
        h.history_dir / "item_popularity.parquet",
        columns=["item_idx", "hist_pos_count", "recent_90d_pos_count"],
    ).to_pandas().sort_values("item_idx")
    hist_pos_cnt = ipop["hist_pos_count"].to_numpy(dtype=np.float64)
    recent_pos_cnt = ipop["recent_90d_pos_count"].to_numpy(dtype=np.float64)
    tier_ids = h.item_pop_tier_ids

    # 1. Compact summary across all 8 implicit models
    compact_all8: List[Dict[str, Any]] = []
    best_scores_cache: Dict[str, np.ndarray] = {}
    mean_rb_user_factor = None

    for cid in implicit_config_ids():
        cfg = config_by_id(cid)
        ai = prov["implicit_artifacts"][cid]
        fac = load_factors(Path(ai["factors_dir"]) / "factors.npz", ai["factors_sha256"])
        val = validate_factors(fac, h, snap.snapshot_id)

        sA = score_pairs(val, pops["A"]["user_idx"], pops["A"]["item_idx"])
        sB = score_pairs(val, pops["B"]["user_idx"], pops["B"]["item_idx"])
        sCm = score_pairs(val, pops["C_matched_D"]["user_idx"], pops["C_matched_D"]["item_idx"])
        sCu = score_pairs(val, pops["C_uniform"]["user_idx"], pops["C_uniform"]["item_idx"])
        sD = score_pairs(val, pops["D"]["user_idx"], pops["D"]["item_idx"])
        sE = score_pairs(val, pops["E"]["user_idx"], pops["E"]["item_idx"])
        sPm = score_pairs(val, pop_match["user_idx"], pop_match["control_item_idx"])

        for name, arr in (("A", sA), ("B", sB), ("Cm", sCm), ("Cu", sCu), ("D", sD), ("E", sE), ("Pm", sPm)):
            if not np.isfinite(arr).all():
                raise FloatingPointError(f"Non-finite scores in {cid} population {name}")

        # Exact average score of each factor-backed item across all 49,584 Rule B users:
        rb_rows = factor_row_lookup(fac.user_indices, h.num_users)[rb.user_indices]
        mean_u = fac.user_factors[rb_rows].astype(np.float64).mean(axis=0)
        item_mean_all_rb = fac.item_factors.astype(np.float64) @ mean_u
        fb_ord_items = np.sort(fac.item_indices)  # note: validate_factors orders item_factors by item_idx
        item_mean_by_idx = val.item_factors.astype(np.float64) @ mean_u
        v_norms = np.linalg.norm(val.item_factors.astype(np.float64), axis=1)

        item_pop_corr = {
            "item_mean_vs_hist_pos": pearson_and_spearman(item_mean_by_idx, hist_pos_cnt[fb_ord_items]),
            "item_mean_vs_log_hist_pos": pearson_and_spearman(item_mean_by_idx, np.log1p(hist_pos_cnt[fb_ord_items])),
            "item_mean_vs_recent_pos": pearson_and_spearman(item_mean_by_idx, recent_pos_cnt[fb_ord_items]),
            "item_mean_vs_log_recent_pos": pearson_and_spearman(item_mean_by_idx, np.log1p(recent_pos_cnt[fb_ord_items])),
            "item_mean_vs_item_norm": pearson_and_spearman(item_mean_by_idx, v_norms),
            "item_norm_vs_hist_pos": pearson_and_spearman(v_norms, hist_pos_cnt[fb_ord_items]),
        }

        sep_ac = histogram_overlap_and_ks(sA, sCm)
        sep_dc = histogram_overlap_and_ks(sD, sCm)
        sep_ab = histogram_overlap_and_ks(sA, sB)
        sep_de = histogram_overlap_and_ks(sD, sE)
        sep_db = histogram_overlap_and_ks(sD, sB)
        sep_d_pm = histogram_overlap_and_ks(sD, sPm)
        win_pm = float(((sD > sPm).astype(np.float64) + 0.5 * (sD == sPm)).mean())

        entry = {
            "config_id": cid,
            "rank": cfg.rank,
            "reg_param": cfg.reg_param,
            "alpha": cfg.alpha,
            "rule_b_ndcg_at_10": ai["rule_b_ndcg_at_10"],
            "populations": {
                "A_hist_pos": score_summary_stats(sA),
                "B_hist_low": score_summary_stats(sB),
                "C_matched_D": score_summary_stats(sCm),
                "C_uniform": score_summary_stats(sCu),
                "D_val_pos": score_summary_stats(sD),
                "E_val_low": score_summary_stats(sE),
                "C_popmatch": score_summary_stats(sPm),
            },
            "separations": {
                "A_vs_C_matched_D": sep_ac,
                "D_vs_C_matched_D": sep_dc,
                "A_vs_B": sep_ab,
                "D_vs_E": sep_de,
                "D_vs_B": sep_db,
                "D_vs_C_popmatch": sep_d_pm,
                "within_user_win_rate_D_over_C_popmatch": win_pm,
                "auc_drop_train_to_val_pos_vs_C": float(sep_ac["auc"] - sep_dc["auc"]),
                "auc_drop_train_to_val_pos_vs_low": float(sep_ab["auc"] - sep_de["auc"]),
            },
            "item_level_associations": item_pop_corr,
        }
        compact_all8.append(entry)

        if cid == BEST_IMPLICIT_CONFIG_ID:
            best_scores_cache = {"A": sA, "B": sB, "Cm": sCm, "Cu": sCu, "D": sD, "E": sE, "Pm": sPm}
            mean_rb_user_factor = (item_mean_by_idx, v_norms, fb_ord_items)

    # 2. Detailed diagnostics for the best model (als_implicit_r64_reg0.05_a40)
    best_val = validate_factors(best_factors, h, snap.snapshot_id)
    sA = best_scores_cache["A"]
    sB = best_scores_cache["B"]
    sCm = best_scores_cache["Cm"]
    sCu = best_scores_cache["Cu"]
    sD = best_scores_cache["D"]
    sE = best_scores_cache["E"]
    sPm = best_scores_cache["Pm"]

    # Break down C into strict unobserved vs later appearing in D or E
    cm_in_d = pops["C_matched_D"]["in_val_pos_D"]
    cm_in_e = pops["C_matched_D"]["in_val_low_E"]
    cm_strict = ~pops["C_matched_D"]["in_any_val_warm"]
    cu_in_d = pops["C_uniform"]["in_val_pos_D"]
    cu_in_e = pops["C_uniform"]["in_val_low_E"]
    cu_strict = ~pops["C_uniform"]["in_any_val_warm"]

    # Break down E by exact rating (1, 2, 3) and B by exact rating (1, 2, 3)
    b_by_rating = {str(int(r)): score_summary_stats(sB[pops["B"]["rating"] == r]) for r in (1.0, 2.0, 3.0)}
    a_by_rating = {str(int(r)): score_summary_stats(sA[pops["A"]["rating"] == r]) for r in (4.0, 5.0)}
    e_by_rating = {str(int(r)): score_summary_stats(sE[pops["E"]["rating"] == r]) for r in (1.0, 2.0, 3.0)}

    # Overlap matrix between populations
    pop_map = {
        "A_hist_pos": sA,
        "B_hist_low": sB,
        "C_matched_D": sCm,
        "C_uniform": sCu,
        "D_val_pos": sD,
        "E_val_low": sE,
    }
    pair_overlaps = {}
    for p1, p2 in [
        ("A_hist_pos", "C_matched_D"),
        ("A_hist_pos", "B_hist_low"),
        ("A_hist_pos", "D_val_pos"),
        ("D_val_pos", "C_matched_D"),
        ("D_val_pos", "C_uniform"),
        ("D_val_pos", "B_hist_low"),
        ("D_val_pos", "E_val_low"),
        ("B_hist_low", "C_matched_D"),
        ("E_val_low", "C_matched_D"),
    ]:
        pair_overlaps[f"{p1}__vs__{p2}"] = histogram_overlap_and_ks(pop_map[p1], pop_map[p2])

    # Score distributions by item popularity tier across A, B, C_matched_D, D, E
    by_tier: Dict[str, Any] = {}
    pop_items_map = {
        "A_hist_pos": (pops["A"]["item_idx"], sA),
        "B_hist_low": (pops["B"]["item_idx"], sB),
        "C_matched_D": (pops["C_matched_D"]["item_idx"], sCm),
        "D_val_pos": (pops["D"]["item_idx"], sD),
        "E_val_low": (pops["E"]["item_idx"], sE),
    }
    for pname, (it_arr, sc_arr) in pop_items_map.items():
        by_tier[pname] = {}
        t_arr = tier_ids[it_arr]
        for t_id, t_name in enumerate(POP_TIER_ORDER):
            by_tier[pname][t_name] = score_summary_stats(sc_arr[t_arr == t_id])

    # Score distributions by user activity segment across A, B, C_matched_D, D, E
    by_seg: Dict[str, Any] = {}
    pop_users_map = {
        "A_hist_pos": (pops["A"]["user_idx"], sA),
        "B_hist_low": (pops["B"]["user_idx"], sB),
        "C_matched_D": (pops["C_matched_D"]["user_idx"], sCm),
        "D_val_pos": (pops["D"]["user_idx"], sD),
        "E_val_low": (pops["E"]["user_idx"], sE),
    }
    u_bins_all = h.user_activity_bins
    for pname, (u_arr, sc_arr) in pop_users_map.items():
        by_seg[pname] = {}
        ub = u_bins_all[u_arr]
        for b_name in ACTIVITY_BINS:
            by_seg[pname][b_name] = score_summary_stats(sc_arr[ub == b_name])

    # Train-to-validation separation change per segment and per tier
    sep_change_by_seg = {}
    for b_name in ACTIVITY_BINS:
        mA = u_bins_all[pops["A"]["user_idx"]] == b_name
        mCm = u_bins_all[pops["C_matched_D"]["user_idx"]] == b_name
        mD = u_bins_all[pops["D"]["user_idx"]] == b_name
        tr_sep = histogram_overlap_and_ks(sA[mA], sCm[mCm])
        va_sep = histogram_overlap_and_ks(sD[mD], sCm[mCm])
        sep_change_by_seg[b_name] = {
            "train_A_vs_C_auc": tr_sep["auc"],
            "val_D_vs_C_auc": va_sep["auc"],
            "auc_drop": float(tr_sep["auc"] - va_sep["auc"]),
            "train_A_vs_C_cohens_d": tr_sep["cohens_d"],
            "val_D_vs_C_cohens_d": va_sep["cohens_d"],
        }
    sep_change_by_tier = {}
    for t_id, t_name in enumerate(POP_TIER_ORDER):
        mA = tier_ids[pops["A"]["item_idx"]] == t_id
        mCm = tier_ids[pops["C_matched_D"]["item_idx"]] == t_id
        mD = tier_ids[pops["D"]["item_idx"]] == t_id
        tr_sep = histogram_overlap_and_ks(sA[mA], sCm[mCm])
        va_sep = histogram_overlap_and_ks(sD[mD], sCm[mCm])
        sep_change_by_tier[t_name] = {
            "train_A_vs_C_auc": tr_sep["auc"],
            "val_D_vs_C_auc": va_sep["auc"],
            "auc_drop": float(tr_sep["auc"] - va_sep["auc"]),
            "train_A_vs_C_cohens_d": tr_sep["cohens_d"],
            "val_D_vs_C_cohens_d": va_sep["cohens_d"],
        }

    # Within-user matched separation comparisons
    within_user_seps = {
        "A_vs_C_uniform": _within_user_matched_sep(pops["A"]["user_idx"], sA, pops["C_uniform"]["user_idx"], sCu),
        "D_vs_C_uniform": _within_user_matched_sep(pops["D"]["user_idx"], sD, pops["C_uniform"]["user_idx"], sCu),
        "A_vs_D": _within_user_matched_sep(pops["A"]["user_idx"], sA, pops["D"]["user_idx"], sD),
        "A_vs_B": _within_user_matched_sep(pops["A"]["user_idx"], sA, pops["B"]["user_idx"], sB),
        "D_vs_E": _within_user_matched_sep(pops["D"]["user_idx"], sD, pops["E"]["user_idx"], sE),
    }

    # Pair-level associations with item popularity on C_uniform, D, and A
    pair_pop_assocs = {}
    for pname, it_arr, sc_arr in [
        ("C_uniform", pops["C_uniform"]["item_idx"], sCu),
        ("C_matched_D", pops["C_matched_D"]["item_idx"], sCm),
        ("D_val_pos", pops["D"]["item_idx"], sD),
        ("A_hist_pos", pops["A"]["item_idx"], sA),
    ]:
        hp = hist_pos_cnt[it_arr]
        rp = recent_pos_cnt[it_arr]
        pair_pop_assocs[pname] = {
            "score_vs_hist_pos": pearson_and_spearman(sc_arr, hp),
            "score_vs_log_hist_pos": pearson_and_spearman(sc_arr, np.log1p(hp)),
            "score_vs_recent_pos": pearson_and_spearman(sc_arr, rp),
            "score_vs_log_recent_pos": pearson_and_spearman(sc_arr, np.log1p(rp)),
        }

    # Factor norms by item popularity tier & count deciles, and user activity segment
    item_mean_by_idx, v_norms_fb, fb_ord_items = mean_rb_user_factor
    norm_by_tier = {}
    for t_id, t_name in enumerate(POP_TIER_ORDER):
        m = tier_ids[fb_ord_items] == t_id
        norm_by_tier[t_name] = {
            "item_norm": norm_quantiles(v_norms_fb[m]),
            "item_mean_score_rb": norm_quantiles(item_mean_by_idx[m]),
            "hist_pos_mean": float(hist_pos_cnt[fb_ord_items[m]].mean()),
            "recent_pos_mean": float(recent_pos_cnt[fb_ord_items[m]].mean()),
        }

    # Item norms by hist_pos_count buckets
    hp_fb = hist_pos_cnt[fb_ord_items]
    norm_by_count_bucket = {}
    for lbl, lo, hi in [("1", 1, 1), ("2-5", 2, 5), ("6-20", 6, 20), ("21-100", 21, 100), ("101-500", 101, 500), ("501+", 501, 100000)]:
        m = (hp_fb >= lo) & (hp_fb <= hi)
        if m.any():
            norm_by_count_bucket[lbl] = {
                "num_items": int(m.sum()),
                "item_norm_mean": float(v_norms_fb[m].mean()),
                "item_norm_median": float(np.median(v_norms_fb[m])),
                "item_mean_score_mean": float(item_mean_by_idx[m].mean()),
            }

    # User factor norms across ALL factor-backed users and Rule B users by activity segment
    rb_u_rows = factor_row_lookup(best_factors.user_indices, h.num_users)[rb.user_indices]
    rb_u_norms = np.linalg.norm(best_factors.user_factors[rb_u_rows].astype(np.float64), axis=1)
    all_u_norms = np.linalg.norm(best_factors.user_factors.astype(np.float64), axis=1)
    norm_by_user_seg = {}
    for b_name in ACTIVITY_BINS:
        m = rb.activity_bins == b_name
        norm_by_user_seg[b_name] = norm_quantiles(rb_u_norms[m])
    user_norm_corr = {
        "rb_user_norm_vs_hist_pos": pearson_and_spearman(rb_u_norms, h.user_hist_pos[rb.user_indices].astype(np.float64)),
        "rb_user_norm_vs_hist_total": pearson_and_spearman(rb_u_norms, h.user_hist_total[rb.user_indices].astype(np.float64)),
        "all_user_norm_vs_hist_pos": pearson_and_spearman(all_u_norms, h.user_hist_pos[best_factors.user_indices].astype(np.float64)),
    }

    # 3. Popularity-controlled comparison (best model + original vs shuffled comparison)
    shuf42_factors, _ = permute_user_factors_within_bins(best_factors, rb, h, seed=42)
    shuf42_val = validate_factors(shuf42_factors, h, snap.snapshot_id)

    sD_shuf = score_pairs(shuf42_val, pops["D"]["user_idx"], pops["D"]["item_idx"])
    sPm_shuf = score_pairs(shuf42_val, pop_match["user_idx"], pop_match["control_item_idx"])
    # 1st sampled unmatched C item per D pair (109,277 pairs) for paired unmatched comparison
    c1_u = pops["C_matched_D"]["user_idx"][0::5]
    c1_i = pops["C_matched_D"]["item_idx"][0::5]
    sC1_orig = sCm[0::5]
    sC1_shuf = score_pairs(shuf42_val, c1_u, c1_i)

    def _pairwise_block(pos_s: np.ndarray, ctrl_s: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
        if mask is not None:
            pos_s = pos_s[mask]
            ctrl_s = ctrl_s[mask]
        if pos_s.size == 0:
            return {"n": 0}
        diff = pos_s - ctrl_s
        win = (pos_s > ctrl_s).astype(np.float64) + 0.5 * (pos_s == ctrl_s).astype(np.float64)
        return {
            "n": int(pos_s.size),
            "pos_mean": float(pos_s.mean()),
            "pos_median": float(np.median(pos_s)),
            "ctrl_mean": float(ctrl_s.mean()),
            "ctrl_median": float(np.median(ctrl_s)),
            "mean_diff": float(diff.mean()),
            "std_diff": float(diff.std(ddof=0)),
            "median_diff": float(np.median(diff)),
            "p25_diff": float(np.quantile(diff, 0.25)),
            "p75_diff": float(np.quantile(diff, 0.75)),
            "frac_pos_gt_ctrl": float((pos_s > ctrl_s).mean()),
            "frac_tie": float((pos_s == ctrl_s).mean()),
            "win_rate_with_ties": float(win.mean()),
            "pair_auc": roc_auc_from_scores(pos_s, ctrl_s),
        }

    pm_tier_ids = tier_ids[pops["D"]["item_idx"]]
    pm_u_bins = u_bins_all[pops["D"]["user_idx"]]
    in_cal = pop_match["in_caliper"]
    rec_diff = pop_match["target_recent_pos"] - pop_match["control_recent_pos"]

    pop_matched_detailed = {
        "matching_quality": pop_match["matching_quality"],
        "overall_orig": _pairwise_block(sD, sPm),
        "overall_shuf42": _pairwise_block(sD_shuf, sPm_shuf),
        "caliper_only_orig": _pairwise_block(sD, sPm, in_cal),
        "fallback_only_orig": _pairwise_block(sD, sPm, ~in_cal),
        "unmatched_C1_orig": _pairwise_block(sD, sC1_orig),
        "unmatched_C1_shuf42": _pairwise_block(sD_shuf, sC1_shuf),
        "by_tier_orig": {
            t_name: _pairwise_block(sD, sPm, pm_tier_ids == t_id) for t_id, t_name in enumerate(POP_TIER_ORDER)
        },
        "by_tier_shuf42": {
            t_name: _pairwise_block(sD_shuf, sPm_shuf, pm_tier_ids == t_id) for t_id, t_name in enumerate(POP_TIER_ORDER)
        },
        "by_activity_segment_orig": {
            b_name: _pairwise_block(sD, sPm, pm_u_bins == b_name) for b_name in ACTIVITY_BINS
        },
        "by_activity_segment_shuf42": {
            b_name: _pairwise_block(sD_shuf, sPm_shuf, pm_u_bins == b_name) for b_name in ACTIVITY_BINS
        },
        "stratified_by_recent_pop_diff_orig": {
            "target_more_recent_gt_5": _pairwise_block(sD, sPm, rec_diff > 5),
            "approx_balanced_recent_abs_le_5": _pairwise_block(sD, sPm, np.abs(rec_diff) <= 5),
            "control_more_recent_lt_neg5": _pairwise_block(sD, sPm, rec_diff < -5),
            "control_ge_target_recent": _pairwise_block(sD, sPm, rec_diff <= 0),
        },
        "stratified_by_recent_pop_diff_shuf42": {
            "target_more_recent_gt_5": _pairwise_block(sD_shuf, sPm_shuf, rec_diff > 5),
            "approx_balanced_recent_abs_le_5": _pairwise_block(sD_shuf, sPm_shuf, np.abs(rec_diff) <= 5),
            "control_more_recent_lt_neg5": _pairwise_block(sD_shuf, sPm_shuf, rec_diff < -5),
            "control_ge_target_recent": _pairwise_block(sD_shuf, sPm_shuf, rec_diff <= 0),
        },
    }

    # 4. Orig vs Shuf42 on common sampled pairs + 2000x2000 ANOVA grid
    orig_vs_shuf_pairs = {
        "D_val_pos": {
            **pearson_and_spearman(sD, sD_shuf),
            "mean_abs_diff": float(np.abs(sD - sD_shuf).mean()),
            "std_orig": float(sD.std(ddof=0)),
            "std_shuf": float(sD_shuf.std(ddof=0)),
            "std_diff": float((sD - sD_shuf).std(ddof=0)),
        },
        "C_popmatch": {
            **pearson_and_spearman(sPm, sPm_shuf),
            "mean_abs_diff": float(np.abs(sPm - sPm_shuf).mean()),
            "std_orig": float(sPm.std(ddof=0)),
            "std_shuf": float(sPm_shuf.std(ddof=0)),
            "std_diff": float((sPm - sPm_shuf).std(ddof=0)),
        },
        "C1_unmatched": {
            **pearson_and_spearman(sC1_orig, sC1_shuf),
            "mean_abs_diff": float(np.abs(sC1_orig - sC1_shuf).mean()),
            "std_orig": float(sC1_orig.std(ddof=0)),
            "std_shuf": float(sC1_shuf.std(ddof=0)),
            "std_diff": float((sC1_orig - sC1_shuf).std(ddof=0)),
        },
    }
    anova = two_way_anova_grid(best_factors, shuf42_factors, h, rb, n_users=2000, n_items=2000, seed=104)

    # Save exact score & factor-norm arrays for faithful histogram/scatter plotting
    np.savez(
        RESULTS_DIR / "plot_cache.npz",
        sA=sA.astype(np.float32),
        sB=sB.astype(np.float32),
        sCm=sCm.astype(np.float32),
        sCu=sCu.astype(np.float32),
        sD=sD.astype(np.float32),
        sE=sE.astype(np.float32),
        sPm=sPm.astype(np.float32),
        sD_shuf=sD_shuf.astype(np.float32),
        sPm_shuf=sPm_shuf.astype(np.float32),
        sC1_orig=sC1_orig.astype(np.float32),
        sC1_shuf=sC1_shuf.astype(np.float32),
        pm_tier_ids=pm_tier_ids.astype(np.int8),
        pm_rec_diff=rec_diff.astype(np.float32),
        fb_item_ids=fb_ord_items.astype(np.int32),
        fb_item_norms=v_norms_fb.astype(np.float32),
        fb_item_mean_score=item_mean_by_idx.astype(np.float32),
        fb_item_hist_pos=hist_pos_cnt[fb_ord_items].astype(np.int32),
        fb_item_recent_pos=recent_pos_cnt[fb_ord_items].astype(np.int32),
        fb_item_tier=tier_ids[fb_ord_items].astype(np.int8),
        rb_user_norms=rb_u_norms.astype(np.float32),
        rb_user_hist_pos=h.user_hist_pos[rb.user_indices].astype(np.int32),
        rb_user_bins=rb.activity_bins,
    )

    exp_c = {
        "diagnostic_id": DIAGNOSTIC_ID,
        "population_counts": pops["counts"],
        "all_8_implicit_summary": compact_all8,
        "best_model_detailed": {
            "config_id": BEST_IMPLICIT_CONFIG_ID,
            "populations": {
                "A_hist_pos": score_summary_stats(sA),
                "A_by_rating": a_by_rating,
                "B_hist_low": score_summary_stats(sB),
                "B_by_rating": b_by_rating,
                "C_matched_D_all": score_summary_stats(sCm),
                "C_matched_D_strict_nonval": score_summary_stats(sCm[cm_strict]),
                "C_matched_D_later_in_D": score_summary_stats(sCm[cm_in_d]),
                "C_matched_D_later_in_E": score_summary_stats(sCm[cm_in_e]),
                "C_uniform_all": score_summary_stats(sCu),
                "C_uniform_strict_nonval": score_summary_stats(sCu[cu_strict]),
                "C_uniform_later_in_D": score_summary_stats(sCu[cu_in_d]),
                "C_uniform_later_in_E": score_summary_stats(sCu[cu_in_e]),
                "D_val_pos": score_summary_stats(sD),
                "E_val_low": score_summary_stats(sE),
                "E_by_rating": e_by_rating,
            },
            "population_overlaps": pair_overlaps,
            "by_item_popularity_tier": by_tier,
            "by_user_activity_segment": by_seg,
            "train_to_val_separation_change_by_segment": sep_change_by_seg,
            "train_to_val_separation_change_by_tier": sep_change_by_tier,
            "within_user_matched_separations": within_user_seps,
            "pair_popularity_associations": pair_pop_assocs,
            "factor_norms_by_tier": norm_by_tier,
            "factor_norms_by_item_count_bucket": norm_by_count_bucket,
            "factor_norms_by_user_segment": norm_by_user_seg,
            "user_norm_correlations": user_norm_corr,
        },
        "popularity_matched_comparison": pop_matched_detailed,
        "orig_vs_shuf_on_common_pairs": orig_vs_shuf_pairs,
        "balanced_two_way_anova_2000x2000": anova,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    _write_json(RESULTS_DIR / "experiment_c.json", exp_c)
    return exp_c


def main() -> None:
    # Fail closed before expensive diagnostics if frozen public results already exist.
    for name in ("provenance.json", "experiment_a.json", "experiment_b.json", "experiment_c.json", "run_meta.json"):
        _refuse_overwrite(RESULTS_DIR / name, kind="result")
    t_total = time.perf_counter()
    prov, snap, refs = run_provenance_and_snapshot()
    print(f"[Provenance] HEAD={prov['git_head_short']} clean={prov['git_working_tree_clean']} verified={len(prov['implicit_artifacts'])} configs ({prov['elapsed_sec']}s)")
    exp_a = run_experiment_a(prov, snap, refs)
    print(f"[Experiment A] orig NDCG@10={exp_a['summary_metrics']['ndcg_at_10']['orig']:.5f}, shuf_mean={exp_a['summary_metrics']['ndcg_at_10']['shuf_mean']:.5f} ({exp_a['elapsed_sec']}s)")
    exp_b = run_experiment_b(prov, snap)
    print(f"[Experiment B] computed objective decomposition for {len(exp_b['configs'])} configs ({exp_b['elapsed_sec']}s)")
    exp_c = run_experiment_c(prov, snap)
    print(f"[Experiment C] popmatch win_rate={exp_c['popularity_matched_comparison']['overall_orig']['win_rate_with_ties']:.4f} vs shuf42={exp_c['popularity_matched_comparison']['overall_shuf42']['win_rate_with_ties']:.4f} ({exp_c['elapsed_sec']}s)")

    # Peak RSS in MiB (on macOS, ru_maxrss is in bytes!)
    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    meta = {
        "diagnostic_id": DIAGNOSTIC_ID,
        "total_elapsed_sec": round(time.perf_counter() - t_total, 3),
        "peak_rss_mib": round(rss_bytes / (1024 * 1024), 1),
        "timings_sec": {
            "provenance": prov["elapsed_sec"],
            "experiment_a": exp_a["elapsed_sec"],
            "experiment_b": exp_b["elapsed_sec"],
            "experiment_c": exp_c["elapsed_sec"],
        },
    }
    _write_json(RESULTS_DIR / "run_meta.json", meta)
    print(f"[Done] total={meta['total_elapsed_sec']}s, peak_rss={meta['peak_rss_mib']} MiB")


if __name__ == "__main__":
    main()
