#!/usr/bin/env python3
"""Evaluate Signed ALS personalization shrinkage on Validation (no new fits)."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/movielens/<namespace>/<run_id>/ "
            "(guidance only; alternate output roots are not implemented)."
        )

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib_ps import (  # noqa: E402
    REPO,
    RESULTS_DIR,
    install_read_guard,
    load_declaration,
    load_s1_validated,
    load_snap,
    paired_bootstrap_ci,
    write_json,
)

from src.evaluation.baselines import recommend_popularity_cohort  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    _per_user_metrics,
    _validate_recommendations,
    evaluate_ranking,
)
from src.evaluation.preference_auc import (  # noqa: E402
    build_pos_neg_by_user,
    eligible_users,
    macro_preference_auc,
)
from src.evaluation.scoring import (  # noqa: E402
    DEFAULT_TOP_K,
    recommend_cohort,
    score_pairs,
    select_cohort,
)
from src.evaluation.shrinkage import (  # noqa: E402
    global_mean_user_factor,
    score_decomposition,
    shrink_validated_factors,
)


def _per_user_ndcg10(snapshot, recs) -> np.ndarray:
    cohort, hits = _validate_recommendations(snapshot, recs, (10,))
    rel = np.diff(cohort.target_indptr).astype(np.int64)
    return _per_user_metrics(hits, rel, (10,))["ndcg_at_10"]


def _overlap_at_k(recs_a, recs_b, k: int = 10) -> float:
    n = recs_a.items.shape[0]
    overlaps: List[float] = []
    for i in range(n):
        sa = set(recs_a.items[i, :k][recs_a.items[i, :k] >= 0].tolist())
        sb = set(recs_b.items[i, :k][recs_b.items[i, :k] >= 0].tolist())
        overlaps.append(len(sa & sb) / float(k))
    return float(np.mean(overlaps)) if n else float("nan")


def _n_distinct_at_k(recs, k: int = 10) -> int:
    items = recs.items[:, :k]
    return int(np.unique(items[items >= 0]).size)


def _save_top20(runs_root: Path, model_name: str, recs, run_ts: str) -> Path:
    runs_root.mkdir(parents=True, exist_ok=True)
    out = runs_root / f"{model_name}_{run_ts}_top20.npz"
    np.savez(
        out,
        snapshot_id=np.array(recs.snapshot_id),
        model_name=np.array(model_name),
        cohort_name=np.array(recs.cohort_name),
        eval_user_ids=recs.eval_user_ids,
        user_indices=recs.user_indices,
        items=recs.items[:, :20],
        sources=recs.sources[:, :20],
    )
    return out


def _target_bins(snapshot, recs, per_user_ndcg: np.ndarray) -> Dict[str, Any]:
    cohort = snapshot.cohorts["rule_b"]
    rel = np.diff(cohort.target_indptr).astype(np.int64)
    _, hits = _validate_recommendations(snapshot, recs, (10,))
    per = _per_user_metrics(hits, rel, (10,))
    out: Dict[str, Any] = {}
    for lo, hi, name in ((1, 1, "1"), (2, 4, "2-4"), (5, 9, "5-9"), (10, 19, "10-19"), (20, 49, "20-49"), (50, None, "50+")):
        mask = rel >= lo if hi is None else (rel >= lo) & (rel <= hi)
        n = int(mask.sum())
        out[name] = {
            "num_users": n,
            "ndcg_at_10": float(per_user_ndcg[mask].mean()) if n else None,
            "precision_at_10": float(per["precision_at_10"][mask].mean()) if n else None,
            "recall_at_10": float(per["recall_at_10"][mask].mean()) if n else None,
        }
    return out


def _list_agreement(a_items: np.ndarray, b_items: np.ndarray, k: int = 20) -> Dict[str, Any]:
    n = a_items.shape[0]
    exact = 0
    mean_overlap = 0.0
    for i in range(n):
        aa = a_items[i, :k]
        bb = b_items[i, :k]
        if np.array_equal(aa, bb):
            exact += 1
        sa = set(aa[aa >= 0].tolist())
        sb = set(bb[bb >= 0].tolist())
        mean_overlap += len(sa & sb) / float(k)
    return {
        "n_users": n,
        "exact_topk_lists": exact,
        "exact_topk_frac": exact / max(n, 1),
        "mean_set_overlap_at_k": mean_overlap / max(n, 1),
        "k": k,
    }


def main() -> None:
    _refuse_overwrite(RESULTS_DIR / "shrinkage_eval_summary.json", kind="result")
    _refuse_overwrite(RESULTS_DIR / "selection.json", kind="result")
    decl = load_declaration()
    install_read_guard()
    snap = load_snap()
    history = snap.history
    exp_id = decl["experiment_id"]
    run_ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    reps = int(decl["evaluation"]["bootstrap_reps"])
    boot_seed = int(decl["evaluation"]["bootstrap_seed"])
    k = DEFAULT_TOP_K

    rule_b = snap.cohorts["rule_b"]
    rule_a = snap.cohorts["rule_a"]
    pop_check = {
        "rule_b_users": int(rule_b.eval_user_ids.size),
        "rule_b_targets": int(np.diff(rule_b.target_indptr).sum()),
    }
    assert pop_check["rule_b_users"] == decl["evaluation"]["rule_b_users_expected"]
    assert pop_check["rule_b_targets"] == decl["evaluation"]["rule_b_targets_expected"]

    base = load_s1_validated(decl, snap)
    xbar = global_mean_user_factor(base.user_factors)
    factor_info = {
        "n_factor_users": int(base.user_factors.shape[0]),
        "n_factor_items": int(base.item_factors.shape[0]),
        "dim": int(base.dim),
        "xbar_norm": float(np.linalg.norm(xbar.astype(np.float64))),
        "exact_zero_users": int(np.sum(np.linalg.norm(base.user_factors, axis=1) == 0)),
        "exact_zero_items": int(np.sum(np.linalg.norm(base.item_factors, axis=1) == 0)),
        "mapping_version": base.mapping_version,
        "factors_sha256": decl["source_model"]["factors_sha256"],
    }

    # Popularity reference
    rec_rp_a = recommend_popularity_cohort(history, snap.snapshot_id, rule_a, "recent_popularity", k)
    rec_rp = select_cohort(rec_rp_a, rule_b)
    rp_metrics = evaluate_ranking(snap, rec_rp)
    rp_ndcg = _per_user_ndcg10(snap, rec_rp)
    rp_ndcg10 = float(rp_metrics["metrics"]["ndcg_at_10"])

    # Preference cohort
    by_user = build_pos_neg_by_user(
        snap.warm_rating_user_idx, snap.warm_rating_item_idx, snap.warm_rating_true
    )
    eligible = eligible_users(by_user)
    cohort_path = REPO / "experiments/movielens/movielens_feedback_benchmark/results/preference_common_cohort.json"
    frozen = json_load(cohort_path)
    common_users = [int(u) for u in frozen["user_indices"]]
    assert len(common_users) == decl["evaluation"]["preference_common_cohort_expected"]
    assert len(eligible) == decl["evaluation"]["preference_eligible_expected"]

    runs_root = (
        REPO
        / decl["namespaces"]["runs_root"]
        / decl["dataset"]["snapshot_id"]
        / exp_id
    )

    gamma_order = ["S1-G000", "S1-G025", "S1-G050", "S1-G075", "S1-G100"]
    results: Dict[str, Any] = {}
    recs_b: Dict[str, Any] = {}
    per_user_ndcg: Dict[str, np.ndarray] = {}
    per_user_auc: Dict[str, Dict[str, float]] = {}

    for cid in gamma_order:
        gamma = float(decl["gamma_matrix"][cid]["gamma"])
        vf, sinfo = shrink_validated_factors(base, gamma)
        rec_a = recommend_cohort(history, snap.snapshot_id, rule_a, vf, cid, k)
        rec_b = select_cohort(rec_a, rule_b)
        ranking = evaluate_ranking(snap, rec_b)
        ndcg_u = _per_user_ndcg10(snap, rec_b)

        def score_fn(u: int, items: List[int], _vf=vf):
            ui = np.full(len(items), u, dtype=np.int64)
            return score_pairs(_vf, ui, np.asarray(items, dtype=np.int64))

        auc_common = macro_preference_auc(by_user, common_users, score_fn)
        auc_full = macro_preference_auc(by_user, eligible, score_fn)

        results[cid] = {
            "gamma": gamma,
            "role": decl["gamma_matrix"][cid]["role"],
            "new_experiment": decl["gamma_matrix"][cid]["new_experiment"],
            "shrink_info": sinfo,
            "rule_b": ranking,
            "preference_common": {k: v for k, v in auc_common.items() if k != "per_user_auc"},
            "preference_full_eligible": {k: v for k, v in auc_full.items() if k != "per_user_auc"},
            "overlap_rp90_at_10": _overlap_at_k(rec_b, rec_rp, 10),
            "n_distinct_items_at_10": _n_distinct_at_k(rec_b, 10),
            "top20_path": str(_save_top20(runs_root, cid, rec_b, run_ts)),
        }
        recs_b[cid] = rec_b
        per_user_ndcg[cid] = ndcg_u
        per_user_auc[cid] = auc_common.get("per_user_auc") or {}

    # Endpoint overlaps among gammas
    for cid in gamma_order:
        results[cid]["overlap_S1G100_at_10"] = _overlap_at_k(recs_b[cid], recs_b["S1-G100"], 10)
        results[cid]["overlap_S1G000_at_10"] = _overlap_at_k(recs_b[cid], recs_b["S1-G000"], 10)

    # Endpoint verification vs historical benchmark numbers
    hist = decl["endpoint_verification"]
    endpoint_check = {
        "gamma1_ndcg10": float(results["S1-G100"]["rule_b"]["metrics"]["ndcg_at_10"]),
        "gamma0_ndcg10": float(results["S1-G000"]["rule_b"]["metrics"]["ndcg_at_10"]),
        "gamma1_auc": results["S1-G100"]["preference_common"]["macro_auc"],
        "gamma0_auc": results["S1-G000"]["preference_common"]["macro_auc"],
        "hist_ndcg_S1": hist["historical_ndcg10_S1"],
        "hist_ndcg_item_mean": hist["historical_ndcg10_item_mean"],
        "hist_auc_S1": hist["historical_auc_S1"],
        "hist_auc_item_mean": hist["historical_auc_item_mean"],
        "ndcg_g1_abs_diff_vs_hist": abs(
            float(results["S1-G100"]["rule_b"]["metrics"]["ndcg_at_10"]) - hist["historical_ndcg10_S1"]
        ),
        "ndcg_g0_abs_diff_vs_hist": abs(
            float(results["S1-G000"]["rule_b"]["metrics"]["ndcg_at_10"]) - hist["historical_ndcg10_item_mean"]
        ),
        "auc_g1_abs_diff_vs_hist": abs(
            float(results["S1-G100"]["preference_common"]["macro_auc"]) - hist["historical_auc_S1"]
        ),
        "auc_g0_abs_diff_vs_hist": abs(
            float(results["S1-G000"]["preference_common"]["macro_auc"]) - hist["historical_auc_item_mean"]
        ),
        "list_agreement_note": "Endpoints rescored with same infrastructure; compare metrics to historical.",
    }
    # Strict float equality tolerance for metric reproduction
    endpoint_check["ndcg_endpoints_ok"] = (
        endpoint_check["ndcg_g1_abs_diff_vs_hist"] < 1e-12
        and endpoint_check["ndcg_g0_abs_diff_vs_hist"] < 1e-12
    )
    endpoint_check["auc_endpoints_ok"] = (
        endpoint_check["auc_g1_abs_diff_vs_hist"] < 1e-12
        and endpoint_check["auc_g0_abs_diff_vs_hist"] < 1e-12
    )

    # Also compare gamma=1 factors identity: interpolated uf must equal original
    vf1, _ = shrink_validated_factors(base, 1.0)
    vf0, _ = shrink_validated_factors(base, 0.0)
    endpoint_check["gamma1_user_factors_identical"] = bool(np.array_equal(vf1.user_factors, base.user_factors))
    endpoint_check["gamma0_all_rows_equal_xbar"] = bool(
        np.allclose(vf0.user_factors, xbar[None, :], rtol=0, atol=0)
        or np.array_equal(vf0.user_factors, np.broadcast_to(xbar, vf0.user_factors.shape))
    )
    # float32 mean broadcast
    endpoint_check["gamma0_all_rows_equal_xbar"] = bool(np.all(vf0.user_factors == vf0.user_factors[0])) and bool(
        np.allclose(vf0.user_factors[0].astype(np.float64), xbar.astype(np.float64), rtol=0, atol=1e-7)
    )

    # Paired comparisons
    paired_ndcg: Dict[str, Any] = {}
    paired_auc: Dict[str, Any] = {}
    intermediates = ["S1-G025", "S1-G050", "S1-G075"]
    for cid in intermediates:
        paired_ndcg[f"{cid}_vs_RP90"] = paired_bootstrap_ci(per_user_ndcg[cid], rp_ndcg, reps, boot_seed)
        paired_ndcg[f"{cid}_vs_S1G100"] = paired_bootstrap_ci(
            per_user_ndcg[cid], per_user_ndcg["S1-G100"], reps, boot_seed
        )
        paired_ndcg[f"{cid}_vs_S1G000"] = paired_bootstrap_ci(
            per_user_ndcg[cid], per_user_ndcg["S1-G000"], reps, boot_seed
        )
        # AUC paired on common users
        users = [u for u in common_users if str(u) in per_user_auc[cid] and str(u) in per_user_auc["S1-G100"]]
        a = np.array([per_user_auc[cid][str(u)] for u in users])
        b1 = np.array([per_user_auc["S1-G100"][str(u)] for u in users])
        b0 = np.array([per_user_auc["S1-G000"][str(u)] for u in users])
        paired_auc[f"{cid}_vs_S1G100"] = paired_bootstrap_ci(a, b1, reps, boot_seed)
        paired_auc[f"{cid}_vs_S1G000"] = paired_bootstrap_ci(a, b0, reps, boot_seed)

    # Also endpoints vs RP90
    paired_ndcg["S1-G100_vs_RP90"] = paired_bootstrap_ci(per_user_ndcg["S1-G100"], rp_ndcg, reps, boot_seed)
    paired_ndcg["S1-G000_vs_RP90"] = paired_bootstrap_ci(per_user_ndcg["S1-G000"], rp_ndcg, reps, boot_seed)

    # Strongest intermediate
    strongest = max(intermediates, key=lambda c: results[c]["rule_b"]["metrics"]["ndcg_at_10"])
    # exact tie -> larger gamma
    best_ndcg = results[strongest]["rule_b"]["metrics"]["ndcg_at_10"]
    tied = [c for c in intermediates if results[c]["rule_b"]["metrics"]["ndcg_at_10"] == best_ndcg]
    if len(tied) > 1:
        strongest = max(tied, key=lambda c: float(decl["gamma_matrix"][c]["gamma"]))

    rp_ref = float(decl["selection"]["rp90_baseline_ndcg10"])
    practical_thresh = 1.03 * rp_ref
    strong_ndcg = float(results[strongest]["rule_b"]["metrics"]["ndcg_at_10"])
    selection = {
        "strongest_intermediate": strongest,
        "strongest_gamma": float(decl["gamma_matrix"][strongest]["gamma"]),
        "ndcg_at_10": strong_ndcg,
        "exceeds_S1G100": strong_ndcg > float(results["S1-G100"]["rule_b"]["metrics"]["ndcg_at_10"]),
        "exceeds_S1G000": strong_ndcg > float(results["S1-G000"]["rule_b"]["metrics"]["ndcg_at_10"]),
        "exceeds_RP90": strong_ndcg > rp_ndcg10,
        "meets_plus3pct_practical": strong_ndcg >= practical_thresh,
        "practical_threshold_ndcg10": practical_thresh,
        "rp90_ndcg10_observed": rp_ndcg10,
        "promote_shrinkage_candidate": bool(
            strong_ndcg > float(results["S1-G100"]["rule_b"]["metrics"]["ndcg_at_10"])
            and strong_ndcg > float(results["S1-G000"]["rule_b"]["metrics"]["ndcg_at_10"])
            and strong_ndcg >= practical_thresh
        ),
    }

    # Target-count bins for strongest intermediate
    target_bins = {
        strongest: {
            "bins": _target_bins(snap, recs_b[strongest], per_user_ndcg[strongest]),
            "paired_vs_S1G100": paired_ndcg[f"{strongest}_vs_S1G100"],
            "paired_vs_S1G000": paired_ndcg[f"{strongest}_vs_S1G000"],
            "paired_vs_RP90": paired_ndcg[f"{strongest}_vs_RP90"],
            "bin_paired_mean_diff_vs_refs": {},
        }
    }
    # per-bin paired mean diffs (point estimates)
    rel = np.diff(rule_b.target_indptr).astype(np.int64)
    for lo, hi, name in ((1, 1, "1"), (2, 4, "2-4"), (5, 9, "5-9"), (10, 19, "10-19"), (20, 49, "20-49"), (50, None, "50+")):
        mask = rel >= lo if hi is None else (rel >= lo) & (rel <= hi)
        if not mask.any():
            continue
        target_bins[strongest]["bin_paired_mean_diff_vs_refs"][name] = {
            "vs_S1G100": float(per_user_ndcg[strongest][mask].mean() - per_user_ndcg["S1-G100"][mask].mean()),
            "vs_S1G000": float(per_user_ndcg[strongest][mask].mean() - per_user_ndcg["S1-G000"][mask].mean()),
            "vs_RP90": float(per_user_ndcg[strongest][mask].mean() - rp_ndcg[mask].mean()),
            "n": int(mask.sum()),
        }

    # Score-component magnitude (eligible catalog sample over Rule B users with factors)
    g_all = []
    d_all = []
    abs_g = []
    abs_d = []
    for u in rule_b.user_indices.tolist():
        ur = int(base.user_factor_row[u])
        if ur < 0:
            continue
        g, d = score_decomposition(base.user_factors[ur], base.item_factors, xbar)
        # mask seen
        seen = history.seen_indices[history.seen_indptr[u] : history.seen_indptr[u + 1]]
        # item_cols are catalog indices; build mask over factor-backed items
        backed = base.item_cols
        keep = np.ones(backed.size, dtype=bool)
        if seen.size:
            # mark seen backed items
            seen_set = set(seen.tolist())
            keep = np.array([int(ii) not in seen_set for ii in backed.tolist()], dtype=bool)
        g_k = g[keep]
        d_k = d[keep]
        g_all.append(g_k)
        d_all.append(d_k)
        abs_g.append(np.abs(g_k))
        abs_d.append(np.abs(d_k))
    g_cat = np.concatenate(g_all) if g_all else np.array([])
    d_cat = np.concatenate(d_all) if d_all else np.array([])
    ag = np.concatenate(abs_g) if abs_g else np.array([])
    ad = np.concatenate(abs_d) if abs_d else np.array([])

    def _q(arr: np.ndarray) -> Dict[str, float]:
        if arr.size == 0:
            return {}
        return {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "p10": float(np.quantile(arr, 0.10)),
            "p50": float(np.quantile(arr, 0.50)),
            "p90": float(np.quantile(arr, 0.90)),
        }

    score_components = {
        "n_score_entries": int(g_cat.size),
        "global_component_g": _q(g_cat),
        "deviation_component_d": _q(d_cat),
        "abs_g": _q(ag),
        "abs_d": _q(ad),
        "mean_abs_d_over_mean_abs_g": float(ad.mean() / ag.mean()) if ag.size and ag.mean() != 0 else None,
        "note": "Over unseen factor-backed items for Rule B users with user factors; gamma=0.5 is not half the ranking information.",
    }

    summary = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment_id": exp_id,
        "declaration_sha256": decl["declaration_sha256"],
        "population_check": pop_check,
        "factor_info": factor_info,
        "endpoint_verification": endpoint_check,
        "recent_popularity": {
            "ndcg_at_10": rp_ndcg10,
            "metrics": rp_metrics["metrics"],
            "coverage_at_10": rp_metrics["metrics"].get("catalog_coverage_at_10"),
        },
        "gamma_results": results,
        "paired_ndcg": paired_ndcg,
        "paired_auc": paired_auc,
        "selection": selection,
        "target_bins": target_bins,
        "score_components": score_components,
        "new_scoring_configurations": 3,
        "new_als_fits": 0,
        "test_scoring": False,
    }
    write_json(RESULTS_DIR / "shrinkage_eval_summary.json", summary)
    write_json(RESULTS_DIR / "gamma_metrics.json", results)
    write_json(RESULTS_DIR / "paired_comparisons.json", {"ndcg": paired_ndcg, "auc": paired_auc})
    write_json(RESULTS_DIR / "endpoint_verification.json", endpoint_check)
    write_json(RESULTS_DIR / "selection.json", selection)
    print(f"Shrinkage evaluation complete -> {RESULTS_DIR / 'shrinkage_eval_summary.json'}")
    print("selection:", selection)


def json_load(path: Path) -> Dict[str, Any]:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
