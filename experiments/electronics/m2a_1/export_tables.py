"""Export flat machine-readable CSV tables from M2a.1 diagnostic JSON results."""

from __future__ import annotations

import csv
import json
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/."
        )



M2A1_DIR = Path(__file__).resolve().parent
RESULTS_DIR = M2A1_DIR / "results"
TABLES_DIR = M2A1_DIR / "tables"


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    prov = json.loads((RESULTS_DIR / "provenance.json").read_text())
    exp_a = json.loads((RESULTS_DIR / "experiment_a.json").read_text())
    exp_b = json.loads((RESULTS_DIR / "experiment_b.json").read_text())
    exp_c = json.loads((RESULTS_DIR / "experiment_c.json").read_text())
    supp = json.loads((RESULTS_DIR / "supplemental_checks.json").read_text())

    # 1. Experiment A overall metrics
    refs = prov["baseline_references_full_precision"]
    rows_a = []
    for k, sm in exp_a["summary_metrics"].items():
        rows_a.append(
            {
                "metric": k,
                "orig": sm["orig"],
                "shuf_42": exp_a["shuffled_runs"]["42"]["ranking_result"]["metrics"][k],
                "shuf_43": exp_a["shuffled_runs"]["43"]["ranking_result"]["metrics"][k],
                "shuf_44": exp_a["shuffled_runs"]["44"]["ranking_result"]["metrics"][k],
                "shuf_mean": sm["shuf_mean"],
                "shuf_min": sm["shuf_min"],
                "shuf_max": sm["shuf_max"],
                "abs_diff_orig_minus_shuf_mean": sm["abs_diff_orig_minus_shuf_mean"],
                "rel_change_shuf_mean_vs_orig": sm["rel_change_shuf_mean_vs_orig"],
                "hist_pop": refs["historical_popularity_rule_b_metrics"][k],
                "recent_pop": refs["recent_popularity_rule_b_metrics"][k],
            }
        )
    _write_csv(TABLES_DIR / "experiment_a_metrics.csv", rows_a)

    # 2. Experiment A activity segments
    rows_aseg = []
    for b, seg in exp_a["summary_segments_ndcg10"].items():
        boot = exp_a["exploratory_paired_bootstrap_by_segment"][b]
        rows_aseg.append(
            {
                "activity_bin": b,
                "num_users": seg["num_users"],
                "orig_ndcg10": seg["orig_ndcg10"],
                "shuf_mean_ndcg10": seg["shuf_mean_ndcg10"],
                "shuf_min_ndcg10": seg["shuf_min_ndcg10"],
                "shuf_max_ndcg10": seg["shuf_max_ndcg10"],
                "abs_diff_orig_minus_shuf_mean": seg["abs_diff_orig_minus_shuf_mean"],
                "rel_change": seg["rel_change_shuf_mean_vs_orig"],
                "boot_ci95_low": boot["ci95_low"],
                "boot_ci95_high": boot["ci95_high"],
                "hist_pop_ndcg10": seg["hist_pop_ndcg10"],
                "recent_pop_ndcg10": seg["recent_pop_ndcg10"],
            }
        )
    _write_csv(TABLES_DIR / "experiment_a_segments.csv", rows_aseg)

    # 3. Experiment B objective decomposition (all 8 models)
    supp_by_id = {r["config_id"]: r for r in supp["all_8_models_tier_spectrum_and_grad"]}
    rows_b = []
    for c in exp_b["configs"]:
        srow = supp_by_id[c["config_id"]]
        rows_b.append(
            {
                "config_id": c["config_id"],
                "rank": c["rank"],
                "reg_param": c["reg_param"],
                "alpha": c["alpha"],
                "num_factor_users": c["num_factor_users"],
                "num_factor_items": c["num_factor_items"],
                "num_positive_pairs": c["num_positive_pairs"],
                "num_unknown_pairs": c["num_unknown_pairs"],
                "L_positive": c["L_positive"],
                "L_unknown": c["L_unknown"],
                "L_reg": c["L_reg"],
                "L_reg_user": c["L_reg_user"],
                "L_reg_item": c["L_reg_item"],
                "L_total": c["L_total"],
                "frac_positive": c["frac_positive"],
                "frac_unknown": c["frac_unknown"],
                "frac_reg": c["frac_reg"],
                "unweighted_positive_mse": c["unweighted_positive_mse"],
                "unknown_mean_sq_score": c["unknown_mean_sq_score"],
                "positive_score_mean": c["positive_score_mean"],
                "positive_score_std": c["positive_score_std"],
                "user_norm_mean": c["user_norm_quantiles"]["mean"],
                "user_norm_p50": c["user_norm_quantiles"]["p50"],
                "user_norm_p95": c["user_norm_quantiles"]["p95"],
                "item_norm_mean": c["item_norm_quantiles"]["mean"],
                "item_norm_p50": c["item_norm_quantiles"]["p50"],
                "item_norm_p95": c["item_norm_quantiles"]["p95"],
                "weighted_user_norm_sq": c["weighted_user_norm_sq"],
                "weighted_item_norm_sq": c["weighted_item_norm_sq"],
                "aggregate_positive_weight": c["aggregate_positive_weight"],
                "aggregate_unknown_weight": c["aggregate_unknown_weight"],
                "weight_share_positive": c["weight_share_positive"],
                "rel_grad_user_fro": srow["rel_grad_user_fro"],
                "rel_grad_item_fro": srow["rel_grad_item_fro"],
                "rule_b_ndcg_at_10": c["rule_b_ndcg_at_10"],
                "rule_b_cov_at_10": c["rule_b_cov_at_10"],
                "relevant_target_factor_coverage": c["relevant_target_factor_coverage"],
            }
        )
    _write_csv(TABLES_DIR / "experiment_b_decomposition.csv", rows_b)

    # 4. Experiment C compact 8-model summary
    rows_c8 = []
    for m in exp_c["all_8_implicit_summary"]:
        p = m["populations"]
        sp = m["separations"]
        ia = m["item_level_associations"]
        rows_c8.append(
            {
                "config_id": m["config_id"],
                "rank": m["rank"],
                "reg_param": m["reg_param"],
                "alpha": m["alpha"],
                "rule_b_ndcg_at_10": m["rule_b_ndcg_at_10"],
                "A_mean": p["A_hist_pos"]["mean"],
                "B_mean": p["B_hist_low"]["mean"],
                "C_matched_mean": p["C_matched_D"]["mean"],
                "D_mean": p["D_val_pos"]["mean"],
                "D_frac_neg": p["D_val_pos"]["frac_negative"],
                "E_mean": p["E_val_low"]["mean"],
                "C_popmatch_mean": p["C_popmatch"]["mean"],
                "auc_A_vs_C": sp["A_vs_C_matched_D"]["auc"],
                "auc_D_vs_C": sp["D_vs_C_matched_D"]["auc"],
                "auc_A_vs_B": sp["A_vs_B"]["auc"],
                "auc_D_vs_E": sp["D_vs_E"]["auc"],
                "auc_D_vs_C_popmatch": sp["D_vs_C_popmatch"]["auc"],
                "win_rate_D_over_C_popmatch": sp["within_user_win_rate_D_over_C_popmatch"],
                "auc_drop_pos_vs_C": sp["auc_drop_train_to_val_pos_vs_C"],
                "item_mean_rho_hist_pos": ia["item_mean_vs_hist_pos"]["spearman_rho"],
                "item_mean_rho_recent_pos": ia["item_mean_vs_recent_pos"]["spearman_rho"],
                "item_norm_rho_hist_pos": ia["item_norm_vs_hist_pos"]["spearman_rho"],
            }
        )
    _write_csv(TABLES_DIR / "experiment_c_all8_summary.csv", rows_c8)

    # 5. Experiment C best model populations
    rows_cp = []
    for pname, stats in exp_c["best_model_detailed"]["populations"].items():
        if isinstance(stats, dict) and "n" in stats and stats["n"] > 0:
            rows_cp.append({"population": pname, **stats})
    _write_csv(TABLES_DIR / "experiment_c_best_populations.csv", rows_cp)

    # 6. Experiment C popularity-matched comparisons
    pm = exp_c["popularity_matched_comparison"]
    rows_pm = []
    for key in ("overall_orig", "overall_shuf42", "caliper_only_orig", "fallback_only_orig", "unmatched_C1_orig", "unmatched_C1_shuf42"):
        rows_pm.append({"stratum": key, **pm[key]})
    for k, d in pm["by_tier_orig"].items():
        rows_pm.append({"stratum": f"tier_orig_{k}", **d})
    for k, d in pm["by_tier_shuf42"].items():
        rows_pm.append({"stratum": f"tier_shuf42_{k}", **d})
    for k, d in pm["by_activity_segment_orig"].items():
        rows_pm.append({"stratum": f"seg_orig_{k}", **d})
    for k, d in pm["by_activity_segment_shuf42"].items():
        rows_pm.append({"stratum": f"seg_shuf42_{k}", **d})
    for k, d in pm["stratified_by_recent_pop_diff_orig"].items():
        rows_pm.append({"stratum": f"rec_orig_{k}", **d})
    for k, d in pm["stratified_by_recent_pop_diff_shuf42"].items():
        rows_pm.append({"stratum": f"rec_shuf42_{k}", **d})
    _write_csv(TABLES_DIR / "experiment_c_popmatch.csv", rows_pm)
    print(f"Exported 6 CSV tables to {TABLES_DIR}")


if __name__ == "__main__":
    main()
