"""Read-only collector summarizing MovieLens Stage B results + Electronics Validation reference numbers."""

from __future__ import annotations

import json
from pathlib import Path

M5_1_DIR = Path("experiments/movielens/m5_1")


def main() -> None:
    audit = json.loads((M5_1_DIR / "data_audit.json").read_text(encoding="utf-8"))
    base = json.loads((M5_1_DIR / "baseline_results.json").read_text(encoding="utf-8"))
    als = json.loads((M5_1_DIR / "als_eval_and_diag_results.json").read_text(encoding="utf-8"))

    # Read-only Electronics Validation references from stored M1/M2a/M2a.1 artifacts
    el_m2a_val_als_dir = Path("artifacts/protocol_v1/runs/dev_train_to_val/als_benchmark/20261203T230116Z_b154ce65")
    el_m2a_extra = json.loads((el_m2a_val_als_dir / "extra.json").read_text(encoding="utf-8"))
    el_exp_a = json.loads(Path("experiments/electronics/m2a_1/results/experiment_a.json").read_text(encoding="utf-8"))
    el_exp_b = json.loads(Path("experiments/electronics/m2a_1/results/experiment_b.json").read_text(encoding="utf-8"))
    el_exp_c = json.loads(Path("experiments/electronics/m2a_1/results/experiment_c.json").read_text(encoding="utf-8"))
    el_dataset = json.loads(Path("data/processed/protocol_v1/dataset_manifest.json").read_text(encoding="utf-8"))
    el_split = json.loads(Path("data/processed/protocol_v1/splits/g1/split_manifest.json").read_text(encoding="utf-8"))
    el_dev_elig = json.loads(Path("data/processed/protocol_v1/snapshots/dev_train_to_val/evaluation/eligibility_diagnostics.json").read_text(encoding="utf-8"))
    el_dev_snap = json.loads(Path("data/processed/protocol_v1/snapshots/dev_train_to_val/snapshot_manifest.json").read_text(encoding="utf-8"))
    el_rp_rk = json.loads(Path("artifacts/protocol_v1/runs/dev_train_to_val/recent_popularity/20261203T222721Z_9a6a3f32/ranking_metrics.json").read_text(encoding="utf-8"))
    el_hp_rk = json.loads(Path("artifacts/protocol_v1/runs/dev_train_to_val/historical_popularity/20261203T222720Z_8e2d5682/ranking_metrics.json").read_text(encoding="utf-8"))
    el_rand_rk = json.loads(Path("artifacts/protocol_v1/runs/dev_train_to_val/random/20261203T222719Z_ff4c5348/ranking_metrics.json").read_text(encoding="utf-8"))
    el_best_als_entry = el_m2a_extra["selection"]["ranking_by_family"]["als_implicit"]
    el_best_als_dir = next(e["run_dir"] for e in el_m2a_extra["ledger"] if e["config_id"] == el_best_als_entry["config_id"])
    el_best_als_rk = json.loads((Path(el_best_als_dir) / "ranking_metrics.json").read_text(encoding="utf-8"))

    print("=== MOVIELENS VALIDATION RULE B METRICS ===")
    for name in ("random", "historical_popularity", "recent_popularity"):
        m = base["models"][name]["cohorts"]["rule_b"]["metrics"]
        print(f"{name:30s} P@5={m['precision_at_5']:.6f} R@5={m['recall_at_5']:.6f} N@5={m['ndcg_at_5']:.6f} | "
              f"P@10={m['precision_at_10']:.6f} R@10={m['recall_at_10']:.6f} N@10={m['ndcg_at_10']:.6f} Cov@10={m['catalog_coverage_at_10']:.6f} | "
              f"P@20={m['precision_at_20']:.6f} R@20={m['recall_at_20']:.6f} N@20={m['ndcg_at_20']:.6f}")
    for cid in ("als_implicit_r32_reg0.05_a10", "als_implicit_r64_reg0.05_a40", "als_implicit_r64_reg1_a40"):
        m = als["als_configs"][cid]["cohorts"]["rule_b"]["metrics"]
        d_rp = als["als_configs"][cid]["diff_vs_recent_pop"]
        d_hp = als["als_configs"][cid]["diff_vs_hist_pop"]
        print(f"{cid:30s} P@5={m['precision_at_5']:.6f} R@5={m['recall_at_5']:.6f} N@5={m['ndcg_at_5']:.6f} | "
              f"P@10={m['precision_at_10']:.6f} R@10={m['recall_at_10']:.6f} N@10={m['ndcg_at_10']:.6f} Cov@10={m['catalog_coverage_at_10']:.6f} | "
              f"P@20={m['precision_at_20']:.6f} R@20={m['recall_at_20']:.6f} N@20={m['ndcg_at_20']:.6f} | "
              f"vs_RP={d_rp['abs']:+.6f} ({d_rp['rel']:+.2%}) | vs_HP={d_hp['abs']:+.6f} ({d_hp['rel']:+.2%})")
    sm = als["personalization_diagnostic"]["shuffled_rule_b"]["metrics"]
    print(f"{'best_als_shuffled_s42':30s} P@5={sm['precision_at_5']:.6f} R@5={sm['recall_at_5']:.6f} N@5={sm['ndcg_at_5']:.6f} | "
          f"P@10={sm['precision_at_10']:.6f} R@10={sm['recall_at_10']:.6f} N@10={sm['ndcg_at_10']:.6f} Cov@10={sm['catalog_coverage_at_10']:.6f} | "
          f"P@20={sm['precision_at_20']:.6f} R@20={sm['recall_at_20']:.6f} N@20={sm['ndcg_at_20']:.6f}")

    print("\n=== MOVIELENS COLD USERS ===")
    for name in ("random", "historical_popularity", "recent_popularity"):
        m = base["models"][name]["cohorts"]["cold_users"]["metrics"]
        print(f"{name:30s} P@5={m['precision_at_5']:.6f} R@5={m['recall_at_5']:.6f} N@5={m['ndcg_at_5']:.6f} | "
              f"P@10={m['precision_at_10']:.6f} R@10={m['recall_at_10']:.6f} N@10={m['ndcg_at_10']:.6f} Cov@10={m['catalog_coverage_at_10']:.6f} | "
              f"P@20={m['precision_at_20']:.6f} R@20={m['recall_at_20']:.6f} N@20={m['ndcg_at_20']:.6f}")

    print("\n=== MOVIELENS ACTIVITY SEGMENTS (NDCG@10) ===")
    for b in ("1-2", "3-4", "5-9", "10-19", "20+"):
        rp_b = base["models"]["recent_popularity"]["cohorts"]["rule_b"]["user_activity_segments"][b]
        hp_b = base["models"]["historical_popularity"]["cohorts"]["rule_b"]["user_activity_segments"][b]
        a1_b = als["als_configs"]["als_implicit_r32_reg0.05_a10"]["cohorts"]["rule_b"]["user_activity_segments"][b]
        a2_b = als["als_configs"]["als_implicit_r64_reg0.05_a40"]["cohorts"]["rule_b"]["user_activity_segments"][b]
        a3_b = als["als_configs"]["als_implicit_r64_reg1_a40"]["cohorts"]["rule_b"]["user_activity_segments"][b]
        sh_b = als["personalization_diagnostic"]["shuffled_rule_b"]["user_activity_segments"][b]
        print(f"{b:6s} n={rp_b['num_users']:3d} tgts={rp_b['total_relevant_targets']:5d} | "
              f"HP={str(round(hp_b['metrics']['ndcg_at_10'], 5)) if hp_b['metrics']['ndcg_at_10'] is not None else 'None':7s} "
              f"RP={str(round(rp_b['metrics']['ndcg_at_10'], 5)) if rp_b['metrics']['ndcg_at_10'] is not None else 'None':7s} "
              f"ALS1={str(round(a1_b['metrics']['ndcg_at_10'], 5)) if a1_b['metrics']['ndcg_at_10'] is not None else 'None':7s} "
              f"ALS2={str(round(a2_b['metrics']['ndcg_at_10'], 5)) if a2_b['metrics']['ndcg_at_10'] is not None else 'None':7s} "
              f"ALS3={str(round(a3_b['metrics']['ndcg_at_10'], 5)) if a3_b['metrics']['ndcg_at_10'] is not None else 'None':7s} "
              f"SHUF={str(round(sh_b['metrics']['ndcg_at_10'], 5)) if sh_b['metrics']['ndcg_at_10'] is not None else 'None':7s}")

    print("\n=== MOVIELENS FINE 20+ BREAKDOWN (NDCG@10) ===")
    fine = als["personalization_diagnostic"]["fine_activity_segments_rule_b"]
    for b in ("lt20", "20-49", "50-99", "100-199", "200+"):
        print(f"{b:8s} n={fine['recent_popularity'][b]['num_users']:3d} | "
              f"RP={fine['recent_popularity'][b]['ndcg_at_10']:.5f} "
              f"HP={fine['historical_popularity'][b]['ndcg_at_10']:.5f} "
              f"ALS1={fine['als_implicit_r32_reg0.05_a10'][b]['ndcg_at_10']:.5f} "
              f"ALS2={fine['als_implicit_r64_reg0.05_a40'][b]['ndcg_at_10']:.5f} "
              f"ALS3={fine['als_implicit_r64_reg1_a40'][b]['ndcg_at_10']:.5f} "
              f"SHUF={fine['als_implicit_r32_reg0.05_a10_shuffled'][b]['ndcg_at_10']:.5f}")

    print("\n=== MOVIELENS ITEM POPULARITY TIERS (RULE B @10) ===")
    for label, tiers in [
        ("recent_popularity", base["models"]["recent_popularity"]["cohorts"]["rule_b"]["item_popularity_tiers"]["tiers"]),
        ("historical_popularity", base["models"]["historical_popularity"]["cohorts"]["rule_b"]["item_popularity_tiers"]["tiers"]),
        ("als_r32_a10_reg0.05", als["als_configs"]["als_implicit_r32_reg0.05_a10"]["cohorts"]["rule_b"]["item_popularity_tiers"]["tiers"]),
        ("als_r64_a40_reg0.05", als["als_configs"]["als_implicit_r64_reg0.05_a40"]["cohorts"]["rule_b"]["item_popularity_tiers"]["tiers"]),
        ("als_r64_a40_reg1.00", als["als_configs"]["als_implicit_r64_reg1_a40"]["cohorts"]["rule_b"]["item_popularity_tiers"]["tiers"]),
        ("best_als_shuffled", als["personalization_diagnostic"]["shuffled_rule_b"]["item_popularity_tiers"]["tiers"]),
    ]:
        print(f"{label:22s}", {t: {"tgts": tiers[t]["relevant_targets"], "hits": tiers[t]["retrieved_targets"], "recall": round(tiers[t]["target_level_recall"], 5), "rec_share": round(tiers[t]["recommended_slot_share"], 5)} for t in ("head", "mid_tail", "tail")})

    print("\n=== MOVIELENS OBJECTIVE & TIMING ===")
    for cid, d in als["als_configs"].items():
        print(cid, "coverage=", d["cohorts"]["rule_b"]["factor_coverage"], "timings=", d["timings_sec"])
        print("  obj=", {k: round(als["personalization_diagnostic"]["objective_decompositions"][cid][k], 4) if isinstance(als["personalization_diagnostic"]["objective_decompositions"][cid][k], float) else als["personalization_diagnostic"]["objective_decompositions"][cid][k] for k in ("frac_positive", "frac_unknown", "frac_reg", "positive_score_mean", "density")})

    print("\n=== MOVIELENS BOOTSTRAPS ===")
    for k, b in als["personalization_diagnostic"]["bootstraps_exploratory_rule_b"].items():
        ps = b["paired_summary"]
        print(f"{k:40s} diff={b['observed_mean_diff']:+.6f} CI95=[{b['ci95_low']:+.6f}, {b['ci95_high']:+.6f}] disc={ps['n_discordant']} frac_A>B={ps['frac_orig_better']:.3f}")

    print("\n=== ELECTRONICS VALIDATION REFERENCE ===")
    el_best_als_entry = el_m2a_extra["selection"]["ranking_by_family"]["als_implicit"]
    el_rp_m = el_rp_rk["cohorts"]["rule_b"]["metrics"]
    el_hp_m = el_hp_rk["cohorts"]["rule_b"]["metrics"]
    el_rand_m = el_rand_rk["cohorts"]["rule_b"]["metrics"]
    el_als_m = el_best_als_rk["cohorts"]["rule_b"]["metrics"]
    print("el_dataset:", {k: el_dataset["validation"][k] for k in ("total_rows", "unique_users", "unique_items", "positive_share", "rating_mean")})
    print("el_split_rows:", {k: el_split["partitions"][k]["rows"] for k in ("train", "val", "test")})
    print("el_dev_snap:", el_dev_snap["history_summary"], el_dev_snap["eligibility_summary"])
    print("el_dev_rb_support:", el_dev_elig["cohorts"]["rule_b"])
    print("el_val_rp:", el_rp_m)
    print("el_val_hp:", el_hp_m)
    print("el_val_rand:", el_rand_m)
    print("el_val_best_als:", el_best_als_entry["config_id"], el_als_m, "rel_vs_rp=", el_best_als_entry["rel_lift_vs_recent_popularity"])
    print("el_val_als_r32_a10_reg0.05:", [e["rule_b"]["ndcg_at_10"] for e in el_m2a_extra["ledger"] if e["config_id"] == "als_implicit_r32_reg0.05_a10"])
    el_m2a2_sum = json.loads(Path("experiments/electronics/m2a_2/results/summary.json").read_text(encoding="utf-8"))
    el_r64_reg1_row = next(e for e in el_m2a2_sum["ranking_rows"] if e["config_id"] == "als_implicit_r64_reg1_a40")
    print("el_val_als_r64_reg1_a40:", el_r64_reg1_row)
    print("el_val_als_timings_best:", [e["timings"] for e in el_m2a_extra["ledger"] if e["config_id"] == el_best_als_entry["config_id"]])
    print("el_m2a1_shuf_ndcg10:", el_exp_a["summary_metrics"]["ndcg_at_10"], "cov10:", el_exp_a["summary_metrics"]["catalog_coverage_at_10"])
    print("el_m2a1_anova_orig:", el_exp_c["balanced_two_way_anova_2000x2000"]["orig_anova"])
    print("el_m2a1_expB_r64_a40_reg0.05:", {k: [c for c in el_exp_b["configs"] if c["config_id"] == "als_implicit_r64_reg0.05_a40"][0][k] for k in ("frac_positive", "frac_unknown", "frac_reg", "positive_score_mean", "density")})


if __name__ == "__main__":
    main()
