"""M2b post-hoc analysis (descriptive only). Reads the frozen Test summary, the stored Validation runs and the per-user Test arrays.

Nothing here selects, tunes or re-evaluates a model; it never opens Test targets. Outputs:
  results/analysis.json, results/analysis_tables.md, plots/*.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/."
        )

from typing import Any, Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m2b_lib as L  # noqa: E402

RANKING = ["random", "historical_popularity", "recent_popularity", "als_explicit", "als_implicit", "itemknn", "hybrid"]
LABEL = {"random": "Random", "historical_popularity": "Historical Popularity", "recent_popularity": "Recent Popularity (90d)", "als_explicit": "Explicit ALS (raw)",
         "als_implicit": "Implicit ALS", "itemknn": "Temporal ItemKNN", "hybrid": "Hybrid beta=0.10"}
RATING = ["global_mean", "user_item_bias", "als_explicit"]
RLABEL = {"global_mean": "Global Mean", "user_item_bias": "User+Item Bias (lambda=5)", "als_explicit": "Explicit ALS (raw, r64 reg0.2)"}
SEGMENTS = ["1-2", "3-4", "5-9", "10-19", "20+"]
TIERS = ["head", "mid_tail", "tail"]
KS = (5, 10, 20)


def load_validation() -> Dict[str, Any]:
    summ = json.loads((L.RUNS_ROOT / L.DEV_ID / "baseline_benchmark" / L.M1_BASELINE_SUMMARY_RUN / "extra.json").read_text())["child_runs"]
    m2a = {e["config_id"]: e for e in json.loads((L.RUNS_ROOT / L.DEV_ID / "als_benchmark" / L.M2A_SUMMARY_RUN / "extra.json").read_text())["ledger"]}
    fam = {"random": ("random", summ["random"]["run_id"]), "historical_popularity": ("historical_popularity", summ["historical_popularity"]["run_id"]),
           "recent_popularity": ("recent_popularity", summ["recent_popularity"]["run_id"]), "als_explicit": ("als_explicit", m2a[L.EXPLICIT_RANKING_CONFIG]["run_id"]),
           "als_implicit": ("als_implicit", m2a[L.IMPLICIT_CONFIG]["run_id"]), "itemknn": ("itemknn", L.M2A3_KNN_RUN), "hybrid": ("hybrid", L.M2A4_HYBRID_RUN)}
    ranking = {n: json.loads((L.RUNS_ROOT / L.DEV_ID / f / r / "ranking_metrics.json").read_text()) for n, (f, r) in fam.items()}
    rating = {"global_mean": json.loads((L.RUNS_ROOT / L.DEV_ID / "global_mean" / summ["global_mean"]["run_id"] / "rating_metrics.json").read_text()),
              "user_item_bias": json.loads((L.RUNS_ROOT / L.DEV_ID / "user_item_bias" / next(r for r in summ["user_item_bias"] if float(r["lambda"]) == 5.0)["run_id"] / "rating_metrics.json").read_text()),
              "als_explicit": json.loads((L.RUNS_ROOT / L.DEV_ID / "als_explicit" / m2a[L.EXPLICIT_RATING_CONFIG]["run_id"] / "rating_metrics.json").read_text())}
    return {"ranking": ranking, "rating": rating, "run_ids": {n: r for n, (f, r) in fam.items()}}


def diff(test: float, val: float) -> Dict[str, Any]:
    return {"val": val, "test": test, "abs_diff": test - val, "rel_diff": (test - val) / val if val else None}


def rank_of(values: Dict[str, float]) -> Dict[str, int]:
    order = sorted(values, key=lambda k: -values[k])
    return {k: i + 1 for i, k in enumerate(order)}


def kendall_tau(a: List[float], b: List[float]) -> float:
    n, c, d = len(a), 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            s = (a[i] - a[j]) * (b[i] - b[j])
            c += s > 0
            d += s < 0
    return (c - d) / (n * (n - 1) / 2)


def spearman(a: List[float], b: List[float]) -> float:
    ra, rb = np.argsort(np.argsort(-np.asarray(a))), np.argsort(np.argsort(-np.asarray(b)))
    return float(np.corrcoef(ra, rb)[0, 1])


def fmt(x: Any, p: int = 6) -> str:
    return "n/a" if x is None else (f"{x:.{p}f}" if isinstance(x, float) else str(x))


def pct(x: Any) -> str:
    return "n/a" if x is None else f"{100 * x:+.2f}%"


def micro_recall10(ranking: Dict[str, Any], cohort: str = "rule_b") -> float:
    c = ranking["cohorts"][cohort]
    t = c["item_popularity_tiers"]["tiers"]
    return sum(t[k]["retrieved_targets"] for k in TIERS) / c["support"]["total_relevant_targets"]


def main() -> None:
    # Fail closed before analysis assembly if frozen public outputs already exist.
    for path in (
        L.RESULTS / "analysis.json",
        L.RESULTS / "analysis_tables.md",
        HERE / "plots" / "m2b_ndcg10_validation_vs_test.png",
        HERE / "plots" / "m2b_paired_difference_vs_recent_popularity.png",
        HERE / "plots" / "m2b_segments_validation_vs_test.png",
        HERE / "plots" / "m2b_item_tier_recall.png",
        HERE / "plots" / "m2b_rating_rmse.png",
    ):
        _refuse_overwrite(path, kind="frozen-output")
    summ = json.loads((L.RESULTS / "summary.json").read_text())
    decl = L.load_declaration(check_code=False)
    val = load_validation()
    test = {n: summ["ranking"][n]["ranking"] for n in RANKING}
    out: Dict[str, Any] = {"benchmark_id": summ["benchmark_id"], "declaration_sha256": summ["declaration_sha256"], "validation_run_ids": val["run_ids"]}
    md: List[str] = []

    # ---- consolidated ranking tables ---------------------------------------------------------------------------------------------
    cons: Dict[str, Any] = {}
    for cohort in ("rule_b", "rule_a"):
        cons[cohort] = {}
        for n in RANKING:
            vm, tm = val["ranking"][n]["cohorts"][cohort]["metrics"], test[n]["cohorts"][cohort]["metrics"]
            cons[cohort][n] = {k: diff(tm[k], vm[k]) for k in vm}
    out["consolidated_ranking"] = cons
    for cohort, title in (("rule_b", "Rule B (primary)"), ("rule_a", "Rule A (secondary)")):
        for metric in (("ndcg_at_10", "NDCG@10"),) if cohort != "rule_b" else (("ndcg_at_10", "NDCG@10"), ("precision_at_10", "P@10"), ("recall_at_10", "R@10"), ("ndcg_at_5", "NDCG@5"), ("ndcg_at_20", "NDCG@20"), ("catalog_coverage_at_10", "Coverage@10")):
            md += [f"**{title} - {metric[1]} (macro over users), Validation vs Test**", "", "| Model | Validation | Test | Abs diff | Rel diff |", "|---|---:|---:|---:|---:|"]
            for n in RANKING:
                d = cons[cohort][n][metric[0]]
                md.append(f"| {LABEL[n]} | {fmt(d['val'], 9)} | {fmt(d['test'], 9)} | {d['abs_diff']:+.3e} | {pct(d['rel_diff'])} |")
            md.append("")

    # full Test table
    md += ["**Complete Test ranking metrics, Rule B (macro over 48,856 users)**", "", "| Model | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Coverage@10 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in RANKING:
        m = test[n]["cohorts"]["rule_b"]["metrics"]
        md.append(f"| {LABEL[n]} | " + " | ".join(fmt(m[f"{a}_at_{k}"], 6) for k in KS for a in ("precision", "recall", "ndcg")) + f" | {fmt(m['catalog_coverage_at_10'], 4)} |")
    md += ["", "**Complete Test ranking metrics, Rule A (secondary, 49,928 users)**", "", "| Model | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Coverage@10 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in RANKING:
        m = test[n]["cohorts"]["rule_a"]["metrics"]
        md.append(f"| {LABEL[n]} | " + " | ".join(fmt(m[f"{a}_at_{k}"], 6) for k in KS for a in ("precision", "recall", "ndcg")) + f" | {fmt(m['catalog_coverage_at_10'], 4)} |")
    md += ["", "**Complete Test ranking metrics, cold users (3,511 users; separate cohort)**", "", "| Model | P@5 | R@5 | NDCG@5 | P@10 | R@10 | NDCG@10 | P@20 | R@20 | NDCG@20 | Coverage@10 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in RANKING:
        m = test[n]["cohorts"]["cold_users"]["metrics"]
        md.append(f"| {LABEL[n]} | " + " | ".join(fmt(m[f"{a}_at_{k}"], 6) for k in KS for a in ("precision", "recall", "ndcg")) + f" | {fmt(m['catalog_coverage_at_10'], 4)} |")
    md.append("")

    # ---- rating ------------------------------------------------------------------------------------------------------------------
    rt: Dict[str, Any] = {}
    md += ["**Rating, warm pairs (clipped to [1,5] unless stated)**", "", "| Model | Split | RMSE | MAE | RMSE unclipped | MAE unclipped | Clipped fraction | Missing | Pairs |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for n in RATING:
        v, t = val["rating"][n]["metrics"], summ["rating"][n]["metrics"]
        rt[n] = {k: diff(t[k], v[k]) for k in ("rmse", "mae", "rmse_unclipped", "mae_unclipped", "clipped_prediction_fraction")}
        rt[n]["missing_predictions"] = {"val": v["missing_predictions_count"], "test": t["missing_predictions_count"]}
        rt[n]["num_pairs"] = {"val": v["num_pairs"], "test": t["num_pairs"]}
        for split, m in (("Validation", v), ("Test", t)):
            md.append(f"| {RLABEL[n]} | {split} | {fmt(m['rmse'], 6)} | {fmt(m['mae'], 6)} | {fmt(m['rmse_unclipped'], 6)} | {fmt(m['mae_unclipped'], 6)} | {fmt(m['clipped_prediction_fraction'], 6)} | {m['missing_predictions_count']} | {m['num_pairs']} |")
    md += ["", "**Test rating differences (clipped RMSE / MAE)**", "", "| Model | vs Global Mean RMSE (abs, rel) | vs User+Item Bias RMSE (abs, rel) | vs Global Mean MAE (abs, rel) | vs User+Item Bias MAE (abs, rel) |", "|---|---|---|---|---|"]
    for n in RATING:
        c = summ["rating"][n]["comparison"]
        md.append(f"| {RLABEL[n]} | {c['global_mean']['rmse']['abs_diff']:+.6f}, {pct(c['global_mean']['rmse']['rel_diff'])} | {c['user_item_bias']['rmse']['abs_diff']:+.6f}, {pct(c['user_item_bias']['rmse']['rel_diff'])} | "
                  f"{c['global_mean']['mae']['abs_diff']:+.6f}, {pct(c['global_mean']['mae']['rel_diff'])} | {c['user_item_bias']['mae']['abs_diff']:+.6f}, {pct(c['user_item_bias']['mae']['rel_diff'])} |")
    md += ["", "**Rating Validation vs Test (clipped RMSE)**", "", "| Model | Validation | Test | Abs diff | Rel diff |", "|---|---:|---:|---:|---:|"]
    for n in RATING:
        d = rt[n]["rmse"]
        md.append(f"| {RLABEL[n]} | {fmt(d['val'], 6)} | {fmt(d['test'], 6)} | {d['abs_diff']:+.6f} | {pct(d['rel_diff'])} |")
    md.append("")
    out["rating"] = rt

    # ---- the seven questions --------------------------------------------------------------------------------------------------------
    vb = {n: val["ranking"][n]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"] for n in RANKING}
    tb = {n: test[n]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"] for n in RANKING}
    boot = summ["bootstrap"]["comparisons"]
    q: Dict[str, Any] = {}
    q["Q1"] = {"criterion": decl["analysis_plan"]["questions"]["Q1"], "val_rp_minus_hp": vb["recent_popularity"] - vb["historical_popularity"], "test_rp_minus_hp": tb["recent_popularity"] - tb["historical_popularity"],
               "val_rel": vb["recent_popularity"] / vb["historical_popularity"] - 1, "test_rel": tb["recent_popularity"] / tb["historical_popularity"] - 1, "test_bootstrap": boot["recent_vs_historical_popularity"],
               "answer": bool(tb["recent_popularity"] > tb["historical_popularity"])}
    q["Q2"] = {"criterion": decl["analysis_plan"]["questions"]["Q2"], "test_implicit": tb["als_implicit"], "test_rp": tb["recent_popularity"], "test_hp": tb["historical_popularity"],
               "implicit_vs_rp": boot["als_implicit_vs_recent_popularity"], "answer": bool(tb["als_implicit"] < tb["recent_popularity"] and tb["als_implicit"] < tb["historical_popularity"]),
               "val_implicit_rel_to_rp": vb["als_implicit"] / vb["recent_popularity"] - 1, "test_implicit_rel_to_rp": tb["als_implicit"] / tb["recent_popularity"] - 1,
               "val_implicit_rel_to_hp": vb["als_implicit"] / vb["historical_popularity"] - 1, "test_implicit_rel_to_hp": tb["als_implicit"] / tb["historical_popularity"] - 1}
    tier_stats: Dict[str, Any] = {}
    for split, src in (("val", {n: val["ranking"][n]["cohorts"]["rule_b"] for n in RANKING}), ("test", {n: test[n]["cohorts"]["rule_b"] for n in RANKING})):
        tier_stats[split] = {n: {t: src[n]["item_popularity_tiers"]["tiers"][t] for t in TIERS} for n in RANKING}
    knn_t = tier_stats["test"]["itemknn"]
    q3_ok = all(knn_t[t]["target_level_recall"] > 0 and knn_t[t]["target_level_recall"] > tier_stats["test"]["recent_popularity"][t]["target_level_recall"] and knn_t[t]["target_level_recall"] > tier_stats["test"]["historical_popularity"][t]["target_level_recall"]
                and knn_t[t]["recommended_slot_share"] > 0 for t in ("mid_tail", "tail"))
    q["Q3"] = {"criterion": decl["analysis_plan"]["questions"]["Q3"], "answer": bool(q3_ok), "itemknn_test_tier": knn_t, "itemknn_val_tier": tier_stats["val"]["itemknn"],
               "rp_test_tier": tier_stats["test"]["recent_popularity"], "hp_test_tier": tier_stats["test"]["historical_popularity"]}
    q["Q4"] = {"criterion": decl["analysis_plan"]["questions"]["Q4"], "answer": bool(tb["hybrid"] < tb["recent_popularity"]), "val_rel_gap": vb["hybrid"] / vb["recent_popularity"] - 1, "test_rel_gap": tb["hybrid"] / tb["recent_popularity"] - 1,
               "val_abs_gap": vb["hybrid"] - vb["recent_popularity"], "test_abs_gap": tb["hybrid"] - tb["recent_popularity"], "test_bootstrap": boot["hybrid_vs_recent_popularity"]}
    rm = {n: summ["rating"][n]["metrics"]["rmse"] for n in RATING}
    q["Q6"] = {"criterion": decl["analysis_plan"]["questions"]["Q6"], "answer": bool(rm["user_item_bias"] < rm["als_explicit"] and rm["user_item_bias"] < rm["global_mean"]), "test_rmse": rm,
               "val_rmse": {n: val["rating"][n]["metrics"]["rmse"] for n in RATING}}
    rv, rt_rank = rank_of(vb), rank_of(tb)
    names = RANKING
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            sv, st = np.sign(vb[a] - vb[b]), np.sign(tb[a] - tb[b])
            if sv != st:
                pairs.append({"a": a, "b": b, "val_diff": vb[a] - vb[b], "test_diff": tb[a] - tb[b]})
    q["Q7"] = {"criterion": decl["analysis_plan"]["questions"]["Q7"], "val_ranks": rv, "test_ranks": rt_rank, "spearman": spearman([vb[n] for n in names], [tb[n] for n in names]), "kendall_tau": kendall_tau([vb[n] for n in names], [tb[n] for n in names]),
               "order_reversals": pairs, "num_reversals": len(pairs), "num_pairs": len(names) * (len(names) - 1) // 2, "answer": bool(len(pairs) == 0)}

    # ---- segments (Q5): per-segment NDCG@10 + descriptive paired intervals vs RP ---------------------------------------------------
    z = np.load(L.EVAL_ARTIFACTS_ROOT / L.FINAL_ID / summ["benchmark_id"] / "per_user_rule_b.npz", allow_pickle=False)
    bins = z["activity_bins"]
    seg: Dict[str, Any] = {"rule_b": {}}
    models_vs_rp = ["historical_popularity", "als_implicit", "itemknn", "hybrid", "als_explicit", "random"]
    for s in SEGMENTS:
        mask = bins == s
        arrays = {n: z[f"{n}__ndcg_at_10"][mask] for n in RANKING}
        bs = L.bootstrap_paired(arrays, [(f"{m}_vs_recent_popularity", m, "recent_popularity") for m in models_vs_rp], L.BOOTSTRAP_REPLICATES, L.BOOTSTRAP_SEED)
        rec: Dict[str, Any] = {"num_users": int(mask.sum()), "models": {}}
        for n in RANKING:
            t_s = test[n]["cohorts"]["rule_b"]["user_activity_segments"][s]
            v_s = val["ranking"][n]["cohorts"]["rule_b"]["user_activity_segments"][s]
            rec["models"][n] = {"val_ndcg_at_10": v_s["metrics"]["ndcg_at_10"], "test_ndcg_at_10": t_s["metrics"]["ndcg_at_10"], "val_users": v_s["num_users"], "test_users": t_s["num_users"],
                                "test_ndcg_mean_from_per_user_arrays": float(arrays[n].mean()), "test_recall_at_10": t_s["metrics"]["recall_at_10"], "val_recall_at_10": v_s["metrics"]["recall_at_10"],
                                "val_oracle_p10": v_s["references"]["oracle_precision_at_10"], "test_oracle_p10": t_s["references"]["oracle_precision_at_10"]}
            if abs(arrays[n].mean() - t_s["metrics"]["ndcg_at_10"]) > 1e-12:
                raise SystemExit(f"segment mean mismatch {n} {s}")
        rec["vs_recent_popularity_test"] = {k: {"observed_mean_diff": v["observed_mean_diff"], "ci95_low": v["ci95_low"], "ci95_high": v["ci95_high"], "relative_diff": v["observed_relative_diff"],
                                              "relative_ci95": [v["relative_ci95_low"], v["relative_ci95_high"]]} for k, v in bs["comparisons"].items()}
        for n in models_vs_rp:
            vv, vr = val["ranking"][n]["cohorts"]["rule_b"]["user_activity_segments"][s]["metrics"]["ndcg_at_10"], val["ranking"]["recent_popularity"]["cohorts"]["rule_b"]["user_activity_segments"][s]["metrics"]["ndcg_at_10"]
            rec["vs_recent_popularity_test"][f"{n}_vs_recent_popularity"]["val_relative_diff"] = vv / vr - 1
            rec["vs_recent_popularity_test"][f"{n}_vs_recent_popularity"]["sign_matches_validation"] = bool(np.sign(vv - vr) == np.sign(rec["vs_recent_popularity_test"][f"{n}_vs_recent_popularity"]["observed_mean_diff"]))
        seg["rule_b"][s] = rec
    seg["note"] = ("Segment intervals are DESCRIPTIVE (users resampled within a segment, seed %d, %d replicates); they were not part of the three predeclared comparisons and carry no multiplicity control." % (L.BOOTSTRAP_SEED, L.BOOTSTRAP_REPLICATES))
    order_cmp = {}
    for s in SEGMENTS:
        mv = {n: seg["rule_b"][s]["models"][n]["val_ndcg_at_10"] for n in RANKING if n not in ("random", "als_explicit")}
        mt = {n: seg["rule_b"][s]["models"][n]["test_ndcg_at_10"] for n in RANKING if n not in ("random", "als_explicit")}
        order_cmp[s] = {"val_order": sorted(mv, key=lambda k: -mv[k]), "test_order": sorted(mt, key=lambda k: -mt[k])}
    seg["order_by_segment_(excluding_random_and_explicit_als)"] = order_cmp
    q["Q5"] = {"criterion": decl["analysis_plan"]["questions"]["Q5"], "segments": seg["rule_b"], "order_by_segment": order_cmp,
               "sign_flips_vs_rp": [(s, m) for s in SEGMENTS for m in models_vs_rp if not seg["rule_b"][s]["vs_recent_popularity_test"][f"{m}_vs_recent_popularity"]["sign_matches_validation"]]}
    out["questions"] = q
    out["segments"] = seg

    md += ["**Rule B NDCG@10 by activity segment (total historical interactions), Validation -> Test**", "", "| Segment | Users (Val -> Test) | " + " | ".join(LABEL[n] for n in RANKING) + " |", "|---|---|" + "---|" * len(RANKING)]
    for s in SEGMENTS:
        r = seg["rule_b"][s]
        md.append(f"| {s} | {r['models']['random']['val_users']} -> {r['models']['random']['test_users']} | " + " | ".join(f"{r['models'][n]['val_ndcg_at_10']:.5f} -> {r['models'][n]['test_ndcg_at_10']:.5f}" for n in RANKING) + " |")
    md += ["", "**Test Rule B segment NDCG@10 difference vs Recent Popularity (descriptive paired 95% bootstrap interval; relative difference; Validation relative difference)**", "",
           "| Segment | Users | Historical Pop. | Implicit ALS | ItemKNN | Hybrid |", "|---|---:|---|---|---|---|"]
    for s in SEGMENTS:
        r = seg["rule_b"][s]
        cells = []
        for m in ("historical_popularity", "als_implicit", "itemknn", "hybrid"):
            c = r["vs_recent_popularity_test"][f"{m}_vs_recent_popularity"]
            cells.append(f"{c['observed_mean_diff']:+.5f} [{c['ci95_low']:+.5f}, {c['ci95_high']:+.5f}]; {pct(c['relative_diff'])}; Val {pct(c['val_relative_diff'])}")
        md.append(f"| {s} | {r['num_users']} | " + " | ".join(cells) + " |")
    md.append("")

    # ---- tiers ---------------------------------------------------------------------------------------------------------------------
    out["tiers"] = tier_stats
    md += ["**Item tiers at K=10, Rule B: target-level recall (micro) and recommended-slot share, Validation -> Test**", "", "| Model | Head recall | Mid-tail recall | Tail recall | Head slots | Mid-tail slots | Tail slots |", "|---|---|---|---|---|---|---|"]
    for n in RANKING:
        a, b = tier_stats["val"][n], tier_stats["test"][n]
        md.append(f"| {LABEL[n]} | " + " | ".join(f"{a[t]['target_level_recall']:.4f} -> {b[t]['target_level_recall']:.4f}" for t in TIERS) + " | " + " | ".join(f"{a[t]['recommended_slot_share']:.3f} -> {b[t]['recommended_slot_share']:.3f}" for t in TIERS) + " |")
    ref_t = {sp: {t: tier_stats[sp]["random"][t] for t in TIERS} for sp in ("val", "test")}
    md += ["", "Tier composition (relevant targets, catalog items): " + "; ".join(f"{sp}: " + ", ".join(f"{t} {ref_t[sp][t]['relevant_targets']} targets / {ref_t[sp][t]['catalog_items']} items" for t in TIERS) for sp in ("val", "test")), ""]

    # ---- composition / confounders -------------------------------------------------------------------------------------------------------
    comp: Dict[str, Any] = {}
    for sp, src in (("val", val["ranking"]["recent_popularity"]), ("test", test["recent_popularity"])):
        c = src["cohorts"]
        comp[sp] = {coh: {"users": c[coh]["support"]["num_users"], "targets": c[coh]["support"]["total_relevant_targets"], "targets_per_user": c[coh]["support"]["total_relevant_targets"] / c[coh]["support"]["num_users"],
                          "catalog_size": c[coh]["support"]["catalog_size"], "oracle_p10": c[coh]["references"]["oracle_precision_at_10"], "expected_random_p10": c[coh]["references"]["expected_random_precision_at_10"]} for coh in (("rule_b", "rule_a") if sp == "val" else ("rule_b", "rule_a", "cold_users"))}
    comp["micro_target_recall_at_10_rule_b"] = {n: {"val": micro_recall10(val["ranking"][n]), "test": micro_recall10(test[n])} for n in RANKING}
    comp["macro_recall_at_10_rule_b"] = {n: {"val": val["ranking"][n]["cohorts"]["rule_b"]["metrics"]["recall_at_10"], "test": test[n]["cohorts"]["rule_b"]["metrics"]["recall_at_10"]} for n in RANKING}
    comp["random_ndcg_at_10_rule_b"] = {"val": vb["random"], "test": tb["random"], "ratio": tb["random"] / vb["random"]}
    out["composition"] = comp
    md += ["**Cohort composition and target density, Validation vs Test**", "", "| Cohort | Split | Users | Targets | Targets/user | Catalog | Oracle P@10 | Expected-random P@10 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for coh in ("rule_b", "rule_a", "cold_users"):
        for sp in ("val", "test"):
            if coh not in comp[sp]:
                continue
            c = comp[sp][coh]
            md.append(f"| {coh} | {sp} | {c['users']} | {c['targets']} | {c['targets_per_user']:.4f} | {c['catalog_size']} | {c['oracle_p10']:.6f} | {c['expected_random_p10']:.4e} |")
    md += ["", "**Macro vs micro at K=10, Rule B (macro = mean per-user recall; micro = retrieved targets / all targets)**", "", "| Model | Macro R@10 Val | Macro R@10 Test | Micro R@10 Val | Micro R@10 Test |", "|---|---:|---:|---:|---:|"]
    for n in RANKING:
        md.append(f"| {LABEL[n]} | {comp['macro_recall_at_10_rule_b'][n]['val']:.5f} | {comp['macro_recall_at_10_rule_b'][n]['test']:.5f} | {comp['micro_target_recall_at_10_rule_b'][n]['val']:.5f} | {comp['micro_target_recall_at_10_rule_b'][n]['test']:.5f} |")
    md.append("")

    # ---- direct standardisation: how much of the Validation->Test shift is cohort activity-mix (descriptive) ------------------------------
    wv = {s_: seg["rule_b"][s_]["models"]["random"]["val_users"] for s_ in SEGMENTS}
    wt = {s_: seg["rule_b"][s_]["models"]["random"]["test_users"] for s_ in SEGMENTS}
    wv = {k: v / sum(wv.values()) for k, v in wv.items()}
    wt = {k: v / sum(wt.values()) for k, v in wt.items()}
    std: Dict[str, Any] = {"validation_segment_weights": wv, "test_segment_weights": wt, "models": {}}
    for n in RANKING:
        m = seg["rule_b"]
        val_actual = sum(wv[s_] * m[s_]["models"][n]["val_ndcg_at_10"] for s_ in SEGMENTS)
        test_actual = sum(wt[s_] * m[s_]["models"][n]["test_ndcg_at_10"] for s_ in SEGMENTS)
        test_on_val_mix = sum(wv[s_] * m[s_]["models"][n]["test_ndcg_at_10"] for s_ in SEGMENTS)
        val_on_test_mix = sum(wt[s_] * m[s_]["models"][n]["val_ndcg_at_10"] for s_ in SEGMENTS)
        total = test_actual - val_actual
        std["models"][n] = {"val_actual": val_actual, "test_actual": test_actual, "total_shift": total, "shift_with_val_activity_mix_held_fixed": test_on_val_mix - val_actual,
                            "shift_attributable_to_activity_mix_only": val_on_test_mix - val_actual, "check_vs_reported_val": abs(val_actual - vb[n]), "check_vs_reported_test": abs(test_actual - tb[n])}
    out["activity_mix_standardisation"] = std
    md += ["**Activity-mix standardisation of the Rule B NDCG@10 shift (descriptive; segment mix of Validation vs Test cohorts)**", "",
           "| Model | Validation | Test | Total shift | Shift if activity mix held at Validation mix | Shift from mix alone (Val per-segment values on Test mix) |", "|---|---:|---:|---:|---:|---:|"]
    for n in RANKING:
        r = std["models"][n]
        md.append(f"| {LABEL[n]} | {r['val_actual']:.6f} | {r['test_actual']:.6f} | {r['total_shift']:+.6f} | {r['shift_with_val_activity_mix_held_fixed']:+.6f} | {r['shift_attributable_to_activity_mix_only']:+.6f} |")
    md += ["", "Segment shares (Validation -> Test): " + ", ".join(f"{s_} {100 * wv[s_]:.1f}% -> {100 * wt[s_]:.1f}%" for s_ in SEGMENTS), ""]

    # ---- fallback / candidate diagnostics --------------------------------------------------------------------------------------------------------
    fb: Dict[str, Any] = {}
    md += ["**Fallback and coverage diagnostics at K=10 (Test)**", "", "| Model | Cohort | Model slots | Fallback slots (user) | Fallback slots (item) | Users w/ user fallback | Users w/ item fallback | Factor coverage (user / item / target) |", "|---|---|---:|---:|---:|---:|---:|---|"]
    for n in ("als_explicit", "als_implicit", "itemknn", "hybrid"):
        fb[n] = {}
        for coh in ("rule_b", "rule_a"):
            c = test[n]["cohorts"][coh]
            f10 = (c["fallback"] or {}).get("per_k", {}).get("10") if c.get("fallback") else None
            fc = c.get("factor_coverage")
            fb[n][coh] = {"fallback_k10": f10, "factor_coverage": fc}
            if f10:
                md.append(f"| {LABEL[n]} | {coh} | {f10['model_slots']} | {f10['user_fallback_slots']} | {f10['item_fallback_slots']} | {f10['users_with_user_fallback']} | {f10['users_with_item_fallback']} | "
                          + (f"{fc['user_factor_coverage']:.4f} / {fc['item_factor_coverage']:.4f} / {fc['relevant_target_factor_coverage']:.4f}" if fc else "n/a (no factors)") + " |")
    md.append("")
    out["fallback"] = fb
    kd = summ.get("knn_diagnostics", {})
    out["itemknn_candidate_diagnostics_keys"] = list(kd)

    hd_t = test["hybrid"]["hybrid_diagnostics"]
    hd_v = val["ranking"]["hybrid"]["hybrid_diagnostics"]
    cg_t, cg_v = hd_t["candidate_generation"], hd_v["candidate_generation"]
    out["hybrid"] = {"candidate_generation_test": {k: cg_t[k] for k in ("sources", "union_vs_size_matched_recent", "targets_outside_every_source", "unique_relevant_targets_by_source", "unique_relevant_targets_by_source_by_tier", "targets_found_by_two_or_more_sources", "union_size", "mean_jaccard_per_user")},
                     "candidate_generation_val": {k: cg_v[k] for k in ("sources", "union_vs_size_matched_recent", "targets_outside_every_source", "unique_relevant_targets_by_source", "unique_relevant_targets_by_source_by_tier", "targets_found_by_two_or_more_sources", "union_size", "mean_jaccard_per_user")},
                     "gain_loss_vs_references_top10_test": hd_t["gain_loss_vs_references_top10"], "gain_loss_vs_references_top10_val": hd_v["gain_loss_vs_references_top10"], "final_list_top10_test": hd_t["final_list_top10"]}
    md += ["**Hybrid candidate generation (depth 200 per source), Rule B, Validation -> Test (descriptive diagnostics only)**", "", "| Source | Target recall micro Val | Target recall micro Test | User recall macro Val | User recall macro Test | Users w/ >=1 relevant Val | Test |", "|---|---:|---:|---:|---:|---:|---:|"]
    for s in cg_t["sources"]:
        a, b = cg_v["sources"][s], cg_t["sources"][s]
        md.append(f"| {s} | {a['target_recall_micro']:.4f} | {b['target_recall_micro']:.4f} | {a['user_recall_macro']:.4f} | {b['user_recall_macro']:.4f} | {a['fraction_users_with_at_least_one_relevant_candidate']:.4f} | {b['fraction_users_with_at_least_one_relevant_candidate']:.4f} |")
    md += ["", "Union vs size-matched Recent Popularity (Test): `" + json.dumps(cg_t["union_vs_size_matched_recent"], default=float)[:600] + "`", "",
           "Union vs size-matched Recent Popularity (Validation): `" + json.dumps(cg_v["union_vs_size_matched_recent"], default=float)[:600] + "`", ""]
    g_t, g_v = hd_t["gain_loss_vs_references_top10"]["recent_popularity"], hd_v["gain_loss_vs_references_top10"]["recent_popularity"]
    md += ["**Hybrid top-10 hits vs Recent Popularity (Rule B)**", "", "| Split | Hybrid hits | RP hits | Gained | Lost | Mean shared items |", "|---|---:|---:|---:|---:|---:|",
           f"| Validation | {g_v['hits']} | {g_v['reference_hits']} | {g_v['gained']} | {g_v['lost']} | {g_v['mean_shared_items']:.3f} |", f"| Test | {g_t['hits']} | {g_t['reference_hits']} | {g_t['gained']} | {g_t['lost']} | {g_t['mean_shared_items']:.3f} |", ""]

    # ---- bootstrap table -----------------------------------------------------------------------------------------------------------------------
    md += ["**Predeclared paired-user bootstrap on Test Rule B NDCG@10 (2,000 replicates, seed %d; individual 95%% percentile intervals)**" % L.BOOTSTRAP_SEED, "", "| Comparison (A - B) | Observed diff | 95% CI | Relative diff | Relative 95% CI | Discordant users | A better / B better / tied |", "|---|---:|---|---:|---|---:|---|"]
    for k, v in boot.items():
        md.append(f"| {k} | {v['observed_mean_diff']:+.6f} | [{v['ci95_low']:+.6f}, {v['ci95_high']:+.6f}] | {pct(v['observed_relative_diff'])} | [{pct(v['relative_ci95_low'])}, {pct(v['relative_ci95_high'])}] | {v['paired_users']['n_discordant']} | "
                  f"{v['paired_users']['frac_a_better']:.4f} / {v['paired_users']['frac_b_better']:.4f} / {v['paired_users']['frac_tied']:.4f} |")
    md += ["", "**Test Rule B NDCG@10 with individual 95% bootstrap intervals**", "", "| Model | NDCG@10 | 95% CI |", "|---|---:|---|"]
    for n in RANKING:
        m = summ["bootstrap"]["models"][n]
        md.append(f"| {LABEL[n]} | {m['observed_mean']:.6f} | [{m['ci95_low']:.6f}, {m['ci95_high']:.6f}] |")
    md.append("")

    # post-hoc descriptive: ItemKNN vs Implicit ALS (the one Test order reversal relative to Validation), clearly labelled
    arrays = {n: z[f"{n}__ndcg_at_10"] for n in ("itemknn", "als_implicit", "recent_popularity", "hybrid", "historical_popularity")}
    ph = L.bootstrap_paired(arrays, [("itemknn_vs_als_implicit", "itemknn", "als_implicit"), ("hybrid_vs_historical_popularity", "hybrid", "historical_popularity"), ("hybrid_vs_itemknn", "hybrid", "itemknn")], L.BOOTSTRAP_REPLICATES, L.BOOTSTRAP_SEED)
    out["post_hoc_descriptive_comparisons"] = {"label": "NOT predeclared; descriptive; no multiplicity control", **{k: v for k, v in ph["comparisons"].items()}}
    md += ["**Post-hoc descriptive paired comparisons (NOT predeclared; no multiplicity control)**", "", "| Comparison | Observed diff | 95% CI |", "|---|---:|---|"]
    for k, v in ph["comparisons"].items():
        md.append(f"| {k} | {v['observed_mean_diff']:+.6f} | [{v['ci95_low']:+.6f}, {v['ci95_high']:+.6f}] |")
    md.append("")

    md += ["**Model order by Rule B NDCG@10**", "", "| Model | Validation | Val rank | Test | Test rank |", "|---|---:|---:|---:|---:|"]
    for n in sorted(RANKING, key=lambda k: -tb[k]):
        md.append(f"| {LABEL[n]} | {vb[n]:.6f} | {rv[n]} | {tb[n]:.6f} | {rt_rank[n]} |")
    md += ["", f"Spearman {q['Q7']['spearman']:.4f}; Kendall tau {q['Q7']['kendall_tau']:.4f}; reversals {q['Q7']['num_reversals']} of {q['Q7']['num_pairs']} pairs: " + "; ".join(f"{LABEL[p['a']]} vs {LABEL[p['b']]}" for p in pairs), ""]

    # costs
    out["costs"] = {"stage_b1_als_training": json.loads((L.RESULTS / "stage_b1_als_training_ledger.json").read_text()), "stage_b2": json.loads((L.RESULTS / "stage_b2_host_fit_and_verification.json").read_text()).get("timings_sec"),
                    "stage_c_timings": summ["timings_sec"], "stage_c_per_model_seconds": {n: summ["ranking"][n]["timings_sec"] for n in RANKING}, "peak_rss_bytes_by_stage": summ["peak_rss_bytes_by_stage"],
                    "artifact_sizes_bytes": summ["model_artifact_sizes_bytes"]}

    _refuse_overwrite((L.RESULTS / "analysis.json"), kind="file")
    (L.RESULTS / "analysis.json").write_text(json.dumps(out, indent=1, default=float))
    _refuse_overwrite((L.RESULTS / "analysis_tables.md"), kind="file")
    (L.RESULTS / "analysis_tables.md").write_text("\n".join(md))
    make_plots(summ, val, tier_stats, seg, vb, tb, rm)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("answer", "val_rel_gap", "test_rel_gap", "spearman", "kendall_tau", "num_reversals", "sign_flips_vs_rp")} for k, v in q.items()}, indent=1, default=float))


def make_plots(summ: Dict[str, Any], val: Dict[str, Any], tiers: Dict[str, Any], seg: Dict[str, Any], vb: Dict[str, float], tb: Dict[str, float], rm: Dict[str, float]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pdir = HERE / "plots"
    pdir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    models = [n for n in RANKING if n != "random"]
    short = {"historical_popularity": "Historical\nPopularity", "recent_popularity": "Recent\nPopularity", "als_explicit": "Explicit\nALS", "als_implicit": "Implicit\nALS", "itemknn": "Temporal\nItemKNN", "hybrid": "Hybrid\n(beta=0.10)"}

    # 1 validation vs test, rule B ndcg@10, with test CIs
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(models))
    bm = summ["bootstrap"]["models"]
    ax.bar(x - 0.2, [vb[n] for n in models], 0.38, label="Validation (2014-01-01 to 03-31)", color="#9ecae1")
    err = np.array([[tb[n] - bm[n]["ci95_low"], bm[n]["ci95_high"] - tb[n]] for n in models]).T
    ax.bar(x + 0.2, [tb[n] for n in models], 0.38, yerr=err, capsize=2, label="Test (2014-04-01 to 07-23), 95% bootstrap CI", color="#3182bd")
    ax.set_xticks(x, [short[n] for n in models])
    ax.set_ylabel("Rule B NDCG@10")
    ax.set_title("Frozen ranking models: Validation vs held-out Test")
    ax.legend(frameon=False)
    fig.tight_layout()
    _refuse_overwrite(pdir / "m2b_ndcg10_validation_vs_test.png", kind="figure")
    fig.savefig(pdir / "m2b_ndcg10_validation_vs_test.png", dpi=160)
    plt.close(fig)

    # 2 paired differences vs recent popularity (predeclared)
    fig, ax = plt.subplots(figsize=(7, 2.8))
    comps = [("hybrid_vs_recent_popularity", "Hybrid"), ("als_implicit_vs_recent_popularity", "Implicit ALS"), ("itemknn_vs_recent_popularity", "Temporal ItemKNN")]
    for i, (k, lab) in enumerate(comps):
        c = summ["bootstrap"]["comparisons"][k]
        ax.errorbar(c["observed_mean_diff"], i, xerr=[[c["observed_mean_diff"] - c["ci95_low"]], [c["ci95_high"] - c["observed_mean_diff"]]], fmt="o", color="#3182bd", capsize=3)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_yticks(range(len(comps)), [c[1] for c in comps])
    ax.set_xlabel("Test Rule B NDCG@10 difference vs Recent Popularity (paired bootstrap, individual 95% CI)")
    fig.tight_layout()
    _refuse_overwrite(pdir / "m2b_paired_difference_vs_recent_popularity.png", kind="figure")
    fig.savefig(pdir / "m2b_paired_difference_vs_recent_popularity.png", dpi=160)
    plt.close(fig)

    # 3 segments
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, sp, title in ((axes[0], "val_ndcg_at_10", "Validation"), (axes[1], "test_ndcg_at_10", "Test")):
        for n, col in (("historical_popularity", "#969696"), ("recent_popularity", "#d94801"), ("als_implicit", "#6a51a3"), ("itemknn", "#238b45"), ("hybrid", "#2171b5")):
            ax.plot(SEGMENTS, [seg["rule_b"][s]["models"][n][sp] for s in SEGMENTS], marker="o", label=LABEL[n], color=col)
        ax.set_title(f"{title}: Rule B NDCG@10 by activity segment")
        ax.set_xlabel("historical interactions")
    axes[0].set_ylabel("NDCG@10")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    _refuse_overwrite(pdir / "m2b_segments_validation_vs_test.png", kind="figure")
    fig.savefig(pdir / "m2b_segments_validation_vs_test.png", dpi=160)
    plt.close(fig)

    # 4 tiers
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    cols = {"historical_popularity": "#969696", "recent_popularity": "#d94801", "als_implicit": "#6a51a3", "itemknn": "#238b45", "hybrid": "#2171b5"}
    for ax, t in zip(axes, TIERS):
        for j, sp in enumerate(("val", "test")):
            ax.bar(np.arange(len(cols)) + (j - 0.5) * 0.38, [tiers[sp][n][t]["target_level_recall"] for n in cols], 0.36, color=list(cols.values()), alpha=0.5 if sp == "val" else 1.0, edgecolor="k", linewidth=0.3)
        ax.set_xticks(range(len(cols)), [short[n].replace("\n", " ") for n in cols], rotation=35, ha="right", fontsize=7)
        ax.set_title(f"{t} items: target-level recall@10 (light = Val, solid = Test)", fontsize=8)
    fig.tight_layout()
    _refuse_overwrite(pdir / "m2b_item_tier_recall.png", kind="figure")
    fig.savefig(pdir / "m2b_item_tier_recall.png", dpi=160)
    plt.close(fig)

    # 5 rating
    fig, ax = plt.subplots(figsize=(6, 3.4))
    x = np.arange(len(RATING))
    ax.bar(x - 0.2, [val["rating"][n]["metrics"]["rmse"] for n in RATING], 0.38, label="Validation", color="#c7e9c0")
    ax.bar(x + 0.2, [rm[n] for n in RATING], 0.38, label="Test", color="#31a354")
    ax.set_xticks(x, ["Global\nMean", "User+Item\nBias (lambda=5)", "Explicit ALS\n(raw)"])
    ax.set_ylim(0.9, 1.5)
    ax.set_ylabel("RMSE (clipped)")
    ax.set_title("Rating prediction on warm pairs")
    ax.legend(frameon=False)
    fig.tight_layout()
    _refuse_overwrite(pdir / "m2b_rating_rmse.png", kind="figure")
    fig.savefig(pdir / "m2b_rating_rmse.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
