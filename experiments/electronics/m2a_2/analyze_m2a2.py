"""M2a.2 consolidated analysis: selection, paired bootstrap, tables, plots, machine-readable summary.

  PYTHONPATH=. uv run python experiments/electronics/m2a_2/analyze_m2a2.py

Reads results/diag_stageA.json, results/diag_stageB.json, stage_b_anchor.json and the canonical
M2a / M1.2 run artifacts (read-only). Writes results/summary.json, (bootstrap inside summary.json),
tables/*.md and plots/*.png (exclusive creation for JSON; tables/plots are regenerated).
"""

from __future__ import annotations

import json
import os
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


os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_m2a2")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from m2a2_lib import (  # noqa: E402
    BEST_IMPLICIT_CONFIG_ID, CANONICAL_M2A_BENCHMARK_ID, ORIGINAL_BEST_NDCG10, RANDOM_REFERENCE_NDCG10, REPO, RUNS_ROOT,
    load_config, load_original,
)
from diag_lib import evaluate_rule_b_with_per_user, paired_bootstrap_ci, summarize_paired_diffs  # noqa: E402
from train_m2a2 import load_declaration  # noqa: E402

from src.evaluation.als_benchmark import load_baseline_references  # noqa: E402
from src.evaluation.metrics import K_VALUES, _per_user_metrics, _validate_recommendations, evaluate_ranking  # noqa: E402
from src.evaluation.scoring import recommend_static_cohort  # noqa: E402
from src.evaluation.snapshots import ACTIVITY_BINS, POP_TIER_ORDER, load_evaluation_snapshot  # noqa: E402

RES, TAB, PLT = HERE / "results", HERE / "tables", HERE / "plots"
BOOT_SEED, N_BOOT = 20261205, 2000


def md(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def f(x, n=6):
    return "—" if x is None else f"{x:.{n}f}"


def pct(x, n=2):
    return "—" if x is None else f"{100 * x:+.{n}f}%"


def main() -> None:
    t_start = time.perf_counter()
    for d in (TAB, PLT):
        d.mkdir(exist_ok=True)
    decl = load_declaration()
    bid = decl["benchmark_id"]
    anchor = json.loads((HERE / "stage_b_anchor.json").read_text())
    diag = {}
    for t in ("stageA", "stageB"):
        diag.update(json.loads((RES / f"diag_{t}.json").read_text())["configs"])
    diag_meta = json.loads((RES / "diag_stageA.json").read_text())
    ids = [c["config_id"] for c in decl["stage_a"]["configurations"]] + [anchor["run_7_config_id"], anchor["run_8_config_id"]]
    run_no = {cid: i + 1 for i, cid in enumerate(ids)}
    orig = diag["original"]
    refs = load_baseline_references(REPO / "artifacts/protocol_v1/runs", "dev_train_to_val")
    rb_hist = refs["historical_popularity"]["cohorts"]["rule_b"]["metrics"]
    rb_rec = refs["recent_popularity"]["cohorts"]["rule_b"]["metrics"]
    ra_hist = refs["historical_popularity"]["cohorts"]["rule_a"]["metrics"]
    ra_rec = refs["recent_popularity"]["cohorts"]["rule_a"]["metrics"]
    o_nd = orig["ranking"]["rule_b"]["metrics"]["ndcg_at_10"]
    assert abs(o_nd - ORIGINAL_BEST_NDCG10) < 1e-12 and abs(rb_rec["ndcg_at_10"] - 0.023814912791) < 1e-10

    # ---------------- selection (predeclared rules) ---------------------------------------------------
    rows = []
    for cid in ids:
        e = diag[cid]
        r = {"run": run_no[cid], "config_id": cid, "status": e["status"]}
        if e["status"] == "ok":
            nd = e["ranking"]["rule_b"]["metrics"]["ndcg_at_10"]
            r.update(rank=e["config"]["rank"], ndcg=nd, degenerate=e["degeneracy"]["degenerate"],
                     meaningful=(not e["degeneracy"]["degenerate"]) and nd >= 10 * RANDOM_REFERENCE_NDCG10)
        rows.append(r)
    eligible = [r for r in rows if r.get("meaningful")]
    best = min(eligible, key=lambda r: (-r["ndcg"], r["rank"], r["run"]))
    best_id = best["config_id"]
    material = best["ndcg"] >= 1.05 * ORIGINAL_BEST_NDCG10
    n_beat_orig = [r["config_id"] for r in eligible if r["ndcg"] > ORIGINAL_BEST_NDCG10]
    n_beat_hist = [r["config_id"] for r in eligible if r["ndcg"] > rb_hist["ndcg_at_10"]]
    n_beat_rec = [r["config_id"] for r in eligible if r["ndcg"] > rb_rec["ndcg_at_10"]]
    selection = {"best_new_config_id": best_id, "best_new_run": best["run"], "best_new_ndcg_at_10": best["ndcg"],
                 "abs_diff_vs_original": best["ndcg"] - o_nd, "rel_diff_vs_original": (best["ndcg"] - o_nd) / o_nd,
                 "material_improvement_threshold": 1.05 * ORIGINAL_BEST_NDCG10, "material_improvement": bool(material),
                 "configs_beating_original": n_beat_orig, "configs_beating_historical_popularity": n_beat_hist,
                 "configs_beating_recent_popularity": n_beat_rec,
                 "shuffled_user_factor_diagnostic": "executed" if material else "not triggered (best new configuration does not improve materially on the original ALS)"}

    # ---------------- paired user-level bootstrap (exploratory, post-selection) -------------------------
    snap = load_evaluation_snapshot(REPO / "data/processed/protocol_v1/snapshots/dev_train_to_val")
    h, rb = snap.history, snap.cohorts["rule_b"]
    per_user = {}
    for key, cfg in (("original", load_original()), ("best_new", load_config(bid, best_id)), ("anchor", load_config(bid, anchor["anchor_config_id"]))):
        ev = evaluate_rule_b_with_per_user(snap, cfg["factors"], f"m2a2_boot_{key}")
        stored = cfg["ranking"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"]
        assert abs(ev["per_user_ndcg_at_10"].mean() - stored) < 1e-12, (key, ev["per_user_ndcg_at_10"].mean(), stored)
        per_user[key] = ev["per_user_ndcg_at_10"]
    recs = recommend_static_cohort(h, snap.snapshot_id, rb, h.recent_pop_order, "recent_popularity", k=max(K_VALUES))
    cohort, hits = _validate_recommendations(snap, recs, K_VALUES)
    per_user["recent_pop"] = _per_user_metrics(hits, np.diff(cohort.target_indptr).astype(np.int64), K_VALUES)["ndcg_at_10"]
    assert abs(per_user["recent_pop"].mean() - rb_rec["ndcg_at_10"]) < 1e-12
    boot = {}
    comps = [("best_new_vs_original_als", "best_new", "original", True), ("best_new_vs_recent_popularity", "best_new", "recent_pop", True),
             ("supplementary_not_predeclared_best_new_vs_stage_a_anchor", "best_new", "anchor", False)]
    for name, a, b, predeclared in comps:
        diff = per_user[a] - per_user[b]
        boot[name] = {"predeclared": predeclared, "a": a, "b": b, "bootstrap": paired_bootstrap_ci(diff, n_boot=N_BOOT, seed=BOOT_SEED),
                      "paired_summary": summarize_paired_diffs(per_user[a], per_user[b]), "mean_a": float(per_user[a].mean()), "mean_b": float(per_user[b].mean()),
                      "relative_lift_of_means": float((per_user[a].mean() - per_user[b].mean()) / per_user[b].mean())}
    boot["_meta"] = {"replicates": N_BOOT, "seed": BOOT_SEED, "note": "exploratory post-selection intervals over Rule B users; not confirmatory", "num_users": int(per_user["best_new"].size)}

    # ---------------- canonical M2a implicit ledger ------------------------------------------------------
    sm = next(p.parent for p in sorted((RUNS_ROOT / "als_benchmark").glob("*/run_manifest.json"))
              if json.loads(p.read_text()).get("benchmark_id") == CANONICAL_M2A_BENCHMARK_ID)
    ledger = json.loads((sm / "extra.json").read_text())["ledger"]
    m2a_imp = [e for e in ledger if e["family"] == "als_implicit"]

    # ---------------- tables --------------------------------------------------------------------------------
    t = {}
    # T1: all attempted configurations
    hdr = ["Run", "Config", "rank", "alpha", "regParam", "maxIter", "Status", "NDCG@5", "NDCG@10", "NDCG@20", "R@10", "P@10", "Cov@10",
           "Δ vs original", "Rel. vs original", "Rel. vs Hist", "Rel. vs Recent", "Rule A NDCG@10", "Degenerate"]
    rws = []
    for cid in ids:
        e = diag[cid]
        m = e["ranking"]["rule_b"]["metrics"]
        c = e["config"]
        rws.append([run_no[cid], f"`{cid}`", c["rank"], f"{c['alpha']:g}", f"{c['reg_param']:g}", c["max_iter"], e["status"], f(m["ndcg_at_5"]), f(m["ndcg_at_10"], 9),
                    f(m["ndcg_at_20"]), f(m["recall_at_10"]), f(m["precision_at_10"]), f(m["catalog_coverage_at_10"], 5), f"{m['ndcg_at_10'] - o_nd:+.6f}",
                    pct((m["ndcg_at_10"] - o_nd) / o_nd), pct((m["ndcg_at_10"] - rb_hist["ndcg_at_10"]) / rb_hist["ndcg_at_10"]),
                    pct((m["ndcg_at_10"] - rb_rec["ndcg_at_10"]) / rb_rec["ndcg_at_10"]), f(e["ranking"]["rule_a"]["metrics"]["ndcg_at_10"], 6),
                    "yes" if e["degeneracy"]["degenerate"] else "no"])
    om = orig["ranking"]["rule_b"]["metrics"]
    rws.append(["ref", "`als_implicit_r64_reg0.05_a40` (original M2a)", 64, "40", "0.05", 10, "ok", f(om["ndcg_at_5"]), f(om["ndcg_at_10"], 9), f(om["ndcg_at_20"]),
                f(om["recall_at_10"]), f(om["precision_at_10"]), f(om["catalog_coverage_at_10"], 5), "0", "0%", pct((om["ndcg_at_10"] - rb_hist["ndcg_at_10"]) / rb_hist["ndcg_at_10"]),
                pct((om["ndcg_at_10"] - rb_rec["ndcg_at_10"]) / rb_rec["ndcg_at_10"]), f(orig["ranking"]["rule_a"]["metrics"]["ndcg_at_10"]), "no"])
    for nm, mm, ma in (("Historical Popularity", rb_hist, ra_hist), ("Recent Popularity", rb_rec, ra_rec)):
        rws.append(["ref", nm, "—", "—", "—", "—", "ok", f(mm["ndcg_at_5"]), f(mm["ndcg_at_10"], 9), f(mm["ndcg_at_20"]), f(mm["recall_at_10"]), f(mm["precision_at_10"]),
                    f(mm["catalog_coverage_at_10"], 5), f"{mm['ndcg_at_10'] - o_nd:+.6f}", pct((mm["ndcg_at_10"] - o_nd) / o_nd), "", "", f(ma["ndcg_at_10"]), "—"])
    t["01_ranking_all_configs"] = md(hdr, rws)

    # T1b: all K and both cohorts
    rws = []
    for cid in ids + ["original"]:
        e = diag[cid]
        for coh in ("rule_b", "rule_a"):
            m = e["ranking"][coh]["metrics"]
            rws.append([cid if cid != "original" else "original M2a best", coh] + [f(m[k], 7) for k in (
                "precision_at_5", "recall_at_5", "ndcg_at_5", "precision_at_10", "recall_at_10", "ndcg_at_10", "precision_at_20", "recall_at_20", "ndcg_at_20", "catalog_coverage_at_10")])
    for nm, d in (("Historical Popularity", refs["historical_popularity"]), ("Recent Popularity", refs["recent_popularity"])):
        for coh in ("rule_b", "rule_a"):
            m = d["cohorts"][coh]["metrics"]
            rws.append([nm, coh] + [f(m[k], 7) for k in ("precision_at_5", "recall_at_5", "ndcg_at_5", "precision_at_10", "recall_at_10", "ndcg_at_10", "precision_at_20", "recall_at_20", "ndcg_at_20", "catalog_coverage_at_10")])
    t["02_all_metrics_k5_10_20"] = md(["Config", "Cohort", "P@5", "R@5", "NDCG@5", "P@10", "R@10", "NDCG@10", "P@20", "R@20", "NDCG@20", "Cov@10"], rws)

    # T2: vs canonical M2a implicit configs
    rws = []
    for e in sorted(m2a_imp, key=lambda e: -e["rule_b"]["ndcg_at_10"]):
        c = e["config"]
        rws.append(["M2a", f"r{c['rank']} reg{c['reg_param']:g} a{c['alpha']:g} it10", f(e["rule_b"]["ndcg_at_10"], 9), f(e["rule_b"]["catalog_coverage_at_10"], 5), pct((e["rule_b"]["ndcg_at_10"] - o_nd) / o_nd)])
    for cid in ids:
        c, m = diag[cid]["config"], diag[cid]["ranking"]["rule_b"]["metrics"]
        rws.append(["M2a.2", f"r{c['rank']} reg{c['reg_param']:g} a{c['alpha']:g} it{c['max_iter']}", f(m["ndcg_at_10"], 9), f(m["catalog_coverage_at_10"], 5), pct((m["ndcg_at_10"] - o_nd) / o_nd)])
    rws.sort(key=lambda r: -float(r[2]))
    t["03_vs_canonical_m2a"] = md(["Benchmark", "Config", "Rule B NDCG@10", "Cov@10", "Rel. vs original best"], rws)

    # T3: objective / score diagnostics
    all_ids = ["original"] + ids
    def label(cid):
        c = diag[cid]["config"]
        return f"orig r{c['rank']} reg{c['reg_param']:g} a{c['alpha']:g} it{c['max_iter']}" if cid == "original" else f"{run_no[cid]}: r{c['rank']} reg{c['reg_param']:g} a{c['alpha']:g} it{c['max_iter']}"
    rws = []
    for cid in all_ids:
        o, n, s = diag[cid]["objective"], diag[cid]["factor_norms"], diag[cid]["stationarity"]
        rws.append([label(cid), f"{o['L_total']:.4g}", pct(o["frac_positive"], 1)[1:], pct(o["frac_unknown"], 1)[1:], pct(o["frac_reg"], 2)[1:], f"{o['L_reg_user']:.3g} / {o['L_reg_item']:.3g}",
                    f(o["unweighted_positive_mse"], 4), f"{o['positive_score_mean']:.4f} ± {o['positive_score_std']:.3f}", f"{o['unknown_mean_sq_score']:.3e}",
                    f"{o['weighted_user_norm_sq']:.4g}", f"{o['weighted_item_norm_sq']:.4g}", f"{o['weighted_user_norm_sq'] / o['weighted_item_norm_sq']:.2f}"])
    t["04_objective_decomposition"] = md(["Config", "L_total (not comparable across settings)", "f_pos", "f_unk", "f_reg", "L_reg user / item", "Pos MSE", "Pos score mean ± std",
                                          "Unknown mean sq score", "Σ n_u‖x_u‖²", "Σ n_i‖y_i‖²", "user/item weighted"], rws)
    rws = []
    for cid in all_ids:
        n, s = diag[cid]["factor_norms"], diag[cid]["stationarity"]
        rws.append([label(cid), f"{n['user']['mean']:.3f} / {n['user']['p50']:.3f} / {n['user']['p95']:.3f} / {n['user']['max']:.3f}",
                    f"{n['item']['mean']:.3f} / {n['item']['p50']:.3f} / {n['item']['p95']:.3f} / {n['item']['max']:.3f}", f"{n['mean_user_norm_over_mean_item_norm']:.1f}",
                    f"{n['XtX_trace']:.4g}", f"{n['YtY_trace']:.4g}", f"{s['rel_grad_user_fro']:.2e}", f"{100 * s['rel_grad_item_fro']:.2f}%"])
    t["05_norms_and_stationarity"] = md(["Config", "User norm mean/p50/p95/max", "Item norm mean/p50/p95/max", "mean‖x‖/mean‖y‖", "tr(XᵀX)", "tr(YᵀY)",
                                         "rel. residual users (solved last)", "rel. residual items"], rws)
    rws = []
    for cid in all_ids:
        e = diag[cid]
        a, p = e["auc"], e["popularity_associations"]
        rws.append([label(cid), f(a["train_pos_vs_unobserved_A_vs_Cm"], 4), f(a["val_pos_vs_unobserved_D_vs_Cm"], 4), f(a["auc_drop_train_to_val"], 4),
                    f"{100 * e['within_user_popmatched_win_rate_D_over_Pm']:.2f}%", f(a["val_pos_vs_val_low_D_vs_E"], 4), f"{100 * e['scores']['D']['frac_negative']:.1f}%",
                    f"{e['scores']['A']['mean']:.4f}", f"{e['scores']['D']['mean']:.4f}", f"{e['scores']['Cm']['mean']:.5f}",
                    f(p["item_mean_score_vs_hist_pos"]["spearman_rho"], 3), f(p["item_mean_score_vs_recent_90d_pos"]["spearman_rho"], 3)])
    t["06_score_distribution_and_generalization"] = md(["Config", "AUC train-pos vs unobserved (A vs C)", "AUC val-pos vs unobserved (D vs C)", "Drop", "Within-user pop-matched win rate",
                                                       "AUC val-pos vs val-low (D vs E)", "% D scores < 0", "mean A", "mean D", "mean C", "ρ item mean score ~ hist pop", "ρ ~ recent-90d pop"], rws)

    # T4: convergence and rank checks vs exact anchor
    a_id, r7, r8 = anchor["anchor_config_id"], anchor["run_7_config_id"], anchor["run_8_config_id"]
    def row_for(cid):
        e = diag[cid]; m = e["ranking"]["rule_b"]["metrics"]; o, n, s, a = e["objective"], e["factor_norms"], e["stationarity"], e["auc"]
        return {"NDCG@10": m["ndcg_at_10"], "NDCG@5": m["ndcg_at_5"], "NDCG@20": m["ndcg_at_20"], "Recall@10": m["recall_at_10"], "Precision@10": m["precision_at_10"], "Cov@10": m["catalog_coverage_at_10"],
                "f_pos": o["frac_positive"], "f_unk": o["frac_unknown"], "f_reg": o["frac_reg"], "pos MSE": o["unweighted_positive_mse"], "mean positive score": o["positive_score_mean"],
                "unknown mean sq": o["unknown_mean_sq_score"], "Σ n_u‖x‖²": o["weighted_user_norm_sq"], "Σ n_i‖y‖²": o["weighted_item_norm_sq"],
                "weighted user/item ratio": o["weighted_user_norm_sq"] / o["weighted_item_norm_sq"], "mean user norm": n["user"]["mean"], "mean item norm": n["item"]["mean"],
                "user-side residual": s["rel_grad_user_fro"], "item-side residual": s["rel_grad_item_fro"], "AUC A vs C": a["train_pos_vs_unobserved_A_vs_Cm"], "AUC D vs C": a["val_pos_vs_unobserved_D_vs_Cm"],
                "AUC D vs E": a["val_pos_vs_val_low_D_vs_E"], "pop-matched win rate": e["within_user_popmatched_win_rate_D_over_Pm"], "ρ(item mean, hist pop)": e["popularity_associations"]["item_mean_score_vs_hist_pos"]["spearman_rho"],
                "ρ(item mean, recent pop)": e["popularity_associations"]["item_mean_score_vs_recent_90d_pos"]["spearman_rho"]}
    A, B7, B8 = row_for(a_id), row_for(r7), row_for(r8)
    rws = [[k, f"{A[k]:.6g}", f"{B7[k]:.6g}", f"{B7[k] - A[k]:+.4g}", f"{B8[k]:.6g}", f"{B8[k] - A[k]:+.4g}"] for k in A]
    t["07_convergence_and_rank_vs_anchor"] = md(["Quantity", "Anchor (run 1: r64 reg1 a40 it10)", "Run 7 (it30)", "Δ run 7 − anchor", "Run 8 (r32)", "Δ run 8 − anchor"], rws)

    # T5: factorial effects (rank 64, maxIter 10)
    nd = {(diag[c]["config"]["alpha"], diag[c]["config"]["reg_param"]): diag[c]["ranking"]["rule_b"]["metrics"]["ndcg_at_10"] for c in ids[:6]}
    m2a_nd = {(e["config"]["alpha"], e["config"]["reg_param"]): e["rule_b"]["ndcg_at_10"] for e in m2a_imp if e["config"]["rank"] == 64}
    allnd = {**m2a_nd, **nd}
    rws = []
    for al in (10.0, 40.0, 120.0, 400.0):
        rws.append([f"{al:g}"] + [f(allnd.get((al, rg)), 6) if (al, rg) in allnd else "—" for rg in (0.05, 0.2, 1.0, 3.0)])
    t["08_alpha_by_reg_ndcg10_rank64_it10"] = md(["alpha \\ regParam", "0.05 (M2a)", "0.2 (M2a)", "1.0 (new)", "3.0 (new)"], rws)
    eff = {"reg_3_minus_1_at_alpha": {str(al): nd[(al, 3.0)] - nd[(al, 1.0)] for al in (40.0, 120.0, 400.0)},
           "alpha_120_minus_40_at_reg": {str(rg): nd[(120.0, rg)] - nd[(40.0, rg)] for rg in (1.0, 3.0)},
           "alpha_400_minus_40_at_reg": {str(rg): nd[(400.0, rg)] - nd[(40.0, rg)] for rg in (1.0, 3.0)},
           "alpha_400_minus_120_at_reg": {str(rg): nd[(400.0, rg)] - nd[(120.0, rg)] for rg in (1.0, 3.0)}}
    eff["mean_main_effect_reg_3_minus_1"] = float(np.mean(list(eff["reg_3_minus_1_at_alpha"].values())))
    eff["interaction_reg_effect_at_120_minus_at_40"] = eff["reg_3_minus_1_at_alpha"]["120.0"] - eff["reg_3_minus_1_at_alpha"]["40.0"]
    eff["interaction_reg_effect_at_400_minus_at_40"] = eff["reg_3_minus_1_at_alpha"]["400.0"] - eff["reg_3_minus_1_at_alpha"]["40.0"]
    eff["alpha40_reg_sweep_0.05_0.2_1_3"] = [allnd[(40.0, rg)] for rg in (0.05, 0.2, 1.0, 3.0)]

    # T6: tiers and segments
    rws = []
    for cid in all_ids:
        tr = diag[cid]["ranking"]["rule_b"]["tiers"]
        rws.append([label(cid)] + [f"{tr[tn]['target_level_recall']:.5f} ({100 * tr[tn]['recommended_slot_share']:.1f}%)" for tn in POP_TIER_ORDER])
    for nm, d in (("Historical Popularity", refs["historical_popularity"]), ("Recent Popularity", refs["recent_popularity"])):
        tr = d["cohorts"]["rule_b"]["item_popularity_tiers"]["tiers"]
        rws.append([nm] + [f"{tr[tn]['target_level_recall']:.5f} ({100 * tr[tn]['recommended_slot_share']:.1f}%)" for tn in POP_TIER_ORDER])
    t["09_item_tiers_target_recall_slot_share"] = md(["Config (Rule B, K=10)"] + [f"{tn}: target recall (slot share)" for tn in POP_TIER_ORDER], rws)
    rws = []
    for cid in all_ids:
        sg = diag[cid]["ranking"]["rule_b"]["activity_segments_ndcg10"]
        rws.append([label(cid)] + [f(sg[b], 5) for b in ACTIVITY_BINS])
    for nm, d in (("Historical Popularity", refs["historical_popularity"]), ("Recent Popularity", refs["recent_popularity"])):
        sg = d["cohorts"]["rule_b"]["user_activity_segments"]
        rws.append([nm] + [f(sg[b]["metrics"]["ndcg_at_10"], 5) for b in ACTIVITY_BINS])
    nus = diag["original"]["ranking"]["rule_b"]["activity_segments_users"]
    t["10_activity_segments_ndcg10"] = md(["Config (Rule B; total-historical-review-count bins)"] + [f"{b} (n={nus[b]:,})" for b in ACTIVITY_BINS], rws)

    # T7: fallback & coverage
    rws = []
    for cid in ids:
        e = diag[cid]["ranking"]
        rb_, ra_ = e["rule_b"], e["rule_a"]
        rws.append([label(cid), rb_["fallback"]["users_without_factor"], rb_["fallback"]["per_k"]["10"]["user_fallback_slots"] + rb_["fallback"]["per_k"]["10"]["item_fallback_slots"],
                    ra_["fallback"]["users_without_factor"], ra_["fallback"]["per_k"]["10"]["user_fallback_slots"], ra_["fallback"]["per_k"]["10"]["item_fallback_slots"],
                    ra_["fallback"]["per_k"]["10"]["popularity_filled_slots"], f"{100 * rb_['factor_coverage']['item_factor_coverage']:.2f}%",
                    f"{100 * rb_['factor_coverage']['relevant_target_factor_coverage']:.2f}%"])
    t["11_fallback_counts_K10"] = md(["Config", "Rule B users w/o factor", "Rule B fallback slots", "Rule A users w/o factor", "Rule A user-fallback slots", "Rule A item-fallback slots",
                                      "Rule A popularity-filled slots", "item factor coverage", "target factor coverage"], rws)

    # T8: costs
    rws = []
    for cid in ids:
        cfg = load_config(bid, cid)
        tm, rm = cfg["train_manifest"], cfg["run_manifest"]
        ts, ev = tm["timings_sec"], cfg["run_extra"]["evaluation_timings_sec"]
        rws.append([label(cid), ts["fit"], ts["export"], ts["verification"], ts["write_factors"], ts["total"], tm["resources_end"]["jvm_peak_rss_mib"],
                    f"{tm['artifact']['factors_bytes'] / 2**20:.1f}", round(ev["recommend_rule_a"], 1), round(ev["evaluate_ranking"], 2), round(ev["verify_float64"], 2), diag[cid]["elapsed_seconds"]])
    t["12_costs"] = md(["Config", "Spark fit (s)", "export (s)", "Spark verification (s)", "factor write (s)", "train total (s)", "JVM peak RSS (MiB)", "factor file (MiB)",
                        "Rule A scoring (s)", "metrics (s)", "float64 check (s)", "M2a.1-style diagnostics (s)"], rws)

    # T9: numerical verification
    rws = []
    for cid in ids:
        cfg = load_config(bid, cid)
        tm = cfg["train_manifest"]; v = tm["validation"]; ex = cfg["run_extra"]
        f64 = cfg["ranking"]["checks"]["float64_verification"]
        eff_p = tm["effective_spark_params"]
        rws.append([label(cid), f"rank {eff_p['rank']}, reg {eff_p['regParam']:g}, α {eff_p['alpha']:g}, maxIter {eff_p['maxIter']}, seed {eff_p['seed']}, implicit {eff_p['implicitPrefs']}, nonneg {eff_p['nonnegative']}",
                    f"{v['spark_prediction_agreement']['max_abs_diff']:.2e}", f"{v['normal_equation_check']['relative_residual_weighted_lambda_max']:.2e}",
                    f"{v['normal_equation_check']['relative_residual_unweighted_lambda_median']:.2e}", "yes" if v["artifact_round_trip_exact"] else "NO",
                    f"{tm['factor_coverage']['users_in_training']:,} / {tm['factor_coverage']['items_in_training']:,}", f64["num_users_with_list_mismatch"],
                    f"{f64['max_rel_score_error_f32_vs_f64']:.2e}", ex["scoring_fp_warning_count"], "yes" if diag[cid]["objective"]["all_values_finite"] else "NO"])
    t["13_numerical_verification"] = md(["Config", "Spark parameters read back from fitted model", "max |Spark pred − factor dot|", "normal-eq residual (weighted λ, max)",
                                         "normal-eq residual (unweighted λ, median; control)", "export round trip exact", "users / items with factors", "float64 Top-K list mismatches (60 users)",
                                         "max rel. score err f32 vs f64", "Accelerate FP warnings recorded", "objective finite"], rws)

    # T10: bootstrap
    rws = []
    for name, d in boot.items():
        if name.startswith("_"):
            continue
        b = d["bootstrap"]
        rws.append([name + ("" if d["predeclared"] else " (supplementary)"), f(d["mean_a"], 9), f(d["mean_b"], 9), f"{b['observed_mean_diff']:+.6f}", f"[{b['ci95_low']:+.6f}, {b['ci95_high']:+.6f}]",
                    pct(d["relative_lift_of_means"]), d["paired_summary"]["n_discordant"], f"{100 * d['paired_summary']['frac_orig_better_among_discordant']:.1f}%"])
    t["14_exploratory_bootstrap"] = md(["Comparison (A − B, Rule B per-user NDCG@10)", "mean A", "mean B", "mean diff", f"95% percentile CI ({N_BOOT} reps, seed {BOOT_SEED})", "relative (of means)", "discordant users", "A better among discordant"], rws)

    for k, v in t.items():
        _refuse_overwrite((TAB / f"{k}.md"), kind="file")
        (TAB / f"{k}.md").write_text(v, encoding="utf-8")

    # ---------------- plots ----------------------------------------------------------------------------------
    lab = lambda cid: f"{run_no[cid]}: r{diag[cid]['config']['rank']} reg{diag[cid]['config']['reg_param']:g}\nα{diag[cid]['config']['alpha']:g} it{diag[cid]['config']['max_iter']}"
    fig, ax = plt.subplots(figsize=(11, 4.6))
    vals = [diag[c]["ranking"]["rule_b"]["metrics"]["ndcg_at_10"] for c in ids]
    cols = ["#4c78a8"] * 6 + ["#f58518", "#54a24b"]
    ax.bar(range(8), vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.0002, f"{v:.5f}", ha="center", fontsize=8)
    ax.axhline(o_nd, color="k", ls="--", lw=1.2, label=f"original ALS r64 reg0.05 a40 it10 ({o_nd:.5f})")
    ax.axhline(rb_hist["ndcg_at_10"], color="#7b3294", ls=":", lw=1.5, label=f"Historical Popularity ({rb_hist['ndcg_at_10']:.5f})")
    ax.axhline(rb_rec["ndcg_at_10"], color="#1b7837", ls="-.", lw=1.5, label=f"Recent Popularity ({rb_rec['ndcg_at_10']:.5f})")
    ax.set_xticks(range(8)); ax.set_xticklabels([lab(c) for c in ids], fontsize=8)
    ax.set_ylabel("Validation Rule B NDCG@10"); ax.set_ylim(0, 0.027); ax.legend(fontsize=8, loc="upper right")
    ax.set_title("M2a.2: all eight new configurations vs original ALS and popularity baselines")
    _refuse_overwrite(PLT / "fig1_ranking_all_configs.png", kind="figure")
    fig.tight_layout(); fig.savefig(PLT / "fig1_ranking_all_configs.png", dpi=140); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for rg, c in ((0.05, "#999999"), (0.2, "#bbbb55"), (1.0, "#4c78a8"), (3.0, "#e45756")):
        xs = [al for al in (10.0, 40.0, 120.0, 400.0) if (al, rg) in allnd]
        axs[0].plot(xs, [allnd[(al, rg)] for al in xs], "o-", color=c, label=f"regParam {rg:g}" + (" (M2a)" if rg < 1 else " (M2a.2)"))
    axs[0].axhline(rb_hist["ndcg_at_10"], color="#7b3294", ls=":", label="Historical Popularity")
    axs[0].set_xscale("log"); axs[0].set_xlabel("alpha (log scale)"); axs[0].set_ylabel("Rule B NDCG@10"); axs[0].legend(fontsize=8)
    axs[0].set_title("A. NDCG@10 vs alpha (rank 64, maxIter 10)")
    for cid in ids[:6]:
        c = diag[cid]["config"]; cov = diag[cid]["ranking"]["rule_b"]["metrics"]["catalog_coverage_at_10"]
        axs[1].scatter(cov, diag[cid]["ranking"]["rule_b"]["metrics"]["ndcg_at_10"], s=40 + 18 * np.log2(c["alpha"] / 10), c="#e45756" if c["reg_param"] == 3 else "#4c78a8")
        axs[1].annotate(f"a{c['alpha']:g}/reg{c['reg_param']:g}", (cov, diag[cid]["ranking"]["rule_b"]["metrics"]["ndcg_at_10"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    axs[1].scatter(om["catalog_coverage_at_10"], o_nd, marker="*", s=140, c="k", label="original ALS")
    axs[1].set_xlabel("Catalog Coverage@10"); axs[1].set_ylabel("Rule B NDCG@10"); axs[1].legend(fontsize=8)
    axs[1].set_title("B. Higher alpha / reg buys coverage, not NDCG@10")
    _refuse_overwrite(PLT / "fig2_alpha_regularization_response.png", kind="figure")
    fig.tight_layout(); fig.savefig(PLT / "fig2_alpha_regularization_response.png", dpi=140); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    names = ["original"] + ids
    x = np.arange(len(names))
    xl = ["orig"] + [str(run_no[c]) for c in ids]
    axs[0].bar(x - 0.2, [diag[c]["auc"]["train_pos_vs_unobserved_A_vs_Cm"] for c in names], 0.4, label="train-pos vs unobserved (A vs C)", color="#4c78a8")
    axs[0].bar(x + 0.2, [diag[c]["auc"]["val_pos_vs_unobserved_D_vs_Cm"] for c in names], 0.4, label="val-pos vs unobserved (D vs C)", color="#f58518")
    axs[0].set_ylim(0.5, 1.2); axs[0].set_xticks(x); axs[0].set_xticklabels(xl); axs[0].set_xlabel("run"); axs[0].legend(fontsize=7); axs[0].set_title("A. Pooled ROC-AUC, sampled pairs")
    axs[1].bar(x, [100 * diag[c]["within_user_popmatched_win_rate_D_over_Pm"] for c in names], color="#54a24b")
    axs[1].axhline(50, color="k", lw=0.8); axs[1].set_ylim(48, 64); axs[1].set_xticks(x); axs[1].set_xticklabels(xl); axs[1].set_xlabel("run")
    axs[1].set_ylabel("%"); axs[1].set_title("B. Within-user pop-matched win rate (different statistic)")
    axs[2].bar(x - 0.2, [100 * diag[c]["stationarity"]["rel_grad_item_fro"] for c in names], 0.4, color="#b279a2", label="item-side residual (%)")
    axs[2].set_xticks(x); axs[2].set_xticklabels(xl); axs[2].set_xlabel("run"); axs[2].set_ylabel("relative stationarity residual (%)")
    ax2 = axs[2].twinx(); ax2.plot(x, [diag[c]["factor_norms"]["mean_user_norm_over_mean_item_norm"] for c in names], "ko-", ms=4, label="mean user norm / mean item norm")
    ax2.set_ylabel("user/item mean-norm ratio"); axs[2].set_title("C. Convergence and factor-scale balance")
    h1, l1 = axs[2].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); axs[2].legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right")
    _refuse_overwrite(PLT / "fig3_generalization_and_convergence.png", kind="figure")
    fig.tight_layout(); fig.savefig(PLT / "fig3_generalization_and_convergence.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.2))
    names_b = [k for k in boot if not k.startswith("_")]
    for i, k in enumerate(names_b):
        b = boot[k]["bootstrap"]
        ax.errorbar(b["observed_mean_diff"], i, xerr=[[b["observed_mean_diff"] - b["ci95_low"]], [b["ci95_high"] - b["observed_mean_diff"]]], fmt="o", capsize=4, color="#4c78a8")
    ax.axvline(0, color="k", lw=0.8); ax.set_yticks(range(len(names_b))); ax.set_yticklabels([n.replace("supplementary_not_predeclared_", "(suppl.) ").replace("_", " ") for n in names_b], fontsize=8)
    ax.set_xlabel("mean per-user NDCG@10 difference (95% percentile CI, exploratory, post-selection)")
    ax.set_title(f"Best new config ({run_no[best_id]}: {best_id}) — paired-user bootstrap, {N_BOOT} reps")
    _refuse_overwrite(PLT / "fig4_exploratory_bootstrap.png", kind="figure")
    fig.tight_layout(); fig.savefig(PLT / "fig4_exploratory_bootstrap.png", dpi=140); plt.close(fig)

    summary = {
        "benchmark_id": bid, "declaration_sha256": decl["declaration_sha256"], "anchor": {k: v for k, v in anchor.items() if k != "stage_a_table"},
        "selection": selection, "ranking_rows": rows, "factorial_effects_ndcg10": eff, "bootstrap": boot,
        "references_full_precision": {"original_best_ndcg10": o_nd, "historical_popularity_ndcg10": rb_hist["ndcg_at_10"], "recent_popularity_ndcg10": rb_rec["ndcg_at_10"], "random_ndcg10": RANDOM_REFERENCE_NDCG10},
        "diagnostics": {cid: {k: v for k, v in diag[cid].items() if k not in ("scores",)} for cid in all_ids},
        "diag_context": {"population_counts": diag_meta["population_counts"], "matching_quality": diag_meta["matching_quality"]},
        "analysis_seconds": round(time.perf_counter() - t_start, 1),
    }
    with open(RES / "summary.json", "x") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(selection, indent=1))
    print(json.dumps({k: v for k, v in boot.items() if not k.startswith("_")}, indent=1, default=float)[:3500])
    print("effects", json.dumps(eff, indent=1))


if __name__ == "__main__":
    main()
