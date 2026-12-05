"""M2a consolidated analysis (Validation only, dev_train_to_val).

Usage:  PYTHONPATH=. uv run python experiments/electronics/m2a/analyze_als.py --benchmark-id M2A_...
Reads ONLY the run JSON of the given benchmark id (+ the canonical M1.2 baseline runs) and writes
(gitignored) experiments/electronics/m2a/{tables.md, summary.json, plots/*.png}. No model is re-evaluated.
"""
from __future__ import annotations

import argparse
import json
import os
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

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.evaluation.als_benchmark import CANONICAL_BASELINE_SUMMARY_ID, load_baseline_references  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "artifacts/protocol_v1/runs"
SNAP = "dev_train_to_val"
OUT = Path(__file__).resolve().parent
KS = (5, 10, 20)
SEGMENTS = ("1-2", "3-4", "5-9", "10-19", "20+")
TIERS = ("head", "mid_tail", "tail")


def md(headers: List[str], rows: List[List[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def f(x, n=5):
    return "n/a" if x is None else f"{x:.{n}f}"


def pct(x, n=1):
    return "n/a" if x is None else f"{100 * x:+.{n}f}%"


def jload(p: Path) -> Any:
    return json.loads(p.read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-id", required=True)
    args = ap.parse_args()
    bid = args.benchmark_id
    refs = load_baseline_references(RUNS, SNAP, CANONICAL_BASELINE_SUMMARY_ID)
    base_extra = jload(RUNS / SNAP / "baseline_benchmark" / CANONICAL_BASELINE_SUMMARY_ID / "extra.json")
    rand = jload(RUNS / SNAP / "random" / base_extra["child_runs"]["random"]["run_id"] / "ranking_metrics.json")
    summary_dirs = [p for p in (RUNS / SNAP / "als_benchmark").glob("*/run_manifest.json") if jload(p)["benchmark_id"] == bid]
    assert len(summary_dirs) == 1, f"expected one summary run for {bid}, found {len(summary_dirs)}"
    sdir = summary_dirs[0].parent
    S = jload(sdir / "extra.json")
    ledger = S["ledger"]
    sel = S["selection"]

    cfgs: Dict[str, Dict[str, Any]] = {}
    for e in ledger:
        d: Dict[str, Any] = {"ledger": e, "config": e["config"], "status": e["status"]}
        if e["status"] == "ok":
            rd = Path(e["run_dir"])
            d["rank"] = jload(rd / "ranking_metrics.json")
            d["extra"] = jload(rd / "extra.json")
            d["manifest"] = jload(rd / "run_manifest.json")
            if (rd / "rating_metrics.json").exists():
                d["rating"] = jload(rd / "rating_metrics.json")
        cfgs[e["config_id"]] = d
    ok = {k: v for k, v in cfgs.items() if v["status"] == "ok"}
    fam_ids = {fam: [k for k, v in cfgs.items() if v["config"]["family"] == fam] for fam in ("als_explicit", "als_implicit")}
    best_ex = sel["ranking_by_family"].get("als_explicit", {}).get("config_id")
    best_im = sel["ranking_by_family"].get("als_implicit", {}).get("config_id")
    best_rt = (sel.get("explicit_rating") or {}).get("config_id")

    def rb(cid, cohort="rule_b"):
        return ok[cid]["rank"]["cohorts"][cohort]

    ref_rb = refs["recent_popularity"]["cohorts"]["rule_b"]
    his_rb = refs["historical_popularity"]["cohorts"]["rule_b"]
    ran_rb = rand["cohorts"]["rule_b"]
    ref_ndcg = ref_rb["metrics"]["ndcg_at_10"]

    t: List[str] = [f"# M2a consolidated tables — benchmark `{bid}` (snapshot `{SNAP}`, Validation only)\n"]
    summary: Dict[str, Any] = {"benchmark_id": bid, "summary_run_id": sdir.name, "selection": sel, "attempt_counts": S["attempt_counts"]}

    # 1. ledger -------------------------------------------------------------------------------
    rows = []
    for e in ledger:
        c = e["config"]
        rows.append([e["declared_index"] + 1, e["config_id"], c["family"].replace("als_", ""), c["rank"], f"{c['reg_param']:g}",
                     "inactive" if c["alpha"] is None else f"{c['alpha']:g}", e["status"], e.get("run_id", "–"),
                     e.get("mlflow_run_id") or "–", (e.get("failure") or {}).get("message", "")[:80]])
    t.append("## 1. Attempted configurations (declared grid, in predeclared order)\n"
             + md(["#", "Config", "Family", "Rank", "regParam", "alpha", "Status", "Run id", "MLflow run", "Failure"], rows))
    t.append(f"Declared {S['attempt_counts']['declared']}, ok {S['attempt_counts']['ok']}, failed {S['attempt_counts']['failed']}, "
             f"not run {S['attempt_counts']['not_run']}. Search-space declaration sha256 matches file: {S['search_space']['matches_declaration_file']}.\n")

    # 2. ranking Rule B -------------------------------------------------------------------------
    def row_for(label, res, lift=True):
        m = res["metrics"]
        r = [label]
        for k in KS:
            r += [f(m[f"precision_at_{k}"]), f(m[f"recall_at_{k}"]), f(m[f"ndcg_at_{k}"])]
        r.append(f(m["catalog_coverage_at_10"], 5))
        if lift:
            r += [f"{m['ndcg_at_10'] - ref_ndcg:+.5f}", pct((m["ndcg_at_10"] - ref_ndcg) / ref_ndcg)]
        return r

    hdr = ["Model"] + [f"{n}@{k}" for k in KS for n in ("P", "R", "NDCG")] + ["Cov@10", "ΔNDCG@10 vs Recent", "Rel. lift"]
    for cohort, lab in (("rule_b", "Rule B (primary, 49,584 users)"), ("rule_a", "Rule A (secondary, 51,086 users)")):
        rows = [row_for("Random", rand["cohorts"][cohort]), row_for("Historical Pop.", refs["historical_popularity"]["cohorts"][cohort]),
                row_for("**Recent Pop. (frozen ref.)**", refs["recent_popularity"]["cohorts"][cohort])]
        for fam in ("als_explicit", "als_implicit"):
            for cid in fam_ids[fam]:
                if cid in ok:
                    rows.append(row_for(cid + (" ★" if cid in (best_ex, best_im) else ""), rb(cid, cohort)))
        t.append(f"## 2. Ranking results — {lab}\n(★ = best of its family by Rule B NDCG@10)\n" + md(hdr, rows))
    ref = ref_rb["references"]
    t.append(f"Rule B oracle P@5/10/20 = {f(ref['oracle_precision_at_5'],4)}/{f(ref['oracle_precision_at_10'],4)}/{f(ref['oracle_precision_at_20'],4)}; expected-random P@K = {ref['expected_random_precision_at_10']:.3e}.\n")
    cold = refs["historical_popularity"]["cohorts"]["cold_users"]["metrics"]
    t.append(f"Cold users (5,261; no factor for either family -> Historical Popularity fallback, reused from M1.2 run `{refs['run_ids']['historical_popularity']}`): "
             f"NDCG@10 {f(cold['ndcg_at_10'])}, P@10 {f(cold['precision_at_10'])}, R@10 {f(cold['recall_at_10'])}. Engine-path equivalence checks: "
             f"{json.dumps({k: {kk: v[kk] for kk in ('all_slots_are_user_fallback','max_abs_metric_difference_vs_stored_historical_popularity','checked_with_config')} for k, v in (S['cold_fallback_checks'] or {}).items()})}\n")

    # 3. Explicit rating --------------------------------------------------------------------------
    gm, bs = refs["global_mean"]["metrics"], refs["user_item_bias"]["metrics"]
    rows = [["Global Mean", "–", f(gm["rmse"]), f(gm["mae"]), f(gm["rmse_unclipped"]), "0.00%", "0", "–", "–", "–", "–"],
            [f"User+Item Bias λ={refs['bias_lambda']:g}", "–", f(bs["rmse"]), f(bs["mae"]), f(bs["rmse_unclipped"]), f"{100*bs['clipped_prediction_fraction']:.2f}%", "0", "–", "–", "–", "–"]]
    for cid in fam_ids["als_explicit"]:
        if cid not in ok:
            continue
        r = ok[cid]["rating"]
        m = r["metrics"]
        tr = (r.get("training_rmse") or {}).get("train_rmse_clipped")
        rows.append([cid + (" ◆" if cid == best_rt else ""), f"{ok[cid]['config']['rank']}/{ok[cid]['config']['reg_param']:g}", f(m["rmse"]), f(m["mae"]), f(m["rmse_unclipped"]),
                     f"{100*m['clipped_prediction_fraction']:.2f}%", m["missing_predictions_count"], pct(r["comparison"]["vs_global_mean"]["rmse"]["rel_diff"]),
                     pct(r["comparison"]["vs_user_item_bias"]["rmse"]["rel_diff"]), f(tr, 4), f(m["rmse"] - tr, 4) if tr else "n/a"])
    t.append(f"## 3. Explicit ALS rating results (n = {gm['num_pairs']:,} common warm pairs; ◆ = selected by clipped RMSE)\n"
             + md(["Model", "rank/reg", "RMSE (clipped)", "MAE (clipped)", "RMSE (unclipped)", "Clipped frac", "Missing", "RMSE vs GM", "RMSE vs Bias", "Train RMSE", "Gen. gap"], rows))

    # 4. RMSE vs NDCG ---------------------------------------------------------------------------
    rows = []
    for cid in fam_ids["als_explicit"]:
        if cid in ok:
            rows.append([cid, f(ok[cid]["rating"]["metrics"]["rmse"]), f(rb(cid)["metrics"]["ndcg_at_10"], 6), f(rb(cid)["metrics"]["catalog_coverage_at_10"], 4)])
    order_rmse = sorted(rows, key=lambda r: float(r[1]))
    order_ndcg = sorted(rows, key=lambda r: -float(r[2]))
    t.append("## 4. Explicit ALS: RMSE vs ranking\n" + md(["Config", "RMSE", "NDCG@10 (Rule B)", "Cov@10"], rows)
             + f"\nRank by RMSE (best first): {[r[0] for r in order_rmse]}\n\nRank by NDCG@10 (best first): {[r[0] for r in order_ndcg]}\n")

    # 5. hyper-parameter effects ------------------------------------------------------------------
    for fam, title in (("als_explicit", "Explicit"), ("als_implicit", "Implicit")):
        rows = []
        for cid in fam_ids[fam]:
            if cid in ok:
                c = ok[cid]["config"]
                m = rb(cid)["metrics"]
                rows.append([c["rank"], f"{c['reg_param']:g}", "–" if c["alpha"] is None else f"{c['alpha']:g}", f(m["ndcg_at_10"], 5), f(m["recall_at_10"], 5),
                             f(m["precision_at_10"], 5), f(m["catalog_coverage_at_10"], 4)] + ([f(ok[cid]["rating"]["metrics"]["rmse"])] if fam == "als_explicit" else []))
        t.append(f"## 5. {title} ALS hyper-parameter table (Rule B)\n" + md(["rank", "regParam", "alpha", "NDCG@10", "R@10", "P@10", "Cov@10"] + (["RMSE"] if fam == "als_explicit" else []), rows))

    # 6. selections ---------------------------------------------------------------------------------
    rows = []
    for fam, v in sel["ranking_by_family"].items():
        rows.append([f"ranking / {fam}", v["config_id"], f(v["rule_b_ndcg_at_10"]), f"{v['abs_diff_vs_recent_popularity']:+.5f}", pct(v["rel_lift_vs_recent_popularity"]),
                     json.dumps({k: x["at_boundary"] for k, x in v["grid_boundary"].items()}), v["run_id"]])
    if sel.get("explicit_rating"):
        v = sel["explicit_rating"]
        rows.append(["rating / als_explicit", v["config_id"], f"RMSE {f(v['rmse'])}", f"{v['vs_user_item_bias']['rmse']['abs_diff']:+.5f} vs bias", pct(v["vs_user_item_bias"]["rmse"]["rel_diff"]),
                     json.dumps({k: x["at_boundary"] for k, x in v["grid_boundary"].items()}), v["run_id"]])
    t.append("## 6. Provisional Validation selections (pending owner review)\n" + md(["Task / family", "Config", "Value", "Abs. diff vs reference", "Relative", "At grid boundary", "Run id"], rows)
             + "\n(rank has only two declared values, so it is always at a boundary; regParam / alpha flags are the informative ones.)\n")

    # 7. segments --------------------------------------------------------------------------------------
    show = [("Historical Pop.", his_rb), ("Recent Pop.", ref_rb)]
    if best_im:
        show.append((f"Implicit {best_im}", rb(best_im)))
    if best_ex:
        show.append((f"Explicit {best_ex}", rb(best_ex)))
    rows = []
    for s in SEGMENTS:
        r0 = ref_rb["user_activity_segments"][s]
        row = [s, r0["num_users"], f"{100*r0['user_share']:.1f}%", f(r0["references"]["oracle_precision_at_10"], 4)]
        for lab, res in show:
            row.append(f(res["user_activity_segments"][s]["metrics"]["ndcg_at_10"], 5))
        if best_im:
            a, b_ = rb(best_im)["user_activity_segments"][s]["metrics"]["ndcg_at_10"], r0["metrics"]["ndcg_at_10"]
            row.append(pct((a - b_) / b_))
        rows.append(row)
    t.append("## 7. NDCG@10 by user activity segment (Rule B; segments = total historical review count, all ratings)\n"
             + md(["Segment", "Users", "Share", "Oracle P@10"] + [lab for lab, _ in show] + (["Implicit best vs Recent"] if best_im else []), rows))
    rows = []
    for cid in ok:
        row = [cid]
        for s in SEGMENTS:
            row.append(f(rb(cid)["user_activity_segments"][s]["metrics"]["ndcg_at_10"], 5))
        rows.append(row)
    t.append("### 7b. NDCG@10 by activity segment — every configuration\n" + md(["Config"] + list(SEGMENTS), rows))

    # 8. tiers ---------------------------------------------------------------------------------------------
    def tier_rows(label, res):
        tt = res["item_popularity_tiers"]["tiers"]
        return [[label, tr, tt[tr]["relevant_targets"], tt[tr]["retrieved_targets"], f(tt[tr]["target_level_recall"], 4), f"{100*tt[tr]['recommended_slot_share']:.2f}%"] for tr in TIERS]

    rows = []
    for lab, res in [("Random", ran_rb)] + show:
        rows += tier_rows(lab, res)
    tt0 = ref_rb["item_popularity_tiers"]["tiers"]
    tot = sum(tt0[x]["relevant_targets"] for x in TIERS)
    t.append("## 8. Item-popularity tiers (Rule B, K=10; head = top 1%, mid-tail = next 19%, tail = 80%)\n"
             + md(["Model", "Tier", "Relevant targets", "Retrieved", "Target-level recall", "Slot share"], rows)
             + "\nTarget shares: " + ", ".join(f"{x} {100*tt0[x]['relevant_targets']/tot:.1f}%" for x in TIERS) + "\n")
    rows = []
    for cid in ok:
        tt = rb(cid)["item_popularity_tiers"]["tiers"]
        rows.append([cid] + [f"{f(tt[x]['target_level_recall'],4)} / {100*tt[x]['recommended_slot_share']:.1f}%" for x in TIERS])
    t.append("### 8b. Every configuration: target-level recall / slot share by tier\n" + md(["Config", "head", "mid_tail", "tail"], rows))

    # 9. coverage & fallback ---------------------------------------------------------------------------
    rows = []
    for cid in ok:
        for cohort in ("rule_b", "rule_a"):
            r = rb(cid, cohort)
            fc, fb = r["factor_coverage"], r["fallback"]
            pk = fb["per_k"]["10"]
            rows.append([cid, cohort, f"{100*fc['user_factor_coverage']:.2f}%", f"{100*fc['item_factor_coverage']:.2f}%", f"{100*fc['relevant_target_factor_coverage']:.2f}%",
                         fb["users_without_factor"], f"{100*fb['user_fallback_rate']:.2f}%", pk["user_fallback_slots"], pk["item_fallback_slots"], pk["popularity_filled_slots"],
                         f(r["metrics"]["catalog_coverage_at_10"], 5), round(r["metrics"]["catalog_coverage_at_10"] * r["support"]["catalog_size"])])
    t.append("## 9. Factor coverage, fallback and catalog coverage (K=10)\n"
             + md(["Config", "Cohort", "User cov.", "Item cov.", "Target cov.", "Users w/o factor", "User fallback rate", "User-fallback slots", "Item-fallback slots", "Pop.-filled slots", "Cov@10", "~Distinct items"], rows))

    # 10. costs --------------------------------------------------------------------------------------------------
    rows = []
    for cid in ok:
        tr = ok[cid]["extra"]["training"]
        ev = ok[cid]["extra"]["evaluation_timings_sec"]
        rows.append([cid, tr["timings_sec"]["fit"], tr["timings_sec"]["export"], tr["timings_sec"]["verification"], tr["timings_sec"]["total"],
                     tr["resources_end"]["jvm_peak_rss_mib"], tr["resources_end"]["python_peak_rss_mib"], f"{ev['recommend_rule_a']:.1f}", f"{ev['evaluate_ranking']:.2f}",
                     f"{ev.get('evaluate_rating', 0):.3f}", tr["factor_dimensions"]["num_user_factors"], tr["artifact"]["factors_bytes"] // 2**20])
    t.append("## 10. Training / export / evaluation cost (Docker training, host evaluation)\n"
             + md(["Config", "Fit s", "Export s", "Spark verification s", "Train total s", "JVM peak RSS MiB", "Python peak RSS MiB", "Score Rule A s", "Metrics s", "Rating eval s", "User factors", "Factor file MiB"], rows))
    env = next(iter(ok.values()))["extra"]["training"]["environment"]
    t.append(f"Training environment: {json.dumps({k: env[k] for k in ('spark','pyspark','java_version','scala_version','python','numpy','platform','cpu_count','default_parallelism')})}\n\n"
             f"Spark conf: {json.dumps(env['spark_conf'])}\n")

    # 11. numerical verification --------------------------------------------------------------------------------
    rows = []
    for cid in ok:
        v = ok[cid]["extra"]["training"]["validation"]
        c64 = ok[cid]["rank"]["checks"]["float64_verification"]
        ne = v["normal_equation_check"]
        rows.append([cid, f"{v['spark_prediction_agreement']['max_abs_diff']:.2e}", f"{ne['relative_residual_weighted_lambda_max']:.1e}", f"{ne['relative_residual_unweighted_lambda_median']:.1e}",
                     ne["weighted_lambda_semantics_confirmed"], v["artifact_round_trip_exact"], c64["num_users_with_list_mismatch"], f"{c64['max_rel_score_error_f32_vs_f64']:.1e}",
                     ok[cid]["extra"]["scoring_fp_warning_count"], f"{ok[cid]['rating']['independent_float64_max_abs_diff']:.1e}" if "rating" in ok[cid] else "–"])
    t.append("## 11. Numerical verification\n"
             + md(["Config", "Spark pred. max |Δ|", "Normal-eq. residual (weighted λ)", "Residual (unweighted λ, median)", "ALS-WR confirmed", "Round trip exact", "Float64 list mismatches (60 users)",
                   "Max rel. score err f32/f64", "FP warnings (Accelerate)", "Rating f64 max |Δ|"], rows))

    # 12. input semantics ----------------------------------------------------------------------------------------
    rows = []
    for fam in ("als_explicit", "als_implicit"):
        cid = next((c for c in fam_ids[fam] if c in ok), None)
        if cid:
            ti = ok[cid]["extra"]["training"]["training_input"]
            rows.append([fam, ti["num_rows"], ti["num_users"], ti["num_items"], ti["value_min"], ti["value_max"], ti["num_low_rating_rows_included"], ti["source_file"].split("/")[-1]])
    t.append("## 12. Training input (history only)\n" + md(["Family", "Rows", "Users", "Items", "Min value", "Max value", "Low-rating rows included", "Source"], rows))

    _refuse_overwrite((OUT / "tables.md"), kind="file")
    (OUT / "tables.md").write_text("\n".join(t))

    # machine-readable summary --------------------------------------------------------------------------------------
    summary["configs"] = {
        cid: {"status": v["status"], "config": v["config"], "run_id": v["ledger"].get("run_id"),
              **({"rule_b": rb(cid)["metrics"], "rule_a": rb(cid, "rule_a")["metrics"],
                  "rating": ok[cid]["rating"]["metrics"] if "rating" in ok[cid] else None,
                  "segments_ndcg_at_10": {s: rb(cid)["user_activity_segments"][s]["metrics"]["ndcg_at_10"] for s in SEGMENTS},
                  "tiers": rb(cid)["item_popularity_tiers"]["tiers"]} if v["status"] == "ok" else {"failure": v["ledger"].get("failure")})}
        for cid, v in cfgs.items()}
    summary["references"] = S["references"]
    _refuse_overwrite((OUT / "summary.json"), kind="file")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    # plots ----------------------------------------------------------------------------------------------------------------
    pdir = OUT / "plots"
    pdir.mkdir(exist_ok=True)
    C = {"Random": "#999999", "Historical Pop.": "#1f77b4", "Recent Pop.": "#d62728", "Implicit ALS": "#2ca02c", "Explicit ALS": "#ff7f0e"}
    entries = [("Random", ran_rb, C["Random"]), ("Historical Pop.", his_rb, C["Historical Pop."]), ("Recent Pop.", ref_rb, C["Recent Pop."])]
    if best_im:
        entries.append((f"Implicit ALS\n({best_im.replace('als_implicit_', '')})", rb(best_im), C["Implicit ALS"]))
    if best_ex:
        entries.append((f"Explicit ALS\n({best_ex.replace('als_explicit_', '')})", rb(best_ex), C["Explicit ALS"]))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].bar(range(len(entries)), [e[1]["metrics"]["ndcg_at_10"] for e in entries], color=[e[2] for e in entries])
    for i, e in enumerate(entries):
        ax[0].text(i, e[1]["metrics"]["ndcg_at_10"], f"{e[1]['metrics']['ndcg_at_10']:.4f}", ha="center", va="bottom", fontsize=8)
    ax[0].set_xticks(range(len(entries))); ax[0].set_xticklabels([e[0] for e in entries], fontsize=7); ax[0].set_ylabel("Rule B NDCG@10"); ax[0].set_title("Best configuration per family vs baselines")
    for lab, res, col in entries:
        ax[1].plot(KS, [res["metrics"][f"ndcg_at_{k}"] for k in KS], "o-", label=lab.replace("\n", " "), color=col)
    ax[1].set_yscale("log"); ax[1].set_xticks(KS); ax[1].set_xlabel("K"); ax[1].set_ylabel("NDCG@K"); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3); ax[1].set_title("NDCG@K (Rule B)")
    _refuse_overwrite(pdir / "best_vs_baselines.png", kind="figure")
    fig.tight_layout(); fig.savefig(pdir / "best_vs_baselines.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for r_, mk in ((32, "o-"), (64, "s--")):
        pts = sorted((ok[c]["config"]["reg_param"], rb(c)["metrics"]["ndcg_at_10"]) for c in fam_ids["als_explicit"] if c in ok and ok[c]["config"]["rank"] == r_)
        if pts:
            ax[0].plot(*zip(*pts), mk, label=f"rank {r_}", color=C["Explicit ALS"])
    ax[0].axhline(ref_ndcg, color=C["Recent Pop."], ls=":", label="Recent Pop."); ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("regParam"); ax[0].set_ylabel("Rule B NDCG@10"); ax[0].set_title("Explicit ALS"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    for r_, a_, mk in ((32, 10, "o-"), (32, 40, "o--"), (64, 10, "s-"), (64, 40, "s--")):
        pts = sorted((ok[c]["config"]["reg_param"], rb(c)["metrics"]["ndcg_at_10"]) for c in fam_ids["als_implicit"] if c in ok and ok[c]["config"]["rank"] == r_ and ok[c]["config"]["alpha"] == a_)
        if pts:
            ax[1].plot(*zip(*pts), mk, label=f"rank {r_}, alpha {a_}", color=C["Implicit ALS"], alpha=0.5 + 0.5 * (a_ == 10))
    ax[1].axhline(ref_ndcg, color=C["Recent Pop."], ls=":", label="Recent Pop."); ax[1].axhline(his_rb["metrics"]["ndcg_at_10"], color=C["Historical Pop."], ls=":", label="Historical Pop.")
    ax[1].set_xscale("log"); ax[1].set_xlabel("regParam"); ax[1].set_ylabel("Rule B NDCG@10"); ax[1].set_title("Implicit ALS"); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
    _refuse_overwrite(pdir / "hyperparameters.png", kind="figure")
    fig.tight_layout(); fig.savefig(pdir / "hyperparameters.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.2))
    for c in fam_ids["als_explicit"]:
        if c in ok:
            x, y = ok[c]["rating"]["metrics"]["rmse"], rb(c)["metrics"]["ndcg_at_10"]
            ax.scatter(x, y, color=C["Explicit ALS"], s=45)
            ax.annotate(c.replace("als_explicit_", ""), (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.axvline(gm["rmse"], color="#1f77b4", ls=":", label="Global Mean RMSE"); ax.axvline(bs["rmse"], color="#9467bd", ls=":", label="User+Item Bias RMSE")
    ax.axhline(ref_ndcg, color=C["Recent Pop."], ls=":", label="Recent Pop. NDCG@10"); ax.set_yscale("log")
    ax.set_xlabel("Validation clipped RMSE (warm pairs)"); ax.set_ylabel("Rule B NDCG@10"); ax.set_title("Explicit ALS: RMSE vs ranking"); ax.legend(fontsize=7); ax.grid(alpha=.3)
    _refuse_overwrite(pdir / "explicit_rmse_vs_ndcg.png", kind="figure")
    fig.tight_layout(); fig.savefig(pdir / "explicit_rmse_vs_ndcg.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / (len(entries) - 1)
    xs = np.arange(len(SEGMENTS))
    for i, (lab, res, col) in enumerate(entries[1:]):
        ax.bar(xs + (i - (len(entries) - 2) / 2) * w, [res["user_activity_segments"][s]["metrics"]["ndcg_at_10"] for s in SEGMENTS], w, label=lab.replace("\n", " "), color=col)
    ax.set_xticks(xs); ax.set_xticklabels(SEGMENTS); ax.set_xlabel("# historical reviews (all ratings)"); ax.set_ylabel("Rule B NDCG@10")
    ax.set_title("Ranking by user activity segment (Rule B)"); ax.legend(fontsize=7); ax.grid(alpha=.3, axis="y")
    _refuse_overwrite(pdir / "activity_segments.png", kind="figure")
    fig.tight_layout(); fig.savefig(pdir / "activity_segments.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    xs = np.arange(len(TIERS))
    n_m = len(entries) - 1
    w = 0.8 / n_m
    for i, (lab, res, col) in enumerate(entries[1:]):
        tt = res["item_popularity_tiers"]["tiers"]
        ax[0].bar(xs + (i - (n_m - 1) / 2) * w, [tt[x]["target_level_recall"] for x in TIERS], w, label=lab.replace("\n", " "), color=col)
        ax[1].bar(xs + (i - (n_m - 1) / 2) * w, [tt[x]["recommended_slot_share"] for x in TIERS], w, color=col)
    ax[2].bar(xs, [tt0[x]["relevant_targets"] / tot for x in TIERS], 0.5, color="#555555")
    ax[0].set_title("Target-level recall@10 by tier"); ax[1].set_title("Recommendation slot share by tier (K=10)"); ax[2].set_title("Share of relevant targets by tier")
    for a in ax:
        a.set_xticks(xs); a.set_xticklabels(TIERS); a.grid(alpha=.3, axis="y")
    ax[0].legend(fontsize=7)
    _refuse_overwrite(pdir / "tiers.png", kind="figure")
    fig.tight_layout(); fig.savefig(pdir / "tiers.png", dpi=130); plt.close(fig)
    print((OUT / "tables.md").read_text())


if __name__ == "__main__":
    main()
