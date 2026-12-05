"""M1.2 consolidated analysis: reads ONLY run_type == 'benchmark' runs of dev_train_to_val.

Usage:  uv run python experiments/electronics/m1_2/analyze_baselines.py [--benchmark-id ID]
Outputs (gitignored): experiments/electronics/m1_2/{tables.md, summary.json, plots/*.png}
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

from src.evaluation.reporting import load_benchmark_runs  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "artifacts/protocol_v1/runs"
OUT = Path(__file__).resolve().parent
KS = (5, 10, 20)
MODELS = ("random", "historical_popularity", "recent_popularity")
LABEL = {"random": "Random", "historical_popularity": "Historical Pop.", "recent_popularity": "Recent Pop. (90d)"}
COHORTS = (("rule_b", "Rule B (primary)"), ("rule_a", "Rule A (secondary)"), ("cold_users", "Cold users (separate)"))
SEGMENTS = ("1-2", "3-4", "5-9", "10-19", "20+")
TIERS = ("head", "mid_tail", "tail")


def load(benchmark_id: str | None) -> Dict[str, Any]:
    manifests = load_benchmark_runs(RUNS, "dev_train_to_val")
    ids = sorted({m["benchmark_id"] for m in manifests})
    bid = benchmark_id or ids[-1]
    sel = [m for m in manifests if m["benchmark_id"] == bid]
    out: Dict[str, Any] = {"benchmark_id": bid, "all_benchmark_ids": ids, "ranking": {}, "rating": {}, "bias": []}
    for m in sel:
        d = Path(m["run_dir"])
        fam = m["model_family"]
        if (d / "ranking_metrics.json").exists():
            out["ranking"][fam] = {"manifest": m, **json.loads((d / "ranking_metrics.json").read_text())}
            if (d / "extra.json").exists():
                out["ranking"][fam]["extra"] = json.loads((d / "extra.json").read_text())
        elif (d / "rating_metrics.json").exists():
            r = {"manifest": m, **json.loads((d / "rating_metrics.json").read_text())}
            if fam == "user_item_bias":
                out["bias"].append(r)
            else:
                out["rating"][fam] = r
        elif fam == "baseline_benchmark":
            out["summary"] = {"manifest": m, **json.loads((d / "extra.json").read_text())}
    out["bias"].sort(key=lambda r: r["lambda"])
    return out


def md(headers: List[str], rows: List[List[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def f(x, n=5):
    return "n/a" if x is None else f"{x:.{n}f}"


def sci(x):
    return "n/a" if x is None else f"{x:.3e}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-id", default=None)
    args = ap.parse_args()
    D = load(args.benchmark_id)
    R = D["ranking"]
    t: List[str] = [f"# M1.2 consolidated tables (benchmark_id `{D['benchmark_id']}`, snapshot dev_train_to_val, Validation only)\n"]
    summary: Dict[str, Any] = {"benchmark_id": D["benchmark_id"], "all_benchmark_ids": D["all_benchmark_ids"]}

    def cm(model, cohort):
        return R[model]["cohorts"][cohort]

    # 0. support
    rows = [[lab, cm("recent_popularity", c)["support"]["num_users"], cm("recent_popularity", c)["support"]["total_relevant_targets"],
             cm("recent_popularity", c)["support"]["catalog_size"]] for c, lab in COHORTS]
    t.append("## 0. Evaluation populations\n" + md(["Cohort", "Users", "Relevant targets", "Catalog"], rows))

    # 1. headline ranking
    for c, lab in COHORTS:
        rows = []
        for m in MODELS:
            met = cm(m, c)["metrics"]
            row = [LABEL[m]]
            for k in KS:
                row += [f(met[f"precision_at_{k}"], 5), f(met[f"recall_at_{k}"], 5), f(met[f"ndcg_at_{k}"], 5)]
            row.append(f(met["catalog_coverage_at_10"], 5))
            rows.append(row)
        hdr = ["Model"] + [f"{n}@{k}" for k in KS for n in ("P", "R", "NDCG")] + ["Coverage@10"]
        ref = cm("recent_popularity", c)["references"]
        t.append(f"## 1. Ranking metrics — {lab}\n" + md(hdr, rows)
                 + f"\nOracle P@5/10/20 = {f(ref['oracle_precision_at_5'],4)}/{f(ref['oracle_precision_at_10'],4)}/{f(ref['oracle_precision_at_20'],4)}; "
                   f"analytical expected-random P@K = {sci(ref['expected_random_precision_at_10'])} (all K)\n")

    # 2. Hist vs Recent, 3. over random
    rows = []
    for k in KS:
        for n, key in (("Precision", "precision"), ("Recall", "recall"), ("NDCG", "ndcg")):
            h = cm("historical_popularity", "rule_b")["metrics"][f"{key}_at_{k}"]
            r = cm("recent_popularity", "rule_b")["metrics"][f"{key}_at_{k}"]
            rows.append([f"{n}@{k}", f(h), f(r), f(r - h), f"{100*(r/h-1):+.1f}%"])
    t.append("## 2. Historical vs Recent popularity (Rule B)\n" + md(["Metric", "Historical", "Recent", "Δ (R−H)", "Relative"], rows))
    rows = []
    for k in KS:
        exp = cm("random", "rule_b")["references"][f"expected_random_precision_at_{k}"]
        for m in MODELS:
            met = cm(m, "rule_b")["metrics"]
            rows.append([f"{k}", LABEL[m], f(met[f"precision_at_{k}"], 6), f"{met[f'precision_at_{k}']/exp:.1f}×", f(met[f"ndcg_at_{k}"], 6),
                         f"{met[f'ndcg_at_{k}']/max(cm('random','rule_b')['metrics'][f'ndcg_at_{k}'],1e-12):.0f}×"])
    t.append("## 3. Improvement over Random (Rule B)\nP ratio uses the analytical expected-random precision; NDCG ratio uses the observed Random run (very low power; see §8).\n"
             + md(["K", "Model", "Precision", "P / expected-random", "NDCG", "NDCG / Random-run"], rows))

    # 4. activity segments (Rule B), NDCG@10 / P@10 / R@10
    rows = []
    for s in SEGMENTS:
        seg0 = cm("recent_popularity", "rule_b")["user_activity_segments"][s]
        row = [s, seg0["num_users"], f"{100*seg0['user_share']:.1f}%", seg0["total_relevant_targets"], f(seg0["references"]["oracle_precision_at_10"], 4)]
        for m in MODELS[1:]:
            mm = cm(m, "rule_b")["user_activity_segments"][s]["metrics"]
            row += [f(mm["precision_at_10"], 5), f(mm["recall_at_10"], 5), f(mm["ndcg_at_10"], 5)]
        rows.append(row)
    t.append("## 4. Activity segments (Rule B, @10; segment = bucket of TOTAL historical review count, all ratings; corrected label in M2a)\n"
             + md(["Segment", "Users", "Share", "Targets", "Oracle P@10", "Hist P", "Hist R", "Hist NDCG", "Recent P", "Recent R", "Recent NDCG"], rows))

    # 5. tiers
    rows = []
    summary["tiers"] = {}
    for m in MODELS:
        tiers = cm(m, "rule_b")["item_popularity_tiers"]["tiers"]
        for tier in TIERS:
            x = tiers[tier]
            rows.append([LABEL[m], tier, x["catalog_items"], x["relevant_targets"], x["retrieved_targets"], f(x["target_level_recall"], 4),
                         f"{100*x['recommended_slot_share']:.2f}%"])
    t.append("## 5. Warm-item popularity tiers (Rule B, K=10)\n"
             + md(["Model", "Tier", "Catalog items", "Relevant targets", "Retrieved", "Target-level recall", "Slot share"], rows))
    tot = sum(cm("recent_popularity", "rule_b")["item_popularity_tiers"]["tiers"][x]["relevant_targets"] for x in TIERS)
    rows = [[x, f"{100*cm('recent_popularity','rule_b')['item_popularity_tiers']['tiers'][x]['relevant_targets']/tot:.1f}%"] for x in TIERS]
    t.append("Share of Rule B relevant targets by tier:\n\n" + md(["Tier", "Target share"], rows))

    # 6. coverage
    rows = []
    for m in MODELS:
        row = [LABEL[m]]
        for c, _ in COHORTS:
            cov = cm(m, c)["metrics"]["catalog_coverage_at_10"]
            row.append(f"{cov:.5f} (~{round(cov*cm(m,c)['support']['catalog_size'])} items)")
        rows.append(row)
    t.append("## 6. Catalog coverage@10\n" + md(["Model"] + [lab for _, lab in COHORTS], rows))

    # 7. warm vs cold
    rows = []
    for m in MODELS[1:]:
        for k in (10,):
            w, cdt = cm(m, "rule_b"), cm(m, "cold_users")
            rows.append([LABEL[m], f"P@{k}", f(w["metrics"][f"precision_at_{k}"], 5), f(cdt["metrics"][f"precision_at_{k}"], 5),
                         f(w["references"][f"oracle_precision_at_{k}"], 4), f(cdt["references"][f"oracle_precision_at_{k}"], 4),
                         f"{100*w['metrics'][f'precision_at_{k}']/w['references'][f'oracle_precision_at_{k}']:.2f}%",
                         f"{100*cdt['metrics'][f'precision_at_{k}']/cdt['references'][f'oracle_precision_at_{k}']:.2f}%",
                         f"{w['support']['total_relevant_targets']/w['support']['num_users']:.2f}", f"{cdt['support']['total_relevant_targets']/cdt['support']['num_users']:.2f}"])
    t.append("## 7. Warm (Rule B) vs cold users — normalised by oracle bound & target density\n"
             + md(["Model", "Metric", "Warm P", "Cold P", "Warm oracle", "Cold oracle", "Warm P/oracle", "Cold P/oracle", "Warm targets/user", "Cold targets/user"], rows))

    # 8. random sanity
    rows = []
    for c, lab in COHORTS:
        for k in KS:
            s = R["random"]["random_sanity"][c][str(k)]
            sens = R["random"]["extra"]["seed_sensitivity"]["cohorts"][c][str(k)]
            rows.append([lab, k, f"{s['observed_hits']:.0f}", f(s["expected_hits"], 2), f(s["sd_hits"], 2), f(s["z_score"], 2),
                         s["observed_within_95_interval"], f(sens["mean_hits"], 2), f(sens["empirical_sd_hits"], 2), f(sens["z_of_mean"], 2)])
    t.append("## 8. Random sanity check (observed vs analytical hits; seed 42 and 20 extra seeds)\n"
             + md(["Cohort", "K", "Observed hits (seed 42)", "Expected", "SD", "z", "In 95% interval", "Mean hits (20 seeds)", "Empirical SD", "z of mean"], rows))

    # 9. rating
    gm = D["rating"]["global_mean"]
    rows = [["Global Mean", "–", f(gm["metrics"]["rmse"]), f(gm["metrics"]["mae"]), f(gm["metrics"]["rmse_unclipped"]), "0.00%", "–", "–", f"{gm['train_seconds']+gm['evaluate_seconds']:.2f}"]]
    for b in D["bias"]:
        m = b["metrics"]
        g = b["diagnostics"]
        rows.append([f"User+Item Bias", f"{b['lambda']:g}", f(m["rmse"]), f(m["mae"]), f(m["rmse_unclipped"]), f"{100*m['clipped_prediction_fraction']:.2f}%",
                     g["iterations"], g["converged"], f"{b['train_seconds']+b['evaluate_seconds']:.2f}"])
    t.append("## 9. Rating baselines (Validation, common warm-pair population, n = %d)\n" % gm["metrics"]["num_pairs"]
             + md(["Model", "λ", "RMSE (clipped)", "MAE (clipped)", "RMSE (unclipped)", "Clipped frac", "Iterations", "Converged", "Fit+eval s"], rows))
    sel = D["summary"]["selection"]
    best = sel["user_item_bias_configuration"]["lambda"]
    bb = next(b for b in D["bias"] if b["lambda"] == best)
    t.append(f"Selected λ = {best:g} (min clipped Validation RMSE). Improvement over Global Mean: RMSE {gm['metrics']['rmse']-bb['metrics']['rmse']:+.5f} "
             f"({100*(1-bb['metrics']['rmse']/gm['metrics']['rmse']):.2f}%), MAE {gm['metrics']['mae']-bb['metrics']['mae']:+.5f} "
             f"({100*(1-bb['metrics']['mae']/gm['metrics']['mae']):.2f}%).\n")
    rows = []
    for b in D["bias"]:
        g = b["diagnostics"]
        rows.append([f"{b['lambda']:g}", g["iterations"], g["converged"], sci(g["final_max_abs_change"]), g["objective_monotone_nonincreasing"],
                     f"{g['objective_initial']:.1f}", f"{g['objective_final']:.1f}", sci(g["final_relative_objective_change"]), f(g["train_rmse_unclipped"], 4),
                     f"{g['user_bias_summary']['std']:.3f}", f"{g['item_bias_summary']['std']:.3f}",
                     f"[{g['user_bias_summary']['min']:.2f}, {g['user_bias_summary']['max']:.2f}]", f"[{g['item_bias_summary']['min']:.2f}, {g['item_bias_summary']['max']:.2f}]",
                     b["fit_runtime_warning_count"]])
    t.append("### Convergence & bias summaries (rule: max |Δbias| < 1e-6, cap 500)\n"
             + md(["λ", "Iter", "Converged", "Final max|Δ|", "Objective monotone", "J initial", "J final", "Final rel ΔJ", "Train RMSE", "σ(b_u)", "σ(b_i)", "b_u range", "b_i range", "Fit FP warnings"], rows))

    # 10. reproducibility between benchmark ids
    repro = {}
    ids = D["all_benchmark_ids"]
    if len(ids) > 1:
        other = [i for i in ids if i != D["benchmark_id"]][-1]
        O = load(other)
        diffs = []
        for m in MODELS:
            for c, _ in COHORTS:
                a, b = cm(m, c)["metrics"], O["ranking"][m]["cohorts"][c]["metrics"]
                diffs.append(max(abs(a[k] - b[k]) for k in a))
        for a, b in zip(D["bias"], O["bias"]):
            diffs.append(abs(a["metrics"]["rmse"] - b["metrics"]["rmse"]))
        diffs.append(abs(D["rating"]["global_mean"]["metrics"]["rmse"] - O["rating"]["global_mean"]["metrics"]["rmse"]))
        repro = {"compared_with_benchmark_id": other, "max_abs_metric_difference": max(diffs)}
        t.append(f"## 10. Reproducibility across two full benchmark executions\nbenchmark `{D['benchmark_id']}` vs `{other}`: max absolute metric difference = {max(diffs):.3e} (over {len(diffs)} compared metric blocks).\n")
    summary["reproducibility"] = repro

    # timings
    rows = []
    for m in MODELS:
        tm = R[m]["manifest"]["timings_sec"]
        rows.append([LABEL[m], f"{tm.get('recommend', 0):.2f}", f"{tm.get('evaluate', 0):.2f}", R[m]["manifest"]["fp_warnings_observed"]])
    t.append("## 11. Ranking timings (s) and recorded FP warnings\n" + md(["Model", "Recommend (3 cohorts)", "Evaluate", "FP warnings"], rows))

    summary["selection"] = sel
    _refuse_overwrite((OUT / "tables.md"), kind="file")
    (OUT / "tables.md").write_text("\n".join(t))
    _refuse_overwrite((OUT / "summary.json"), kind="file")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    # ---- plots ----
    pdir = OUT / "plots"
    pdir.mkdir(exist_ok=True)
    colors = {"random": "#999999", "historical_popularity": "#1f77b4", "recent_popularity": "#d62728"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, key, ttl in zip(axes, ("precision", "recall", "ndcg"), ("Precision@K", "Recall@K", "NDCG@K")):
        for m in MODELS:
            ax.plot(KS, [cm(m, "rule_b")["metrics"][f"{key}_at_{k}"] for k in KS], "o-", label=LABEL[m], color=colors[m])
        ax.set_yscale("log"); ax.set_xticks(KS); ax.set_title(ttl + " (Rule B, Validation)"); ax.set_xlabel("K"); ax.grid(alpha=.3)
    axes[0].legend(fontsize=8)
    _refuse_overwrite(pdir / "ranking_rule_b.png", kind="figure")
    fig.tight_layout(); fig.savefig(pdir / "ranking_rule_b.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    w = 0.27
    x = np.arange(len(TIERS))
    tiers_rel = [cm("recent_popularity", "rule_b")["item_popularity_tiers"]["tiers"][tr]["relevant_targets"] / tot for tr in TIERS]
    ax[0].bar(x - w, tiers_rel, w, label="Relevant targets", color="#2ca02c")
    for i, m in enumerate(MODELS[1:]):
        ax[0].bar(x + i * w, [cm(m, "rule_b")["item_popularity_tiers"]["tiers"][tr]["recommended_slot_share"] for tr in TIERS], w, label=f"{LABEL[m]} slots", color=colors[m])
    ax[0].set_xticks(x); ax[0].set_xticklabels(TIERS); ax[0].set_ylabel("share"); ax[0].set_title("Slot allocation vs target share (K=10)"); ax[0].legend(fontsize=7)
    xs = np.arange(len(SEGMENTS))
    for i, m in enumerate(MODELS[1:]):
        ax[1].bar(xs + (i - 0.5) * 0.35, [cm(m, "rule_b")["user_activity_segments"][s]["metrics"]["ndcg_at_10"] for s in SEGMENTS], 0.35, label=LABEL[m], color=colors[m])
    ax[1].set_xticks(xs); ax[1].set_xticklabels(SEGMENTS); ax[1].set_title("NDCG@10 by activity segment (Rule B)"); ax[1].set_xlabel("# historical reviews (all ratings)"); ax[1].legend(fontsize=8)
    _refuse_overwrite(pdir / "tiers_and_segments.png", kind="figure")
    fig.tight_layout(); fig.savefig(pdir / "tiers_and_segments.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    lam = [b["lambda"] for b in D["bias"]]
    ax.plot(lam, [b["metrics"]["rmse"] for b in D["bias"]], "o-", label="User+Item Bias (clipped)", color="#d62728")
    ax.plot(lam, [b["metrics"]["rmse_unclipped"] for b in D["bias"]], "s--", label="User+Item Bias (unclipped)", color="#ff9896")
    ax.axhline(gm["metrics"]["rmse"], color="#1f77b4", ls=":", label="Global Mean")
    ax.set_xscale("log"); ax.set_xlabel("λ"); ax.set_ylabel("Validation RMSE"); ax.set_title("Rating baselines (warm pairs)"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    _refuse_overwrite(pdir / "rating_rmse_vs_lambda.png", kind="figure")
    fig.tight_layout(); fig.savefig(pdir / "rating_rmse_vs_lambda.png", dpi=130); plt.close(fig)
    print((OUT / "tables.md").read_text())


if __name__ == "__main__":
    main()
