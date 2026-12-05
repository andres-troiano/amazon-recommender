#!/usr/bin/env python3
"""Produce at most five main figures for the demand-aware personalization report."""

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
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/ "
            "(guidance only; alternate output roots are not implemented)."
        )


import matplotlib.pyplot as plt
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from lib import PLOTS_DIR, RESULTS_DIR

plt.rcParams.update(
    {
        "figure.dpi": 140,
        "savefig.dpi": 140,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def fig1_ranking_comparison():
    bench = json.loads((RESULTS_DIR / "benchmark_results.json").read_text())
    rows = []
    for c in bench["configurations"]:
        cfg = c["config"]
        vs = c["overall_vs_strongest_global"]["paired_ndcg10_rule_b"]
        rows.append(
            {
                "id": cfg["id"],
                "ndcg": c["rule_b"]["metrics"]["ndcg_at_10"],
                "diff": vs["obs_diff"],
                "lo": vs["ci95_diff"][0],
                "hi": vs["ci95_diff"][1],
                "demand": cfg["demand"],
                "beta": cfg["beta"],
            }
        )
    # Also show controls as reference lines
    r30 = bench["controls"]["C_recent_30d"]["rule_b"]["metrics"]["ndcg_at_10"]
    thr = bench["decision_preview"]["threshold_abs"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)

    ax = axes[0]
    ids = [r["id"] for r in rows]
    ndcgs = [r["ndcg"] for r in rows]
    colors = ["#1f4e79" if r["demand"] == "recent_30d_pos" else "#8b4513" for r in rows]
    ax.barh(ids[::-1], ndcgs[::-1], color=colors[::-1], height=0.7)
    ax.axvline(r30, color="#c0392b", lw=1.5, label=f"recent_30d ({r30:.5f})")
    ax.axvline(thr, color="#7f8c8d", ls="--", lw=1.2, label=f"+2% threshold ({thr:.5f})")
    ax.set_xlabel("Rule B NDCG@10")
    ax.set_title("Personalized configs vs strongest global baseline")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(0.0245, 0.0259)

    ax = axes[1]
    y = np.arange(len(rows))
    diffs = [r["diff"] for r in rows]
    lo = [r["diff"] - r["lo"] for r in rows]
    hi = [r["hi"] - r["diff"] for r in rows]
    ax.errorbar(
        diffs[::-1],
        y,
        xerr=[lo[::-1], hi[::-1]],
        fmt="o",
        color="#1f4e79",
        ecolor="#7f8c8d",
        capsize=3,
    )
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(ids[::-1])
    ax.set_xlabel("Paired ΔNDCG@10 vs recent_30d (exploratory 95% CI)")
    ax.set_title("Incremental overall lift (unadjusted)")

    _refuse_overwrite(PLOTS_DIR / "fig1_ranking_comparison.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig1_ranking_comparison.png")
    plt.close(fig)


def fig2_affinity_distributions():
    diag = json.loads((RESULTS_DIR / "ablation_diagnostics.json").read_text())
    # Reconstruct approximate distributions from quantiles is weak; instead recompute light sample
    # Use stored quantile summaries as annotated bars comparing beta levels
    by_beta = diag["affinity_diagnostics"]["by_beta"]
    betas = ["0.1", "0.25", "1.0"]
    labels = ["β=0.10", "β=0.25", "β=1 (undamped)"]

    fig, ax = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
    x = np.arange(len(betas))
    q50 = [by_beta[b]["multiplier"]["q50"] for b in betas]
    q95 = [by_beta[b]["multiplier"]["q95"] for b in betas]
    q99 = [by_beta[b]["multiplier"]["q99"] for b in betas]
    mx = [by_beta[b]["multiplier"]["max"] for b in betas]

    ax.plot(x, q50, "o-", label="median", color="#1f4e79")
    ax.plot(x, q95, "s--", label="p95", color="#2e86ab")
    ax.plot(x, q99, "^--", label="p99", color="#e67e22")
    ax.plot(x, mx, "x-", label="max", color="#c0392b")
    ax.axhline(1.0, color="gray", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_yscale("log")
    ax.set_ylabel("Category affinity multiplier M = A^β")
    ax.set_title("Raw vs damped category-affinity multipliers (user–category pairs)")
    ax.legend()
    # Annotate max for undamped
    ax.text(2.05, mx[2], f"max={mx[2]:.0f}", color="#c0392b", va="bottom", fontsize=8)
    _refuse_overwrite(PLOTS_DIR / "fig2_affinity_distributions.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig2_affinity_distributions.png")
    plt.close(fig)


def fig3_overlap_and_hits():
    diag = json.loads((RESULTS_DIR / "ablation_diagnostics.json").read_text())
    ov = diag["recommendation_list_changes"]["vs_matched_standalone"]
    gl = diag["gained_lost_hits"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    ax = axes[0]
    labels = ["Identical\nlists", "Identical\nsets", "Mean\noverlap", "Mean\nJaccard", "Top-1\nagree"]
    vals = [
        ov["identical_list_share"],
        ov["identical_set_share"],
        ov["mean_topk_overlap"],
        ov["mean_jaccard"],
        ov["top1_agreement"],
    ]
    ax.bar(labels, vals, color="#1f4e79")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Share / similarity")
    ax.set_title("Top-10 overlap vs matched standalone demand")

    ax = axes[1]
    cats = ["Both", "Only P4", "Only\nstandalone"]
    counts = [
        gl["targets_retrieved_both"],
        gl["targets_retrieved_only_model"],
        gl["targets_retrieved_only_baseline"],
    ]
    ax.bar(cats, counts, color=["#7f8c8d", "#1f4e79", "#c0392b"])
    ax.set_ylabel("Retrieved relevant targets @10")
    ax.set_title("Gained / lost hits (Rule B)")
    for i, v in enumerate(counts):
        ax.text(i, v + max(counts) * 0.01, str(v), ha="center", fontsize=9)
    _refuse_overwrite(PLOTS_DIR / "fig3_overlap_and_hits.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig3_overlap_and_hits.png")
    plt.close(fig)


def fig4_activity_and_tiers():
    bench = json.loads((RESULTS_DIR / "benchmark_results.json").read_text())
    p4 = next(c for c in bench["configurations"] if c["config"]["id"] == "P4")
    by_act = p4["incremental_vs_matched_demand"]["by_activity_rule_b"]
    tiers = p4["rule_b"]["item_popularity_tiers"]["tiers"]
    base_tiers = bench["controls"]["C_recent_30d"]["rule_b"]["item_popularity_tiers"]["tiers"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    ax = axes[0]
    bins = ["1-2", "3-4", "5-9", "10-19", "20+"]
    diffs = [by_act[b]["mean_diff"] for b in bins]
    ax.bar(bins, diffs, color=["#1f4e79" if d >= 0 else "#c0392b" for d in diffs])
    ax.axhline(0, color="black", lw=1)
    ax.set_ylabel("Mean ΔNDCG@10 vs matched demand")
    ax.set_title("P4 incremental lift by historical activity")

    ax = axes[1]
    tnames = ["head", "mid_tail", "tail"]
    rec_m = [tiers[t]["target_level_recall"] or 0 for t in tnames]
    rec_b = [base_tiers[t]["target_level_recall"] or 0 for t in tnames]
    x = np.arange(len(tnames))
    w = 0.35
    ax.bar(x - w / 2, rec_b, w, label="recent_30d", color="#7f8c8d")
    ax.bar(x + w / 2, rec_m, w, label="P4", color="#1f4e79")
    ax.set_xticks(x)
    ax.set_xticklabels(tnames)
    ax.set_ylabel("Target-level recall@10")
    ax.set_title("Recall by item popularity tier")
    ax.legend()
    _refuse_overwrite(PLOTS_DIR / "fig4_activity_and_tiers.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig4_activity_and_tiers.png")
    plt.close(fig)


def fig5_historical_robustness():
    hist = json.loads((RESULTS_DIR / "historical_robustness.json").read_text())
    bench = json.loads((RESULTS_DIR / "benchmark_results.json").read_text())
    sel_id = bench["selected_config"]["id"]

    windows = [
        ("canonical\n2014-01-01", {
            "recent_90d_pos": bench["controls"]["C_recent_90d"]["rule_b"]["metrics"]["ndcg_at_10"],
            "recent_30d_pos": bench["controls"]["C_recent_30d"]["rule_b"]["metrics"]["ndcg_at_10"],
            "exp_decay_hl30d_pos": bench["controls"]["C_exp_hl30d"]["rule_b"]["metrics"]["ndcg_at_10"],
            sel_id: bench["selected_config"]["rule_b_ndcg_at_10"],
        }),
    ]
    for sid, label in (("h_2013_07_01", "2013-07-01"), ("h_2013_10_01", "2013-10-01")):
        cut = hist["cutoffs"][sid]
        scores = dict(cut["standalone_ndcg10"])
        scores[sel_id] = cut["models"][sel_id]["rule_b"]["metrics"]["ndcg_at_10"]
        windows.append((label, scores))

    models = ["recent_90d_pos", "recent_30d_pos", "exp_decay_hl30d_pos", sel_id]
    colors = {"recent_90d_pos": "#95a5a6", "recent_30d_pos": "#c0392b", "exp_decay_hl30d_pos": "#e67e22", sel_id: "#1f4e79"}
    short = {
        "recent_90d_pos": "RP90d",
        "recent_30d_pos": "RP30d",
        "exp_decay_hl30d_pos": "ExpHL30",
        sel_id: sel_id,
    }

    fig, ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
    x = np.arange(len(windows))
    w = 0.18
    for i, m in enumerate(models):
        vals = [win[1][m] for win in windows]
        ax.bar(x + (i - 1.5) * w, vals, w, label=short[m], color=colors[m])
    ax.set_xticks(x)
    ax.set_xticklabels([w[0] for w in windows])
    ax.set_ylabel("Rule B NDCG@10")
    ax.set_title("Historical temporal robustness (retrospective Train windows)")
    ax.legend(ncol=4, fontsize=8, loc="upper left")
    _refuse_overwrite(PLOTS_DIR / "fig5_historical_robustness.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig5_historical_robustness.png")
    plt.close(fig)


def main() -> None:
    for _name in (
        "fig1_ranking_comparison.png",
        "fig2_affinity_distributions.png",
        "fig3_overlap_and_hits.png",
        "fig4_activity_and_tiers.png",
        "fig5_historical_robustness.png",
    ):
        _refuse_overwrite(PLOTS_DIR / _name, kind="figure")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig1_ranking_comparison()
    fig2_affinity_distributions()
    fig3_overlap_and_hits()
    fig4_activity_and_tiers()
    fig5_historical_robustness()
    print("Wrote 5 figures to", PLOTS_DIR)


if __name__ == "__main__":
    main()
