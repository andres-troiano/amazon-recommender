#!/usr/bin/env python3
"""Produce at most five main figures for the contextual feasibility report."""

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


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib import PLOTS_DIR, RESULTS_DIR

PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def fig1_horizon_cohort(a: dict) -> None:
    common = a["train_internal_horizon_common_anchor_90d_complete"]
    hs = [7, 30, 90]
    frac_elig = [common[str(h)]["frac_followed_by_eligible_positive_target"] for h in hs]
    funnel = a["validation_cohort"]["funnel"]
    labels = [
        "Val active\nusers",
        "Full-horizon\nanchors",
        "Any future\nreview",
        "Future\npositive",
        "Eligible\ntarget cohort",
    ]
    vals = [
        funnel["users_active_during_validation"],
        funnel["selected_first_eligible_anchors"],
        funnel["contexts_followed_by_future_reviews"],
        funnel["contexts_followed_by_positive_reviews"],
        funnel["contexts_with_at_least_one_eligible_positive_target"],
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].bar([str(h) for h in hs], frac_elig, color="#2f5d8a")
    axes[0].set_xlabel("Horizon (days) on common 90d-complete Train anchors")
    axes[0].set_ylabel("Fraction with eligible positive target")
    axes[0].set_title("Train-internal horizon feasibility")
    axes[0].set_ylim(0, max(frac_elig) * 1.25)
    axes[1].bar(range(len(vals)), vals, color="#2f5d8a")
    axes[1].set_xticks(range(len(vals)))
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("Count")
    axes[1].set_title("Validation contextual selection funnel")
    for i, v in enumerate(vals):
        axes[1].text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    _refuse_overwrite(PLOTS_DIR / "fig1_horizon_and_cohort.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig1_horizon_and_cohort.png", dpi=140)
    plt.close(fig)


def fig2_assoc_support(bcd: dict) -> None:
    c1 = bcd["stage_c1_item_association_support"]
    c2 = bcd["stage_c2_context_coverage"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    th = [1, 2, 5, 10]
    fr = [c1[f"frac_support_ge_{t}"] for t in th]
    axes[0].bar([f"≥{t}" for t in th], fr, color="#8b4513")
    axes[0].set_ylabel("Share of directional pairs")
    axes[0].set_title(f"Item-association distinct-user support\n(n_pairs={c1['n_pairs']:,})")
    axes[0].set_ylim(0, 1.05)
    cov_labels = ["Source in\ngraph", "Has masked\nneighbors", "Any target\nconnected", "Connected\nsupport≥2"]
    cov_vals = [
        c2["frac_contexts_with_source_in_graph"],
        c2["frac_contexts_with_supported_neighbors"],
        c2["frac_targets_connected_any_support"],
        c2["frac_users_target_connected_ge2_user_support"],
    ]
    axes[1].bar(range(len(cov_vals)), cov_vals, color="#8b4513")
    axes[1].set_xticks(range(len(cov_vals)))
    axes[1].set_xticklabels(cov_labels, fontsize=8)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Fraction of ranking contexts")
    axes[1].set_title("Validation context / target coverage")
    fig.tight_layout()
    _refuse_overwrite(PLOTS_DIR / "fig2_association_support_coverage.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig2_association_support_coverage.png", dpi=140)
    plt.close(fig)


def fig3_category(bcd: dict) -> None:
    b2 = bcd["stage_b2_category_prediction"]
    methods = ["recent_global_30d", "static_user_k50", "context_bag_k50", "contextual_association"]
    short = ["Recent\nglobal", "Static\nuser κ50", "Context\nbag κ50", "Contextual\nassoc."]
    logp = [b2[m]["overall"]["logprob_macro"] for m in methods]
    ndcg = [b2[m]["overall"]["cat_ndcg_at_3"] for m in methods]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].bar(range(4), logp, color="#3d6b4f")
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels(short, fontsize=8)
    axes[0].set_ylabel("Macro target-category log-prob")
    axes[0].set_title("Category prediction (higher is better)")
    axes[1].bar(range(4), ndcg, color="#3d6b4f")
    axes[1].set_xticks(range(4))
    axes[1].set_xticklabels(short, fontsize=8)
    axes[1].set_ylabel("CatNDCG@3")
    axes[1].set_title("Category ranking quality")
    fig.tight_layout()
    _refuse_overwrite(PLOTS_DIR / "fig3_contextual_category_prediction.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig3_contextual_category_prediction.png", dpi=140)
    plt.close(fig)


def fig4_recall(bcd: dict) -> None:
    budgets = bcd["stage_d_fixed_budget_retrieval"]["budgets"]
    ks = [10, 50, 100]
    methods = ["recent_30d", "exp_hl30d", "graph", "combined", "itemknn"]
    labels = ["RP30d", "ExpHL30", "Graph", "Combined", "ItemKNN"]
    x = np.arange(len(ks))
    width = 0.15
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = ["#2f5d8a", "#4a7a9b", "#a65d3f", "#6b4c9a", "#5a5a5a"]
    for i, (m, lab, c) in enumerate(zip(methods, labels, colors)):
        vals = [budgets[str(k)][m]["macro_recall"] for k in ks]
        ax.bar(x + (i - 2) * width, vals, width, label=lab, color=c)
    ax.set_xticks(x)
    ax.set_xticklabels([f"K={k}" for k in ks])
    ax.set_ylabel("Macro Recall@K")
    ax.set_title("Fixed-budget candidate retrieval (contextual Validation cohort)")
    ax.legend(fontsize=8, ncol=5, loc="upper left")
    fig.tight_layout()
    _refuse_overwrite(PLOTS_DIR / "fig4_fixed_budget_recall.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig4_fixed_budget_recall.png", dpi=140)
    plt.close(fig)


def fig5_gained_lost(bcd: dict, e: dict) -> None:
    budgets = bcd["stage_d_fixed_budget_retrieval"]["budgets"]
    ks = [10, 50, 100]
    gained = [budgets[str(k)]["targets_recovered_exclusively_by_graph_vs_recent30d"] for k in ks]
    lost = [budgets[str(k)]["targets_lost_replacing_recent30d_with_graph"] for k in ks]
    incr = [
        budgets[str(k)]["incremental_combined_vs_strongest_global"]["obs_diff"] * 100 for k in ks
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    x = np.arange(len(ks))
    axes[0].bar(x - 0.2, gained, 0.4, label="Exclusive graph recoveries", color="#3d6b4f")
    axes[0].bar(x + 0.2, lost, 0.4, label="Lost vs RP30d (graph-only)", color="#a65d3f")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"K={k}" for k in ks])
    axes[0].set_ylabel("Target hit count (summed over contexts)")
    axes[0].set_title("Graph vs Recent Popularity 30d tradeoff")
    axes[0].legend(fontsize=8)
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].axhline(1.0, color="gray", ls="--", lw=0.8, label="+1 pp decision ref.")
    axes[1].bar(x, incr, color="#6b4c9a")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"K={k}" for k in ks])
    axes[1].set_ylabel("Combined − strongest global (pp Recall)")
    axes[1].set_title(
        "Incremental combined recall\n"
        f"(Stage E controls skipped; gate_passed={e['gate_operationalization']['gate_passed']})"
    )
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    _refuse_overwrite(PLOTS_DIR / "fig5_gained_lost_and_incremental.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig5_gained_lost_and_incremental.png", dpi=140)
    plt.close(fig)


def main() -> None:
    for _name in (
        "fig1_horizon_and_cohort.png",
        "fig2_association_support_coverage.png",
        "fig3_contextual_category_prediction.png",
        "fig4_fixed_budget_recall.png",
        "fig5_gained_lost_and_incremental.png",
    ):
        _refuse_overwrite(PLOTS_DIR / _name, kind="figure")
    a = json.loads((RESULTS_DIR / "stage_a_horizon_cohort.json").read_text())
    bcd = json.loads((RESULTS_DIR / "stage_bcd_results.json").read_text())
    e = json.loads((RESULTS_DIR / "stage_e_controls.json").read_text())
    fig1_horizon_cohort(a)
    fig2_assoc_support(bcd)
    fig3_category(bcd)
    fig4_recall(bcd)
    fig5_gained_lost(bcd, e)
    print("Wrote 5 figures to", PLOTS_DIR)


if __name__ == "__main__":
    main()
