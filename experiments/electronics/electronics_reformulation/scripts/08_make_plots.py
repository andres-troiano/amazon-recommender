#!/usr/bin/env python3
"""Generate concise, publication-quality diagnostic figures under plots/."""

from __future__ import annotations

import json
import os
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


os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_electronics_reformulation")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from lib import PLOTS_DIR, RESULTS_DIR


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "figure.dpi": 160,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def plot_fig1_category_structure(sb: dict, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # Panel A: L1 Train pos vs Val target shares
    rows = sb["b1_descriptive"]["L1"]["cohorts"]["rule_b"]["val_vs_train_category_distribution"]
    # Sort ascending by Val share for clean horizontal bar plot
    rows = sorted(rows, key=lambda r: r["val_target_share"])
    labels = [r["label"] for r in rows]
    tr_pos = [r["train_pos_share"] * 100.0 for r in rows]
    val_tgt = [r["val_target_share"] * 100.0 for r in rows]

    y = np.arange(len(labels))
    h = 0.38
    ax = axes[0]
    ax.barh(y - h / 2, tr_pos, height=h, color="#4C72B0", label="Train Positives (H)")
    ax.barh(y + h / 2, val_tgt, height=h, color="#DD8452", label="Validation Targets (Rule B)")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Share of Positive Interactions (%)")
    ax.set_title("A. L1 Category Shares & Temporal Drift (Train vs Validation)")
    ax.legend(loc="lower right", frameon=True)
    for i, (t, v) in enumerate(zip(tr_pos, val_tgt)):
        if max(t, v) >= 4.0:
            ax.text(max(t, v) + 0.6, i, f"{v - t:+.1f} pp", va="center", fontsize=7.8, color="#333333")

    # Panel B: Overlap vs Marginal Expectation by Activity Bin (L1 & L2_pooled)
    ax2 = axes[1]
    bins = ["1-2", "3-4", "5-9", "10-19", "20+"]
    x = np.arange(len(bins))

    l1_bins = sb["b1_descriptive"]["L1"]["cohorts"]["rule_b"]["by_activity_bin"]
    l2_bins = sb["b1_descriptive"]["L2_pooled"]["cohorts"]["rule_b"]["by_activity_bin"]

    l1_obs = [l1_bins[b]["target_in_seen_cat_all_user_macro"] * 100.0 for b in bins]
    l1_exp = [l1_bins[b]["target_in_seen_cat_all_expected_marginal"] * 100.0 for b in bins]
    l2_obs = [l2_bins[b]["target_in_seen_cat_all_user_macro"] * 100.0 for b in bins]
    l2_exp = [l2_bins[b]["target_in_seen_cat_all_expected_marginal"] * 100.0 for b in bins]

    ax2.plot(x, l1_obs, "o-", color="#1f77b4", lw=2, label="L1 Observed Overlap (all history)")
    ax2.plot(x, l1_exp, "o--", color="#1f77b4", alpha=0.55, lw=1.6, label="L1 Marginal Expected Overlap")
    ax2.fill_between(x, l1_exp, l1_obs, color="#1f77b4", alpha=0.12)

    ax2.plot(x, l2_obs, "s-", color="#d62728", lw=2, label="L2_pooled Observed Overlap")
    ax2.plot(x, l2_exp, "s--", color="#d62728", alpha=0.55, lw=1.6, label="L2_pooled Marginal Expected")
    ax2.fill_between(x, l2_exp, l2_obs, color="#d62728", alpha=0.12)

    for xi in range(len(bins)):
        ax2.text(xi, l1_obs[xi] + 2.2, f"+{l1_obs[xi]-l1_exp[xi]:.1f}pp", ha="center", fontsize=7.6, color="#1f77b4")
        ax2.text(xi, l2_obs[xi] + 2.2, f"+{l2_obs[xi]-l2_exp[xi]:.1f}pp", ha="center", fontsize=7.6, color="#d62728")

    ax2.set_xticks(x)
    ax2.set_xticklabels(bins)
    ax2.set_xlabel("Historical User Activity Bin (Total Train Reviews)")
    ax2.set_ylabel("Target in Previously Seen Category (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title("B. Historical–Future Category Overlap vs Marginal Expectation (Rule B)")
    ax2.legend(loc="upper left", frameon=True, fontsize=7.8)

    fig.tight_layout()
    out = out_dir / "fig1_category_structure_and_profiles.png"
    _refuse_overwrite(out, kind="figure")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig2_stage_b_prediction(sb: dict, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))

    # Panel A: L2_pooled Rule B mean logprob across kappa vs global & shuffled controls
    ax = axes[0]
    b2 = sb["b2_predictive_controls"]["L2_pooled"]["rule_b"]
    kappas = [2.0, 10.0, 50.0]
    xk = np.arange(len(kappas))
    pos_lp = [b2["by_kappa"][str(k)]["user_pos_profile"]["logprob_macro"] for k in kappas]
    all_lp = [b2["by_kappa"][str(k)]["user_all_profile"]["logprob_macro"] for k in kappas]
    shuf_lp = [b2["by_kappa"][str(k)]["shuffled_pos_mean"]["logprob_macro"] for k in kappas]
    rec_lp = b2["recent_global_pos"]["logprob_macro"]
    hist_lp = b2["hist_global_pos"]["logprob_macro"]

    ax.axhline(rec_lp, color="#2ca02c", ls="-", lw=1.8, label=f"Recent Global 90d ({rec_lp:.3f})")
    ax.axhline(hist_lp, color="#7f7f7f", ls=":", lw=1.6, label=f"Hist Global ({hist_lp:.3f})")
    ax.plot(xk, all_lp, "o-", color="#1f77b4", lw=2.2, label="User All-Reviews Profile")
    ax.plot(xk, pos_lp, "s--", color="#ff7f0e", lw=2.0, label="User Positive-Only Profile")
    ax.plot(xk, shuf_lp, "^:", color="#d62728", lw=1.8, label="Shuffled Control (3 seeds)")

    for xi, (a, p) in enumerate(zip(all_lp, pos_lp)):
        dy = -0.048 if xi == 0 else 0.025
        ax.text(xi, a + dy, f"{a:.3f}", ha="center", fontsize=8.0, color="#1f77b4")

    ax.set_xticks(xk)
    ax.set_xticklabels([f"κ = {int(k)}" for k in kappas])
    ax.set_xlabel("Dirichlet Prior Strength κ (toward Recent 90d Prior)")
    ax.set_ylabel("Mean Per-User Log Probability (nats, higher = better)")
    ax.set_ylim(-3.88, -2.98)
    ax.set_title("A. L2_pooled Category Prediction vs Controls (Rule B, n=49,584)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.9)

    # Panel B: Stage B3 Feedback Semantics (Delta logprob with 95% CI)
    ax2 = axes[1]
    b3_l1 = sb["b3_feedback_semantics"]["L1"]
    b3_l2 = sb["b3_feedback_semantics"]["L2_pooled"]

    labels_b = [
        "L1 Mixed Rule B\n(All − Pos, n=28,008)",
        "L2 Mixed Rule B\n(All − Pos, n=28,008)",
        "L1 Zero-Pos Rule A\n(All − Recent, n=1,502)",
        "L2 Zero-Pos Rule A\n(All − Recent, n=1,502)",
        "L1 Zero-Pos Rule A\n(All − Shuffled, n=1,502)",
        "L2 Zero-Pos Rule A\n(All − Shuffled, n=1,502)",
    ]
    y = np.arange(len(labels_b))
    h = 0.35

    for idx_k, (kap_str, color) in enumerate([("10.0", "#55a868"), ("50.0", "#4c72b0")]):
        entries = [
            b3_l1["rule_b"][kap_str]["rule_b_with_ge1_nonpos"]["all_minus_pos_logprob"],
            b3_l2["rule_b"][kap_str]["rule_b_with_ge1_nonpos"]["all_minus_pos_logprob"],
            b3_l1["rule_a"][kap_str]["zero_positive_history_users"]["all_minus_recent_logprob"],
            b3_l2["rule_a"][kap_str]["zero_positive_history_users"]["all_minus_recent_logprob"],
            b3_l1["rule_a"][kap_str]["zero_positive_history_users"]["all_minus_shuffled_logprob"],
            b3_l2["rule_a"][kap_str]["zero_positive_history_users"]["all_minus_shuffled_logprob"],
        ]
        vals = [e["obs_diff"] for e in entries]
        err_lo = [e["obs_diff"] - e["ci95_diff"][0] for e in entries]
        err_hi = [e["ci95_diff"][1] - e["obs_diff"] for e in entries]
        offs = (idx_k - 0.5) * h
        ax2.barh(
            y + offs,
            vals,
            height=h,
            xerr=[err_lo, err_hi],
            color=color,
            capsize=3,
            label=f"κ = {int(float(kap_str))}",
        )

    ax2.axvline(0.0, color="#222222", lw=1.1, ls="--")
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels_b)
    ax2.invert_yaxis()
    ax2.set_xlabel("Paired Δ Log Probability (nats) with 95% Bootstrap CI")
    ax2.set_title("B. Non-Positive Review Signal Across Mixed & Zero-Positive Users")
    ax2.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    out = out_dir / "fig2_stage_b_category_prediction.png"
    _refuse_overwrite(out, kind="figure")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig3_item_ranking(sc: dict, se: dict, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # Panel A: Rule B NDCG@10 across Canonical Baselines, Stage C, and Stage E
    can = sc["canonical_val_baselines"]
    cfgs = {c["config"]["id"]: c for c in sc["configurations"]}
    shuf = sc["shuffled_control_for_strongest"]
    est = se["estimators"]

    bars = [
        ("Random (canonical)", can["random"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"], "#999999"),
        ("ALS Explicit (canonical)", can["als_explicit"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"], "#999999"),
        ("ItemKNN (canonical)", can["itemknn"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"], "#8c564b"),
        ("ALS Implicit (canonical)", can["als_implicit"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"], "#8c564b"),
        ("Historical Pop (canonical)", can["historical_popularity"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"], "#7f7f7f"),
        ("Stage C: L2 All κ=10", cfgs["c3_l2_all_k10"]["rule_b"]["metrics"]["ndcg_at_10"], "#d62728"),
        ("Stage C: L2 Pos κ=10", cfgs["c1_l2_pos_k10"]["rule_b"]["metrics"]["ndcg_at_10"], "#d62728"),
        ("Hybrid (canonical)", can["hybrid"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"], "#8c564b"),
        ("Stage C: L1 Pos κ=10", cfgs["c5_l1_pos_k10"]["rule_b"]["metrics"]["ndcg_at_10"], "#ff7f0e"),
        ("Stage C: L2 Pos κ=50 Shuffled", shuf["rule_b"]["metrics"]["ndcg_at_10"], "#c49c94"),
        ("Recent Pop 90d (canonical)", can["recent_popularity"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"], "#2ca02c"),
        ("Stage C: L2 All κ=50", cfgs["c4_l2_all_k50"]["rule_b"]["metrics"]["ndcg_at_10"], "#1f77b4"),
        ("Stage C: L2 Pos κ=50", cfgs["c2_l2_pos_k50"]["rule_b"]["metrics"]["ndcg_at_10"], "#1f77b4"),
        ("Stage E: ExpDecay HL30d", est["exp_decay_hl30d_pos"]["ranking"]["rule_b"]["metrics"]["ndcg_at_10"], "#9467bd"),
        ("Stage E: Recent Pop 30d", est["recent_30d_pos"]["ranking"]["rule_b"]["metrics"]["ndcg_at_10"], "#6a3d9a"),
    ]
    labels = [b[0] for b in bars]
    vals = [b[1] for b in bars]
    colors = [b[2] for b in bars]

    ax = axes[0]
    y = np.arange(len(bars))
    ax.barh(y, vals, color=colors, height=0.72)
    ref_v = can["recent_popularity"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"]
    ax.axvline(ref_v, color="#2ca02c", ls="--", lw=1.2)
    for i, v in enumerate(vals):
        ax.text(v + 0.0003, i, f"{v:.5f}", va="center", fontsize=7.6)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.0295)
    ax.set_xlabel("Rule B Macro Binary NDCG@10 (Validation)")
    ax.set_title("A. Exact Full-Catalog Item Ranking Comparison (Rule B, n=49,584)")

    # Panel B: Paired Delta NDCG@10 vs Recent Pop 90d by Historical Activity Bin
    ax2 = axes[1]
    bins = ["1-2", "3-4", "5-9", "10-19", "20+"]
    xb = np.arange(len(bins))

    series = [
        ("Stage C: L2 Pos κ=10", [cfgs["c1_l2_pos_k10"]["paired_vs_recent_pop_rule_b_by_activity"][b]["mean_diff"] for b in bins], "#d62728", "o-"),
        ("Stage C: L2 Pos κ=50", [cfgs["c2_l2_pos_k50"]["paired_vs_recent_pop_rule_b_by_activity"][b]["mean_diff"] for b in bins], "#1f77b4", "s-"),
        ("Stage E: ExpDecay HL30d", [est["exp_decay_hl30d_pos"]["paired_vs_recent90_rule_b_by_activity"][b]["mean_diff"] for b in bins], "#9467bd", "^--"),
        ("Stage E: Recent Pop 30d", [est["recent_30d_pos"]["paired_vs_recent90_rule_b_by_activity"][b]["mean_diff"] for b in bins], "#6a3d9a", "D-"),
    ]
    ax2.axhline(0.0, color="#2ca02c", ls="--", lw=1.3, label="Recent Pop 90d (0 baseline)")
    for lbl, ys, col, fmt in series:
        ax2.plot(xb, ys, fmt, color=col, lw=2.0, label=lbl)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(bins)
    ax2.set_xlabel("Historical User Activity Bin")
    ax2.set_ylabel("Mean Paired ΔNDCG@10 vs Recent Pop 90d")
    ax2.set_title("B. Activity-Segment Ranking Differences vs Recent Pop 90d")
    ax2.legend(loc="lower left", frameon=True, fontsize=8.0)

    fig.tight_layout()
    out = out_dir / "fig3_stage_c_and_e_item_ranking.png"
    _refuse_overwrite(out, kind="figure")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig4_stage_d_transitions(sd: dict, sb: dict, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: 12x12 L1 Cross-Day Lift Matrix
    t_l1 = sd["train_transitions"]["L1_full_all_to_pos"]
    cats = t_l1["per_category_recurrence"]
    # Short readable labels
    short_map = {
        "Accessories & Supplies": "Accessories",
        "Camera & Photo": "Camera/Photo",
        "Car & Vehicle Electronics": "Car Elec.",
        "Computers & Accessories": "Computers",
        "Electronics Warranties": "Warranties",
        "GPS & Navigation": "GPS/Nav",
        "Home Audio": "Home Audio",
        "Portable Audio & Video": "Port. Audio",
        "Security & Surveillance": "Security",
        "Service & Replacement Plans": "Svc Plans",
        "Television & Video": "TV & Video",
        "eBook Readers & Accessories": "eBook",
    }
    lbls = [short_map.get(c["label"], c["label"]) for c in cats]
    lift = np.array(t_l1["lift_matrix"], dtype=np.float64)
    # Order by train step volume descending for cleaner reading
    order = np.argsort([-c["src_steps"] for c in cats])
    lift_ord = lift[np.ix_(order, order)]
    lbls_ord = [lbls[i] for i in order]

    ax = axes[0]
    im = ax.imshow(np.log2(np.clip(lift_ord, 0.25, 4.0)), cmap="RdBu_r", vmin=-1.5, vmax=1.5)
    ax.set_xticks(np.arange(len(lbls_ord)))
    ax.set_yticks(np.arange(len(lbls_ord)))
    ax.set_xticklabels(lbls_ord, rotation=42, ha="right", fontsize=7.8)
    ax.set_yticklabels(lbls_ord, fontsize=7.8)
    ax.set_xlabel("Next-Day Positive L1 Category")
    ax.set_ylabel("Previous-Day L1 Category")
    ax.set_title("A. Train Cross-Day L1 Transition Lift (All → Pos, 599k Day-Steps)")
    ax.grid(False)
    for r in range(len(lbls_ord)):
        for c in range(len(lbls_ord)):
            val = lift_ord[r, c]
            txt_col = "white" if abs(np.log2(max(val, 0.25))) > 0.85 else "black"
            ax.text(c, r, f"{val:.1f}", ha="center", va="center", fontsize=6.6, color=txt_col)
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("log2 Lift(a → b)", fontsize=8.5)

    # Panel B: Elapsed Gap Recurrence (L1 & L2_pooled)
    ax2 = axes[1]
    gaps = ["1-7d", "8-30d", "31-90d", "91-365d", ">365d"]
    xg = np.arange(len(gaps))
    g_l1 = sd["train_transitions"]["L1_gap_recurrence"]
    g_l2 = sd["train_transitions"]["L2_pooled_gap_recurrence"]

    l1_obs = [g_l1[g]["observed_same_cat_rate"] * 100.0 for g in gaps]
    l1_exp = [g_l1[g]["marginal_expected_same_cat_rate"] * 100.0 for g in gaps]
    l2_obs = [g_l2[g]["observed_same_cat_rate"] * 100.0 for g in gaps]
    l2_exp = [g_l2[g]["marginal_expected_same_cat_rate"] * 100.0 for g in gaps]

    ax2.plot(xg, l1_obs, "o-", color="#1f77b4", lw=2.2, label="L1 Observed Same-Category")
    ax2.plot(xg, l1_exp, "o--", color="#1f77b4", alpha=0.55, lw=1.6, label="L1 Marginal Expected")
    ax2.plot(xg, l2_obs, "s-", color="#d62728", lw=2.2, label="L2_pooled Observed Same-Category")
    ax2.plot(xg, l2_exp, "s--", color="#d62728", alpha=0.55, lw=1.6, label="L2_pooled Marginal Expected")

    # Add dt=0 same-day co-occurrence markers on left edge annotation
    sd_l1 = sd["same_day_cooccurrence"]["L1"]["same_l1_cooccurrence_rate"] * 100.0
    sd_l2 = sd["same_day_cooccurrence"]["L2_pooled"]["same_l2_cooccurrence_rate"] * 100.0
    ax2.annotate(
        f"Same-day (dt=0) co-occ:\nL1: {sd_l1:.1f}% (1.77x) | L2: {sd_l2:.1f}% (3.17x)",
        xy=(0, l1_obs[0]),
        xytext=(0.02, 59.5),
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f7f7", edgecolor="#cccccc"),
    )
    for i in range(len(gaps)):
        ax2.text(i, l1_obs[i] + 1.8, f"{g_l1[gaps[i]]['recurrence_lift']:.2f}x", ha="center", fontsize=7.8, color="#1f77b4")
        ax2.text(i, l2_obs[i] + 1.8, f"{g_l2[gaps[i]]['recurrence_lift']:.2f}x", ha="center", fontsize=7.8, color="#d62728")

    ax2.set_xticks(xg)
    ax2.set_xticklabels(gaps)
    ax2.set_xlabel("Elapsed Time Between Consecutive Active Train Dates")
    ax2.set_ylabel("Same-Category Recurrence Probability (%)")
    ax2.set_ylim(0, 72)
    ax2.set_title("B. Cross-Day Same-Category Recurrence Decay by Elapsed Gap")
    ax2.legend(loc="upper right", frameon=True, fontsize=7.8)

    fig.tight_layout()
    out = out_dir / "fig4_stage_d_temporal_transitions.png"
    _refuse_overwrite(out, kind="figure")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig5_stage_e_demand(se: dict, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))

    est_ids = ["historical_popularity", "recent_90d_pos", "recent_30d_pos", "exp_decay_hl30d_pos"]
    est_labels = ["Historical Pos", "Recent 90d Pos", "Recent 30d Pos", "ExpDecay HL=30d"]
    x = np.arange(len(est_ids))
    w = 0.25

    # Panel A: Aggregate Future Volume Correlations (All Validation Positives across |I_H|=61,195)
    ax = axes[0]
    pearson = [se["estimators"][e]["aggregate_volume"]["vs_val_pos_all_users"]["pearson"] for e in est_ids]
    log_r = [se["estimators"][e]["aggregate_volume"]["vs_val_pos_all_users"]["log1p_pearson"] for e in est_ids]
    spearman = [se["estimators"][e]["aggregate_volume"]["vs_val_pos_all_users"]["spearman"] for e in est_ids]

    ax.bar(x - w, pearson, width=w, color="#4c72b0", label="Linear Pearson r")
    ax.bar(x, log_r, width=w, color="#dd8452", label="log1p Pearson r")
    ax.bar(x + w, spearman, width=w, color="#55a868", label="Spearman ρ")
    for i in range(len(est_ids)):
        ax.text(i - w, pearson[i] + 0.015, f"{pearson[i]:.3f}", ha="center", fontsize=7.4)
        ax.text(i, log_r[i] + 0.015, f"{log_r[i]:.3f}", ha="center", fontsize=7.4)
        ax.text(i + w, spearman[i] + 0.015, f"{spearman[i]:.3f}", ha="center", fontsize=7.4)

    ax.set_xticks(x)
    ax.set_xticklabels(est_labels, rotation=12)
    ax.set_ylim(0, 1.06)
    ax.set_ylabel("Correlation with Future Validation Volume (|I_H|=61,195)")
    ax.set_title("A. Global Demand Volume Association on Validation")
    ax.legend(loc="upper left", frameon=True)

    # Panel B: Tier-Level log1p Pearson & Zero-Score Volume Leakage
    ax2 = axes[1]
    tiers = ["head", "mid_tail", "tail"]
    tier_lbls = ["Head (Top 1%)", "Mid-Tail (1–20%)", "Tail (Bottom 80%)"]
    tier_cols = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for t_i, (t, t_lbl, col) in enumerate(zip(tiers, tier_lbls, tier_cols)):
        vals = [
            se["estimators"][e]["aggregate_volume"]["by_item_pop_tier"][t]["log1p_pearson_val_all"]
            for e in est_ids
        ]
        ax2.bar(x + (t_i - 1) * w, vals, width=w, color=col, label=t_lbl)
        for j, v in enumerate(vals):
            ax2.text(j + (t_i - 1) * w, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.2)

    ax2.set_xticks(x)
    ax2.set_xticklabels(est_labels, rotation=12)
    ax2.set_ylim(0, 1.06)
    ax2.set_ylabel("Within-Tier log1p Pearson r vs Validation Volume")
    ax2.set_title("B. Within-Tier Demand Correlation (Head vs Mid-Tail vs Tail)")
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    out = out_dir / "fig5_stage_e_demand_forecasting.png"
    _refuse_overwrite(out, kind="figure")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    for _name in (
        "fig1_category_structure.png",
        "fig2_stage_b_category_prediction.png",
        "fig3_stage_c_and_e_item_ranking.png",
        "fig4_stage_d_temporal_transitions.png",
        "fig5_stage_e_demand_forecasting.png",
    ):
        _refuse_overwrite(PLOTS_DIR / _name, kind="figure")
    _setup_style()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sb = json.loads((RESULTS_DIR / "stage_b_category_signal.json").read_text())
    sc = json.loads((RESULTS_DIR / "stage_c_demand_personalization.json").read_text())
    sd = json.loads((RESULTS_DIR / "stage_d_temporal_transitions.json").read_text())
    se = json.loads((RESULTS_DIR / "stage_e_temporal_demand.json").read_text())

    paths = [
        plot_fig1_category_structure(sb, PLOTS_DIR),
        plot_fig2_stage_b_prediction(sb, PLOTS_DIR),
        plot_fig3_item_ranking(sc, se, PLOTS_DIR),
        plot_fig4_stage_d_transitions(sd, sb, PLOTS_DIR),
        plot_fig5_stage_e_demand(se, PLOTS_DIR),
    ]
    for p in paths:
        print("Wrote", p)


if __name__ == "__main__":
    main()
