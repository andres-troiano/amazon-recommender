"""Generate diagnostic figures for M2a.1 under experiments/electronics/m2a_1/plots/."""

from __future__ import annotations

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


os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_m2a1")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

M2A1_DIR = Path(__file__).resolve().parent
RESULTS_DIR = M2A1_DIR / "results"
PLOTS_DIR = M2A1_DIR / "plots"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def fig1_personalization_ablation(prov: dict, exp_a: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    refs = prov["baseline_references_full_precision"]
    sm = exp_a["summary_metrics"]

    # Panel A: Core Rule B metrics across models
    ax = axes[0]
    metrics = ["ndcg_at_5", "ndcg_at_10", "ndcg_at_20", "recall_at_10", "precision_at_10"]
    labels = ["NDCG@5", "NDCG@10", "NDCG@20", "Recall@10", "Prec@10"]
    rp_vals = [refs["recent_popularity_rule_b_metrics"][m] for m in metrics]
    hp_vals = [refs["historical_popularity_rule_b_metrics"][m] for m in metrics]
    orig_vals = [sm[m]["orig"] for m in metrics]
    shuf_vals = [sm[m]["shuf_mean"] for m in metrics]
    shuf_err = [
        [sm[m]["shuf_mean"] - sm[m]["shuf_min"] for m in metrics],
        [sm[m]["shuf_max"] - sm[m]["shuf_mean"] for m in metrics],
    ]

    x = np.arange(len(metrics))
    w = 0.20
    ax.bar(x - 1.5 * w, rp_vals, w, label="Recent Popularity", color="#1b7837")
    ax.bar(x - 0.5 * w, hp_vals, w, label="Historical Popularity", color="#762a83")
    ax.bar(x + 0.5 * w, orig_vals, w, label="Best ALS (r64, reg0.05, a40)", color="#2166ac")
    ax.bar(
        x + 1.5 * w,
        shuf_vals,
        w,
        yerr=shuf_err,
        capsize=3,
        label="Shuffled ALS (mean & range, n=3)",
        color="#d95f02",
    )
    for i, (ov, sv) in enumerate(zip(orig_vals, shuf_vals)):
        drop_pct = (sv - ov) / ov * 100.0
        ax.text(i + 0.52 * w, ov + 0.0005, f"{ov:.4f}", ha="center", va="bottom", fontsize=6.8, color="#2166ac", rotation=25)
        ax.text(i + 1.55 * w, sv + 0.0007, f"{drop_pct:.0f}%", ha="center", va="bottom", fontsize=7.0, color="#b34400")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Validation Rule B Metric")
    ax.set_title("A. Full-Catalog Rule B Ranking vs Baselines & Ablation")
    ax.set_ylim(0, max(rp_vals) * 1.16)
    ax.legend(loc="upper left", frameon=True)

    # Panel B: Activity segment NDCG@10
    ax = axes[1]
    bins = ["1-2", "3-4", "5-9", "10-19", "20+"]
    seg = exp_a["summary_segments_ndcg10"]
    xb = np.arange(len(bins))
    rp_s = [seg[b]["recent_pop_ndcg10"] for b in bins]
    hp_s = [seg[b]["hist_pop_ndcg10"] for b in bins]
    or_s = [seg[b]["orig_ndcg10"] for b in bins]
    sh_s = [seg[b]["shuf_mean_ndcg10"] for b in bins]
    sh_lo = [seg[b]["shuf_mean_ndcg10"] - seg[b]["shuf_min_ndcg10"] for b in bins]
    sh_hi = [seg[b]["shuf_max_ndcg10"] - seg[b]["shuf_mean_ndcg10"] for b in bins]

    ax.plot(xb, rp_s, marker="s", lw=2.0, color="#1b7837", label="Recent Popularity")
    ax.plot(xb, hp_s, marker="^", lw=2.0, color="#762a83", label="Historical Popularity")
    ax.plot(xb, or_s, marker="o", lw=2.2, color="#2166ac", label="Best ALS Original")
    ax.errorbar(
        xb,
        sh_s,
        yerr=[sh_lo, sh_hi],
        marker="x",
        lw=2.0,
        ls="--",
        capsize=4,
        color="#d95f02",
        label="Shuffled ALS (mean & range)",
    )
    ax.fill_between(xb, sh_s, or_s, color="#2166ac", alpha=0.12, label="Personalization gap (Orig - Shuf)")
    ax.set_xticks(xb)
    ax.set_xticklabels([f"{b}\n(n={seg[b]['num_users']:,})" for b in bins])
    ax.set_xlabel("User Activity Bin (total historical review count, any rating)")
    ax.set_ylabel("Validation NDCG@10")
    ax.set_title("B. NDCG@10 by User Activity Segment (Random ≈ 0.00008)")
    ax.set_ylim(0, 0.030)
    ax.legend(loc="upper right", frameon=True, ncol=2, fontsize=8)

    fig.suptitle("Experiment A: Within-Bin User Factor Permutation Ablation (Validation Rule B)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    _refuse_overwrite(PLOTS_DIR / "fig1_exp_a_personalization_ablation.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig1_exp_a_personalization_ablation.png", bbox_inches="tight")
    plt.close(fig)


def fig2_objective_decomposition(exp_b: dict) -> None:
    cfgs = exp_b["configs"]
    short_labels = [f"r{c['rank']} reg{c['reg_param']} α{int(c['alpha'])}" for c in cfgs]
    frac_pos = np.array([c["frac_positive"] * 100.0 for c in cfgs])
    frac_unk = np.array([c["frac_unknown"] * 100.0 for c in cfgs])
    frac_reg_u = np.array([c["frac_reg_user"] * 100.0 for c in cfgs])
    frac_reg_i = np.array([c["frac_reg_item"] * 100.0 for c in cfgs])

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # Left: Objective component shares
    ax = axes[0]
    y = np.arange(len(cfgs))
    ax.barh(y, frac_pos, color="#2166ac", label="L_positive / L_total")
    ax.barh(y, frac_unk, left=frac_pos, color="#fdae61", label="L_unknown / L_total")
    ax.barh(y, frac_reg_u + frac_reg_i, left=frac_pos + frac_unk, color="#d73027", label="L_reg / L_total (0.66%-2.03%)")
    for idx, c in enumerate(cfgs):
        ax.text(
            101.2,
            idx,
            f"L={c['L_total']/1e6:.1f}M | NDCG={c['rule_b_ndcg_at_10']:.5f}",
            va="center",
            fontsize=8,
        )
    ax.set_yticks(y)
    ax.set_yticklabels(short_labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 142)
    ax.set_ylim(len(cfgs) + 0.6, -0.7)
    ax.set_xlabel("Share of Exact Spark ALS-WR Objective (%)")
    ax.set_title("A. Objective Component Proportions (Aggregate Pos Weight: 0.11% vs 0.40%)")
    ax.legend(loc="lower center", ncol=2, frameon=True, fontsize=7.8)

    # Right: Positive fit vs Reg share & User/Item reg imbalance
    ax = axes[1]
    pos_mean = np.array([c["positive_score_mean"] for c in cfgs])
    pos_mse = np.array([c["unweighted_positive_mse"] for c in cfgs])
    reg_pct = np.array([c["frac_reg"] * 100.0 for c in cfgs])
    colors = ["#4575b4" if c["alpha"] == 10 else "#d73027" for c in cfgs]
    markers = ["o" if c["rank"] == 32 else "^" for c in cfgs]

    for i in range(len(cfgs)):
        edge = "#111111" if cfgs[i]["reg_param"] == 0.2 else "#999999"
        lw = 1.6 if cfgs[i]["reg_param"] == 0.2 else 1.0
        ax.scatter(pos_mean[i], reg_pct[i], s=95, color=colors[i], marker=markers[i], edgecolor=edge, linewidth=lw, zorder=3)
        dx = 0.005 if cfgs[i]["alpha"] == 10 else -0.020
        dy = 0.06 if cfgs[i]["reg_param"] == 0.2 else -0.10
        ax.text(pos_mean[i] + dx, reg_pct[i] + dy, short_labels[i], fontsize=7.5)

    # Dummy legend entries
    ax.scatter([], [], color="#4575b4", marker="o", s=70, label="α=10, rank=32")
    ax.scatter([], [], color="#4575b4", marker="^", s=70, label="α=10, rank=64")
    ax.scatter([], [], color="#d73027", marker="o", s=70, label="α=40, rank=32")
    ax.scatter([], [], color="#d73027", marker="^", s=70, label="α=40, rank=64")
    ax.scatter([], [], color="white", edgecolor="#111111", lw=1.6, s=70, label="Dark edge: reg=0.2 (vs 0.05)")
    ax.set_xlabel("Mean Fitted Score on Training Positives E_P[x_u^T y_i]")
    ax.set_ylabel("Regularization Share L_reg / L_total (%)")
    ax.set_title("B. Low Positive Target Fit vs Weak Regularization Regime")
    ax.set_xlim(0.08, 0.355)
    ax.set_ylim(0.4, 2.72)
    ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=7.8)

    fig.suptitle("Experiment B: Exact Spark ALS-WR Objective Decomposition Across All 8 Implicit Models", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    _refuse_overwrite(PLOTS_DIR / "fig2_exp_b_objective_decomposition.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig2_exp_b_objective_decomposition.png", bbox_inches="tight")
    plt.close(fig)


def fig3_score_distributions(exp_c: dict, pc: np.lib.npyio.NpzFile) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0))

    # Left: Score distributions on best model (clipped display [-0.25, 0.95] for readability)
    ax = axes[0]
    bins = np.linspace(-0.22, 0.92, 95)
    pops = [
        ("A: Hist Pos (4-5★, n=320k)", pc["sA"], "#1b7837", "-", 2.0),
        ("B: Hist Low (1-3★, n=70k)", pc["sB"], "#762a83", "-.", 1.7),
        ("C: Hist Unobserved (n=546k)", pc["sCm"], "#636363", ":", 2.0),
        ("D: Val Pos (4-5★, n=109k)", pc["sD"], "#2166ac", "-", 2.2),
        ("E: Val Low (1-3★, n=16k)", pc["sE"], "#d95f02", "--", 1.8),
    ]
    for lbl, arr, col, ls, lw in pops:
        clipped = np.clip(arr.astype(np.float64), bins[0], bins[-1])
        hist, edges = np.histogram(clipped, bins=bins, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax.plot(centers, hist, label=lbl, color=col, ls=ls, lw=lw)
    ax.axvline(0.0, color="black", lw=0.9, ls="--", alpha=0.6)
    ax.set_yscale("log")
    ax.set_ylim(1e-2, 60)
    ax.set_xlabel("ALS Dot-Product Score (clipped to [-0.22, 0.92] for log-density view)")
    ax.set_ylabel("Density (log scale)")
    ax.set_title("A. Best Model Score Distributions (31.9% of Val Pos D < 0)")
    ax.text(
        -0.205,
        8.5,
        "Medians:\nA: 0.2506\nB: 0.0142\nD: 0.0057\nE: 0.0034\nC: 0.0004",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc"),
    )
    ax.legend(loc="upper right", frameon=True, fontsize=7.8)

    # Right: Train vs Val AUC collapse across all 8 configs
    ax = axes[1]
    all8 = exp_c["all_8_implicit_summary"]
    labels = [f"r{m['rank']}\nreg{m['reg_param']}\nα{int(m['alpha'])}" for m in all8]
    auc_ac = [m["separations"]["A_vs_C_matched_D"]["auc"] for m in all8]
    auc_dc = [m["separations"]["D_vs_C_matched_D"]["auc"] for m in all8]
    auc_ab = [m["separations"]["A_vs_B"]["auc"] for m in all8]
    auc_de = [m["separations"]["D_vs_E"]["auc"] for m in all8]
    auc_pm = [m["separations"]["D_vs_C_popmatch"]["auc"] for m in all8]

    x = np.arange(len(all8))
    ax.plot(x, auc_ac, "o-", lw=2.0, color="#1b7837", label="Train Pos A vs Unobserved C (0.939-0.978)")
    ax.plot(x, auc_ab, "^-", lw=1.8, color="#762a83", label="Train Pos A vs Hist Low B (0.735-0.833)")
    ax.plot(x, auc_dc, "s-", lw=2.0, color="#2166ac", label="Val Pos D vs Unobserved C (0.626-0.652)")
    ax.plot(x, auc_pm, "D-", lw=1.8, color="#08306b", label="Val Pos D vs Pop-Matched C (0.576-0.588)")
    ax.plot(x, auc_de, "x--", lw=1.8, color="#d95f02", label="Val Pos D vs Val Low E (0.527-0.531)")
    ax.axhline(0.5, color="black", lw=0.9, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Pairwise ROC-AUC")
    ax.set_ylim(0.45, 1.19)
    ax.set_title("B. Train-to-Validation Separation Collapse Across All 8 Models")
    ax.legend(loc="upper center", ncol=1, frameon=True, fontsize=7.4)

    fig.suptitle("Experiment C: Score Overlap and Temporal Generalization Gap", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    _refuse_overwrite(PLOTS_DIR / "fig3_exp_c_score_distributions.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig3_exp_c_score_distributions.png", bbox_inches="tight")
    plt.close(fig)


def fig4_popularity_controlled(exp_c: dict) -> None:
    pm = exp_c["popularity_matched_comparison"]
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0))

    # Left: Win-rate by user activity segment (Orig vs Shuf42)
    ax = axes[0]
    bins = ["1-2", "3-4", "5-9", "10-19", "20+"]
    orig_win = [pm["by_activity_segment_orig"][b]["win_rate_with_ties"] * 100.0 for b in bins]
    shuf_win = [pm["by_activity_segment_shuf42"][b]["win_rate_with_ties"] * 100.0 for b in bins]
    orig_auc = [pm["by_activity_segment_orig"][b]["pair_auc"] * 100.0 for b in bins]

    x = np.arange(len(bins))
    ax.plot(x, orig_win, "o-", lw=2.2, color="#2166ac", label=f"Original ALS Win Rate (overall {pm['overall_orig']['win_rate_with_ties']*100:.2f}%)")
    ax.plot(x, orig_auc, "s--", lw=1.8, color="#4393c3", label=f"Original ALS Pair AUC × 100 (overall {pm['overall_orig']['pair_auc']*100:.2f}%)")
    ax.plot(x, shuf_win, "x-", lw=2.0, color="#d95f02", label=f"Shuffled ALS Seed 42 Win Rate ({pm['overall_shuf42']['win_rate_with_ties']*100:.2f}%)")
    ax.axhline(50.0, color="black", lw=0.9, ls=":", label="50% Chance Baseline")
    for i, (ow, sw) in enumerate(zip(orig_win, shuf_win)):
        ax.text(i, ow + 0.8, f"{ow:.1f}%", ha="center", fontsize=8, color="#2166ac")
        ax.text(i, sw - 1.9, f"{sw:.1f}%", ha="center", fontsize=8, color="#b34400")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={pm['by_activity_segment_orig'][b]['n']:,})" for b in bins])
    ax.set_xlabel("User Activity Segment (total historical review count, any rating)")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(45, 72)
    ax.set_title("A. Within-User Pop-Matched Win Rate by Activity Segment")
    ax.legend(loc="upper left", frameon=True, fontsize=8)

    # Right: Stratified by item tier & recent popularity control
    ax = axes[1]
    cats = [
        ("Overall\n(n=109k)", pm["overall_orig"]["win_rate_with_ties"], pm["overall_shuf42"]["win_rate_with_ties"]),
        ("Head Tier\n(n=25k)", pm["by_tier_orig"]["head"]["win_rate_with_ties"], pm["by_tier_shuf42"]["head"]["win_rate_with_ties"]),
        ("Mid-Tail\n(n=47k)", pm["by_tier_orig"]["mid_tail"]["win_rate_with_ties"], pm["by_tier_shuf42"]["mid_tail"]["win_rate_with_ties"]),
        ("Tail Tier\n(n=37k)", pm["by_tier_orig"]["tail"]["win_rate_with_ties"], pm["by_tier_shuf42"]["tail"]["win_rate_with_ties"]),
        ("Recent Bal\n|Δ|<=5", pm["stratified_by_recent_pop_diff_orig"]["approx_balanced_recent_abs_le_5"]["win_rate_with_ties"], pm["stratified_by_recent_pop_diff_shuf42"]["approx_balanced_recent_abs_le_5"]["win_rate_with_ties"]),
        ("Ctrl Recent\n>= Target", pm["stratified_by_recent_pop_diff_orig"]["control_ge_target_recent"]["win_rate_with_ties"], pm["stratified_by_recent_pop_diff_shuf42"]["control_ge_target_recent"]["win_rate_with_ties"]),
    ]
    xc = np.arange(len(cats))
    w = 0.36
    vals_o = [c[1] * 100.0 for c in cats]
    vals_s = [c[2] * 100.0 for c in cats]
    ax.bar(xc - w / 2, vals_o, w, color="#2166ac", label="Original ALS (r64, reg0.05, α40)")
    ax.bar(xc + w / 2, vals_s, w, color="#d95f02", label="Shuffled ALS (seed 42)")
    ax.axhline(50.0, color="black", lw=0.9, ls=":")
    for i, (vo, vs) in enumerate(zip(vals_o, vals_s)):
        ax.text(i - w / 2, vo + 0.5, f"{vo:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax.text(i + w / 2, vs + 0.5, f"{vs:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xc)
    ax.set_xticklabels([c[0] for c in cats], fontsize=8)
    ax.set_ylabel("Within-User Win Rate P(s_target > s_ctrl) (%)")
    ax.set_ylim(45, 67)
    ax.set_title("B. Pop-Matched Win Rate by Item Tier & Recency Control")
    ax.legend(loc="upper right", frameon=True, fontsize=8)

    fig.suptitle("Experiment C: Popularity-Controlled Within-User Score Comparison (Original vs Shuffled)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    _refuse_overwrite(PLOTS_DIR / "fig4_exp_c_popularity_controlled.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig4_exp_c_popularity_controlled.png", bbox_inches="tight")
    plt.close(fig)


def fig5_norms_and_popularity(exp_a: dict, exp_c: dict, pc: np.lib.npyio.NpzFile) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0))

    # Left: Item factor norm ||y_i||_2 vs log10(hist_pos_count) colored by tier (subsampled deterministically for crispness)
    ax = axes[0]
    hp = pc["fb_item_hist_pos"].astype(np.float64)
    norms = pc["fb_item_norms"].astype(np.float64)
    tiers = pc["fb_item_tier"]

    rng = np.random.default_rng(7)
    tier_styles = [(2, "Tail (48,596 items)", "#bdbdbd", 6), (1, "Mid-Tail (11,628 items)", "#6baed6", 8), (0, "Head (611 items)", "#d73027", 14)]
    for tid, lbl, col, sz in tier_styles:
        idx = np.flatnonzero(tiers == tid)
        if idx.size > 4000:
            idx = rng.choice(idx, size=4000, replace=False)
        ax.scatter(np.log10(hp[idx]), norms[idx], s=sz, alpha=0.45, color=col, label=lbl, rasterized=True)

    # Overlay count bucket means
    buckets = exp_c["best_model_detailed"]["factor_norms_by_item_count_bucket"]
    bucket_x = [np.log10(1.0), np.log10(3.5), np.log10(11.0), np.log10(45.0), np.log10(200.0), np.log10(800.0)]
    bucket_y = [buckets[k]["item_norm_mean"] for k in ("1", "2-5", "6-20", "21-100", "101-500", "501+")]
    ax.plot(bucket_x, bucket_y, "ko-", lw=2.0, markersize=5, label="Bucket mean ||y_i||_2")
    ax.set_xlabel("log10(Historical Positive Item Count)")
    ax.set_ylabel("Item Factor L2 Norm ||y_i||_2")
    ax.set_title("A. Item Factor Norm vs Popularity (Spearman ρ = 0.920)")
    ax.legend(loc="upper left", frameon=True, fontsize=8)

    # Right: User factor norm quantiles by activity segment + Tier exposure vs target share inset/overlay
    ax = axes[1]
    bins = ["1-2", "3-4", "5-9", "10-19", "20+"]
    unorms = exp_c["best_model_detailed"]["factor_norms_by_user_segment"]
    xb = np.arange(len(bins))
    p10 = [unorms[b]["p10"] for b in bins]
    p25 = [unorms[b]["p25"] for b in bins]
    p50 = [unorms[b]["p50"] for b in bins]
    p75 = [unorms[b]["p75"] for b in bins]
    p90 = [unorms[b]["p90"] for b in bins]
    mean_u = [unorms[b]["mean"] for b in bins]

    ax.fill_between(xb, p10, p90, color="#9ecae1", alpha=0.45, label="p10 - p90 user norm band")
    ax.fill_between(xb, p25, p75, color="#4292c6", alpha=0.55, label="p25 - p75 (IQR)")
    ax.plot(xb, p50, "o-", color="#08306b", lw=2.2, label="Median ||x_u||_2")
    ax.plot(xb, mean_u, "s--", color="#d73027", lw=1.8, label="Mean ||x_u||_2")
    for i, (m, med) in enumerate(zip(mean_u, p50)):
        dy = -0.28 if m < med else 0.18
        ax.text(i, m + dy, f"{m:.2f}", ha="center", fontsize=8, color="#a50f15")
    ax.set_xticks(xb)
    ax.set_xticklabels(bins)
    ax.set_xlabel("User Activity Segment (total historical review count, any rating)")
    ax.set_ylabel("User Factor L2 Norm ||x_u||_2")
    ax.set_title("B. Rule B User Factor Norm vs Activity (Spearman ρ = 0.864)")
    ax.set_ylim(0, 6.0)
    ax.legend(loc="upper left", frameon=True, fontsize=8)

    fig.suptitle("Factor Norm Scaling in Best Implicit ALS (als_implicit_r64_reg0.05_a40)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    _refuse_overwrite(PLOTS_DIR / "fig5_exp_c_norms_and_popularity.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig5_exp_c_norms_and_popularity.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    # Fail closed before plotting if frozen figures already exist.
    for name in (
        "fig1_exp_a_personalization_ablation.png",
        "fig2_exp_b_objective_decomposition.png",
        "fig3_exp_c_score_distributions.png",
        "fig4_exp_c_popularity_controlled.png",
        "fig5_exp_c_norms_and_popularity.png",
    ):
        _refuse_overwrite(PLOTS_DIR / name, kind="figure")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    prov = json.loads((RESULTS_DIR / "provenance.json").read_text())
    exp_a = json.loads((RESULTS_DIR / "experiment_a.json").read_text())
    exp_b = json.loads((RESULTS_DIR / "experiment_b.json").read_text())
    exp_c = json.loads((RESULTS_DIR / "experiment_c.json").read_text())
    pc = np.load(RESULTS_DIR / "plot_cache.npz")

    fig1_personalization_ablation(prov, exp_a)
    fig2_objective_decomposition(exp_b)
    fig3_score_distributions(exp_c, pc)
    fig4_popularity_controlled(exp_c)
    fig5_norms_and_popularity(exp_a, exp_c, pc)
    print(f"Generated 5 figures in {PLOTS_DIR}")


if __name__ == "__main__":
    main()
