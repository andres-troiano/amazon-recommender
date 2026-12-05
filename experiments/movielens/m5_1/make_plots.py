"""Generate compact aggregate plots for M5.1 MovieLens 1M Pilot Report."""

from __future__ import annotations

import json
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/movielens/<namespace>/<run_id>/ "
            "(guidance only; alternate output roots are not implemented)."
        )


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

M5_1_DIR = Path("experiments/movielens/m5_1")
PLOTS_DIR = M5_1_DIR / "plots"


def main() -> None:
    _refuse_overwrite(PLOTS_DIR / "fig1_movielens_temporal_audit.png", kind="figure")
    _refuse_overwrite(PLOTS_DIR / "fig2_movielens_val_ranking.png", kind="figure")
    _refuse_overwrite(PLOTS_DIR / "fig3_personalization_segments_tiers.png", kind="figure")
    _refuse_overwrite(PLOTS_DIR / "fig4_cross_dataset_comparison.png", kind="figure")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    for old_png in PLOTS_DIR.glob("*.png"):
        old_png.unlink()

    audit = json.loads((M5_1_DIR / "data_audit.json").read_text(encoding="utf-8"))
    base = json.loads((M5_1_DIR / "baseline_results.json").read_text(encoding="utf-8"))
    als = json.loads((M5_1_DIR / "als_eval_and_diag_results.json").read_text(encoding="utf-8"))

    # Electronics Validation references (stored artifacts)
    el_m2a_extra = json.loads(
        Path("artifacts/protocol_v1/runs/dev_train_to_val/als_benchmark/20261203T230116Z_b154ce65/extra.json").read_text(encoding="utf-8")
    )
    el_rp = json.loads(
        Path("artifacts/protocol_v1/runs/dev_train_to_val/recent_popularity/20261203T222721Z_9a6a3f32/ranking_metrics.json").read_text(encoding="utf-8")
    )["cohorts"]["rule_b"]["metrics"]
    el_hp = json.loads(
        Path("artifacts/protocol_v1/runs/dev_train_to_val/historical_popularity/20261203T222720Z_8e2d5682/ranking_metrics.json").read_text(encoding="utf-8")
    )["cohorts"]["rule_b"]["metrics"]
    el_m2a1_a = json.loads(Path("experiments/electronics/m2a_1/results/experiment_a.json").read_text(encoding="utf-8"))
    el_m2a1_c = json.loads(Path("experiments/electronics/m2a_1/results/experiment_c.json").read_text(encoding="utf-8"))
    el_m2a2_sum = json.loads(Path("experiments/electronics/m2a_2/results/summary.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    })

    # ------------------------------------------------------------------
    # Figure 1: Temporal Volume, Split Cutoffs (ml1m_g1), & Rating Profile
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.4), gridspec_kw={"width_ratios": [1.35, 0.9]})

    months = list(audit["temporal_profile"]["month_counts"].keys())
    counts_k = [audit["temporal_profile"]["month_counts"][m] / 1000.0 for m in months]
    xm = np.arange(len(months))
    bar_cols = []
    for m in months:
        if m <= "2000-11":
            bar_cols.append("#2b5c8f")  # Train (plus Dec 1)
        elif m == "2000-12":
            bar_cols.append("#5c8ec2")  # Dec splits across Train/Val/Test
        else:
            bar_cols.append("#b8c8d8")  # Test tail

    ax1.bar(xm, counts_k, color=bar_cols, width=0.78, edgecolor="#222222", linewidth=0.35)
    # T1 = 2000-12-02 (left edge of 2000-12 bar at idx 8), T2 = 2000-12-30 (right edge of 2000-12 bar)
    dec_idx = months.index("2000-12")
    ax1.axvline(dec_idx - 0.43, color="#1b8a5a", linestyle="--", linewidth=1.4, label="T1 = 2000-12-02 (Train | Val)")
    ax1.axvline(dec_idx + 0.43, color="#c96f32", linestyle=":", linewidth=1.6, label="T2 = 2000-12-30 (Val | Test)")
    ax1.annotate("2000 onboarding\n(90.46% of rows)\nTrain: 79.69%\nVal: 10.31%\nTest: 10.00%",
                 xy=(7, 290.8), xytext=(14, 210),
                 arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 0.9},
                 fontsize=8.4, bbox={"boxstyle": "round,pad=0.35", "fc": "#f8f9fa", "ec": "#cccccc"})
    tick_pos = [i for i, m in enumerate(months) if m.endswith("-04") or m.endswith("-08") or m.endswith("-12")]
    ax1.set_xticks(tick_pos, [months[i] for i in tick_pos], rotation=30, ha="right")
    ax1.set_ylabel("Monthly Ratings (thousands)")
    ax1.set_title("A. Monthly Rating Volume & Frozen Split (ml1m_g1)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=False)

    stars = ["1", "2", "3", "4", "5"]
    star_shares = [audit["data_contract_and_totals"]["rating_shares"][s] * 100.0 for s in stars]
    star_cols = ["#b0b8c2", "#b0b8c2", "#b0b8c2", "#1b8a5a", "#146c45"]
    xs = np.arange(len(stars))
    bs = ax2.bar(xs, star_shares, color=star_cols, width=0.58, edgecolor="#222222", linewidth=0.45)
    for b_bar, val in zip(bs, star_shares):
        ax2.text(b_bar.get_x() + b_bar.get_width() / 2, val + 0.7, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(xs, [f"Rating {s}" + ("\n(pos)" if int(s) >= 4 else "") for s in stars])
    ax2.set_ylabel("Share of 1,000,209 Ratings (%)")
    ax2.set_ylim(0, 42)
    ax2.set_title("B. Rating Distribution (57.52% Positive >= 4)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.text(0.03, 0.87, "User active-span burstiness:\n  48.2% span < 1 hour\n  62.9% span < 1 day\n  Median user: 96 ratings",
             transform=ax2.transAxes, fontsize=8.1, va="top",
             bbox={"boxstyle": "round,pad=0.35", "fc": "#f8f9fa", "ec": "#cccccc"})

    fig.suptitle("MovieLens 1M Data Audit & Chronological Partitioning (1,000,209 Ratings, 6,040 Users, 3,706 Rated Movies)",
                 fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _refuse_overwrite(PLOTS_DIR / "fig1_movielens_temporal_audit.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig1_movielens_temporal_audit.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: MovieLens Validation Ranking (NDCG@10 + K=5/10/20 curves)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7), gridspec_kw={"width_ratios": [1.18, 1.0]})

    models_spec = [
        ("Recent Pop (90d)", base["models"]["recent_popularity"]["cohorts"]["rule_b"]["metrics"], "#2b5c8f"),
        ("Historical Pop", base["models"]["historical_popularity"]["cohorts"]["rule_b"]["metrics"], "#4a7fb0"),
        ("ALS r32, a10, reg0.05 *", als["als_configs"]["als_implicit_r32_reg0.05_a10"]["cohorts"]["rule_b"]["metrics"], "#1b8a5a"),
        ("ALS r64, a40, reg1.00", als["als_configs"]["als_implicit_r64_reg1_a40"]["cohorts"]["rule_b"]["metrics"], "#3ea978"),
        ("ALS r64, a40, reg0.05", als["als_configs"]["als_implicit_r64_reg0.05_a40"]["cohorts"]["rule_b"]["metrics"], "#7ec7a3"),
        ("Shuffled ALS (seed 42)", als["personalization_diagnostic"]["shuffled_rule_b"]["metrics"], "#c96f32"),
        ("Random (seed 42)", base["models"]["random"]["cohorts"]["rule_b"]["metrics"], "#8c8c8c"),
    ]
    labels = [m[0] for m in models_spec][::-1]
    ndcgs = [m[1]["ndcg_at_10"] for m in models_spec][::-1]
    covs = [m[1]["catalog_coverage_at_10"] for m in models_spec][::-1]
    colors = [m[2] for m in models_spec][::-1]

    y = np.arange(len(labels))
    bars = ax1.barh(y, ndcgs, color=colors, height=0.62, edgecolor="#222222", linewidth=0.5)
    ax1.axvline(base["models"]["recent_popularity"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"],
                color="#2b5c8f", linestyle="--", linewidth=1.0, alpha=0.65)
    ax1.set_yticks(y, labels)
    ax1.set_xlabel("Validation Rule B NDCG@10 (n = 509 users)")
    ax1.set_title("A. Primary Ranking Performance & Catalog Coverage@10")
    ax1.set_xlim(0, 0.215)
    for b_bar, val, cov in zip(bars, ndcgs, covs):
        ax1.text(val + 0.0028, b_bar.get_y() + b_bar.get_height() / 2,
                 f"{val:.4f} (Cov {cov*100:.1f}%)", va="center", fontsize=8.3)

    ks = [5, 10, 20]
    curve_specs = [
        ("Recent Pop (90d)", base["models"]["recent_popularity"]["cohorts"]["rule_b"]["metrics"], "#2b5c8f", "-o"),
        ("Historical Pop", base["models"]["historical_popularity"]["cohorts"]["rule_b"]["metrics"], "#4a7fb0", "--s"),
        ("ALS r32, a10, reg0.05", als["als_configs"]["als_implicit_r32_reg0.05_a10"]["cohorts"]["rule_b"]["metrics"], "#1b8a5a", "-^"),
        ("ALS r64, a40, reg1.00", als["als_configs"]["als_implicit_r64_reg1_a40"]["cohorts"]["rule_b"]["metrics"], "#3ea978", ":D"),
        ("Shuffled ALS (seed 42)", als["personalization_diagnostic"]["shuffled_rule_b"]["metrics"], "#c96f32", "-.x"),
    ]
    for name, m, col, fmt in curve_specs:
        recalls = [m[f"recall_at_{k}"] for k in ks]
        ax2.plot(ks, recalls, fmt, color=col, linewidth=1.8, markersize=5.5, label=name)
    ax2.set_xticks(ks)
    ax2.set_xlabel("Cutoff K")
    ax2.set_ylabel("Macro Recall@K (Rule B)")
    ax2.set_title("B. Macro Recall@K Across K = 5, 10, 20")
    ax2.set_ylim(0, 0.13)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8.0, frameon=False)

    fig.suptitle("MovieLens 1M Validation Pilot (ml1m_dev_train_to_val) — Baseline vs Implicit ALS", fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _refuse_overwrite(PLOTS_DIR / "fig2_movielens_val_ranking.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig2_movielens_val_ranking.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Activity Segments (with 20+ split) & Item Popularity Tiers
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7), gridspec_kw={"width_ratios": [1.15, 1.0]})

    fine = als["personalization_diagnostic"]["fine_activity_segments_rule_b"]
    seg_keys = ["lt20", "20-49", "50-99", "100-199", "200+"]
    seg_labels = [
        f"<20\n(n={fine['recent_popularity']['lt20']['num_users']})",
        f"20–49\n(n={fine['recent_popularity']['20-49']['num_users']})",
        f"50–99\n(n={fine['recent_popularity']['50-99']['num_users']})",
        f"100–199\n(n={fine['recent_popularity']['100-199']['num_users']})",
        f"200+\n(n={fine['recent_popularity']['200+']['num_users']})",
    ]
    x = np.arange(len(seg_keys))
    w = 0.21
    seg_series = [
        ("Recent Pop (90d)", "recent_popularity", "#2b5c8f"),
        ("ALS r32, a10, reg0.05", "als_implicit_r32_reg0.05_a10", "#1b8a5a"),
        ("ALS r64, a40, reg1.00", "als_implicit_r64_reg1_a40", "#3ea978"),
        ("Shuffled ALS (seed 42)", "als_implicit_r32_reg0.05_a10_shuffled", "#c96f32"),
    ]
    for idx, (label, key, col) in enumerate(seg_series):
        vals = [fine[key][sk]["ndcg_at_10"] for sk in seg_keys]
        ax1.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=label, edgecolor="#222222", linewidth=0.4)
    ax1.set_xticks(x, seg_labels)
    ax1.set_ylabel("Rule B NDCG@10")
    ax1.set_title("A. NDCG@10 by User Historical Review Count (20+ Sub-Binned)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=False)

    tiers = ["head", "mid_tail", "tail"]
    tier_lbls = ["Head (top 1%)\n1,024 tgts", "Mid-Tail (next 19%)\n8,361 tgts", "Tail (bottom 80%)\n4,407 tgts"]
    rp_t = base["models"]["recent_popularity"]["cohorts"]["rule_b"]["item_popularity_tiers"]["tiers"]
    a1_t = als["als_configs"]["als_implicit_r32_reg0.05_a10"]["cohorts"]["rule_b"]["item_popularity_tiers"]["tiers"]
    a3_t = als["als_configs"]["als_implicit_r64_reg1_a40"]["cohorts"]["rule_b"]["item_popularity_tiers"]["tiers"]
    sh_t = als["personalization_diagnostic"]["shuffled_rule_b"]["item_popularity_tiers"]["tiers"]

    xt = np.arange(len(tiers))
    wt = 0.21
    for idx, (lbl, tdict, col) in enumerate([
        ("Recent Pop (90d)", rp_t, "#2b5c8f"),
        ("ALS r32, a10, reg0.05", a1_t, "#1b8a5a"),
        ("ALS r64, a40, reg1.00", a3_t, "#3ea978"),
        ("Shuffled ALS (seed 42)", sh_t, "#c96f32"),
    ]):
        recalls_t = [tdict[t]["target_level_recall"] for t in tiers]
        slots_t = [tdict[t]["recommended_slot_share"] for t in tiers]
        bars_t = ax2.bar(xt + (idx - 1.5) * wt, recalls_t, width=wt, color=col, label=lbl, edgecolor="#222222", linewidth=0.4)
        for b_t, r_v, s_v in zip(bars_t, recalls_t, slots_t):
            if r_v > 0.001 or s_v > 0.01:
                ax2.text(b_t.get_x() + b_t.get_width() / 2, r_v + 0.012,
                         f"{s_v*100:.0f}%", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax2.set_xticks(xt, tier_lbls)
    ax2.set_ylabel("Target-Level Recall@10")
    ax2.set_ylim(0, 0.67)
    ax2.set_title("B. Item Popularity Tier Recall@10 (Bar Labels = Top-10 Slot Share)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=False)

    fig.suptitle("MovieLens 1M Activity Segments, Item Tiers, and Within-Bin Personalization Collapse", fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _refuse_overwrite(PLOTS_DIR / "fig3_personalization_segments_tiers.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig3_personalization_segments_tiers.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: Cross-Dataset Comparison (Electronics vs MovieLens 1M)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7), gridspec_kw={"width_ratios": [1.15, 1.0]})

    el_ledger = {e["config_id"]: e["rule_b"]["ndcg_at_10"] for e in el_m2a_extra["ledger"]}
    el_r64_reg1 = next(
        e["ndcg"] for e in el_m2a2_sum["ranking_rows"] if e["config_id"] == "als_implicit_r64_reg1_a40"
    )
    el_rp_nd = el_rp["ndcg_at_10"]
    ml_rp_nd = base["models"]["recent_popularity"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"]

    comp_labels = ["Historical Pop", "ALS r32\na10, reg0.05", "ALS r64\na40, reg0.05", "ALS r64\na40, reg1.00"]
    el_lifts = [
        (el_hp["ndcg_at_10"] / el_rp_nd - 1.0) * 100.0,
        (el_ledger["als_implicit_r32_reg0.05_a10"] / el_rp_nd - 1.0) * 100.0,
        (el_ledger["als_implicit_r64_reg0.05_a40"] / el_rp_nd - 1.0) * 100.0,
        (el_r64_reg1 / el_rp_nd - 1.0) * 100.0,
    ]
    ml_lifts = [
        (base["models"]["historical_popularity"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"] / ml_rp_nd - 1.0) * 100.0,
        (als["als_configs"]["als_implicit_r32_reg0.05_a10"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"] / ml_rp_nd - 1.0) * 100.0,
        (als["als_configs"]["als_implicit_r64_reg0.05_a40"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"] / ml_rp_nd - 1.0) * 100.0,
        (als["als_configs"]["als_implicit_r64_reg1_a40"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"] / ml_rp_nd - 1.0) * 100.0,
    ]
    xc = np.arange(len(comp_labels))
    wc = 0.34
    b1 = ax1.bar(xc - wc / 2, el_lifts, width=wc, color="#d95f02", label="Amazon Electronics (Val)", edgecolor="#222222", linewidth=0.5)
    b2 = ax1.bar(xc + wc / 2, ml_lifts, width=wc, color="#1b8a5a", label="MovieLens 1M (Val)", edgecolor="#222222", linewidth=0.5)
    ax1.axhline(0.0, color="#222222", linewidth=0.9)
    for bars_g in (b1, b2):
        for bar_ in bars_g:
            v = bar_.get_height()
            ax1.text(bar_.get_x() + bar_.get_width() / 2, v - 1.8 if v < -3 else v - 2.2,
                     f"{v:+.1f}%", ha="center", va="top", fontsize=8.0, fontweight="bold" if abs(v) < 10 else "normal")
    ax1.set_xticks(xc, comp_labels)
    ax1.set_ylabel("Relative NDCG@10 vs Recent Popularity (%)")
    ax1.set_ylim(-54, 13)
    ax1.set_title("A. Within-Dataset Lift vs Strongest Popularity Baseline")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper center", ncol=2, fontsize=8.2, frameon=False)

    el_anova = el_m2a1_c["balanced_two_way_anova_2000x2000"]["orig_anova"]
    ml_anova = als["personalization_diagnostic"]["score_two_way_anova"]["orig_anova"]

    cat_names = ["User Main\nVar Share", "Item Main\nVar Share", "User x Item\nInteraction Share", "Shuffle NDCG@10\nRetention Ratio"]
    el_vals = [
        el_anova["share_user_main"] * 100.0,
        el_anova["share_item_main"] * 100.0,
        el_anova["share_interaction"] * 100.0,
        (el_m2a1_a["summary_metrics"]["ndcg_at_10"]["shuf_mean"] / el_m2a1_a["summary_metrics"]["ndcg_at_10"]["orig"]) * 100.0,
    ]
    ml_vals = [
        ml_anova["share_user_main"] * 100.0,
        ml_anova["share_item_main"] * 100.0,
        ml_anova["share_interaction"] * 100.0,
        als["personalization_diagnostic"]["ndcg10_retention_ratio"] * 100.0,
    ]
    xa = np.arange(len(cat_names))
    ba1 = ax2.bar(xa - wc / 2, el_vals, width=wc, color="#d95f02", label="Electronics Best ALS", edgecolor="#222222", linewidth=0.5)
    ba2 = ax2.bar(xa + wc / 2, ml_vals, width=wc, color="#1b8a5a", label="MovieLens Best ALS", edgecolor="#222222", linewidth=0.5)
    for bars_g in (ba1, ba2):
        for bar_ in bars_g:
            v = bar_.get_height()
            ax2.text(bar_.get_x() + bar_.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(xa, cat_names)
    ax2.set_ylabel("Share / Retention (%)")
    ax2.set_ylim(0, 112)
    ax2.set_title("B. Latent Score Structure & Shuffle Retention (Best ALS)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8.0, frameon=False)

    fig.suptitle("Cross-Dataset Comparison — Amazon Electronics vs MovieLens 1M (Validation)", fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _refuse_overwrite(PLOTS_DIR / "fig4_cross_dataset_comparison.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig4_cross_dataset_comparison.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote 4 figures under {PLOTS_DIR}")


if __name__ == "__main__":
    main()
