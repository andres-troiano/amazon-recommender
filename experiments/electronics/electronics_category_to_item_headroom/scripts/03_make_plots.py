#!/usr/bin/env python3
"""Produce at most four main figures for the headroom report."""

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

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib import PLOTS_DIR, RESULTS_DIR

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)


def main() -> None:
    for _name in (
        "fig1_rank_distributions.png",
        "fig2_feasibility_decomposition.png",
        "fig3_recall_curves_and_ceiling.png",
        "fig4_bottlenecks_by_category_size.png",
    ):
        _refuse_overwrite(PLOTS_DIR / _name, kind="figure")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads((RESULTS_DIR / "headroom_results.json").read_text())
    sa = data["stage_a_rank_decomposition"]["demand_estimators"]["recent_30d_pos"]
    sc = data["stage_c_allocation_ceilings"]["by_demand"]["recent_30d_pos"]["ceilings_by_K"]
    sd = data["stage_d_bottlenecks"]["by_demand"]["recent_30d_pos"]

    ranks = np.load(RESULTS_DIR / "target_ranks_recent30.npz")
    r_g = ranks["r_global"]
    r_c = ranks["r_within_cat"]

    # Fig 1 — Global vs within-category rank distributions
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, arr, title, color in [
        (axes[0], r_g, "Global demand rank", "#1f4e79"),
        (axes[1], r_c, "Within-category demand rank", "#b85c38"),
    ]:
        caps = np.minimum(arr, np.quantile(arr, 0.99))
        ax.hist(caps, bins=60, color=color, alpha=0.85, edgecolor="white", linewidth=0.3)
        ax.axvline(np.median(arr), color="black", ls="--", lw=1.2, label=f"median={np.median(arr):.0f}")
        ax.set_xlabel(title + " (capped at p99)")
        ax.set_ylabel("Eligible Rule B targets")
        ax.set_title(title)
        ax.legend(frameon=False)
    fig.suptitle("Stage A — Target rank decomposition (Recent Popularity 30d)", fontsize=12)
    fig.tight_layout()
    _refuse_overwrite(PLOTS_DIR / "fig1_rank_distributions.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig1_rank_distributions.png", dpi=140)
    plt.close(fig)

    # Fig 2 — Feasibility decomposition
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    labels = ["K=10", "K=20"]
    g1 = [
        sa["feasibility_groups"]["K10"]["group1_already_global"]["fraction"],
        sa["feasibility_groups"]["K20"]["group1_already_global"]["fraction"],
    ]
    g2 = [
        sa["feasibility_groups"]["K10"]["group2_category_selection"]["fraction"],
        sa["feasibility_groups"]["K20"]["group2_category_selection"]["fraction"],
    ]
    g3 = [
        sa["feasibility_groups"]["K10"]["group3_needs_within_cat"]["fraction"],
        sa["feasibility_groups"]["K20"]["group3_needs_within_cat"]["fraction"],
    ]
    x = np.arange(len(labels))
    w = 0.55
    ax.bar(x, g1, w, label="Group 1: already global Top-K", color="#2a9d8f")
    ax.bar(x, g2, w, bottom=g1, label="Group 2: needs category allocation", color="#e9c46a")
    ax.bar(x, g3, w, bottom=np.array(g1) + np.array(g2), label="Group 3: needs within-category ranking", color="#e76f51")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Fraction of eligible targets")
    ax.set_title("Target-level feasibility decomposition (oracle diagnostic structure)")
    ax.legend(frameon=False, loc="upper right")
    for i in range(len(labels)):
        ax.text(i, 0.02, f"{g1[i]*100:.1f}%", ha="center", fontsize=8, color="white", fontweight="bold")
        ax.text(i, g1[i] + g2[i] / 2, f"{g2[i]*100:.1f}%", ha="center", fontsize=8)
        ax.text(i, g1[i] + g2[i] + g3[i] / 2, f"{g3[i]*100:.1f}%", ha="center", fontsize=9, color="white", fontweight="bold")
    fig.tight_layout()
    _refuse_overwrite(PLOTS_DIR / "fig2_feasibility_decomposition.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig2_feasibility_decomposition.png", dpi=140)
    plt.close(fig)

    # Fig 3 — Recall@K curves including ceiling and oracles
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    Ks = [5, 10, 20, 50, 100]
    series = {
        "Global demand (deployable)": [sc[str(k)]["global_demand_macro_recall"] for k in Ks],
        "ORACLE B1 membership": [sc[str(k)]["B1_macro_recall"] for k in Ks],
        "ORACLE B2 frequency": [sc[str(k)]["B2_macro_recall"] for k in Ks],
        "Exact category-allocation ceiling": [sc[str(k)]["macro_recall_ceiling"] for k in Ks],
        "Individual feasibility (not simultaneous)": [sc[str(k)]["individual_feasibility_macro_recall"] for k in Ks],
        "Unrestricted item oracle": [sc[str(k)]["unrestricted_item_oracle_macro_recall"] for k in Ks],
    }
    styles = {
        "Global demand (deployable)": ("#1f4e79", "-", 2.4),
        "ORACLE B1 membership": ("#2a9d8f", "--", 2.0),
        "ORACLE B2 frequency": ("#264653", "--", 2.0),
        "Exact category-allocation ceiling": ("#b85c38", "-", 2.4),
        "Individual feasibility (not simultaneous)": ("#9a8c98", ":", 1.8),
        "Unrestricted item oracle": ("#6c757d", ":", 1.6),
    }
    for name, ys in series.items():
        color, ls, lw = styles[name]
        ax.plot(Ks, ys, label=name, color=color, ls=ls, lw=lw, marker="o", ms=4)
    ax.set_xlabel("Recommendation budget K")
    ax.set_ylabel("Macro Recall@K")
    ax.set_title("Actual, oracle, and exact category-allocation Recall@K (Recent 30d)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_xticks(Ks)
    fig.tight_layout()
    _refuse_overwrite(PLOTS_DIR / "fig3_recall_curves_and_ceiling.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig3_recall_curves_and_ceiling.png", dpi=140)
    plt.close(fig)

    # Fig 4 — Structural bottlenecks by category size
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    sizes = ["small", "medium", "large"]
    seg = sd["within_category"]["segments_point_to_large_cats"]
    g1s = [seg[s]["group1_frac"] for s in sizes]
    g2s = [seg[s]["group2_frac"] for s in sizes]
    g3s = [seg[s]["group3_frac"] for s in sizes]
    ns = [seg[s]["n"] for s in sizes]
    x = np.arange(len(sizes))
    ax.bar(x, g1s, w, color="#2a9d8f", label="Group 1")
    ax.bar(x, g2s, w, bottom=g1s, color="#e9c46a", label="Group 2")
    ax.bar(x, g3s, w, bottom=np.array(g1s) + np.array(g2s), color="#e76f51", label="Group 3")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\n(n={n:,})" for s, n in zip(sizes, ns)])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Fraction of targets (K=10)")
    ax.set_title("Feasibility by category-size tercile — large categories dominate Group 3")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    _refuse_overwrite(PLOTS_DIR / "fig4_bottlenecks_by_category_size.png", kind="figure")
    fig.savefig(PLOTS_DIR / "fig4_bottlenecks_by_category_size.png", dpi=140)
    plt.close(fig)

    print(f"Wrote figures to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
