"""M2a.4 tables and plots (host, Validation only). Reads results/summary.json, the stored reference runs and the stored
Top-20 arrays; no model is scored or trained. Per-user arrays are rebuilt from the stored lists only for the descriptive
rank-position and per-segment analyses (exploratory, post-hoc; no bootstrap is added).

  PYTHONPATH=experiments/electronics/m2a_4:. uv run python experiments/electronics/m2a_4/analyze_m2a4.py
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

from typing import Any, Dict, List, Optional

import numpy as np

import m2a4_lib as L

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.evaluation.hybrid_benchmark import per_user_ndcg  # noqa: E402
from src.evaluation.metrics import K_VALUES, _validate_recommendations  # noqa: E402
from src.evaluation.reporting import write_json_once  # noqa: E402
from src.evaluation.scoring import Recommendations, select_cohort  # noqa: E402
from src.evaluation.snapshots import ACTIVITY_BINS, POP_TIER_ORDER  # noqa: E402

TABLES, PLOTS = L.HERE / "tables", L.HERE / "plots"
KS = (5, 10, 20)


def md(header: List[str], rows: List[List[Any]]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def f6(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.6f}"


def pc(x: Optional[float], d: int = 2) -> str:
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def main() -> int:
    s = json.loads((L.RESULTS / "summary.json").read_text())
    snap, refs = L.load_snapshot(), L.load_refs()
    h = snap.history
    rule_a, rule_b = snap.cohorts["rule_a"], snap.cohorts["rule_b"]
    knn = json.loads((L.RUNS_ROOT / "dev_train_to_val/itemknn" / L.KNN_RUN_ID / "ranking_metrics.json").read_text())
    ref = {"Recent Popularity": refs["recent_popularity"], "Historical Popularity": refs["historical_popularity"], "Preferred Implicit ALS": refs["preferred_implicit_als"], "Preferred Temporal ItemKNN": knn}
    best = s["selection"]["best_config_id"]
    hyb = {n: v for n, v in s["hybrids"].items()}
    names_h = list(hyb)
    nd = lambda m: m["ndcg_at_10"]  # noqa: E731
    out: List[str] = []

    # ---- T1 / T2 main metrics
    def metric_rows(cohort: str) -> List[List[Any]]:
        rows = []
        for n, r in ref.items():
            m = r["cohorts"][cohort]["metrics"]
            rows.append([n, *[f6(m[f"{x}_at_{k}"]) for k in KS for x in ("precision", "recall", "ndcg")], f"{m['catalog_coverage_at_10']:.4f}"])
        for n, v in hyb.items():
            m = v[cohort]["metrics"]
            rows.append([n, *[f6(m[f"{x}_at_{k}"]) for k in KS for x in ("precision", "recall", "ndcg")], f"{m['catalog_coverage_at_10']:.4f}"])
        if cohort == "rule_b":
            for n, blob in (("beta=0 control", s["control_beta0"]["rule_b"]), (f"{best} shuffled (joint permutation)", s["shuffled_hybrid"]["rule_b"])):
                m = blob["metrics"]
                rows.append([n, *[f6(m[f"{x}_at_{k}"]) for k in KS for x in ("precision", "recall", "ndcg")], f"{m['catalog_coverage_at_10']:.4f}"])
        return rows

    hdr = ["model", *[f"{x}@{k}" for k in KS for x in ("P", "R", "NDCG")], "Cov@10"]
    out.append("## T1 Rule B (primary; 49,584 users; 109,884 targets)\n\n" + md(hdr, metric_rows("rule_b")))
    out.append("## T2 Rule A (secondary; 51,086 users; the 1,502 users without positive history receive Historical Popularity in the hybrids)\n\n" + md(hdr, metric_rows("rule_a")))

    # ---- T3 comparison with the references
    rp = nd(ref["Recent Popularity"]["cohorts"]["rule_b"]["metrics"])
    rows = []
    for n in [*ref, *names_h, "beta=0 control", f"{best} shuffled"]:
        v = nd(ref[n]["cohorts"]["rule_b"]["metrics"]) if n in ref else nd(hyb[n]["rule_b"]["metrics"]) if n in hyb else nd(s["control_beta0"]["rule_b"]["metrics"]) if n == "beta=0 control" else nd(s["shuffled_hybrid"]["rule_b"]["metrics"])
        rows.append([n, f6(v), f"{v - rp:+.6f}", f"{100 * (v / rp - 1):+.2f}%"])
    out.append("## T3 NDCG@10 (Rule B) versus Recent Popularity\n\n" + md(["model", "NDCG@10", "abs diff", "relative"], rows))
    b = s["bootstrap"]["comparisons"]
    out.append(f"## T4 Paired bootstrap ({s['bootstrap']['replicates']} replicates, seed {s['bootstrap']['seed']}; exploratory, post-selection, Rule B)\n\n" + md(
        ["comparison", "mean per-user NDCG@10 diff", "95% percentile CI", "SE", "first better", "second better", "tied"],
        [[k, f"{v['observed_mean_diff']:+.6f}", f"[{v['ci95_low']:+.6f}, {v['ci95_high']:+.6f}]", f"{v['boot_se']:.6f}", pc(v["paired_summary"]["frac_orig_better"]), pc(v["paired_summary"]["frac_shuffled_better"]), pc(v["paired_summary"]["frac_tied"])] for k, v in b.items()]))

    # ---- candidate generation
    c = s["candidate_generation"]
    rows = []
    for nm in ("recent", "als", "itemknn", "union", "size_matched_recent"):
        v = c["sources"][nm]
        cnt = c["candidates_per_source"].get(nm) or c["union_size"]
        rows.append([nm, f"{cnt['mean']:.1f}", v["targets_in_pool"], pc(v["target_recall_micro"]), pc(v["user_recall_macro"]), pc(v["fraction_users_with_at_least_one_relevant_candidate"]), f"{v['oracle_ndcg_at_10']:.4f}"])
    out.append("## T5 Candidate generation (Rule B; target-level micro recall = retrieved/109,884 targets; macro = mean of per-user recall; the size-matched pool has the union's size for every user)\n\n" + md(
        ["pool", "mean items/user", "targets in pool", "micro target recall", "macro user recall", "users with >=1 relevant", "oracle NDCG@10 inside pool"], rows))
    rows = [[nm, *[pc(c["sources"][nm]["by_item_tier"][t]["target_recall_micro"]) for t in POP_TIER_ORDER], *[pc(c["sources"][nm]["by_activity_segment"][bn]["target_recall_micro"]) for bn in ACTIVITY_BINS]] for nm in ("recent", "als", "itemknn", "union", "size_matched_recent")]
    tt = c["sources"]["union"]["by_item_tier"]
    out.append("## T6 Candidate target recall by item tier and activity segment (micro)\n\ntargets per tier: " + ", ".join(f"{t}: {tt[t]['targets']}" for t in POP_TIER_ORDER) + "\n\n" + md(["pool", *POP_TIER_ORDER, *ACTIVITY_BINS], rows))
    ov = c["mean_pairwise_overlap_per_user"]
    out.append("## T7 Source overlap and unique contributions (Rule B)\n\n" + md(["quantity", "value"], [
        *[[f"mean |{k}| per user", f"{v:.2f}"] for k, v in ov.items()], *[[f"mean Jaccard {k}", f"{v:.4f}"] for k, v in c["mean_jaccard_per_user"].items()],
        *[[f"union items that are {k}", pc(v)] for k, v in c["union_items_by_membership_pattern_share"].items()],
        *[[f"relevant targets only in {k}", f"{v} (head {c['unique_relevant_targets_by_source_by_tier'][k]['head']}, mid-tail {c['unique_relevant_targets_by_source_by_tier'][k]['mid_tail']}, tail {c['unique_relevant_targets_by_source_by_tier'][k]['tail']})"] for k, v in c["unique_relevant_targets_by_source"].items()],
        ["relevant targets found by >= 2 sources", c["targets_found_by_two_or_more_sources"]], ["relevant targets outside every source", c["targets_outside_every_source"]],
        *[[k, pc(v)] for k, v in c["signal_support_of_union_items"].items()],
        ["union-only vs size-matched-only targets", f"{c['union_vs_size_matched_recent']['union_only_targets']} vs {c['union_vs_size_matched_recent']['size_matched_only_targets']} (both {c['union_vs_size_matched_recent']['both']})"]]))
    out.append("## T8 Union size distribution (Rule B)\n\n" + md(["statistic", "value"], [[k, f"{v:.1f}"] for k, v in c["union_size"].items()] + [[f"share {k}", pc(v)] for k, v in c["union_size_histogram_share"].items()] + [[f"users with < 200 candidates ({k})", pc(v, 3)] for k, v in c["users_with_fewer_than_depth_candidates"].items()]))

    # ---- segments and tiers
    def seg_row(n, m):
        return [n, *[f6(m["user_activity_segments"][bn]["metrics"]["ndcg_at_10"]) for bn in ACTIVITY_BINS]]

    seg_rows = [seg_row(n, r["cohorts"]["rule_b"]) for n, r in ref.items()] + [seg_row(n, v["rule_b"]) for n, v in hyb.items()] + [seg_row("beta=0 control", s["control_beta0"]["rule_b"]), seg_row(f"{best} shuffled", s["shuffled_hybrid"]["rule_b"])]
    sup = ref["Recent Popularity"]["cohorts"]["rule_b"]["user_activity_segments"]
    out.append("## T9 NDCG@10 by activity segment (Rule B; total historical count)\n\nusers: " + ", ".join(f"{bn}: {sup[bn]['num_users']}" for bn in ACTIVITY_BINS) + "\n\n" + md(["model", *ACTIVITY_BINS], seg_rows))

    def tier_row(n, m):
        t = m["item_popularity_tiers"]["tiers"]
        return [n, *[f"{t[x]['target_level_recall']:.4f} / {t[x]['recommended_slot_share']:.3f} / {t[x]['retrieved_targets']}" for x in POP_TIER_ORDER]]

    tier_rows = [tier_row(n, r["cohorts"]["rule_b"]) for n, r in ref.items()] + [tier_row(n, v["rule_b"]) for n, v in hyb.items()] + [tier_row(f"{best} shuffled", s["shuffled_hybrid"]["rule_b"])]
    tt = ref["Recent Popularity"]["cohorts"]["rule_b"]["item_popularity_tiers"]["tiers"]
    out.append("## T10 Item tiers at K=10 (Rule B): target-level recall / share of slots / retrieved targets\n\ntargets: " + ", ".join(f"{x}: {tt[x]['relevant_targets']}" for x in POP_TIER_ORDER) + "; catalog items: " + ", ".join(f"{x}: {tt[x]['catalog_items']}" for x in POP_TIER_ORDER) + "\n\n" + md(["model", *POP_TIER_ORDER], tier_rows))

    # ---- final lists
    rows = []
    for n, v in hyb.items():
        fl = v["final_list_top10"]
        rows.append([n, *[f"{x['slots']} / {x['hits']}" for x in fl["by_exact_membership_pattern"].values()]])
    out.append("## T11 Top-10 slots / hits by exact source-membership pattern (Rule B; a shared candidate is never attributed to one source)\n\n" + md(["config", *s["hybrids"][names_h[0]]["final_list_top10"]["by_exact_membership_pattern"].keys()], rows))
    rows = []
    for n, v in hyb.items():
        fl = v["final_list_top10"]
        rows.append([n, *[f"{x['mean_items_per_list']:.2f} ({x['hits_with_membership']} hits)" for x in fl["by_source_non_exclusive"].values()], f"{fl['mean_items_per_list_with_two_or_more_sources']:.2f}", f"{fl['mean_items_per_list_recent_only']:.2f}", f"{fl['hits']}"])
    out.append("## T12 Top-10 membership overlap (non-exclusive): mean items per list with membership in each source\n\n" + md(["config", "in Recent set", "in ALS set", "in ItemKNN set", ">=2 sources", "Recent-only", "total hits"], rows))
    rows = []
    for n, v in hyb.items():
        for m, g in v["gain_loss_top10_vs"].items():
            rows.append([n, m, g["hits"], g["reference_hits"], g["gained"], g["lost"], f"{g['mean_shared_items']:.2f}", *[f"{g['by_tier'][t]['hits']} vs {g['by_tier'][t]['reference_hits']}" for t in POP_TIER_ORDER]])
    out.append("## T13 Top-10 hits versus the reference lists (Rule B, target level)\n\n" + md(["config", "reference", "hits", "reference hits", "gained", "lost", "shared items", *[f"{t} hits vs ref" for t in POP_TIER_ORDER]], rows))

    # ---- personalization
    p = s["personalization_ablation"]
    mo, ms = p["metrics_original"], p["metrics_shuffled"]
    out.append(f"## T14 Joint permutation control ({best}, seed {p['seed']}, Rule B)\n\n" + md(["metric", "original", "shuffled"], [[x, f6(mo[x]), f6(ms[x])] for x in ("precision_at_10", "recall_at_10", "ndcg_at_5", "ndcg_at_10", "ndcg_at_20", "catalog_coverage_at_10")]))
    co, cs = p["candidate_generation_original"]["sources"], p["candidate_generation_shuffled"]["sources"]
    out.append(md(["pool", "micro target recall original", "shuffled", "users >=1 relevant original", "shuffled", "oracle NDCG@10 original", "shuffled"],
                  [[nm, pc(co[nm]["target_recall_micro"]), pc(cs[nm]["target_recall_micro"]), pc(co[nm]["fraction_users_with_at_least_one_relevant_candidate"]), pc(cs[nm]["fraction_users_with_at_least_one_relevant_candidate"]), f"{co[nm]['oracle_ndcg_at_10']:.4f}", f"{cs[nm]['oracle_ndcg_at_10']:.4f}"] for nm in ("recent", "als", "itemknn", "union")]))
    out.append(md(["tier", "union recall original", "shuffled", "top-10 target recall original", "shuffled"], [[t, pc(co["union"]["by_item_tier"][t]["target_recall_micro"]), pc(cs["union"]["by_item_tier"][t]["target_recall_micro"]), f"{p['tiers_original']['tiers'][t]['target_level_recall']:.4f}", f"{p['tiers_shuffled']['tiers'][t]['target_level_recall']:.4f}"] for t in POP_TIER_ORDER]))
    out.append(md(["segment", "original NDCG@10", "shuffled", "diff", "orig better", "shuf better", "union recall orig", "shuffled"],
                  [[bn, f6(v["mean_a"]), f6(v["mean_b"]), f"{v['mean_diff']:+.6f}", pc(v["frac_a_better"]), pc(v["frac_b_better"]), pc(co["union"]["by_activity_segment"][bn]["target_recall_micro"]), pc(cs["union"]["by_activity_segment"][bn]["target_recall_micro"])] for bn, v in p["per_user_by_activity_segment"].items()]))
    ov2 = p["top10_overlap_original_vs_shuffled"]
    out.append(f"Mean shared items in top-10 (original vs shuffled): {ov2['mean_top10_shared_items']:.2f}; invariants: {json.dumps(p['invariants'])}\n")

    # ---- rank positions and per-segment uncertainty (rebuilt from stored lists)
    art = L.HYBRID_ARTIFACTS_ROOT / s["benchmark_id"]
    rows_b = np.flatnonzero(h.user_hist_pos[rule_a.user_indices] > 0)

    def recs_from(npz: Path, cohort_a: bool) -> Recommendations:
        z = np.load(npz, allow_pickle=False)
        full = Recommendations(snapshot_id=snap.snapshot_id, mapping_version=h.mapping_version, cohort_name="rule_a" if cohort_a else "rule_b", model_name="x", k=20,
                               eval_user_ids=z["eval_user_ids"], user_indices=(rule_a if cohort_a else rule_b).user_indices.copy(), items=z["items"], sources=z["sources"])
        return select_cohort(full, rule_b) if cohort_a else full

    from src.evaluation.baselines import recommend_popularity_cohort
    from src.evaluation.scoring import recommend_cohort, validate_factors
    from src.models.itemknn import recommend_itemknn_cohort

    factors, _ = L.load_frozen_als(snap)
    ph, graph, _ = L.load_frozen_knn(snap)
    lists: Dict[str, Recommendations] = {"Recent Popularity": recommend_popularity_cohort(h, snap.snapshot_id, rule_b, "recent_popularity", 20),
                                         "Preferred Implicit ALS": recommend_cohort(h, snap.snapshot_id, rule_b, factors, "als", k=20),
                                         "Preferred Temporal ItemKNN": recommend_itemknn_cohort(h, snap.snapshot_id, rule_b, ph, graph, "knn", k=20, half_life_days=L.KNN_HALF_LIFE)[0]}
    for n in names_h:
        lists[n] = recs_from(art / f"top20_rule_a_{n}.npz", True)
    lists[f"{best} shuffled"] = recs_from(art / "top20_rule_b_shuffled_best.npz", False)
    pos_hits, pu = {}, {}
    for n, r in lists.items():
        _, hits = _validate_recommendations(snap, r, K_VALUES)
        pos_hits[n] = hits[:, :10].sum(axis=0)
        pu[n] = per_user_ndcg(snap, r)["ndcg_at_10"]
    for n in names_h:
        if abs(float(pu[n].mean()) - nd(hyb[n]["rule_b"]["metrics"])) > 1e-15:
            raise SystemExit(f"stored list of {n} does not reproduce its metric")
    out.append("## T15 Target hits by rank position within the top-10 (Rule B; sum over users)\n\n" + md(["model", *[f"#{i}" for i in range(1, 11)], "total"], [[n, *[int(x) for x in v], int(v.sum())] for n, v in pos_hits.items()]))
    rows = []
    d_all = pu[best] - pu["Recent Popularity"]
    for bn in ACTIVITY_BINS:
        m = rule_b.activity_bins == bn
        d = d_all[m]
        se = d.std(ddof=1) / np.sqrt(d.size)
        rows.append([bn, int(m.sum()), f6(pu["Recent Popularity"][m].mean()), f6(pu[best][m].mean()), f"{d.mean():+.6f}", f"[{d.mean() - 1.96 * se:+.6f}, {d.mean() + 1.96 * se:+.6f}]", pc(float((d > 0).mean())), pc(float((d < 0).mean()))])
    out.append(f"## T16 {best} vs Recent Popularity by activity segment (Rule B; descriptive normal-approximation interval of the paired mean, exploratory and post hoc, no multiplicity control)\n\n" + md(["segment", "users", "Recent Pop NDCG@10", f"{best} NDCG@10", "mean diff", "approx. 95% interval", "hybrid better", "hybrid worse"], rows))

    # ---- computation
    t = s["timings_sec"]
    ps = s["pool_generation"]["seconds"]
    n_users = s["pool_generation"]["num_users"]
    comp = [["candidate generation: Recent Popularity source", f"{ps['recent']:.2f} s"], ["candidate generation: ALS (batched matmul / seen mask / top-200)", f"{ps['als_matmul']:.2f} / {ps['als_mask']:.2f} / {ps['als_topk']:.2f} s"],
            ["candidate generation: ItemKNN (history weights / sparse scoring / top-200)", f"{ps['knn_weights']:.2f} / {ps['knn_score']:.2f} / {ps['knn_topk']:.2f} s"],
            ["union (deduplication, membership bits)", f"{ps['union']:.2f} s"], ["candidate features (three normalised signals for every pool item)", f"{ps['features']:.2f} s"],
            ["pool generation, total wall time (49,584 users)", f"{t['pool_generation_total']:.1f} s ({1000 * t['pool_generation_total'] / n_users:.2f} ms/user)"],
            *[[f"hybrid reranking + list assembly, Rule A, {n}", f"{t['rerank_and_assemble_' + n]:.2f} s"] for n in ("control_beta0", *names_h)],
            ["evaluation per configuration (Rule A + Rule B)", f"{t['evaluate_hybrid_b0.10']:.2f} s"], ["candidate report (all diagnostics)", f"{t['candidate_report']:.2f} s"], ["size-matched pool", f"{t['size_matched_pool']:.2f} s"],
            ["shuffled control: pools / reranking", f"{t['pool_generation_shuffled']:.1f} / {t['rerank_shuffled']:.2f} s"], ["bootstrap (5 comparisons x 2,000)", f"{t['bootstrap']:.2f} s"],
            ["independent verification (300 + 200 users)", f"{t['independent_verification_original']:.1f} + {t['independent_verification_shuffled']:.1f} s"],
            ["offline single-user path (batch size 1; not serving latency)", f"{1000 * s['single_user_offline_path']['mean_seconds_per_user']:.2f} ms/user"],
            ["driver total", f"{t['total_driver']:.0f} s"], *[[f"peak RSS {k}", f"{v / 1e9:.2f} GB"] for k, v in s["peak_rss_bytes_by_stage"].items()],
            *[[f"artifact {k}", f"{v / 1e6:.1f} MB"] for k, v in s["model_artifact_sizes_bytes"].items()]]
    out.append("## T17 Computation (single process, laptop; offline batch measurements)\n\n" + md(["step", "measured"], comp))
    TABLES.mkdir(exist_ok=True)
    with open(TABLES / "m2a4_tables.md", "x", encoding="utf-8") as fh:
        fh.write("\n".join(out))

    # ---- plots
    PLOTS.mkdir(exist_ok=True)
    col = {"Recent Popularity": "#2f855a", "Historical Popularity": "#718096", "Preferred Implicit ALS": "#dd6b20", "Preferred Temporal ItemKNN": "#2b6cb0", "h0": "#805ad5", "h1": "#6b46c1", "h2": "#44337a", "sh": "#a0aec0"}
    fig, ax = plt.subplots(figsize=(9, 4.4))
    labs = ["Recent Pop", *names_h, f"{best}\nshuffled", "ALS", "ItemKNN", "Hist Pop"]
    vals = [rp, *[nd(hyb[n]["rule_b"]["metrics"]) for n in names_h], nd(s["shuffled_hybrid"]["rule_b"]["metrics"]), nd(ref["Preferred Implicit ALS"]["cohorts"]["rule_b"]["metrics"]), nd(ref["Preferred Temporal ItemKNN"]["cohorts"]["rule_b"]["metrics"]), nd(ref["Historical Popularity"]["cohorts"]["rule_b"]["metrics"])]
    cols = [col["Recent Popularity"], col["h0"], col["h1"], col["h2"], col["sh"], col["Preferred Implicit ALS"], col["Preferred Temporal ItemKNN"], col["Historical Popularity"]]
    ax.bar(range(len(vals)), vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(vals)), labs, fontsize=8)
    ax.set_ylabel("Rule B NDCG@10 (Validation)")
    ax.set_title("Hybrids versus Recent Popularity and the collaborative components")
    fig.tight_layout()
    _refuse_overwrite(PLOTS / "m2a4_ndcg10_models.png", kind="figure")
    fig.savefig(PLOTS / "m2a4_ndcg10_models.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    pools_ = ("recent", "als", "itemknn", "union", "size_matched_recent")
    plabs = ["Recent (200)", "ALS (200)", "ItemKNN (200)", "Union (~522)", "Recent, size-matched (~522)"]
    pcols = [col["Recent Popularity"], col["Preferred Implicit ALS"], col["Preferred Temporal ItemKNN"], "#805ad5", "#9ae6b4"]
    x = np.arange(len(POP_TIER_ORDER) + 1)
    w = 0.16
    for i, (nm, lb, cc) in enumerate(zip(pools_, plabs, pcols)):
        vals_ = [100 * c["sources"][nm]["target_recall_micro"], *[100 * c["sources"][nm]["by_item_tier"][t]["target_recall_micro"] for t in POP_TIER_ORDER]]
        axes[0].bar(x + (i - 2) * w, vals_, w, label=lb, color=cc)
    axes[0].set_xticks(x, ["all targets", *POP_TIER_ORDER]); axes[0].set_ylabel("target-level recall (%)"); axes[0].legend(fontsize=7); axes[0].set_title("Candidate-pool recall (Rule B)", fontsize=9)
    for nm, lb, cc in zip(pools_, plabs, pcols):
        axes[1].plot(range(len(ACTIVITY_BINS)), [100 * c["sources"][nm]["by_activity_segment"][bn]["target_recall_micro"] for bn in ACTIVITY_BINS], "o-", label=lb, color=cc)
    axes[1].set_xticks(range(len(ACTIVITY_BINS)), ACTIVITY_BINS); axes[1].set_xlabel("total historical count"); axes[1].set_ylabel("target-level recall (%)"); axes[1].set_title("By activity segment", fontsize=9)
    fig.tight_layout()
    _refuse_overwrite(PLOTS / "m2a4_candidate_recall.png", kind="figure")
    fig.savefig(PLOTS / "m2a4_candidate_recall.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    series = [("Recent Pop", ref["Recent Popularity"]["cohorts"]["rule_b"], col["Recent Popularity"]), *[(n, hyb[n]["rule_b"], col[f"h{i}"]) for i, n in enumerate(names_h)],
              (f"{best} shuffled", s["shuffled_hybrid"]["rule_b"], col["sh"]), ("ALS", ref["Preferred Implicit ALS"]["cohorts"]["rule_b"], col["Preferred Implicit ALS"]), ("ItemKNN", ref["Preferred Temporal ItemKNN"]["cohorts"]["rule_b"], col["Preferred Temporal ItemKNN"])]
    w = 0.8 / len(series)
    for i, (nm, r, cc) in enumerate(series):
        ax.bar(np.arange(len(ACTIVITY_BINS)) + i * w, [r["user_activity_segments"][bn]["metrics"]["ndcg_at_10"] for bn in ACTIVITY_BINS], w, label=nm, color=cc)
    ax.set_xticks(np.arange(len(ACTIVITY_BINS)) + 0.4 - w / 2, ACTIVITY_BINS); ax.set_xlabel("total historical interaction count"); ax.set_ylabel("NDCG@10"); ax.legend(fontsize=7, ncol=2); ax.set_title("NDCG@10 by activity segment (Rule B)")
    fig.tight_layout()
    _refuse_overwrite(PLOTS / "m2a4_segments.png", kind="figure")
    fig.savefig(PLOTS / "m2a4_segments.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    order = ["Recent Popularity", *names_h, "Preferred Implicit ALS", "Preferred Temporal ItemKNN"]
    metr = lambda n: (hyb[n]["rule_b"] if n in hyb else ref[n]["cohorts"]["rule_b"])["item_popularity_tiers"]["tiers"]  # noqa: E731
    for j, t in enumerate(POP_TIER_ORDER):
        axes[0].bar(np.arange(len(order)) + (j - 1) * 0.26, [metr(n)[t]["retrieved_targets"] for n in order], 0.26, label=t)
        axes[1].bar(np.arange(len(order)) + (j - 1) * 0.26, [100 * metr(n)[t]["recommended_slot_share"] for n in order], 0.26, label=t)
    for a, yl, ti in ((axes[0], "target hits in top-10", "Retrieved targets by tier"), (axes[1], "share of top-10 slots (%)", "Recommendation allocation by tier")):
        a.set_xticks(range(len(order)), ["RecentPop", "b=0.10", "b=0.25", "b=0.50", "ALS", "ItemKNN"], fontsize=8); a.set_ylabel(yl); a.set_title(ti, fontsize=9); a.legend(fontsize=7)
    fig.tight_layout()
    _refuse_overwrite(PLOTS / "m2a4_tiers.png", kind="figure")
    fig.savefig(PLOTS / "m2a4_tiers.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    xx = np.arange(len(ACTIVITY_BINS))
    axes[0].bar(xx - 0.2, [p["segments_original"][bn]["metrics"]["ndcg_at_10"] for bn in ACTIVITY_BINS], 0.4, label=f"{best}", color=col["h0"])
    axes[0].bar(xx + 0.2, [p["segments_shuffled"][bn]["metrics"]["ndcg_at_10"] for bn in ACTIVITY_BINS], 0.4, label="joint permutation", color=col["sh"])
    axes[0].plot(xx, [ref["Recent Popularity"]["cohorts"]["rule_b"]["user_activity_segments"][bn]["metrics"]["ndcg_at_10"] for bn in ACTIVITY_BINS], "k_", ms=22, label="Recent Pop")
    axes[0].set_xticks(xx, ACTIVITY_BINS); axes[0].set_ylabel("NDCG@10"); axes[0].legend(fontsize=7); axes[0].set_title("Personalization control", fontsize=9)
    names = [n for n in b if not n.startswith("supplementary_hybrid_b0.10")]
    for i, n in enumerate(names):
        v = b[n]
        axes[1].errorbar(v["observed_mean_diff"], i, xerr=[[v["observed_mean_diff"] - v["ci95_low"]], [v["ci95_high"] - v["observed_mean_diff"]]], fmt="o", color="#2b6cb0", capsize=3)
    axes[1].axvline(0, color="k", lw=0.8); axes[1].set_yticks(range(len(names)), [n.replace("supplementary_", "").replace("_", " ") for n in names], fontsize=6)
    axes[1].set_xlabel("mean per-user NDCG@10 diff (95% bootstrap CI)"); axes[1].set_title("Paired bootstrap (exploratory)", fontsize=9)
    for n, cc in (("Recent Popularity", col["Recent Popularity"]), (names_h[0], col["h0"]), (names_h[2], col["h2"]), (f"{best} shuffled", col["sh"])):
        axes[2].plot(range(1, 11), pos_hits[n], "o-", label=n, color=cc, ms=3)
    axes[2].set_xlabel("rank position"); axes[2].set_ylabel("target hits (Rule B users)"); axes[2].legend(fontsize=7); axes[2].set_title("Hits by rank position", fontsize=9)
    fig.tight_layout()
    _refuse_overwrite(PLOTS / "m2a4_personalization.png", kind="figure")
    fig.savefig(PLOTS / "m2a4_personalization.png", dpi=140)
    plt.close(fig)
    write_json_once(L.RESULTS / "positions_and_segment_intervals.json", {"hits_by_rank_position_top10": {n: [int(x) for x in v] for n, v in pos_hits.items()},
                                                                           "segment_vs_recent_popularity": {r[0]: {"users": r[1], "mean_diff": r[4], "approx_95": r[5]} for r in rows}})
    print("wrote tables and plots")
    return 0


if __name__ == "__main__":
    sys.exit(main())
