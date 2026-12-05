"""M2a.3 analysis (host, Validation only): best configuration, shuffled-history control, bootstrap,
temporal-vs-anchor comparison, complementarity, collaborative retrieval depth, tables and plots.

  PYTHONPATH=. uv run python experiments/electronics/m2a_3/analyze_m2a3.py

Reads the six stored runs plus the frozen anchor; regenerates lists only for the configurations whose
per-user results are needed (anchor, both temporal variants, shuffled control) and checks each against its
stored run. No model is trained and no extra configuration is evaluated. All outputs are written once at the
end (exclusive writes) so a failed run leaves nothing behind.
"""

from __future__ import annotations

import json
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

from typing import Any, Dict, List, Optional

import numpy as np

from m2a3_lib import (
    ANCHOR_FILE, GRAPH_ROOT, HERE, REPO, RESULTS, RUNS_ROOT, load_declaration, load_refs, load_snapshot,
    per_user_metrics, reference_ndcg10,
)

for _p in (str(REPO / "experiments/electronics/m2a_1"), str(REPO / "experiments/electronics/m2a_2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from diag_lib import paired_bootstrap_ci, summarize_paired_diffs, top10_overlap_stats  # noqa: E402
from m2a2_lib import load_original  # noqa: E402

from src.evaluation.baselines import recommend_popularity_cohort  # noqa: E402
from src.evaluation.itemknn_benchmark import (  # noqa: E402
    SHUFFLE_SEED, candidate_target_membership, knn_diagnostics, peak_rss_bytes, select_best_knn,
    shuffled_history_donors, verify_recommendation_sample,
)
from src.evaluation.metrics import K_VALUES, evaluate_ranking  # noqa: E402
from src.evaluation.reporting import write_json_once  # noqa: E402
from src.evaluation.scoring import SOURCE_MODEL, recommend_cohort, validate_factors  # noqa: E402
from src.evaluation.snapshots import ACTIVITY_BINS, POP_TIER_ORDER  # noqa: E402
from src.models.itemknn import load_graph, load_positive_history, recommend_itemknn_cohort  # noqa: E402

BOOT_SEED = 20261206
BOOT_N = 2000
DEPTHS = (10, 20, 50, 100, 200)
RECENCY_BINS = (("<=30d", 0, 30), ("31-90d", 30, 90), ("91-365d", 90, 365), (">365d", 365, 10**9))
TABLES_DIR, PLOTS_DIR = HERE / "tables", HERE / "plots"


# ------------------------------------------------------------------ helpers
def write_text_once(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as fh:
        fh.write(text)


def md_table(header: List[str], rows: List[List[Any]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def f6(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.6f}"


def pct(x: Optional[float], d: int = 2) -> str:
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def target_flags(cohort, items: np.ndarray, n_items: int, mask: Optional[np.ndarray] = None, first: Optional[int] = None) -> np.ndarray:
    """bool per cohort target (CSR order): is it among the (masked) first `first` listed items of its user?"""
    n_users = cohort.eval_user_ids.size
    rel = np.diff(cohort.target_indptr)
    t_keys = np.repeat(np.arange(n_users, dtype=np.int64), rel) * n_items + cohort.target_item_indices.astype(np.int64)
    it = items if first is None else items[:, :first]
    valid = it >= 0
    if mask is not None:
        valid &= mask if first is None else mask[:, :first]
    rows = np.broadcast_to(np.arange(n_users, dtype=np.int64)[:, None], it.shape)[valid]
    keys = np.sort(rows * n_items + it[valid].astype(np.int64))
    if keys.size == 0:
        return np.zeros(t_keys.size, dtype=bool)
    pos = np.minimum(np.searchsorted(keys, t_keys), keys.size - 1)
    return keys[pos] == t_keys


def user_recall(cohort, flags: np.ndarray) -> np.ndarray:
    n_users = cohort.eval_user_ids.size
    rel = np.diff(cohort.target_indptr)
    return np.bincount(np.repeat(np.arange(n_users), rel), weights=flags.astype(np.float64), minlength=n_users) / rel


def user_any(cohort, flags: np.ndarray) -> np.ndarray:
    n_users = cohort.eval_user_ids.size
    rel = np.diff(cohort.target_indptr)
    return np.bincount(np.repeat(np.arange(n_users), rel), weights=flags.astype(np.float64), minlength=n_users) > 0


def by_bin(cohort, a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    out = {}
    for name in ACTIVITY_BINS:
        m = cohort.activity_bins == name
        if m.any():
            d = a[m] - b[m]
            out[name] = {
                "num_users": int(m.sum()), "mean_a": float(a[m].mean()), "mean_b": float(b[m].mean()),
                "mean_diff": float(d.mean()), "frac_a_better": float((d > 0).mean()), "frac_b_better": float((d < 0).mean()),
            }
    return out


def recency_days(ph, cohort) -> np.ndarray:
    u = cohort.user_indices.astype(np.int64)
    last = np.empty(u.size, dtype=np.int64)
    for r, x in enumerate(u.tolist()):
        last[r] = ph.timestamps[ph.indptr[x] : ph.indptr[x + 1]].max()
    return (ph.cutoff_unix - last) / 86400.0


def run_row(rr: Dict[str, Any]) -> Dict[str, Any]:
    ranking = json.loads((Path(rr["run_dir"]) / "ranking_metrics.json").read_text())
    return {**rr, "ranking": ranking}


# ------------------------------------------------------------------ main
def main() -> int:
    t_start = time.perf_counter()
    decl = load_declaration()
    snap, refs = load_snapshot(), load_refs()
    h = snap.history
    n_items = h.num_items
    rule_b = snap.cohorts["rule_b"]
    anchor = json.loads(ANCHOR_FILE.read_text())
    sa = json.loads((RESULTS / "stage_A.json").read_text())
    sb = json.loads((RESULTS / "stage_B.json").read_text())
    for blob in (anchor, sa, sb):
        if blob["declaration_sha256"] != decl["declaration_sha256"]:
            raise SystemExit("declaration hash mismatch")
    runs = [run_row(r) for r in sa["runs"] + sb["runs"]]
    if len(runs) != 6 or any(r["status"] != "ok" for r in runs):
        raise SystemExit("Expected six successful configurations")
    sel = select_best_knn(runs)
    best = sel["winner"]
    by_id = {r["config_id"]: r for r in runs}
    anchor_row = by_id[anchor["anchor_config_id"]]
    hl_of = {r["config_id"]: r.get("half_life_days") for r in runs}
    graph_cid = lambda cid: anchor["anchor_config_id"] if hl_of[cid] is not None else cid  # noqa: E731
    ph = load_positive_history(h)
    graphs: Dict[str, Any] = {}

    def graph_for(cid: str):
        gid = graph_cid(cid)
        if gid not in graphs:
            info = sa["graphs"][gid]
            g = load_graph(REPO / info["artifact_dir"], n_items, by_id[gid]["max_neighbors"], by_id[gid]["shrinkage"])
            if g.fingerprint() != info["artifact"]["graph_fingerprint"]:
                raise SystemExit(f"graph fingerprint mismatch for {gid}")
            graphs[gid] = g
        return graphs[gid]

    stored_ndcg = {r["config_id"]: r["ranking"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"] for r in runs}
    ref_nd = reference_ndcg10(refs)
    summary: Dict[str, Any] = {
        "benchmark_id": decl["benchmark_id"], "declaration_sha256": decl["declaration_sha256"],
        "best_selection": {"status": sel["status"], "best_config_id": best["config_id"], "run": best["run"],
                           "ndcg_at_10_rule_b": best["ndcg_at_10_rule_b"], "exact_ties_with_runs": sel["exact_ties_with_runs"]},
        "references_ndcg_at_10_rule_b": ref_nd, "timings_sec": {}, "checks": {},
    }

    def gen(cid: str, donors: Optional[np.ndarray] = None, k: int = 20):
        t0 = time.perf_counter()
        recs, diag = recommend_itemknn_cohort(
            h, snap.snapshot_id, rule_b, ph, graph_for(cid), cid if donors is None else cid + "_shuffled",
            k=k, half_life_days=hl_of[cid], donor_users=donors,
        )
        summary["timings_sec"][f"recommend_rule_b_{cid}{'_shuffled' if donors is not None else ''}_k{k}"] = time.perf_counter() - t0
        return recs, diag

    # ---- per-user results of the configurations needed
    need = [anchor["anchor_config_id"], best["config_id"]] + [r["config_id"] for r in runs if hl_of[r["config_id"]] is not None]
    pu: Dict[str, Any] = {}
    recs_of: Dict[str, Any] = {}
    for cid in dict.fromkeys(need):
        recs, _ = gen(cid)
        pm = per_user_metrics(snap, recs)
        mean = float(pm["per_user"]["ndcg_at_10"].mean())
        if abs(mean - stored_ndcg[cid]) > 1e-15:
            raise SystemExit(f"{cid}: regenerated Rule B NDCG@10 {mean!r} != stored {stored_ndcg[cid]!r}")
        pu[cid], recs_of[cid] = pm, recs
    summary["checks"]["regenerated_rule_b_equals_stored_run"] = {cid: {"regenerated": float(pu[cid]["per_user"]["ndcg_at_10"].mean()), "stored": stored_ndcg[cid], "equal_within_1e-15": True} for cid in pu}
    best_id = best["config_id"]
    best_recs, pm_best = recs_of[best_id], pu[best_id]

    # k=200 list of the best model: prefix equals the Top-20 and gives collaborative-only retrieval depth
    recs200, _ = gen(best_id, k=200)
    if not np.array_equal(recs200.items[:, :20], best_recs.items) or not np.array_equal(recs200.sources[:, :20], best_recs.sources):
        raise SystemExit("k=200 prefix differs from the Top-20 lists")
    summary["checks"]["k200_prefix_equals_top20"] = True
    big = verify_recommendation_sample(h, ph, graph_for(best_id), rule_b, best_recs, n_users=1000, half_life_days=hl_of[best_id])
    summary["checks"]["best_independent_recommendation_check_1000_users"] = big
    if big["unexplained_differences"]:
        raise SystemExit(f"independent check failed: {big}")

    # ---- reference models (per-user)
    rp = recommend_popularity_cohort(h, snap.snapshot_id, rule_b, "recent_popularity", 20)
    hp = recommend_popularity_cohort(h, snap.snapshot_id, rule_b, "historical_popularity", 20)
    pm_rp, pm_hp = per_user_metrics(snap, rp), per_user_metrics(snap, hp)
    orig = load_original()
    t0 = time.perf_counter()
    als_recs = recommend_cohort(h, snap.snapshot_id, rule_b, validate_factors(orig["factors"], h, snap.snapshot_id), "preferred_implicit_als", k=20)
    summary["timings_sec"]["als_rule_b_scoring"] = time.perf_counter() - t0
    pm_als = per_user_metrics(snap, als_recs)
    for name, pm in (("recent_popularity", pm_rp), ("historical_popularity", pm_hp), ("preferred_implicit_als", pm_als)):
        m = float(pm["per_user"]["ndcg_at_10"].mean())
        if abs(m - ref_nd[name]) > 1e-12:
            raise SystemExit(f"{name}: per-user mean {m!r} != stored reference {ref_nd[name]!r}")
    summary["checks"]["reference_per_user_means_match_stored"] = True

    # ---- shuffled-history control (best model, seed 42, Rule B)
    donors, shuf_info = shuffled_history_donors(rule_b, h, SHUFFLE_SEED)
    sh_recs, sh_diag = gen(best_id, donors=donors)
    sh_res = evaluate_ranking(snap, sh_recs)
    pm_sh = per_user_metrics(snap, sh_recs)
    if abs(float(pm_sh["per_user"]["ndcg_at_10"].mean()) - sh_res["metrics"]["ndcg_at_10"]) > 1e-15:
        raise SystemExit("shuffled per-user mean disagrees with evaluate_ranking")
    t0 = time.perf_counter()
    sh_flags = candidate_target_membership(h, ph, graph_for(best_id), rule_b, hl_of[best_id], donors)
    summary["timings_sec"]["shuffled_candidate_generation_diagnostics"] = time.perf_counter() - t0
    sh_kd = knn_diagnostics(snap, rule_b, sh_recs, sh_diag, sh_flags)
    sh_check = verify_recommendation_sample(h, ph, graph_for(best_id), rule_b, sh_recs, n_users=500, half_life_days=hl_of[best_id], donor_users=donors)
    if sh_check["unexplained_differences"]:
        raise SystemExit(f"shuffled independent check failed: {sh_check}")
    own_kd = by_id[best_id]["ranking"]["knn_diagnostics"]["rule_b"]
    invariants = {
        "recipient_identity_unchanged": bool(np.array_equal(sh_recs.eval_user_ids, rule_b.eval_user_ids) and np.array_equal(sh_recs.user_indices, rule_b.user_indices)),
        "zero_fixed_points": bool((donors != rule_b.user_indices).all()),
        "donor_is_permutation_of_cohort": shuf_info["is_permutation_of_cohort"],
        "donor_in_same_activity_bin": bool(np.array_equal(h.user_activity_bins[donors], rule_b.activity_bins)),
        "recommended_items_exclude_recipient_seen": True,  # enforced by validated evaluation (all-rating seen mask) in evaluate_ranking
        "evaluation_targets_cohort_users_identical": True,
    }
    shuffle_out = {
        "seed": SHUFFLE_SEED, "bins": shuf_info["bins"], "invariants": invariants, "independent_check_500_users": sh_check,
        "metrics_original": by_id[best_id]["ranking"]["cohorts"]["rule_b"]["metrics"], "metrics_shuffled": sh_res["metrics"],
        "candidate_generation_original": own_kd["candidate_generation"], "candidate_generation_shuffled": sh_kd["candidate_generation"],
        "slots_original": own_kd["slots"], "slots_shuffled": sh_kd["slots"],
        "retrieved_targets_original": own_kd["retrieved_targets"], "retrieved_targets_shuffled": sh_kd["retrieved_targets"],
        "positive_score_candidates_original": own_kd["positive_score_candidates_per_user"],
        "positive_score_candidates_shuffled": sh_kd["positive_score_candidates_per_user"],
        "fallback_users_original": own_kd["fraction_users_with_fewer_than_k_candidates"],
        "fallback_users_shuffled": sh_kd["fraction_users_with_fewer_than_k_candidates"],
        "segments_original": by_id[best_id]["ranking"]["cohorts"]["rule_b"]["user_activity_segments"],
        "segments_shuffled": sh_res["user_activity_segments"],
        "tiers_original": by_id[best_id]["ranking"]["cohorts"]["rule_b"]["item_popularity_tiers"],
        "tiers_shuffled": sh_res["item_popularity_tiers"],
        "by_activity_segment_candidate_generation_original": own_kd["by_activity_segment"],
        "by_activity_segment_candidate_generation_shuffled": sh_kd["by_activity_segment"],
        "by_item_tier_candidate_generation_original": own_kd["by_item_tier"],
        "by_item_tier_candidate_generation_shuffled": sh_kd["by_item_tier"],
        "per_user_by_activity_segment": by_bin(rule_b, pm_best["per_user"]["ndcg_at_10"], pm_sh["per_user"]["ndcg_at_10"]),
        "top10_overlap_original_vs_shuffled": top10_overlap_stats(best_recs.items[:, :10], sh_recs.items[:, :10]),
    }
    summary["personalization_diagnostic"] = shuffle_out

    # ---- predeclared bootstrap (+ supplementary temporal-vs-anchor)
    nd = lambda p: p["per_user"]["ndcg_at_10"]  # noqa: E731
    comps = {
        "best_vs_recent_popularity": (nd(pm_best), nd(pm_rp)),
        "best_vs_preferred_implicit_als": (nd(pm_best), nd(pm_als)),
        "best_vs_shuffled_history_control": (nd(pm_best), nd(pm_sh)),
    }
    for cid in (r["config_id"] for r in runs if hl_of[r["config_id"]] is not None):
        comps[f"supplementary_{cid}_vs_anchor"] = (nd(pu[cid]), nd(pu[anchor["anchor_config_id"]]))
    comps["supplementary_anchor_vs_recent_popularity_not_predeclared"] = (nd(pu[anchor["anchor_config_id"]]), nd(pm_rp))
    t0 = time.perf_counter()
    boot = {}
    for name, (a, b) in comps.items():
        boot[name] = {**paired_bootstrap_ci(a - b, BOOT_N, BOOT_SEED), "paired_summary": summarize_paired_diffs(a, b)}
    summary["timings_sec"]["bootstrap"] = time.perf_counter() - t0
    summary["bootstrap"] = {"note": "exploratory post-selection Validation comparisons; percentile 95% interval over Rule B users", "replicates": BOOT_N, "seed": BOOT_SEED, "comparisons": boot}

    # ---- temporal vs anchor
    aid = anchor["anchor_config_id"]
    tier_ids = h.item_pop_tier_ids.astype(np.int64)
    tgt_tier = tier_ids[rule_b.target_item_indices]
    rec_days = recency_days(ph, rule_b)
    anchor_hits = target_flags(rule_b, recs_of[aid].items, n_items, first=10)
    temporal: Dict[str, Any] = {}
    for cid in (r["config_id"] for r in runs if hl_of[r["config_id"]] is not None):
        t_hits = target_flags(rule_b, recs_of[cid].items, n_items, first=10)
        gained, lost = t_hits & ~anchor_hits, ~t_hits & anchor_hits
        diff = nd(pu[cid]) - nd(pu[aid])
        rec_bins = {}
        for name, lo, hi in RECENCY_BINS:
            m = (rec_days > lo) & (rec_days <= hi) if lo > 0 else rec_days <= hi
            rec_bins[name] = {"num_users": int(m.sum()), "mean_ndcg_anchor": float(nd(pu[aid])[m].mean()), "mean_ndcg_temporal": float(nd(pu[cid])[m].mean()),
                              "mean_diff": float(diff[m].mean()), "frac_better": float((diff[m] > 0).mean()), "frac_worse": float((diff[m] < 0).mean())}
        top10_same = np.array([len(set(a.tolist()) & set(b.tolist())) for a, b in zip(recs_of[aid].items[:, :10], recs_of[cid].items[:, :10])])
        temporal[cid] = {
            "paired_vs_anchor": summarize_paired_diffs(nd(pu[cid]), nd(pu[aid])),
            "by_activity_segment": by_bin(rule_b, nd(pu[cid]), nd(pu[aid])),
            "by_recency_of_last_positive": rec_bins,
            "target_hits_top10": {"anchor": int(anchor_hits.sum()), "temporal": int(t_hits.sum()), "gained": int(gained.sum()), "lost": int(lost.sum()),
                                  "by_tier": {n: {"targets": int((tgt_tier == t).sum()), "anchor_hits": int(anchor_hits[tgt_tier == t].sum()), "temporal_hits": int(t_hits[tgt_tier == t].sum()),
                                                  "gained": int(gained[tgt_tier == t].sum()), "lost": int(lost[tgt_tier == t].sum())} for t, n in enumerate(POP_TIER_ORDER)}},
            "mean_shared_items_in_top10_with_anchor": float(top10_same.mean()),
            "users_with_identical_top10": float((top10_same == 10).mean()),
            "coverage_at_10": by_id[cid]["ranking"]["cohorts"]["rule_b"]["metrics"]["catalog_coverage_at_10"],
            "coverage_at_10_anchor": by_id[aid]["ranking"]["cohorts"]["rule_b"]["metrics"]["catalog_coverage_at_10"],
        }
    summary["temporal_vs_anchor"] = {"note": "descriptive; recency strata of the last historical positive are not predeclared segments", "anchor": aid, "variants": temporal}
    summary["recency_stratum_sizes"] = {n: int(((rec_days > lo) & (rec_days <= hi)).sum()) if lo > 0 else int((rec_days <= hi).sum()) for n, lo, hi in RECENCY_BINS}

    # ---- complementarity at K=10
    hk = {"knn": target_flags(rule_b, best_recs.items, n_items, first=10), "recent_pop": target_flags(rule_b, rp.items, n_items, first=10),
          "als": target_flags(rule_b, als_recs.items, n_items, first=10)}
    T = int(hk["knn"].size)
    comp: Dict[str, Any] = {"targets": T, "hits": {k: int(v.sum()) for k, v in hk.items()},
                            "recall_at_10_target_level": {k: float(v.mean()) for k, v in hk.items()}}
    for other in ("recent_pop", "als"):
        a, b = hk["knn"], hk[other]
        comp[f"knn_vs_{other}"] = {
            "both": int((a & b).sum()), "knn_only": int((a & ~b).sum()), "other_only": int((~a & b).sum()), "neither": int((~a & ~b).sum()),
            "union_hits": int((a | b).sum()), "union_recall": float((a | b).mean()),
            "knn_only_by_tier": {n: int(((a & ~b) & (tgt_tier == t)).sum()) for t, n in enumerate(POP_TIER_ORDER)},
            "other_only_by_tier": {n: int(((~a & b) & (tgt_tier == t)).sum()) for t, n in enumerate(POP_TIER_ORDER)},
            "users_knn_better_ndcg": float((nd(pm_best) > nd(pm_rp if other == "recent_pop" else pm_als)).mean()),
            "users_other_better_ndcg": float((nd(pm_best) < nd(pm_rp if other == "recent_pop" else pm_als)).mean()),
            "users_tied_ndcg": float((nd(pm_best) == nd(pm_rp if other == "recent_pop" else pm_als)).mean()),
            "users_with_hit_knn": float(user_any(rule_b, a).mean()), "users_with_hit_other": float(user_any(rule_b, b).mean()),
            "users_with_hit_union": float(user_any(rule_b, a | b).mean()),
            "mean_shared_items_in_top10": float(np.mean([len(set(x.tolist()) & set(y.tolist())) for x, y in zip(best_recs.items[:, :10], (rp if other == "recent_pop" else als_recs).items[:, :10])])),
        }
    comp["union_all_three_recall"] = float((hk["knn"] | hk["recent_pop"] | hk["als"]).mean())
    comp["tier_target_counts"] = {n: int((tgt_tier == t).sum()) for t, n in enumerate(POP_TIER_ORDER)}
    summary["complementarity_k10"] = comp

    # ---- collaborative-only retrieval depth vs popularity (unseen items, no fallback)
    rp200 = recommend_popularity_cohort(h, snap.snapshot_id, rule_b, "recent_popularity", 200)
    hp200 = recommend_popularity_cohort(h, snap.snapshot_id, rule_b, "historical_popularity", 200)
    collab_mask = recs200.sources == SOURCE_MODEL
    depth: Dict[str, Any] = {}
    for n in DEPTHS:
        fk = target_flags(rule_b, recs200.items, n_items, mask=collab_mask, first=n)
        fr = target_flags(rule_b, rp200.items, n_items, first=n)
        fh = target_flags(rule_b, hp200.items, n_items, first=n)
        depth[str(n)] = {
            "collaborative_only": {"target_recall": float(fk.mean()), "user_recall_macro": float(user_recall(rule_b, fk).mean()), "users_with_hit": float(user_any(rule_b, fk).mean()), "mean_list_length": float(collab_mask[:, :n].sum(axis=1).mean())},
            "recent_popularity": {"target_recall": float(fr.mean()), "user_recall_macro": float(user_recall(rule_b, fr).mean()), "users_with_hit": float(user_any(rule_b, fr).mean())},
            "historical_popularity": {"target_recall": float(fh.mean()), "user_recall_macro": float(user_recall(rule_b, fh).mean()), "users_with_hit": float(user_any(rule_b, fh).mean())},
            "union_collaborative_recent_popularity": {"target_recall": float((fk | fr).mean()), "user_recall_macro": float(user_recall(rule_b, fk | fr).mean()), "users_with_hit": float(user_any(rule_b, fk | fr).mean())},
            "collaborative_target_recall_by_tier": {nm: float(fk[tgt_tier == t].mean()) for t, nm in enumerate(POP_TIER_ORDER)},
            "recent_popularity_target_recall_by_tier": {nm: float(fr[tgt_tier == t].mean()) for t, nm in enumerate(POP_TIER_ORDER)},
        }
    summary["collaborative_retrieval_depth"] = {"model": best_id, "note": "collaborative slots only (positive-score candidates); popularity lists exclude seen items", "depths": depth}

    # ---- assemble tables
    tables: List[str] = []
    tmain = []
    for r in runs:
        m = r["ranking"]["cohorts"]["rule_b"]["metrics"]
        kd = r["ranking"]["knn_diagnostics"]["rule_b"]
        tmain.append([r["run"], r["config_id"], r.get("run_id"), *[f6(m[f"{x}_at_{k}"]) for k in K_VALUES for x in ("precision", "recall", "ndcg")], f6(m["catalog_coverage_at_10"]),
                      f6(kd["candidate_generation"]["target_recall"])])
    tables.append("## T1 Rule B results of the six configurations\n\n" + md_table(
        ["run", "config", "run_id", *[f"{x}@{k}" for k in K_VALUES for x in ("P", "R", "NDCG")], "Coverage@10", "cand.-gen. target recall"], tmain))
    refs_rows = []
    for name, label in (("random", "Random"), ("historical_popularity", "Historical Popularity"), ("recent_popularity", "Recent Popularity"), ("preferred_implicit_als", "Preferred Implicit ALS")):
        m = refs[name]["cohorts"]["rule_b"]["metrics"]
        refs_rows.append([label, refs["run_ids"][name], *[f6(m[f"{x}_at_{k}"]) for k in K_VALUES for x in ("precision", "recall", "ndcg")], f6(m["catalog_coverage_at_10"])])
    tables.append("## T2 Canonical references (Rule B)\n\n" + md_table(["model", "run_id", *[f"{x}@{k}" for k in K_VALUES for x in ("P", "R", "NDCG")], "Coverage@10"], refs_rows))
    cmp_rows = []
    for r in runs:
        v = r["ranking"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"]
        cmp_rows.append([r["config_id"], f6(v)] + [f"{v - ref_nd[n]:+.6f} ({100 * (v / ref_nd[n] - 1):+.1f}%)" for n in ("recent_popularity", "historical_popularity", "preferred_implicit_als")])
    tables.append("## T3 NDCG@10 vs canonical references (Rule B)\n\n" + md_table(["config", "NDCG@10", "vs Recent Pop", "vs Historical Pop", "vs ALS"], cmp_rows))

    def seg_of(res: Dict[str, Any]) -> Dict[str, float]:
        return {b: res["user_activity_segments"][b]["metrics"]["ndcg_at_10"] for b in ACTIVITY_BINS}

    rb = lambda cid: by_id[cid]["ranking"]["cohorts"]["rule_b"]  # noqa: E731
    seg_models = [(best_id, rb(best_id)), (aid, rb(aid))] if best_id != aid else [(best_id, rb(best_id))]
    seg_models += [("preferred_implicit_als", refs["preferred_implicit_als"]["cohorts"]["rule_b"]), ("recent_popularity", refs["recent_popularity"]["cohorts"]["rule_b"]),
                   ("historical_popularity", refs["historical_popularity"]["cohorts"]["rule_b"]), (best_id + " [shuffled history]", sh_res)]
    seg_rows = [[m, *[f6(seg_of(res)[b]) for b in ACTIVITY_BINS]] for m, res in seg_models]
    tables.append("## T4 NDCG@10 by activity segment (Rule B; total historical count)\n\n" + md_table(["model", *ACTIVITY_BINS], seg_rows) +
                  "\nUsers per segment: " + ", ".join(f"{b}: {rb(best_id)['user_activity_segments'][b]['num_users']}" for b in ACTIVITY_BINS) + "\n")
    tier_rows = []
    for m, res in seg_models:
        t = res["item_popularity_tiers"]["tiers"]
        tier_rows.append([m, *[f"{t[n]['target_level_recall']:.4f} / {t[n]['recommended_slot_share']:.3f}" for n in POP_TIER_ORDER]])
    tt = rb(best_id)["item_popularity_tiers"]["tiers"]
    tables.append("## T5 Head / mid-tail / tail: target recall@10 / slot share@10 (Rule B)\n\n" + md_table(["model", *POP_TIER_ORDER], tier_rows) +
                  "\nRelevant targets: " + ", ".join(f"{n}: {tt[n]['relevant_targets']}" for n in POP_TIER_ORDER) + "; catalog items: " + ", ".join(f"{n}: {tt[n]['catalog_items']}" for n in POP_TIER_ORDER) + "\n")
    sup = rb(best_id)["support"]
    tables.append(f"## T6 Cohort support\n\nRule B: {sup['num_users']} users, {sup['total_relevant_targets']} relevant targets, catalog {sup['catalog_size']}. Rule A: {by_id[best_id]['ranking']['cohorts']['rule_a']['support']}. Cold users (5,261) evaluated once via the verified Historical Popularity equivalence.\n")
    d_rows = []
    for r in runs:
        kd = r["ranking"]["knn_diagnostics"]["rule_b"]
        c = kd["candidate_generation"]
        d_rows.append([r["config_id"], f"{kd['positive_score_candidates_per_user']['p05']:.0f}/{kd['positive_score_candidates_per_user']['p50']:.0f}/{kd['positive_score_candidates_per_user']['p95']:.0f}",
                       pct(kd["fraction_users_without_collaborative_candidates"], 3), *[pct(kd["fraction_users_with_fewer_than_k_candidates"][str(k)], 3) for k in K_VALUES],
                       *[pct(kd["slots"][str(k)]["collaborative_slot_share"], 3) for k in K_VALUES],
                       pct(c["target_recall"]), pct(c["fraction_users_with_at_least_one_relevant_candidate"]), pct(kd["retrieved_targets"]["10"]["collaborative_share"], 2)])
    tables.append("## T7 Candidate generation and fallback (Rule B)\n\n" + md_table(
        ["config", "candidates/user p05/p50/p95", "no candidates", "<5", "<10", "<20", "collab slots@5", "@10", "@20", "cand.-gen. target recall", "users >=1 relevant cand.", "share of hits@10 from collab slots"], d_rows))
    slot_rows = []
    for r in runs:
        kd = r["ranking"]["knn_diagnostics"]["rule_b"]
        for k in K_VALUES:
            s, g = kd["slots"][str(k)], kd["retrieved_targets"][str(k)]
            slot_rows.append([r["config_id"], k, s["total_slots"], s["collaborative_slots"], s["fallback_shortfall_slots"], s["fallback_no_positive_history_slots"], s["padding_slots"], g["total"], g["from_collaborative_slots"], g["from_shortfall_fallback_slots"], g["from_no_history_fallback_slots"]])
    tables.append("## T8 Slots and retrieved targets by source (Rule B)\n\n" + md_table(
        ["config", "K", "slots", "collaborative", "shortfall fallback", "no-history fallback", "padding", "hits", "hits collab", "hits shortfall", "hits no-history"], slot_rows))
    kdb = by_id[best_id]["ranking"]["knn_diagnostics"]["rule_b"]
    tables.append(f"## T9 Candidate generation by activity segment / item tier ({best_id}, Rule B)\n\n" + md_table(
        ["segment", "users", "cand.-gen. target recall", "no candidates", "<10 candidates", "mean candidates", "top-10 fallback slot share"],
        [[b, v["num_users"], pct(v["candidate_generation_target_recall"]), pct(v["fraction_users_without_collaborative_candidates"], 3), pct(v["fraction_users_with_fewer_than_10_candidates"], 3), f"{v['mean_positive_score_candidates']:.0f}", pct(v["top10_fallback_slot_share"], 3)] for b, v in kdb["by_activity_segment"].items()]) +
        "\n" + md_table(["tier", "targets", "targets in candidate set", "cand.-gen. target recall", "top-10 collab slots", "top-10 fallback slots"],
                        [[n, v["targets"], v["targets_in_candidate_set"], pct(v["candidate_generation_target_recall"]), v["top10_collaborative_slots"] if "top10_collaborative_slots" in v else v["top10_slots_collaborative"], v["top10_slots_fallback"]] for n, v in kdb["by_item_tier"].items()]))
    g_rows = []
    for gid in (r["config_id"] for r in runs if hl_of[r["config_id"]] is None):
        g = sa["graphs"][gid]
        g_rows.append([gid, g["nnz"], g["items_with_at_least_one_neighbor"], g["items_at_neighbor_cap"], f"{g['neighbor_count_distribution']['p50']:.0f}",
                       f"{g['retained_edge_support_distribution']['p50']:.0f}/{g['retained_edge_support_distribution']['p95']:.0f}/{g['retained_edge_support_distribution']['max']:.0f}", pct(g["retained_edge_support_share_eq1"]), pct(g["asymmetric_edge_share"]),
                       f"{g['sparsity_density_over_all_cells']:.2e}", f"{g['in_memory_bytes'] / 1e6:.1f} MB", f"{g['dense_equivalent_bytes_float64'] / 1e9:.1f} GB"])
    co = sa["cooccurrence"]
    tables.append("## T10 Neighbour graphs\n\n" + md_table(["graph", "stored edges", "items with >=1 neighbour", "items at cap", "median neighbours", "support p50/p95/max of retained edges", "edges with support 1", "edges without reverse edge", "density", "in-memory", "dense equivalent"], g_rows) +
                  f"\nCo-occurrence C=X^T X: {co['nnz_off_diagonal_actual']} off-diagonal non-zeros, support p50/p95/p99/max = {co['off_diagonal_support_distribution']['p50']:.0f}/{co['off_diagonal_support_distribution']['p95']:.0f}/{co['off_diagonal_support_distribution']['p99']:.0f}/{co['max_off_diagonal_support']}; {pct(co['off_diagonal_support_share_eq1'])} of off-diagonal pairs have support 1; items with positives: {co['items_with_positives']} of 61195; CSR memory {co['memory_bytes_csr'] / 1e6:.0f} MB; dense float64 would need {co['dense_item_item_bytes_float64'] / 1e9:.1f} GB.\n")
    t_rows = []
    for cid, v in temporal.items():
        p = v["paired_vs_anchor"]
        t_rows.append([cid, f6(rb(cid)['metrics']['ndcg_at_10']), f"{p['mean_diff']:+.6f}", pct(p["frac_orig_better"]), pct(p["frac_shuffled_better"]), pct(p["frac_tied"]), f"{v['coverage_at_10']:.4f} (anchor {v['coverage_at_10_anchor']:.4f})", f"{v['mean_shared_items_in_top10_with_anchor']:.2f}", pct(v["users_with_identical_top10"])])
    tables.append("## T11 Temporal variants vs the exact anchor (Rule B)\n\n" + md_table(["config", "NDCG@10", "mean per-user diff vs anchor", "users better", "users worse", "tied", "Coverage@10", "shared top-10 items with anchor", "identical top-10"], t_rows))
    for cid, v in temporal.items():
        tables.append(f"### {cid} vs anchor: by activity segment\n\n" + md_table(["segment", "users", "anchor", cid, "diff", "better", "worse"], [[b, x["num_users"], f6(x["mean_b"]), f6(x["mean_a"]), f"{x['mean_diff']:+.6f}", pct(x["frac_a_better"]), pct(x["frac_b_better"])] for b, x in v["by_activity_segment"].items()]) +
                      "\nby recency of the user's last historical positive (descriptive):\n\n" + md_table(["recency", "users", "anchor", cid, "diff", "better", "worse"], [[b, x["num_users"], f6(x["mean_ndcg_anchor"]), f6(x["mean_ndcg_temporal"]), f"{x['mean_diff']:+.6f}", pct(x["frac_better"]), pct(x["frac_worse"])] for b, x in v["by_recency_of_last_positive"].items()]) +
                      "\ntop-10 target hits by item tier:\n\n" + md_table(["tier", "targets", "anchor hits", "temporal hits", "gained", "lost"], [[n, x["targets"], x["anchor_hits"], x["temporal_hits"], x["gained"], x["lost"]] for n, x in v["target_hits_top10"]["by_tier"].items()]))
    b_rows = [[n, f"{v['observed_mean_diff']:+.6f}", f"[{v['ci95_low']:+.6f}, {v['ci95_high']:+.6f}]", f"{v['boot_se']:.6f}", pct(v["paired_summary"]["frac_orig_better"]), pct(v["paired_summary"]["frac_shuffled_better"]), pct(v["paired_summary"]["frac_tied"])] for n, v in boot.items()]
    tables.append(f"## T12 Paired bootstrap ({BOOT_N} replicates, seed {BOOT_SEED}; exploratory, post-selection, Rule B)\n\n" + md_table(["comparison", "mean per-user NDCG@10 diff", "95% percentile CI", "bootstrap SE", "first better", "second better", "tied"], b_rows))
    s = shuffle_out
    sh_rows = [[x, f6(s["metrics_original"][x]), f6(s["metrics_shuffled"][x])] for x in ("precision_at_10", "recall_at_10", "ndcg_at_5", "ndcg_at_10", "ndcg_at_20", "catalog_coverage_at_10")]
    tables.append("## T13 Shuffled-history control (best model; Rule B; seed 42)\n\n" + md_table(["metric", "original", "shuffled"], sh_rows) +
                  "\n" + md_table(["quantity", "original", "shuffled"], [
                      ["candidate-generation target recall", pct(s["candidate_generation_original"]["target_recall"]), pct(s["candidate_generation_shuffled"]["target_recall"])],
                      ["users with >=1 relevant candidate", pct(s["candidate_generation_original"]["fraction_users_with_at_least_one_relevant_candidate"]), pct(s["candidate_generation_shuffled"]["fraction_users_with_at_least_one_relevant_candidate"])],
                      ["median positive-score candidates/user", f"{s['positive_score_candidates_original']['p50']:.0f}", f"{s['positive_score_candidates_shuffled']['p50']:.0f}"],
                      ["users with <10 candidates (fallback)", pct(s["fallback_users_original"]["10"], 3), pct(s["fallback_users_shuffled"]["10"], 3)],
                      ["collaborative slot share @10", pct(s["slots_original"]["10"]["collaborative_slot_share"], 3), pct(s["slots_shuffled"]["10"]["collaborative_slot_share"], 3)],
                      ["hits@10 total / from collaborative slots", f"{s['retrieved_targets_original']['10']['total']} / {s['retrieved_targets_original']['10']['from_collaborative_slots']}", f"{s['retrieved_targets_shuffled']['10']['total']} / {s['retrieved_targets_shuffled']['10']['from_collaborative_slots']}"],
                      ["mean shared items in top-10, original vs shuffled", f"{s['top10_overlap_original_vs_shuffled']['mean_top10_shared_items']:.2f}", ""]]) +
                  "\n" + md_table(["segment", "original NDCG@10", "shuffled NDCG@10", "mean diff", "original better", "shuffled better", "cand.-gen. recall orig", "shuffled"],
                                  [[b, f6(v["mean_a"]), f6(v["mean_b"]), f"{v['mean_diff']:+.6f}", pct(v["frac_a_better"]), pct(v["frac_b_better"]), pct(s["by_activity_segment_candidate_generation_original"][b]["candidate_generation_target_recall"]), pct(s["by_activity_segment_candidate_generation_shuffled"][b]["candidate_generation_target_recall"])] for b, v in s["per_user_by_activity_segment"].items()]) +
                  "\n" + md_table(["tier", "target recall@10 original", "shuffled", "cand.-gen. recall original", "shuffled"],
                                  [[n, f"{s['tiers_original']['tiers'][n]['target_level_recall']:.4f}", f"{s['tiers_shuffled']['tiers'][n]['target_level_recall']:.4f}", pct(s["by_item_tier_candidate_generation_original"][n]["candidate_generation_target_recall"]), pct(s["by_item_tier_candidate_generation_shuffled"][n]["candidate_generation_target_recall"])] for n in POP_TIER_ORDER]))
    c_rows = []
    for other, label in (("recent_pop", "Recent Popularity"), ("als", "Preferred ALS")):
        c = comp[f"knn_vs_{other}"]
        c_rows.append([label, int(comp["hits"][other]), c["both"], c["knn_only"], c["other_only"], c["union_hits"], f"{c['union_recall']:.4f}", pct(c["users_knn_better_ndcg"]), pct(c["users_other_better_ndcg"]), pct(c["users_tied_ndcg"]), f"{c['mean_shared_items_in_top10']:.2f}",
                       ", ".join(f"{n}:{v}" for n, v in c["knn_only_by_tier"].items()), ", ".join(f"{n}:{v}" for n, v in c["other_only_by_tier"].items())])
    tables.append(f"## T14 Complementarity at K=10 (Rule B, {T} targets; best ItemKNN hits {comp['hits']['knn']}, recall@10 {comp['recall_at_10_target_level']['knn']:.4f})\n\n" + md_table(
        ["other model", "other hits", "both", "ItemKNN only", "other only", "union hits", "union recall@10", "ItemKNN better (user NDCG)", "other better", "tied", "shared top-10 items", "ItemKNN-only hits by tier", "other-only hits by tier"], c_rows) + f"\nUnion recall@10 of ItemKNN, Recent Popularity and ALS: {comp['union_all_three_recall']:.4f}.\n")
    dr_rows = []
    for n in DEPTHS:
        d = depth[str(n)]
        dr_rows.append([n, f"{d['collaborative_only']['target_recall']:.4f}", f"{d['recent_popularity']['target_recall']:.4f}", f"{d['historical_popularity']['target_recall']:.4f}", f"{d['union_collaborative_recent_popularity']['target_recall']:.4f}",
                        pct(d["collaborative_only"]["users_with_hit"]), pct(d["recent_popularity"]["users_with_hit"]), f"{d['collaborative_only']['mean_list_length']:.1f}"])
    tables.append("## T15 Collaborative-only retrieval depth vs popularity (Rule B, target-level recall@N, no fallback)\n\n" + md_table(["N", "ItemKNN collaborative", "Recent Pop", "Historical Pop", "union ItemKNN+Recent", "users with hit ItemKNN", "users with hit Recent", "mean collaborative list length"], dr_rows))

    # ---- plots
    colors = {"knn": "#2b6cb0", "als": "#dd6b20", "rp": "#2f855a", "hp": "#718096", "shuf": "#a0aec0"}
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = [r["config_id"] for r in runs] + ["Hist. Pop", "ALS (pref.)", "Recent Pop"]
    vals = [stored_ndcg[r["config_id"]] for r in runs] + [ref_nd["historical_popularity"], ref_nd["preferred_implicit_als"], ref_nd["recent_popularity"]]
    cols = [colors["knn"] if r["config_id"] != best_id else "#1a365d" for r in runs] + [colors["hp"], colors["als"], colors["rp"]]
    ax.bar(range(len(vals)), vals, color=cols)
    ax.set_xticks(range(len(vals)), labels, rotation=35, ha="right", fontsize=8)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=7)
    ax.set_ylabel("Rule B NDCG@10 (Validation)")
    ax.set_title("ItemKNN configurations vs canonical baselines (best ItemKNN dark)")
    fig.tight_layout()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    _refuse_overwrite(PLOTS_DIR / "m2a3_ndcg10_configs.png", kind="figure")
    fig.savefig(PLOTS_DIR / "m2a3_ndcg10_configs.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for gamma, mk in ((0.0, "o--"), (10.0, "s-")):
        pts = sorted((r["max_neighbors"], r) for r in runs if hl_of[r["config_id"]] is None and r["shrinkage"] == gamma)
        axes[0].plot([p[0] for p in pts], [p[1]["ranking"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"] for p in pts], mk, label=f"gamma={gamma:g}")
        axes[1].plot([p[0] for p in pts], [100 * p[1]["ranking"]["knn_diagnostics"]["rule_b"]["candidate_generation"]["target_recall"] for p in pts], mk, label=f"gamma={gamma:g}")
    axes[0].axhline(ref_nd["preferred_implicit_als"], color=colors["als"], lw=1, label="ALS")
    axes[0].set_ylabel("Rule B NDCG@10"); axes[1].set_ylabel("candidate-generation target recall (%)")
    for a in axes:
        a.set_xlabel("neighbours kept per item (L)"); a.set_xticks([50, 200]); a.legend(fontsize=8)
    fig.suptitle("Shrinkage and neighbourhood size (conventional ItemKNN)", fontsize=10)
    fig.tight_layout()
    _refuse_overwrite(PLOTS_DIR / "m2a3_shrinkage_neighbourhood.png", kind="figure")
    fig.savefig(PLOTS_DIR / "m2a3_shrinkage_neighbourhood.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    series = [(best_id, rb(best_id), "#1a365d")]
    if aid != best_id:
        series.append((aid + " (anchor)", rb(aid), colors["knn"]))
    series += [("ALS (pref.)", refs["preferred_implicit_als"]["cohorts"]["rule_b"], colors["als"]), ("Recent Pop", refs["recent_popularity"]["cohorts"]["rule_b"], colors["rp"]), ("Hist. Pop", refs["historical_popularity"]["cohorts"]["rule_b"], colors["hp"])]
    w = 0.8 / len(series)
    for i, (nm, res, c) in enumerate(series):
        ax.bar(np.arange(len(ACTIVITY_BINS)) + i * w, [seg_of(res)[b] for b in ACTIVITY_BINS], w, label=nm, color=c)
    ax.set_xticks(np.arange(len(ACTIVITY_BINS)) + 0.4 - w / 2, ACTIVITY_BINS)
    ax.set_xlabel("total historical interaction count"); ax.set_ylabel("NDCG@10"); ax.legend(fontsize=7)
    ax.set_title("NDCG@10 by user activity segment (Rule B)")
    fig.tight_layout()
    _refuse_overwrite(PLOTS_DIR / "m2a3_segments.png", kind="figure")
    fig.savefig(PLOTS_DIR / "m2a3_segments.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1.2, 1]})
    x = np.arange(len(ACTIVITY_BINS))
    axes[0].bar(x - 0.2, [s["segments_original"][b]["metrics"]["ndcg_at_10"] for b in ACTIVITY_BINS], 0.4, label="original history", color="#1a365d")
    axes[0].bar(x + 0.2, [s["segments_shuffled"][b]["metrics"]["ndcg_at_10"] for b in ACTIVITY_BINS], 0.4, label="shuffled history", color=colors["shuf"])
    axes[0].set_xticks(x, ACTIVITY_BINS); axes[0].set_ylabel("NDCG@10"); axes[0].legend(fontsize=8); axes[0].set_title("Personalization control", fontsize=9)
    names = [n for n in boot if not n.startswith("supplementary_anchor")]
    for i, n in enumerate(names):
        v = boot[n]
        axes[1].errorbar(v["observed_mean_diff"], i, xerr=[[v["observed_mean_diff"] - v["ci95_low"]], [v["ci95_high"] - v["observed_mean_diff"]]], fmt="o", color="#2b6cb0", capsize=3)
    axes[1].axvline(0, color="k", lw=0.8)
    axes[1].set_yticks(range(len(names)), [n.replace("supplementary_", "").replace("_", " ").replace("itemknn ", "") for n in names], fontsize=6)
    axes[1].set_xlabel("mean per-user NDCG@10 difference (95% bootstrap CI)"); axes[1].set_title("Paired bootstrap (exploratory)", fontsize=9)
    fig.tight_layout()
    _refuse_overwrite(PLOTS_DIR / "m2a3_personalization_bootstrap.png", kind="figure")
    fig.savefig(PLOTS_DIR / "m2a3_personalization_bootstrap.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for key, lab, c, ls in (("collaborative_only", "ItemKNN collaborative only", "#1a365d", "-"), ("recent_popularity", "Recent Pop", colors["rp"], "-"), ("historical_popularity", "Hist. Pop", colors["hp"], "-"), ("union_collaborative_recent_popularity", "union ItemKNN + Recent Pop", "#805ad5", "--")):
        ax.plot(DEPTHS, [depth[str(n)][key]["target_recall"] for n in DEPTHS], "o" + ls, label=lab, color=c)
    ax.set_xscale("log"); ax.set_xticks(DEPTHS, [str(n) for n in DEPTHS]); ax.set_xlabel("list depth N (unseen items, no fallback)"); ax.set_ylabel("target-level recall@N")
    ax.legend(fontsize=8); ax.set_title("Retrieval depth (Rule B)", fontsize=10)
    fig.tight_layout()
    _refuse_overwrite(PLOTS_DIR / "m2a3_retrieval_depth.png", kind="figure")
    fig.savefig(PLOTS_DIR / "m2a3_retrieval_depth.png", dpi=140)
    plt.close(fig)

    summary["peak_rss_bytes_end"] = peak_rss_bytes()
    summary["timings_sec"]["analysis_total"] = time.perf_counter() - t_start
    write_text_once(TABLES_DIR / "m2a3_tables.md", "\n".join(tables))
    write_json_once(RESULTS / "summary.json", summary)
    print(json.dumps({"best": best_id, "bootstrap": {k: (v["observed_mean_diff"], v["ci95_low"], v["ci95_high"]) for k, v in boot.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
