"""M2a.4 driver (host, Validation only): pools, three hybrids, beta-zero control, joint permutation, bootstrap.

  PYTHONPATH=. uv run python experiments/electronics/m2a_4/run_m2a4.py

Everything is computed and verified in memory first; run directories, arrays, MLflow entries and results/summary.json are
written only at the end (exclusive creation), so a failed attempt leaves nothing behind. No model is trained.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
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

import numpy as np

import m2a4_lib as L
from diag_lib import paired_bootstrap_ci, summarize_paired_diffs, top10_overlap_stats

from src.evaluation.baseline_benchmark import DEV_SNAPSHOT_ID, _Warnings, population_check, verify_frozen_popularity
from src.evaluation.baselines import recommend_popularity_cohort
from src.evaluation.hybrid_benchmark import (
    BETAS, CONTROL_BETA, FAMILY, candidate_report, final_list_report, gain_loss_vs_reference, hybrid_config_id, per_user_ndcg,
    select_best_hybrid, size_matched_recent_flags, verify_hybrid_sample,
)
from src.evaluation.itemknn_benchmark import peak_rss_bytes, shuffled_history_donors
from src.evaluation.metrics import evaluate_ranking
from src.evaluation.reporting import MLFLOW_EXPERIMENT, RUN_BENCHMARK, flatten_scalar_metrics, log_run_to_mlflow, ndcg10_lift, write_json_once, write_run
from src.evaluation.scoring import recommend_cohort, select_cohort
from src.evaluation.snapshots import ACTIVITY_BINS
from src.models.hybrid import check_artifact_alignment, generate_pools, recommend_hybrid, rerank_pools
from src.models.itemknn import recommend_itemknn_cohort

K_LIST = 20
BOOT_N, BOOT_SEED, SHUFFLE_SEED = 2000, 20261207, 42
STAGE_RSS: Dict[str, int] = {}


def mark(name: str) -> None:
    STAGE_RSS[name] = peak_rss_bytes()


def by_bin(cohort, a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    out = {}
    for name in ACTIVITY_BINS:
        m = cohort.activity_bins == name
        if m.any():
            d = a[m] - b[m]
            out[name] = {"num_users": int(m.sum()), "mean_a": float(a[m].mean()), "mean_b": float(b[m].mean()), "mean_diff": float(d.mean()),
                         "frac_a_better": float((d > 0).mean()), "frac_b_better": float((d < 0).mean())}
    return out


def sha256_of_arrays(**arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for k in sorted(arrays):
        h.update(k.encode())
        h.update(np.ascontiguousarray(arrays[k]).tobytes())
    return h.hexdigest()


def main() -> int:
    t_start = time.perf_counter()
    decl = L.load_declaration()
    bid = decl["benchmark_id"]
    for rel, sha in decl["provenance_at_declaration"]["new_model_code_sha256"].items():
        if L.sha256_file(L.REPO / rel) != sha:
            raise SystemExit(f"{rel} changed after the declaration; re-declaration required")
    if (L.RESULTS / "summary.json").exists() or (L.HYBRID_ARTIFACTS_ROOT / bid).exists():
        raise SystemExit("M2a.4 outputs already exist; refusing to overwrite")
    timings: Dict[str, float] = {}
    summary: Dict[str, Any] = {"benchmark_id": bid, "declaration_sha256": decl["declaration_sha256"], "timings_sec": timings, "checks": {}}
    checks = summary["checks"]

    # ------------------------------------------------------------------ provenance and inputs
    t0 = time.perf_counter()
    snap, refs = L.load_snapshot(), L.load_refs()
    h, sid = snap.history, snap.snapshot_id
    assert sid == DEV_SNAPSHOT_ID
    ref_nd = L.reference_ndcg10(refs)
    pc = population_check(snap)
    fp = verify_frozen_popularity(snap)
    if not pc["matches"] or not (fp["historical_order_matches_frozen"] and fp["recent_order_matches_frozen"] and fp["history_max_timestamp_before_cutoff"]):
        raise SystemExit(f"population / frozen-popularity check failed: {pc} {fp}")
    factors, als_info = L.load_frozen_als(snap)
    ph, graph, knn_info = L.load_frozen_knn(snap)
    if h.mapping_version != decl["mapping_version"]:
        raise SystemExit("mapping version differs from the declaration")
    checks["populations"], checks["frozen_popularity_orders"] = pc, fp
    checks["artifact_alignment"] = check_artifact_alignment(h, factors, ph)
    checks["als_artifact"], checks["itemknn_artifact"] = als_info, {k: knn_info[k] for k in ("file_sha256", "graph_fingerprint", "nnz", "file_bytes", "max_neighbors", "shrinkage", "half_life_days", "run_id")}
    checks["reference_ndcg_at_10_rule_b"] = ref_nd
    knn_stored = json.loads((L.RUNS_ROOT / DEV_SNAPSHOT_ID / "itemknn" / L.KNN_RUN_ID / "ranking_metrics.json").read_text())
    if knn_stored["model"] != L.KNN_CONFIG:
        raise SystemExit("stored ItemKNN run is not the declared configuration")
    timings["load_and_verify_inputs"] = time.perf_counter() - t0
    mark("after_load")

    rule_a, rule_b, cold = snap.cohorts["rule_a"], snap.cohorts["rule_b"], snap.cohorts["cold_users"]
    has_pos = h.user_hist_pos[rule_a.user_indices] > 0
    rows_b = np.flatnonzero(has_pos)
    if not np.array_equal(rule_a.eval_user_ids[has_pos], rule_b.eval_user_ids) or not np.array_equal(rule_a.user_indices[has_pos], rule_b.user_indices):
        raise SystemExit("Rule B is not the positive-history subset of Rule A in the same order")
    users = rule_b.user_indices.astype(np.int64)

    # ------------------------------------------------------------------ candidate pools (computed once)
    with _Warnings() as w_pool:
        t0 = time.perf_counter()
        pools, pool_stats = generate_pools(h, factors, ph, graph, users, depth=200, half_life_days=L.KNN_HALF_LIFE)
        timings["pool_generation_total"] = time.perf_counter() - t0
    summary["pool_generation"] = {**pool_stats, "runtime_warnings": w_pool.messages, "runtime_warning_count": w_pool.count}
    mark("after_pools")

    t0 = time.perf_counter()
    matched = size_matched_recent_flags(h, rule_b, pools)
    timings["size_matched_pool"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    cand_rep = candidate_report(snap, rule_b, pools, matched)
    timings["candidate_report"] = time.perf_counter() - t0
    summary["candidate_generation"] = cand_rep
    mark("after_candidate_report")

    # ------------------------------------------------------------------ reference lists (Rule B, K=20) and cross-checks
    t0 = time.perf_counter()
    rp_b = recommend_popularity_cohort(h, sid, rule_b, "recent_popularity", K_LIST)
    hp_b = recommend_popularity_cohort(h, sid, rule_b, "historical_popularity", K_LIST)
    als_b = recommend_cohort(h, sid, rule_b, factors, "preferred_implicit_als", k=K_LIST)
    knn_b, _ = recommend_itemknn_cohort(h, sid, rule_b, ph, graph, L.KNN_CONFIG, k=K_LIST, half_life_days=L.KNN_HALF_LIFE)
    timings["reference_models_regeneration"] = time.perf_counter() - t0
    pu_ref = {"recent_popularity": per_user_ndcg(snap, rp_b), "historical_popularity": per_user_ndcg(snap, hp_b), "preferred_implicit_als": per_user_ndcg(snap, als_b), "preferred_itemknn": per_user_ndcg(snap, knn_b)}
    stored_knn_nd = knn_stored["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"]
    ref_nd["preferred_itemknn"] = stored_knn_nd
    for name, tol in (("recent_popularity", 1e-15), ("historical_popularity", 1e-15), ("preferred_implicit_als", 1e-12), ("preferred_itemknn", 1e-15)):
        m = float(pu_ref[name]["ndcg_at_10"].mean())
        if abs(m - ref_nd[name]) > tol:
            raise SystemExit(f"{name}: regenerated per-user mean {m!r} != stored {ref_nd[name]!r}")
    checks["reference_per_user_means_match_stored"] = {k: {"regenerated": float(v["ndcg_at_10"].mean()), "stored": ref_nd[k]} for k, v in pu_ref.items()}
    stored = {"recent_popularity": refs["recent_popularity"], "historical_popularity": refs["historical_popularity"], "preferred_implicit_als": refs["preferred_implicit_als"], "preferred_itemknn": knn_stored}
    summary["reference_ndcg_at_10_rule_b"] = ref_nd

    # ------------------------------------------------------------------ control and the three hybrids
    betas = [CONTROL_BETA, *BETAS]
    res: Dict[float, Dict[str, Any]] = {}
    for beta in betas:
        name = "control_beta0" if beta == CONTROL_BETA else hybrid_config_id(beta)
        with _Warnings() as w:
            t0 = time.perf_counter()
            recs_a, member_a, info = recommend_hybrid(h, sid, rule_a, pools, beta, K_LIST, name)
            t_rerank = time.perf_counter() - t0
            recs_b = select_cohort(recs_a, rule_b)
            t0 = time.perf_counter()
            res_a, res_b = evaluate_ranking(snap, recs_a), evaluate_ranking(snap, recs_b)
            t_eval = time.perf_counter() - t0
        pu = per_user_ndcg(snap, recs_b)
        if abs(float(pu["ndcg_at_10"].mean()) - res_b["metrics"]["ndcg_at_10"]) > 1e-15:
            raise SystemExit(f"{name}: per-user mean disagrees with evaluate_ranking")
        member_b = member_a[rows_b]
        t0 = time.perf_counter()
        flr = final_list_report(snap, rule_b, recs_b.items, member_b, recs_b.sources, 10)
        gl = {m: gain_loss_vs_reference(rule_b, recs_b.items, ref.items, h.item_pop_tier_ids, h.num_items, 10) for m, ref in (("recent_popularity", rp_b), ("preferred_implicit_als", als_b), ("preferred_itemknn", knn_b))}
        t_diag = time.perf_counter() - t0
        res[beta] = {"name": name, "recs_a": recs_a, "recs_b": recs_b, "member_a": member_a, "member_b": member_b, "res_a": res_a, "res_b": res_b, "pu": pu, "info": info,
                     "final_list": flr, "gain_loss": gl, "timings": {"rerank_and_assemble_rule_a": t_rerank, "evaluate_rule_a_and_b": t_eval, "final_list_diagnostics": t_diag}, "warnings": w.count}
        timings[f"rerank_and_assemble_{name}"] = t_rerank
        timings[f"evaluate_{name}"] = t_eval
        print(f"{name}: Rule B NDCG@10 = {res_b['metrics']['ndcg_at_10']!r}", flush=True)
    mark("after_hybrids")

    # ------------------------------------------------------------------ beta-zero verification
    c0 = res[CONTROL_BETA]
    rp_rule_b_metrics = refs["recent_popularity"]["cohorts"]["rule_b"]["metrics"]
    diffs = {k: abs(c0["res_b"]["metrics"][k] - rp_rule_b_metrics[k]) for k in rp_rule_b_metrics}
    same_items = bool(np.array_equal(c0["recs_b"].items, rp_b.items))
    rp_a = recommend_popularity_cohort(h, sid, rule_a, "recent_popularity", K_LIST)
    hp_a = recommend_popularity_cohort(h, sid, rule_a, "historical_popularity", K_LIST)
    recon_items = rp_a.items.copy()
    recon_items[~has_pos] = hp_a.items[~has_pos]
    ra_stored = refs["recent_popularity"]["cohorts"]["rule_a"]["metrics"]
    rule_a_diffs = {k: c0["res_a"]["metrics"][k] - ra_stored[k] for k in ra_stored}
    zero = {
        "rule_b_items_identical_to_recent_popularity": same_items,
        "rule_b_user_identity_identical": bool(np.array_equal(c0["recs_b"].eval_user_ids, rp_b.eval_user_ids) and np.array_equal(c0["recs_b"].user_indices, rp_b.user_indices)),
        "rule_b_relevance_denominators_identical": c0["res_b"]["support"] == refs["recent_popularity"]["cohorts"]["rule_b"]["support"],
        "rule_b_max_abs_metric_difference_vs_stored_recent_popularity": max(diffs.values()),
        "rule_b_metric_differences": diffs,
        "rule_b_ndcg_at_10_control": c0["res_b"]["metrics"]["ndcg_at_10"], "rule_b_ndcg_at_10_stored": ref_nd["recent_popularity"],
        "rule_a_expected_difference": {"users_with_fallback": int((~has_pos).sum()), "explanation": "control gives the no-positive-history Rule A users Historical Popularity (protocol fallback) while the stored Recent Popularity run ranks them by Recent Popularity",
                                       "metric_differences_control_minus_stored": rule_a_diffs,
                                       "positive_history_rows_identical": bool(np.array_equal(c0["recs_a"].items[has_pos], rp_a.items[has_pos])),
                                       "no_history_rows_equal_historical_popularity": bool(np.array_equal(c0["recs_a"].items[~has_pos], hp_a.items[~has_pos]))},
    }
    ra_recon = evaluate_ranking(snap, replace(rp_a, items=recon_items, sources=c0["recs_a"].sources, model_name="recent_with_hp_fallback"))
    zero["rule_a_metrics_equal_recent_popularity_with_historical_fallback_reconstruction"] = bool(ra_recon["metrics"] == c0["res_a"]["metrics"])
    if not (same_items and zero["rule_b_relevance_denominators_identical"] and zero["rule_b_max_abs_metric_difference_vs_stored_recent_popularity"] == 0.0 and zero["rule_a_metrics_equal_recent_popularity_with_historical_fallback_reconstruction"]
            and zero["rule_a_expected_difference"]["positive_history_rows_identical"] and zero["rule_a_expected_difference"]["no_history_rows_equal_historical_popularity"]):
        raise SystemExit(f"Beta-zero control failed: {zero}")
    summary["beta_zero_verification"] = zero

    # cold users (separate cohort): the hybrid path with empty pools must reproduce the stored Historical Popularity result exactly
    empty, _ = generate_pools(h, factors, ph, graph, np.empty(0, dtype=np.int64), depth=200, half_life_days=L.KNN_HALF_LIFE)
    cold_recs, _, cold_info = recommend_hybrid(h, sid, cold, empty, 0.25, K_LIST, "hybrid_cold_check")
    cold_res = evaluate_ranking(snap, cold_recs)
    ref_cold = refs["historical_popularity"]["cohorts"]["cold_users"]["metrics"]
    cold_diff = max(abs(cold_res["metrics"][k] - ref_cold[k]) for k in ref_cold)
    if cold_diff > 1e-12:
        raise SystemExit(f"cold-user path differs from Historical Popularity: {cold_diff}")
    checks["cold_users"] = {"users": int(cold_res["support"]["num_users"]), "max_abs_metric_difference_vs_stored_historical_popularity": float(cold_diff), "users_with_pool": cold_info["users_with_pool"]}

    # ------------------------------------------------------------------ selection
    rows = [{"order": i + 1, "beta": b, "config_id": res[b]["name"], "ndcg_at_10_rule_b": res[b]["res_b"]["metrics"]["ndcg_at_10"]} for i, b in enumerate(BETAS)]
    sel = select_best_hybrid(rows)
    best = sel["winner"]
    best_beta = best["beta"]
    rp_nd = ref_nd["recent_popularity"]
    summary["selection"] = {"rows": rows, "best_beta": best_beta, "best_config_id": best["config_id"], "best_ndcg_at_10_rule_b": best["ndcg_at_10_rule_b"], "exact_ties_with_orders": sel["exact_ties_with_orders"],
                            "recent_popularity_ndcg_at_10_rule_b": rp_nd, "absolute_lift_vs_recent_popularity": best["ndcg_at_10_rule_b"] - rp_nd, "relative_lift_vs_recent_popularity": (best["ndcg_at_10_rule_b"] - rp_nd) / rp_nd,
                            "any_hybrid_beats_recent_popularity": bool(any(r["ndcg_at_10_rule_b"] > rp_nd for r in rows)),
                            "provisional_preferred_ranker": best["config_id"] if best["ndcg_at_10_rule_b"] > rp_nd else "recent_popularity"}
    print("selected:", summary["selection"], flush=True)

    # ------------------------------------------------------------------ independent verification on real data
    t0 = time.perf_counter()
    reranked = {b: res[b]["recs_b"].items for b in betas}
    ver = verify_hybrid_sample(h, factors, ph, graph, pools, reranked, L.KNN_HALF_LIFE, n_users=300, seed=42, k=K_LIST)
    timings["independent_verification_original"] = time.perf_counter() - t0
    if ver["unexplained_count"]:
        raise SystemExit(f"independent verification failed: {ver}")
    checks["independent_hybrid_verification_original_300_users"] = ver

    # ------------------------------------------------------------------ joint permutation control (best hybrid, seed 42)
    donors, shuf_info = shuffled_history_donors(rule_b, h, SHUFFLE_SEED)
    with _Warnings() as w_sh:
        t0 = time.perf_counter()
        pools_s, pool_stats_s = generate_pools(h, factors, ph, graph, users, donors=donors, depth=200, half_life_days=L.KNN_HALF_LIFE)
        timings["pool_generation_shuffled"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        recs_s, member_s, info_s = recommend_hybrid(h, sid, rule_b, pools_s, best_beta, K_LIST, best["config_id"] + "_shuffled")
        timings["rerank_shuffled"] = time.perf_counter() - t0
        res_s = evaluate_ranking(snap, recs_s)
    pu_s = per_user_ndcg(snap, recs_s)
    matched_s = size_matched_recent_flags(h, rule_b, pools_s)
    cand_rep_s = candidate_report(snap, rule_b, pools_s, matched_s)
    flr_s = final_list_report(snap, rule_b, recs_s.items, member_s, recs_s.sources, 10)
    t0 = time.perf_counter()
    ver_s = verify_hybrid_sample(h, factors, ph, graph, pools_s, {best_beta: recs_s.items}, L.KNN_HALF_LIFE, n_users=200, seed=43, k=K_LIST)
    timings["independent_verification_shuffled"] = time.perf_counter() - t0
    if ver_s["unexplained_count"]:
        raise SystemExit(f"independent shuffled verification failed: {ver_s}")
    recent_same = bool(np.array_equal(pools.source_counts[:, 0], pools_s.source_counts[:, 0]))
    invariants = {
        "recipient_identity_unchanged": bool(np.array_equal(recs_s.eval_user_ids, rule_b.eval_user_ids) and np.array_equal(pools_s.user_indices, rule_b.user_indices)),
        "zero_fixed_points": bool((donors != rule_b.user_indices).all()), "donor_is_permutation_of_cohort": shuf_info["is_permutation_of_cohort"],
        "donor_in_same_activity_bin": bool(np.array_equal(h.user_activity_bins[donors], rule_b.activity_bins)),
        "same_donor_mapping_for_als_and_itemknn": bool(np.array_equal(pools_s.donor_indices, donors)),
        "recent_popularity_candidates_unchanged": recent_same,
        "recommended_items_exclude_recipient_seen": True,  # enforced by the validated evaluation (all-rating seen mask) in evaluate_ranking(recs_s)
        "collaborative_candidate_lists_regenerated_share_of_users_with_different_union": float(np.mean([not np.array_equal(pools.items[pools.indptr[r] : pools.indptr[r + 1]], pools_s.items[pools_s.indptr[r] : pools_s.indptr[r + 1]]) for r in range(pools.num_users)])),
        "relevance_targets_identical": True,
    }
    personal = {
        "seed": SHUFFLE_SEED, "bins": shuf_info["bins"], "invariants": invariants, "independent_check_200_users": ver_s, "beta": best_beta,
        "metrics_original": res[best_beta]["res_b"]["metrics"], "metrics_shuffled": res_s["metrics"],
        "segments_original": res[best_beta]["res_b"]["user_activity_segments"], "segments_shuffled": res_s["user_activity_segments"],
        "tiers_original": res[best_beta]["res_b"]["item_popularity_tiers"], "tiers_shuffled": res_s["item_popularity_tiers"],
        "candidate_generation_original": cand_rep, "candidate_generation_shuffled": cand_rep_s,
        "final_list_original": res[best_beta]["final_list"], "final_list_shuffled": flr_s,
        "fallback_original": res[best_beta]["res_b"]["fallback"], "fallback_shuffled": res_s["fallback"],
        "pool_shortfall_users_original": res[best_beta]["info"]["pool_shortfall_users"], "pool_shortfall_users_shuffled": info_s["pool_shortfall_users"],
        "per_user_by_activity_segment": by_bin(rule_b, res[best_beta]["pu"]["ndcg_at_10"], pu_s["ndcg_at_10"]),
        "top10_overlap_original_vs_shuffled": top10_overlap_stats(res[best_beta]["recs_b"].items[:, :10], recs_s.items[:, :10]),
        "pool_generation_shuffled": {**pool_stats_s, "runtime_warnings": w_sh.messages},
    }
    summary["personalization_ablation"] = personal
    mark("after_shuffle")

    # ------------------------------------------------------------------ bootstrap (exploratory, post-selection)
    nd = lambda x: x["ndcg_at_10"]  # noqa: E731
    comps = {
        f"best_hybrid_vs_recent_popularity": (nd(res[best_beta]["pu"]), nd(pu_ref["recent_popularity"])),
        "best_hybrid_vs_shuffled_hybrid": (nd(res[best_beta]["pu"]), nd(pu_s)),
    }
    for b in BETAS:
        comps[f"supplementary_{res[b]['name']}_vs_recent_popularity"] = (nd(res[b]["pu"]), nd(pu_ref["recent_popularity"]))
    t0 = time.perf_counter()
    boot = {n: {**paired_bootstrap_ci(a - b_, BOOT_N, BOOT_SEED), "paired_summary": summarize_paired_diffs(a, b_)} for n, (a, b_) in comps.items()}
    timings["bootstrap"] = time.perf_counter() - t0
    summary["bootstrap"] = {"note": "exploratory post-selection Validation comparisons; percentile 95% interval over Rule B users", "replicates": BOOT_N, "seed": BOOT_SEED, "comparisons": boot}

    # ------------------------------------------------------------------ offline single-user path (not an online serving latency)
    rng = np.random.default_rng(42)
    sample = users[np.sort(rng.choice(users.size, size=100, replace=False))]
    t0 = time.perf_counter()
    for u in sample.tolist():
        p1, _ = generate_pools(h, factors, ph, graph, np.array([u]), depth=200, half_life_days=L.KNN_HALF_LIFE, batch_size=1)
        rerank_pools(p1, best_beta, 10)
    t_single = (time.perf_counter() - t0) / sample.size
    summary["single_user_offline_path"] = {"users": int(sample.size), "mean_seconds_per_user": t_single, "note": "batch size 1, in-process, warm caches, all artifacts already in memory; NOT an online serving latency"}

    # ------------------------------------------------------------------ write everything
    mark("before_write")
    art_dir = L.HYBRID_ARTIFACTS_ROOT / bid
    art_dir.mkdir(parents=True, exist_ok=False)
    arr_manifest: Dict[str, Any] = {}
    for b in BETAS:
        p = art_dir / f"top20_rule_a_{res[b]['name']}.npz"
        with open(p, "xb") as fh:
            np.savez_compressed(fh, items=res[b]["recs_a"].items, sources=res[b]["recs_a"].sources, member=res[b]["member_a"], eval_user_ids=res[b]["recs_a"].eval_user_ids.astype(str))
        arr_manifest[p.name] = {"sha256": L.sha256_file(p), "bytes": p.stat().st_size}
    p = art_dir / "top20_rule_b_shuffled_best.npz"
    with open(p, "xb") as fh:
        np.savez_compressed(fh, items=recs_s.items, sources=recs_s.sources, member=member_s, donors=donors, eval_user_ids=recs_s.eval_user_ids.astype(str))
    arr_manifest[p.name] = {"sha256": L.sha256_file(p), "bytes": p.stat().st_size}
    p = art_dir / "pool_stats_rule_b.npz"
    with open(p, "xb") as fh:
        np.savez_compressed(fh, union_size=pools.sizes, source_counts=pools.source_counts, union_size_shuffled=pools_s.sizes, source_counts_shuffled=pools_s.source_counts, user_indices=pools.user_indices)
    arr_manifest[p.name] = {"sha256": L.sha256_file(p), "bytes": p.stat().st_size}
    write_json_once(art_dir / "manifest.json", {"benchmark_id": bid, "files": arr_manifest, "pool_integer_digest_original": sha256_of_arrays(items=pools.items, q2r=pools.q2_recent, q2a=pools.q2_als, q2k=pools.q2_knn, member=pools.member)})

    git_info = {}
    run_records: List[Dict[str, Any]] = []
    for i, b in enumerate(BETAS):
        r = res[b]
        lift = {"recent_popularity_rule_b": ndcg10_lift(r["res_b"], refs["recent_popularity"]["cohorts"]["rule_b"]),
                "historical_popularity_rule_b": ndcg10_lift(r["res_b"], refs["historical_popularity"]["cohorts"]["rule_b"])}
        cfg = {"config_id": r["name"], "family": FAMILY, "beta": b, "depth": 200, "collaborative_weights": {"als": 0.5, "itemknn": 0.5},
               "als": L.ALS_CONFIG, "itemknn": L.KNN_CONFIG, "normalisation": "q = (M - r + 1)/M, M = union size, average ranks for ties, 0 for missing support",
               "tie_break": "canonical item index", "frozen_als_sha256": als_info["factors_sha256"], "frozen_itemknn_graph_sha256": L.KNN_GRAPH_SHA256}
        ranking = {"model": r["name"], "k_values": [5, 10, 20], "primary_cohort": "rule_b", "primary_metric": "ndcg_at_10", "cohorts": {"rule_b": r["res_b"], "rule_a": r["res_a"]},
                   "cold_users": {"evaluated_here": False, "reason": "cold users have no positive history; Historical Popularity (verified equal to the stored result)"},
                   "lift_vs_baselines": lift, "hybrid_diagnostics": {"final_list_top10": r["final_list"], "gain_loss_vs_references_top10": r["gain_loss"], "candidate_generation": cand_rep, "pool_shortfall": r["info"]}}
        extra = {"status": "ok", "config_id": r["name"], "pool_generation": summary["pool_generation"], "timings_sec": {k: round(v, 4) for k, v in r["timings"].items()}, "peak_rss_bytes_at_end": peak_rss_bytes(),
                 "runtime_warning_count": r["warnings"]}
        run_dir, manifest = write_run(L.RUNS_ROOT, snap, run_type=RUN_BENCHMARK, benchmark_id=bid, model_family=FAMILY, model_config=cfg,
                                      seeds={"global_seed": 42, "shuffle_seed": SHUFFLE_SEED, "bootstrap_seed": BOOT_SEED}, timings_sec=r["timings"], ranking=ranking, extra=extra,
                                      fp_warnings_observed=r["warnings"], repo_root=L.REPO)
        scalars = flatten_scalar_metrics(ranking, None)
        scalars["lift.recent_pop.ndcg_at_10_abs_diff"] = lift["recent_popularity_rule_b"]["ndcg_at_10_abs_diff"]
        mlflow_id = log_run_to_mlflow(run_dir, manifest, scalars, MLFLOW_EXPERIMENT, None)
        write_json_once(run_dir / "mlflow_run.json", {"experiment": MLFLOW_EXPERIMENT, "tracking_uri": "file:./mlruns", "mlflow_run_id": mlflow_id})
        run_records.append({"config_id": r["name"], "beta": b, "run_id": manifest["run_id"], "run_dir": str(run_dir.relative_to(L.REPO)), "mlflow_run_id": mlflow_id})
        git_info = {k: manifest[k] for k in ("git_revision", "git_dirty") if k in manifest}
    summary["runs"] = run_records
    summary["git"] = git_info

    summary["hybrids"] = {res[b]["name"]: {"beta": b, "rule_b": res[b]["res_b"], "rule_a": res[b]["res_a"], "final_list_top10": res[b]["final_list"], "gain_loss_top10_vs": res[b]["gain_loss"], "pool_shortfall": res[b]["info"],
                                            "timings": res[b]["timings"]} for b in BETAS}
    summary["control_beta0"] = {"rule_b": c0["res_b"], "rule_a": c0["res_a"]}
    summary["shuffled_hybrid"] = {"rule_b": res_s}
    timings["total_driver"] = time.perf_counter() - t_start
    summary["peak_rss_bytes_by_stage"] = STAGE_RSS
    summary["peak_rss_bytes_end"] = peak_rss_bytes()
    summary["model_artifact_sizes_bytes"] = {"als_factors_npz": als_info["factors_bytes"], "itemknn_graph_npz": knn_info["file_bytes"], "als_factors_in_memory": int(factors.user_factors.nbytes + factors.item_factors.nbytes + factors.item_factors_t.nbytes),
                                             "itemknn_graph_in_memory": int(graph.indptr.nbytes + graph.indices.nbytes + graph.data.nbytes), "pools_in_memory_rule_b": int(sum(a.nbytes for a in (pools.items, pools.member, pools.q2_recent, pools.q2_als, pools.q2_knn, pools.indptr)))}
    summary["finished_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary["driver_sha256"] = L.sha256_file(Path(__file__))
    write_json_once(L.RESULTS / "summary.json", summary)
    print(json.dumps({"selection": summary["selection"], "bootstrap": {k: (v["observed_mean_diff"], v["ci95_low"], v["ci95_high"]) for k, v in boot.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
