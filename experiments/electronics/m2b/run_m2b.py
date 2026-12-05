"""M2b driver: frozen-model evaluation (Stage C) and its Validation replay gate.

  PYTHONPATH=. uv run python experiments/electronics/m2b/run_m2b.py --mode replay-validation   # harness gate on the DEVELOPMENT snapshot (Validation is already open); writes nothing but a result file
  PYTHONPATH=. uv run python experiments/electronics/m2b/run_m2b.py --mode log-frozen          # after Stage B2, BEFORE Test: log the frozen model set to MLflow
  PYTHONPATH=. uv run python experiments/electronics/m2b/run_m2b.py --mode final               # Stage C: Test evaluation of the frozen set (requires declaration + final artifacts)

The final evaluation computes and verifies everything in memory first and writes run directories, arrays, MLflow entries and
results/summary.json only at the end (exclusive creation). The same `evaluate_all` code path runs in the replay gate, where every
Rule A / Rule B / cold metric and every rating metric must reproduce the stored Validation runs.
"""

from __future__ import annotations

import argparse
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


from typing import Any, Dict, List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fit_final_host as FH  # noqa: E402
import m2b_lib as L  # noqa: E402

RANKING_ORDER = ["random", "historical_popularity", "recent_popularity", "als_explicit", "als_implicit", "itemknn", "hybrid"]
RATING_ORDER = ["global_mean", "user_item_bias", "als_explicit"]
ROLES = {"random": "comparison_reference", "historical_popularity": "comparison_reference_and_fallback", "recent_popularity": "preferred_ranker",
         "als_explicit": "comparative_reference_not_newly_selected", "als_implicit": "comparative_reference_not_newly_selected",
         "itemknn": "comparative_reference_not_newly_selected", "hybrid": "comparative_reference_not_newly_selected"}
RATING_ROLES = {"global_mean": "comparison_reference", "user_item_bias": "preferred_rating_predictor", "als_explicit": "comparative_reference_not_newly_selected"}
STAGE_RSS: Dict[str, int] = {}


def mark(name: str) -> None:
    STAGE_RSS[name] = L.peak_rss_bytes()


# =====================================================================================================================
# artifact bundles
# =====================================================================================================================
def load_bundle(mode: str, h: Any, sid: str, decl: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    from src.evaluation.baselines import BiasModel
    from src.evaluation.scoring import validate_factors
    from src.models.als_protocol import TRAIN_MANIFEST_FILE, load_factors
    from src.models.itemknn import load_graph, load_positive_history

    if mode == "final":
        bid = decl["benchmark_id"]
        mm_path = L.FINAL_MODELS_ROOT / L.FINAL_ID / bid / "models_manifest.json"
        stage_b = json.loads((L.RESULTS / "stage_b2_host_fit_and_verification.json").read_text())
        if L.sha256_file(mm_path) != stage_b["models_manifest_sha256"]:
            raise SystemExit("models_manifest.json differs from the one verified at the end of Stage B2")
        mm = json.loads(mm_path.read_text())
        if (mm["declaration_sha256"], mm["snapshot_id"], mm["mapping_version"]) != (decl["declaration_sha256"], L.FINAL_ID, h.mapping_version):
            raise SystemExit("models manifest does not belong to this declaration / final snapshot")
        als_dir = {cid: L.REPO / v["directory"] for cid, v in mm["als"].items()}
        als_sha = {cid: v["factors_sha256"] for cid, v in mm["als"].items()}
        tm_sha = {cid: v["train_manifest_sha256"] for cid, v in mm["als"].items()}
        graph_dir, graph_sha, graph_fp = L.REPO / mm["itemknn"]["directory"], mm["itemknn"]["file_sha256"], mm["itemknn"]["graph_fingerprint"]
        roles = {m["role"]: m["config_id"] for m in decl["frozen_model_set"]["als_fits"]}
    else:
        als_dir = {cid: L.FACTORS_ROOT / L.DEV_ID / L.M2A_BENCHMARK / cid for cid in (L.EXPLICIT_RANKING_CONFIG, L.EXPLICIT_RATING_CONFIG, L.IMPLICIT_CONFIG)}
        als_sha, tm_sha = {}, {}
        graph_dir = L.KNN_ROOT / L.DEV_ID / L.M2A3_BENCHMARK / L.KNN_GRAPH_CONFIG
        graph_sha = graph_fp = None
        roles = {"explicit_ranking": L.EXPLICIT_RANKING_CONFIG, "explicit_rating": L.EXPLICIT_RATING_CONFIG, "implicit": L.IMPLICIT_CONFIG}
    als: Dict[str, Any] = {}
    for role, cid in roles.items():
        d = als_dir[cid]
        tm = json.loads((d / TRAIN_MANIFEST_FILE).read_text())
        if tm["config"]["config_id"] != cid or tm["snapshot_id"] != sid or tm["mapping_version"] != h.mapping_version or tm.get("status") != "ok":
            raise SystemExit(f"{cid}: train manifest does not match the evaluated snapshot / configuration")
        if mode == "final" and L.sha256_file(d / TRAIN_MANIFEST_FILE) != tm_sha[cid]:
            raise SystemExit(f"{cid}: train manifest hash differs from the verified one")
        sha = tm["artifact"]["factors_sha256"]
        if mode == "final" and sha != als_sha[cid]:
            raise SystemExit(f"{cid}: factor hash differs from the manifest")
        raw = load_factors(d / tm["artifact"]["factors_file"], sha)
        als[role] = {"config_id": cid, "raw": raw, "validated": validate_factors(raw, h, sid), "train_manifest": tm, "factors_sha256": sha, "directory": str(d.relative_to(L.REPO))}
    graph = load_graph(graph_dir, h.num_items, L.KNN_L, L.KNN_GAMMA)  # file sha256 + content fingerprint
    gm = json.loads((graph_dir / "graph_manifest.json").read_text())
    if mode == "final" and (gm["file_sha256"] != graph_sha or graph.fingerprint() != graph_fp):
        raise SystemExit("graph differs from the verified final graph")
    ph = load_positive_history(h)
    if mode == "final":
        bdir = L.REPO / mm["bias"]["directory"]
        if L.sha256_file(bdir / mm["bias"]["file"]) != mm["bias"]["sha256"]:
            raise SystemExit("bias artifact hash differs from the manifest")
        z = np.load(bdir / mm["bias"]["file"], allow_pickle=False)
        if str(z["snapshot_id"]) != L.FINAL_ID or str(z["mapping_version"]) != h.mapping_version:
            raise SystemExit("bias artifact belongs to another snapshot / mapping")
        bias, mu, binfo = BiasModel(float(z["mu"]), float(z["lam"]), z["user_bias"], z["item_bias"], {}), float(z["mu"]), json.loads((bdir / "bias_manifest.json").read_text())
    else:
        mu, bias, binfo = FH.fit_bias(h)
    return {"als": als, "graph": graph, "graph_manifest": gm, "ph": ph, "bias": bias, "mu": mu, "bias_info": binfo}


# =====================================================================================================================
# the evaluation (identical code path for the replay gate and the final run)
# =====================================================================================================================
def evaluate_all(snap: Any, bundle: Dict[str, Any], n_boot: int, bootstrap_spec: Dict[str, Any]) -> Dict[str, Any]:
    from src.evaluation.als_benchmark import verify_against_float64
    from src.evaluation.baseline_benchmark import _Warnings
    from src.evaluation.baselines import predict_bias, predict_global_mean, random_hit_sanity, recommend_popularity_cohort, recommend_random_cohort
    from src.evaluation.hybrid_benchmark import candidate_report, final_list_report, gain_loss_vs_reference, per_user_ndcg, size_matched_recent_flags, verify_hybrid_sample
    from src.evaluation.itemknn_benchmark import FALLBACK_LABELS, candidate_target_membership, knn_diagnostics, subset_user_arrays, verify_recommendation_sample
    from src.evaluation.metrics import K_VALUES, evaluate_ranking
    from src.evaluation.reporting import evaluate_rating_boundary, evaluate_ranking_cohorts, ndcg10_lift
    from src.evaluation.scoring import ModelValidationError, recommend_cohort, score_pairs, select_cohort
    from src.models.hybrid import check_artifact_alignment, generate_pools, recommend_hybrid
    from src.models.itemknn import recommend_itemknn_cohort

    h, sid = snap.history, snap.snapshot_id
    rule_a, rule_b, cold = snap.cohorts["rule_a"], snap.cohorts["rule_b"], snap.cohorts["cold_users"]
    als, graph, ph = bundle["als"], bundle["graph"], bundle["ph"]
    ev: Dict[str, Any] = {"ranking": {}, "rating": {}, "checks": {}, "timings_sec": {}, "diagnostics": {}}
    timings, checks = ev["timings_sec"], ev["checks"]
    has_pos = h.user_hist_pos[rule_a.user_indices] > 0
    rows_b = np.flatnonzero(has_pos)
    if not np.array_equal(rule_a.eval_user_ids[has_pos], rule_b.eval_user_ids) or not np.array_equal(rule_a.user_indices[has_pos], rule_b.user_indices):
        raise SystemExit("Rule B is not the positive-history subset of Rule A in the same order")
    checks["rule_b_is_positive_history_subset_of_rule_a_same_order"] = True
    users_b = rule_b.user_indices.astype(np.int64)
    ALS_IMPL = als["implicit"]["validated"]

    entries: Dict[str, Dict[str, Any]] = {}

    def finish(name: str, rec_a: Any, rec_c: Any, rec_b_direct: Any, w: Any, tm: Dict[str, float], extra_checks: Dict[str, Any], diagnostics: Dict[str, Any]) -> None:
        t0 = time.perf_counter()
        results, recs = evaluate_ranking_cohorts(snap, rec_a, rec_c)
        tm["evaluate"] = time.perf_counter() - t0
        pu = per_user_ndcg(snap, recs["rule_b"])
        mean_gap = abs(float(pu["ndcg_at_10"].mean()) - results["rule_b"]["metrics"]["ndcg_at_10"])
        ranking = {
            "model": name, "k_values": list(K_VALUES), "primary_cohort": "rule_b", "primary_metric": "ndcg_at_10", "cohorts": results,
            "checks": {
                "rule_b_derived_from_rule_a_equals_direct_generation": bool(np.array_equal(recs["rule_b"].items, rec_b_direct.items) and np.array_equal(recs["rule_b"].sources, rec_b_direct.sources)),
                "per_user_ndcg_mean_equals_evaluate_ranking": bool(mean_gap <= 1e-15), "per_user_ndcg_mean_gap": mean_gap,
                "cohort_alignment": bool(np.array_equal(recs["rule_b"].eval_user_ids, rule_b.eval_user_ids) and np.array_equal(recs["rule_a"].eval_user_ids, rule_a.eval_user_ids) and np.array_equal(recs["cold_users"].eval_user_ids, cold.eval_user_ids)),
                "relevance_denominators": {c: {"num_users": results[c]["support"]["num_users"], "total_relevant_targets": results[c]["support"]["total_relevant_targets"],
                                               "equals_cohort_targets": bool(results[c]["support"]["total_relevant_targets"] == int(snap.cohorts[c].target_indptr[-1]))} for c in results},
                **extra_checks,
            },
            "runtime_warnings": w.messages, **diagnostics,
        }
        for ck in ("rule_b_derived_from_rule_a_equals_direct_generation", "per_user_ndcg_mean_equals_evaluate_ranking", "cohort_alignment"):
            if not ranking["checks"][ck]:
                raise SystemExit(f"{name}: check {ck} failed")
        if not all(v["equals_cohort_targets"] for v in ranking["checks"]["relevance_denominators"].values()):
            raise SystemExit(f"{name}: relevance denominators differ from the cohort targets")
        entries[name] = {"ranking": ranking, "recs": recs, "per_user": pu, "timings": tm, "warnings": w.count, "rec_a": rec_a, "rec_c": rec_c}
        print(f"{name:24s} Rule B NDCG@10 = {results['rule_b']['metrics']['ndcg_at_10']!r}", flush=True)

    # ------------------------------------------------------------------ popularity baselines and Random (original baseline semantics for every cohort)
    for name in ("random", "historical_popularity", "recent_popularity"):
        tm: Dict[str, float] = {}
        with _Warnings() as w:
            t0 = time.perf_counter()
            if name == "random":
                gen = lambda c: recommend_random_cohort(h, sid, c, L.RANDOM_SEED, L.K_LIST)  # noqa: E731
            else:
                gen = lambda c, n=name: recommend_popularity_cohort(h, sid, c, n, L.K_LIST)  # noqa: E731
            rec_a, rec_c, rec_b = gen(rule_a), gen(cold), gen(rule_b)
            tm["recommend"] = time.perf_counter() - t0
        diag: Dict[str, Any] = {}
        if name == "random":
            res_tmp = evaluate_ranking_cohorts(snap, rec_a, rec_c)[0]
            diag["random_sanity"] = {c: {str(k): random_hit_sanity(snap.cohorts[c], res_tmp[c]["metrics"][f"precision_at_{k}"], k, res_tmp[c]["support"]["num_users"]) for k in K_VALUES} for c in ("rule_b", "rule_a", "cold_users")}
        finish(name, rec_a, rec_c, rec_b, w, tm, {"recommendation_source_is_model_slot_only": bool(all(int((r.sources[r.items >= 0] != 0).sum()) == 0 for r in (rec_a, rec_c)))}, diag)
    hp_cold = entries["historical_popularity"]["rec_c"]
    hp_cold_metrics = entries["historical_popularity"]["ranking"]["cohorts"]["cold_users"]["metrics"]
    mark("after_baselines")

    def cold_equals_hp(name: str) -> Dict[str, Any]:
        e = entries[name]
        same_items = bool(np.array_equal(e["rec_c"].items, hp_cold.items))
        same_metrics = bool(e["ranking"]["cohorts"]["cold_users"]["metrics"] == hp_cold_metrics)
        return {"cold_lists_equal_historical_popularity": same_items, "cold_metrics_equal_historical_popularity": same_metrics, "num_cold_users": int(cold.eval_user_ids.size)}

    # ------------------------------------------------------------------ ALS models (ranking uses explicit ranking config and the implicit config)
    for name, role in (("als_explicit", "explicit_ranking"), ("als_implicit", "implicit")):
        a = als[role]
        tm = {}
        with _Warnings() as w:
            t0 = time.perf_counter()
            rec_a = recommend_cohort(h, sid, rule_a, a["validated"], a["config_id"], k=L.K_LIST)
            tm["recommend_rule_a"] = time.perf_counter() - t0
            rec_c = recommend_cohort(h, sid, cold, a["validated"], a["config_id"], k=L.K_LIST)
            rec_b = recommend_cohort(h, sid, rule_b, a["validated"], a["config_id"], k=L.K_LIST)
        t0 = time.perf_counter()
        with _Warnings() as w_ver:  # Accelerate-BLAS matmul warnings are recorded, never suppressed
            f64 = verify_against_float64(snap, a["raw"], rec_a, 100)
        f64 = {**f64, "runtime_warning_count": w_ver.count, "runtime_warnings": w_ver.messages}
        tm["verify_float64"] = time.perf_counter() - t0
        if f64["num_mismatches_not_explained_by_float32_rounding"]:  # the helper already raises; kept as an explicit gate
            raise SystemExit(f"{name}: float64 verification found unexplained differences: {f64}")
        diag = {"als_config": a["train_manifest"]["config"], "factor_artifact": {"directory": a["directory"], "factors_sha256": a["factors_sha256"]},
                "float64_verification": f64, "rule_a_recommendation_stats": {k: v for k, v in rec_a.stats.items() if k != "fp_warning_messages"},
                "scoring_runtime_warnings": sorted(set(rec_a.stats.get("fp_warning_messages", [])))}
        finish(name, rec_a, rec_c, rec_b, w, tm, {}, diag)
        entries[name]["ranking"]["checks"]["cold_users"] = cold_equals_hp(name)
        if role == "implicit":
            entries[name]["ranking"]["checks"]["artifact_alignment"] = check_artifact_alignment(h, a["validated"], ph)
        tmp = entries[name]["ranking"]["checks"]["cold_users"]
        if not (tmp["cold_lists_equal_historical_popularity"] and tmp["cold_metrics_equal_historical_popularity"]):
            raise SystemExit(f"{name}: cold users do not receive the Historical Popularity fallback: {tmp}")
    mark("after_als")

    # ------------------------------------------------------------------ Temporal ItemKNN
    tm = {}
    with _Warnings() as w:
        t0 = time.perf_counter()
        rec_a, diag_a = recommend_itemknn_cohort(h, sid, rule_a, ph, graph, L.KNN_CONFIG, k=L.K_LIST, half_life_days=L.KNN_HALF_LIFE)
        tm["recommend_rule_a"] = time.perf_counter() - t0
        rec_c, _ = recommend_itemknn_cohort(h, sid, cold, ph, graph, L.KNN_CONFIG, k=L.K_LIST, half_life_days=L.KNN_HALF_LIFE)
        rec_b_direct, _ = recommend_itemknn_cohort(h, sid, rule_b, ph, graph, L.KNN_CONFIG, k=L.K_LIST, half_life_days=L.KNN_HALF_LIFE)
    t0 = time.perf_counter()
    flags_a = candidate_target_membership(h, ph, graph, rule_a, L.KNN_HALF_LIFE)
    tm["candidate_generation_diagnostics"] = time.perf_counter() - t0
    diag_b, flags_b = subset_user_arrays(rule_a, rule_b, diag_a, flags_a)
    t0 = time.perf_counter()
    ver = verify_recommendation_sample(h, ph, graph, rule_a, rec_a, 100, L.KNN_HALF_LIFE)
    tm["verify_sample"] = time.perf_counter() - t0
    if ver["unexplained_differences"]:
        raise SystemExit(f"itemknn: independent recommendation check failed: {ver}")
    finish("itemknn", rec_a, rec_c, rec_b_direct, w, tm, {"independent_recommendation_check": ver}, {"model_config_detail": {"graph": bundle["graph_manifest"].get("graph_stats", bundle["graph_manifest"]), "half_life_days": L.KNN_HALF_LIFE, "temporal_reference_cutoff_unix": ph.cutoff_unix}})
    e = entries["itemknn"]
    e["ranking"]["knn_diagnostics"] = {"rule_b": knn_diagnostics(snap, rule_b, e["recs"]["rule_b"], diag_b, flags_b), "rule_a": knn_diagnostics(snap, rule_a, e["recs"]["rule_a"], diag_a, flags_a)}
    for c in ("rule_b", "rule_a"):
        e["ranking"]["cohorts"][c]["fallback_labels"] = FALLBACK_LABELS
    e["ranking"]["checks"]["cold_users"] = cold_equals_hp("itemknn")
    if not (e["ranking"]["checks"]["cold_users"]["cold_lists_equal_historical_popularity"] and e["ranking"]["checks"]["cold_users"]["cold_metrics_equal_historical_popularity"]):
        raise SystemExit("itemknn: cold users do not receive the Historical Popularity fallback")
    mark("after_itemknn")

    # ------------------------------------------------------------------ hybrid (frozen beta, depth 200 per source)
    tm = {}
    with _Warnings() as w:
        t0 = time.perf_counter()
        pools, pool_stats = generate_pools(h, ALS_IMPL, ph, graph, users_b, depth=200, half_life_days=L.KNN_HALF_LIFE)
        tm["pool_generation"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        rec_a, member_a, info = recommend_hybrid(h, sid, rule_a, pools, L.HYBRID_BETA, L.K_LIST, L.HYBRID_CONFIG)
        tm["rerank_and_assemble_rule_a"] = time.perf_counter() - t0
        rec_b_direct, member_b_direct, _ = recommend_hybrid(h, sid, rule_b, pools, L.HYBRID_BETA, L.K_LIST, L.HYBRID_CONFIG)
        empty, _ = generate_pools(h, ALS_IMPL, ph, graph, np.empty(0, dtype=np.int64), depth=200, half_life_days=L.KNN_HALF_LIFE)
        rec_c, _, cold_info = recommend_hybrid(h, sid, cold, empty, L.HYBRID_BETA, L.K_LIST, L.HYBRID_CONFIG)
    mark("after_hybrid_pools")
    t0 = time.perf_counter()
    matched = size_matched_recent_flags(h, rule_b, pools)
    cand_rep = candidate_report(snap, rule_b, pools, matched)
    tm["candidate_report_and_size_matched_pool"] = time.perf_counter() - t0
    finish("hybrid", rec_a, rec_c, rec_b_direct, w, tm, {"member_bits_rule_b_derived_equal_direct": bool(np.array_equal(member_a[rows_b], member_b_direct))}, {"pool_generation": {**pool_stats, "runtime_warnings": w.messages}})
    e = entries["hybrid"]
    if not e["ranking"]["checks"]["member_bits_rule_b_derived_equal_direct"]:
        raise SystemExit("hybrid: membership bits of derived Rule B differ from direct generation")
    rec_b_h = e["recs"]["rule_b"]
    t0 = time.perf_counter()
    flr = final_list_report(snap, rule_b, rec_b_h.items, member_a[rows_b], rec_b_h.sources, 10)
    gl = {m: gain_loss_vs_reference(rule_b, rec_b_h.items, entries[m]["recs"]["rule_b"].items, h.item_pop_tier_ids, h.num_items, 10) for m in ("recent_popularity", "als_implicit", "itemknn")}
    tm["final_list_diagnostics"] = time.perf_counter() - t0
    e["ranking"]["hybrid_diagnostics"] = {"candidate_generation": cand_rep, "final_list_top10": flr, "gain_loss_vs_references_top10": gl, "pool_shortfall": info, "beta": L.HYBRID_BETA, "depth": 200,
                                          "diagnostic_status": "descriptive only; no depth, weight or transform was tuned"}
    e["ranking"]["checks"]["cold_users"] = cold_equals_hp("hybrid")
    e["ranking"]["checks"]["cold_users"]["users_with_pool"] = cold_info["users_with_pool"]
    if not (e["ranking"]["checks"]["cold_users"]["cold_lists_equal_historical_popularity"] and e["ranking"]["checks"]["cold_users"]["cold_metrics_equal_historical_popularity"]):
        raise SystemExit("hybrid: cold users do not receive the Historical Popularity fallback")
    t0 = time.perf_counter()
    hv = verify_hybrid_sample(h, ALS_IMPL, ph, graph, pools, {L.HYBRID_BETA: rec_b_h.items}, L.KNN_HALF_LIFE, n_users=300, seed=42, k=L.K_LIST)
    tm["independent_verification"] = time.perf_counter() - t0
    if hv["unexplained_count"]:
        raise SystemExit(f"hybrid independent verification failed: {hv}")
    e["ranking"]["checks"]["independent_hybrid_verification_300_users"] = hv
    mark("after_hybrid")

    # ------------------------------------------------------------------ beta-zero control on this snapshot
    t0 = time.perf_counter()
    c0_a, _, _ = recommend_hybrid(h, sid, rule_a, pools, 0.0, L.K_LIST, "control_beta0")
    c0_b = select_cohort(c0_a, rule_b)
    r_c0_a, r_c0_b = evaluate_ranking(snap, c0_a), evaluate_ranking(snap, c0_b)
    rp = entries["recent_popularity"]
    rp_b_m, rp_a_m = rp["ranking"]["cohorts"]["rule_b"]["metrics"], rp["ranking"]["cohorts"]["rule_a"]["metrics"]
    diffs = {k: abs(r_c0_b["metrics"][k] - rp_b_m[k]) for k in rp_b_m}
    hp_a = entries["historical_popularity"]["rec_a"]
    recon = rp["rec_a"].items.copy()
    recon[~has_pos] = hp_a.items[~has_pos]
    ra_recon = evaluate_ranking(snap, replace(rp["rec_a"], items=recon, sources=c0_a.sources, model_name="recent_with_hp_fallback"))
    zero = {
        "rule_b_items_identical_to_recent_popularity": bool(np.array_equal(c0_b.items, rp["recs"]["rule_b"].items)),
        "rule_b_user_identity_identical": bool(np.array_equal(c0_b.eval_user_ids, rp["recs"]["rule_b"].eval_user_ids)),
        "rule_b_relevance_denominators_identical": bool(r_c0_b["support"] == rp["ranking"]["cohorts"]["rule_b"]["support"]),
        "rule_b_max_abs_metric_difference_vs_recent_popularity": float(max(diffs.values())), "rule_b_ndcg_at_10_control": r_c0_b["metrics"]["ndcg_at_10"], "rule_b_ndcg_at_10_recent_popularity": rp_b_m["ndcg_at_10"],
        "rule_a": {"users_without_positive_history_receiving_historical_fallback": int((~has_pos).sum()), "positive_history_rows_identical_to_recent_popularity": bool(np.array_equal(c0_a.items[has_pos], rp["rec_a"].items[has_pos])),
                   "no_history_rows_equal_historical_popularity": bool(np.array_equal(c0_a.items[~has_pos], hp_a.items[~has_pos])),
                   "metrics_equal_recent_popularity_with_historical_fallback_reconstruction": bool(ra_recon["metrics"] == r_c0_a["metrics"]),
                   "metric_differences_control_minus_recent_popularity": {k: r_c0_a["metrics"][k] - rp_a_m[k] for k in rp_a_m}},
    }
    zero["passed"] = bool(zero["rule_b_items_identical_to_recent_popularity"] and zero["rule_b_relevance_denominators_identical"] and zero["rule_b_max_abs_metric_difference_vs_recent_popularity"] == 0.0
                          and all(zero["rule_a"][k] for k in ("positive_history_rows_identical_to_recent_popularity", "no_history_rows_equal_historical_popularity", "metrics_equal_recent_popularity_with_historical_fallback_reconstruction")))
    timings["beta_zero_control"] = time.perf_counter() - t0
    if not zero["passed"]:
        raise SystemExit(f"beta-zero control failed: {zero}")
    checks["beta_zero_control"] = zero

    # ------------------------------------------------------------------ rating (exact warm-pair population, explicit indices)
    wu, wi, wy = snap.warm_rating_user_idx, snap.warm_rating_item_idx, snap.warm_rating_true
    align = {"num_pairs": int(wu.size), "arrays_equal_length": bool(wu.size == wi.size == wy.size), "users_in_mapping": bool(wu.min() >= 0 and wu.max() < h.num_users), "items_in_catalog": bool(wi.min() >= 0 and wi.max() < h.num_items),
             "unique_pairs": bool(np.unique(wu.astype(np.int64) * h.num_items + wi).size == wu.size), "ratings_in_1_to_5": bool(np.isin(wy, [1.0, 2.0, 3.0, 4.0, 5.0]).all()),
             "all_users_have_history": bool((h.user_hist_total[wu] > 0).all()), "pair_arrays_are_the_snapshot_arrays": True}
    if not all(v for k, v in align.items() if k != "num_pairs"):
        raise SystemExit(f"warm-pair alignment check failed: {align}")
    checks["warm_pair_alignment"] = align
    ra = als["explicit_rating"]
    t_rating: Dict[str, float] = {}
    preds: Dict[str, np.ndarray] = {}
    t0 = time.perf_counter(); preds["global_mean"] = predict_global_mean(bundle["mu"], wu, wi); t_rating["global_mean"] = time.perf_counter() - t0
    t0 = time.perf_counter(); preds["user_item_bias"] = predict_bias(bundle["bias"], wu, wi); t_rating["user_item_bias"] = time.perf_counter() - t0
    t0 = time.perf_counter(); preds["als_explicit"] = score_pairs(ra["validated"], wu, wi); t_rating["als_explicit"] = time.perf_counter() - t0
    metrics: Dict[str, Dict[str, Any]] = {}
    for name in RATING_ORDER:
        p = preds[name]
        n_missing, n_nonfinite = int(np.isnan(p).sum()), int((~np.isfinite(p)).sum())
        if n_missing or n_nonfinite:
            raise ModelValidationError(f"{name}: {n_missing} missing / {n_nonfinite} non-finite predictions on the warm-pair population")
        m = evaluate_rating_boundary(snap, p, wu, wi)
        m["missing_predictions_count"] = n_missing
        clipped = np.clip(p.astype(np.float64), 1.0, 5.0)
        ind = {"rmse": float(np.sqrt(np.mean((clipped - wy) ** 2))), "mae": float(np.mean(np.abs(clipped - wy))), "rmse_unclipped": float(np.sqrt(np.mean((p - wy) ** 2))), "mae_unclipped": float(np.mean(np.abs(p - wy))),
               "clipped_prediction_fraction": float(np.mean((p < 1.0) | (p > 5.0)))}
        gap = {k: abs(ind[k] - m[k]) for k in ind}
        if max(gap.values()) > 1e-12:
            raise SystemExit(f"{name}: independent rating recomputation disagrees: {gap}")
        metrics[name] = {"metrics": m, "independent_recomputation_max_abs_gap": max(gap.values()),
                         "prediction_summary": {"mean": float(p.mean()), "std": float(p.std()), "min": float(p.min()), "max": float(p.max()), "fraction_below_1": float((p < 1).mean()), "fraction_above_5": float((p > 5).mean())}}
    ur = np.asarray(ra["raw"].user_indices, dtype=np.int64)
    from src.models.als_protocol import factor_row_lookup
    urow, irow = factor_row_lookup(ra["raw"].user_indices, h.num_users)[wu], factor_row_lookup(ra["raw"].item_indices, h.num_items)[wi]
    if (urow < 0).any() or (irow < 0).any():
        raise SystemExit("explicit ALS has no factor for some warm pair user/item")
    ind64 = (np.asarray(ra["raw"].user_factors, dtype=np.float64)[urow] * np.asarray(ra["raw"].item_factors, dtype=np.float64)[irow]).sum(axis=1)
    metrics["als_explicit"]["independent_float64_dot_max_abs_diff"] = float(np.abs(ind64 - preds["als_explicit"]).max())
    del ur

    def dif(a: float, b: float) -> Dict[str, Optional[float]]:
        return {"abs_diff": float(a - b), "rel_diff": float((a - b) / b) if b else None}

    for name in RATING_ORDER:
        m = metrics[name]["metrics"]
        metrics[name]["comparison"] = {ref: {k: dif(m[k], metrics[ref]["metrics"][k]) for k in ("rmse", "mae", "rmse_unclipped", "mae_unclipped", "clipped_prediction_fraction")} for ref in ("global_mean", "user_item_bias")}
        ev["rating"][name] = {"model": name, "metrics": m, "train_seconds": None, "evaluate_seconds": t_rating[name], "comparison": metrics[name]["comparison"], "prediction_summary": metrics[name]["prediction_summary"],
                              "independent_recomputation_max_abs_gap": metrics[name]["independent_recomputation_max_abs_gap"],
                              **({"independent_float64_dot_max_abs_diff": metrics[name]["independent_float64_dot_max_abs_diff"]} if name == "als_explicit" else {})}
    timings["rating_total"] = float(sum(t_rating.values()))
    mark("after_rating")

    # ------------------------------------------------------------------ paired-user bootstrap on Rule B (declared comparisons, fixed seed)
    arrays = {n: entries[n]["per_user"]["ndcg_at_10"] for n in RANKING_ORDER}
    comps = [(c["label"], c["a"], c["b"]) for c in bootstrap_spec["comparisons"]]
    t0 = time.perf_counter()
    ev["bootstrap"] = L.bootstrap_paired(arrays, comps, n_boot, bootstrap_spec["seed"])
    ev["bootstrap"]["comparisons_declared"] = bootstrap_spec["comparisons"]
    timings["bootstrap"] = time.perf_counter() - t0

    # ------------------------------------------------------------------ assemble
    for n in RANKING_ORDER:
        ev["ranking"][n] = {k: entries[n][k] for k in ("ranking", "timings", "warnings")}
    ev["_entries"] = entries
    ev["_arrays"] = arrays
    ev["diagnostics"]["peak_rss_bytes_by_stage"] = dict(STAGE_RSS)
    for n in ("als_explicit", "als_implicit", "itemknn", "hybrid"):
        ev["ranking"][n]["ranking"]["lift_vs_baselines"] = {}
    for n in RANKING_ORDER:
        ev["ranking"][n]["ranking"]["lift_vs_baselines"] = {"recent_popularity_rule_b": ndcg10_lift(entries[n]["ranking"]["cohorts"]["rule_b"], entries["recent_popularity"]["ranking"]["cohorts"]["rule_b"]),
                                                              "historical_popularity_rule_b": ndcg10_lift(entries[n]["ranking"]["cohorts"]["rule_b"], entries["historical_popularity"]["ranking"]["cohorts"]["rule_b"])}
    return ev


# =====================================================================================================================
# replay gate
# =====================================================================================================================
def stored_ranking(family: str, run_id: str) -> Dict[str, Any]:
    return json.loads((L.RUNS_ROOT / L.DEV_ID / family / run_id / "ranking_metrics.json").read_text())


def max_gap(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    return float(max(abs(a[k] - b[k]) for k in b))


def replay_validation() -> int:
    from src.evaluation.baseline_benchmark import population_check, verify_frozen_popularity
    from src.evaluation.snapshots import load_evaluation_snapshot

    t_start = time.perf_counter()
    snap = load_evaluation_snapshot(L.DEV_DIR)
    if snap.snapshot_id != L.DEV_ID:
        raise SystemExit("replay must run on the Development snapshot")
    pc, fp = population_check(snap), verify_frozen_popularity(snap)
    h = snap.history
    bundle = load_bundle("dev", h, snap.snapshot_id, None)
    spec = {"seed": L.BOOTSTRAP_SEED, "comparisons": [{"label": "hybrid_vs_recent_popularity", "a": "hybrid", "b": "recent_popularity"}, {"label": "als_implicit_vs_recent_popularity", "a": "als_implicit", "b": "recent_popularity"},
                                                        {"label": "itemknn_vs_recent_popularity", "a": "itemknn", "b": "recent_popularity"}, {"label": "recent_vs_historical_popularity", "a": "recent_popularity", "b": "historical_popularity"}]}
    ev = evaluate_all(snap, bundle, 200, spec)
    summ = json.loads((L.RUNS_ROOT / L.DEV_ID / "baseline_benchmark" / L.M1_BASELINE_SUMMARY_RUN / "extra.json").read_text())["child_runs"]
    m2a = {e["config_id"]: e for e in json.loads((L.RUNS_ROOT / L.DEV_ID / "als_benchmark" / L.M2A_SUMMARY_RUN / "extra.json").read_text())["ledger"]}
    stored = {"random": stored_ranking("random", summ["random"]["run_id"]), "historical_popularity": stored_ranking("historical_popularity", summ["historical_popularity"]["run_id"]),
              "recent_popularity": stored_ranking("recent_popularity", summ["recent_popularity"]["run_id"]), "als_explicit": stored_ranking("als_explicit", m2a[L.EXPLICIT_RANKING_CONFIG]["run_id"]),
              "als_implicit": stored_ranking("als_implicit", m2a[L.IMPLICIT_CONFIG]["run_id"]), "itemknn": stored_ranking("itemknn", L.M2A3_KNN_RUN), "hybrid": stored_ranking("hybrid", L.M2A4_HYBRID_RUN)}
    cmp: Dict[str, Any] = {}
    for n in RANKING_ORDER:
        new = ev["ranking"][n]["ranking"]["cohorts"]
        cmp[n] = {c: {"max_abs_metric_gap": max_gap(new[c]["metrics"], stored[n]["cohorts"][c]["metrics"]), "support_equal": new[c]["support"] == stored[n]["cohorts"][c]["support"],
                      "references_equal": new[c]["references"] == stored[n]["cohorts"][c]["references"],
                      "segments_gap": (max(max_gap(new[c]["user_activity_segments"][s]["metrics"], stored[n]["cohorts"][c]["user_activity_segments"][s]["metrics"]) for s in new[c]["user_activity_segments"] if new[c]["user_activity_segments"][s]["num_users"])
                                       if new[c]["user_activity_segments"] else (0.0 if stored[n]["cohorts"][c]["user_activity_segments"] is None else float("inf"))),
                      "tiers_equal": new[c]["item_popularity_tiers"] == stored[n]["cohorts"][c]["item_popularity_tiers"]} for c in stored[n]["cohorts"]}
    rating_stored = {"global_mean": json.loads((L.RUNS_ROOT / L.DEV_ID / "global_mean" / summ["global_mean"]["run_id"] / "rating_metrics.json").read_text()),
                     "user_item_bias": json.loads((L.RUNS_ROOT / L.DEV_ID / "user_item_bias" / next(r for r in summ["user_item_bias"] if float(r["lambda"]) == 5.0)["run_id"] / "rating_metrics.json").read_text()),
                     "als_explicit": json.loads((L.RUNS_ROOT / L.DEV_ID / "als_explicit" / m2a[L.EXPLICIT_RATING_CONFIG]["run_id"] / "rating_metrics.json").read_text())}
    rcmp = {n: {k: abs(ev["rating"][n]["metrics"][k] - rating_stored[n]["metrics"][k]) for k in ("rmse", "mae", "rmse_unclipped", "mae_unclipped", "clipped_prediction_fraction")} | {"num_pairs_equal": ev["rating"][n]["metrics"]["num_pairs"] == rating_stored[n]["metrics"]["num_pairs"]} for n in RATING_ORDER}
    tol = {"random": 0.0, "historical_popularity": 0.0, "recent_popularity": 0.0, "als_explicit": 1e-12, "als_implicit": 1e-12, "itemknn": 0.0, "hybrid": 0.0}
    ok = pc["matches"] and all(cmp[n][c]["max_abs_metric_gap"] <= tol[n] and cmp[n][c]["support_equal"] and cmp[n][c]["references_equal"] and cmp[n][c]["tiers_equal"] and cmp[n][c]["segments_gap"] <= tol[n] for n in cmp for c in cmp[n])
    ok = ok and all(max(v for k, v in rcmp[n].items() if k != "num_pairs_equal") <= (1e-12 if n == "als_explicit" else 0.0) and rcmp[n]["num_pairs_equal"] for n in rcmp)
    out = {"purpose": "harness gate: the final-evaluation code path, run on the Development snapshot with the stored Development artifacts, must reproduce every stored Validation result", "population_check": pc, "frozen_popularity": fp,
           "ranking_comparison_vs_stored_validation": cmp, "rating_comparison_vs_stored_validation": rcmp, "tolerances": tol, "all_reproduced": bool(ok),
           "checks": ev["checks"], "model_checks": {n: ev["ranking"][n]["ranking"]["checks"] for n in RANKING_ORDER}, "timings_sec": ev["timings_sec"], "per_model_timings": {n: ev["ranking"][n]["timings"] for n in RANKING_ORDER},
           "bootstrap_smoke": {k: (v["observed_mean_diff"], v["ci95_low"], v["ci95_high"]) for k, v in ev["bootstrap"]["comparisons"].items()}, "wall_seconds": time.perf_counter() - t_start, "peak_rss_bytes": L.peak_rss_bytes()}
    path = L.write_json_exclusive(L.RESULTS / f"replay_validation_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json", out)
    print(json.dumps({"all_reproduced": ok, "max_gaps": {n: {c: cmp[n][c]["max_abs_metric_gap"] for c in cmp[n]} for n in cmp}, "rating_gaps": rcmp, "wall_seconds": out["wall_seconds"], "file": str(path)}, indent=1, default=str))
    return 0 if ok else 1


# =====================================================================================================================
# MLflow log of the frozen model set (before any Test number exists)
# =====================================================================================================================
def log_frozen() -> int:
    decl = L.load_declaration()
    out = L.RESULTS / "frozen_model_set_mlflow.json"
    if out.exists():
        raise SystemExit("frozen model set already logged")
    bid = decl["benchmark_id"]
    stage_b = json.loads((L.RESULTS / "stage_b2_host_fit_and_verification.json").read_text())
    mm_path = L.REPO / stage_b["models_manifest"]
    if L.sha256_file(mm_path) != stage_b["models_manifest_sha256"]:
        raise SystemExit("models manifest changed since Stage B2")
    if (L.EVAL_ARTIFACTS_ROOT / L.FINAL_ID / bid).exists() or (L.RUNS_ROOT / L.FINAL_ID).exists():
        raise SystemExit("Test outputs already exist; the frozen set must be logged before Test evaluation")
    from src.models.utils import log_mlflow

    params: Dict[str, Any] = {"benchmark_id": bid, "declaration_sha256": decl["declaration_sha256"], "snapshot_id": L.FINAL_ID, "mapping_version": decl["final_snapshot"]["mapping_version"],
                              "preferred_ranker": "recent_popularity", "preferred_rating_predictor": "user_item_bias_lambda5", "git_head": decl["provenance_at_declaration"]["git_head"], "git_dirty": decl["provenance_at_declaration"]["git_dirty"]}
    for m in decl["frozen_model_set"]["ranking_models"]:
        params[f"ranking.{m['name']}"] = json.dumps(m["config"], sort_keys=True)[:240]
    for m in decl["frozen_model_set"]["rating_models"]:
        params[f"rating.{m['name']}"] = json.dumps(m["config"], sort_keys=True)[:240]
    metrics = {f"validation.rule_b_ndcg_at_10.{m['name']}": m["validation_rule_b_ndcg_at_10"] for m in decl["frozen_model_set"]["ranking_models"]}
    metrics.update({f"validation.rmse.{m['name']}": m["validation_rmse"] for m in decl["frozen_model_set"]["rating_models"]})
    arts = [L.DECLARATION, mm_path, L.RESULTS / "stage_b2_host_fit_and_verification.json", L.RESULTS / "stage_b1_als_training_ledger.json"]
    mm = json.loads(mm_path.read_text())
    arts += [L.REPO / v["directory"] / "train_manifest.json" for v in mm["als"].values()] + [L.REPO / mm["itemknn"]["directory"] / "graph_manifest.json", L.REPO / mm["bias"]["directory"] / "bias_manifest.json"]
    tags = {"stage": "frozen_model_set_before_test", "benchmark_id": bid, "declaration_sha256": decl["declaration_sha256"], "snapshot_id": L.FINAL_ID}
    run_id = log_mlflow(params=params, metrics=metrics, tracking_uri=None, experiment_name=L.MLFLOW_EXPERIMENT_FINAL, artifact_paths=arts, run_name=f"frozen_model_set/{bid}", tags=tags)
    L.write_json_exclusive(out, {"experiment": L.MLFLOW_EXPERIMENT_FINAL, "tracking_uri": "file:./mlruns", "mlflow_run_id": run_id, "logged_before_test_outputs_existed": True,
                                 "logged_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    print("logged frozen model set:", run_id)
    return 0 if run_id else 1


# =====================================================================================================================
# final run
# =====================================================================================================================
def run_configs(decl: Dict[str, Any], bundle: Dict[str, Any], mm_hist: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    fm = {m["name"]: m["config"] for m in decl["frozen_model_set"]["ranking_models"]}
    rm = {m["name"]: m["config"] for m in decl["frozen_model_set"]["rating_models"]}
    common = {"declaration_sha256": decl["declaration_sha256"], "evaluation_stage": "final_test_after_freeze"}
    out = {}
    for n in RANKING_ORDER:
        out[("ranking", n)] = {**fm[n], "role": ROLES[n], **common}
    for n in RATING_ORDER:
        out[("rating", n)] = {**rm[n], "role": RATING_ROLES[n], **common}
    return out


def final() -> int:
    t_start = time.perf_counter()
    decl = L.load_declaration()
    bid = decl["benchmark_id"]
    art_dir = L.EVAL_ARTIFACTS_ROOT / L.FINAL_ID / bid
    if art_dir.exists() or (L.RESULTS / "summary.json").exists():
        raise SystemExit("Stage C outputs already exist; refusing to overwrite (a correctness rerun requires an explicit, documented new attempt)")
    if not (L.RESULTS / "frozen_model_set_mlflow.json").exists():
        raise SystemExit("the frozen model set has not been logged to MLflow yet (run --mode log-frozen first)")
    # evaluation files untouched since the declaration, then recorded (hash) for the first time
    stat_now = L.stat_fingerprint(L.FINAL_EVAL_DIR)
    if stat_now != decl["provenance_at_declaration"]["final_evaluation_files_stat_at_declaration"]:
        raise SystemExit("Final evaluation files changed since the declaration")
    L.install_guard([L.DEV_DIR, L.FACTORS_ROOT / L.DEV_ID, L.KNN_ROOT / L.DEV_ID, L.RUNS_ROOT / L.DEV_ID])  # Development artifacts are never read by Stage C
    from src.evaluation.reporting import RUN_BENCHMARK, flatten_scalar_metrics, log_run_to_mlflow, write_json_once, write_run
    from src.evaluation.snapshots import load_evaluation_snapshot

    summary: Dict[str, Any] = {"benchmark_id": bid, "declaration_sha256": decl["declaration_sha256"], "started_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "command": " ".join(sys.argv)}
    timings: Dict[str, float] = {}
    t0 = time.perf_counter()
    eval_hashes = {str(p.relative_to(L.REPO)): L.sha256_file(p) for p in sorted(L.FINAL_EVAL_DIR.iterdir())}
    eval_hashes[str((L.FINAL_DIR / "snapshot_manifest.json").relative_to(L.REPO))] = L.sha256_file(L.FINAL_DIR / "snapshot_manifest.json")
    snap = load_evaluation_snapshot(L.FINAL_DIR)  # first (and only) load of the Test evaluation component
    timings["load_snapshot"] = time.perf_counter() - t0
    h = snap.history
    assert snap.snapshot_id == L.FINAL_ID and h.mapping_version == decl["final_snapshot"]["mapping_version"]
    exp = L.EXPECTED_FINAL_EVAL
    rb, ra, cd = snap.cohorts["rule_b"], snap.cohorts["rule_a"], snap.cohorts["cold_users"]
    obs = {"rule_b_users": int(rb.eval_user_ids.size), "rule_a_users": int(ra.eval_user_ids.size), "cold_users": int(cd.eval_user_ids.size), "warm_rating_pairs": int(snap.warm_rating_true.size), "catalog_size": int(h.num_items),
           "rule_b_targets": int(rb.target_indptr[-1]), "rule_a_targets": int(ra.target_indptr[-1]), "cold_targets": int(cd.target_indptr[-1])}
    pop_ok = all(obs[k] == exp[k] for k in obs)
    pc = {"expected": {k: exp[k] for k in obs}, "observed": obs, "matches": pop_ok, "eligible_cold_users_counts_matches": obs["cold_users"] == exp["cold_users"]}
    summary["populations"] = pc
    summary["final_evaluation_file_sha256_first_read"] = eval_hashes
    if not pop_ok:
        raise SystemExit(f"Test populations differ from the expected M1.1a evidence: {pc}")
    summary["frozen_popularity_orders"] = FH.popularity_check(h)
    bundle = load_bundle("final", h, L.FINAL_ID, decl)
    mark("after_load")
    ev = evaluate_all(snap, bundle, decl["bootstrap"]["replicates"], decl["bootstrap"])
    timings.update({f"evaluate.{k}": v for k, v in ev["timings_sec"].items()})
    refs = {c: ev["ranking"]["recent_popularity"]["ranking"]["cohorts"][c]["references"] for c in ("rule_b", "rule_a")}
    ref_ok = {"rule_b_oracle_precision_at_10": abs(refs["rule_b"]["oracle_precision_at_10"] - exp["rule_b_oracle_precision_at_10"]) < 5e-7,
              "rule_b_expected_random_precision_at_10": abs(refs["rule_b"]["expected_random_precision_at_10"] / exp["rule_b_expected_random_precision_at_10"] - 1) < 1e-6,
              "rule_a_oracle_precision_at_10": abs(refs["rule_a"]["oracle_precision_at_10"] - exp["rule_a_oracle_precision_at_10"]) < 5e-7}
    summary["reference_check"] = {"observed": {"rule_b": refs["rule_b"], "rule_a": refs["rule_a"]}, "matches_expected": ref_ok}
    if not all(ref_ok.values()):
        raise SystemExit(f"oracle / analytical random references differ from the M1.1a evidence: {summary['reference_check']}")

    # ------------------------------------------------------------------ write (exclusive) arrays, runs, MLflow
    mark("before_write")
    art_dir.mkdir(parents=True, exist_ok=False)
    arr_manifest: Dict[str, Any] = {}
    for n in RANKING_ORDER:
        e = ev["_entries"][n]
        p = art_dir / f"top20_{n}.npz"
        with open(p, "xb") as fh:
            np.savez_compressed(fh, rule_a_items=e["rec_a"].items, rule_a_sources=e["rec_a"].sources, rule_a_user_ids=e["rec_a"].eval_user_ids.astype(str), cold_items=e["rec_c"].items, cold_user_ids=e["rec_c"].eval_user_ids.astype(str))
        arr_manifest[p.name] = {"sha256": L.sha256_file(p), "bytes": p.stat().st_size}
    p = art_dir / "per_user_rule_b.npz"
    with open(p, "xb") as fh:
        np.savez_compressed(fh, eval_user_ids=rb.eval_user_ids.astype(str), user_indices=rb.user_indices, activity_bins=rb.activity_bins.astype(str), num_targets=np.diff(rb.target_indptr),
                            **{f"{n}__{k}": ev["_entries"][n]["per_user"][k] for n in RANKING_ORDER for k in ("ndcg_at_5", "ndcg_at_10", "ndcg_at_20", "precision_at_10", "recall_at_10")})
    arr_manifest[p.name] = {"sha256": L.sha256_file(p), "bytes": p.stat().st_size}
    write_json_once(art_dir / "manifest.json", {"benchmark_id": bid, "files": arr_manifest, "note": "internal, gitignored; contains user-level per-user metrics and lists; never published"})

    cfgs = run_configs(decl, bundle, {})
    runs: List[Dict[str, Any]] = []
    git_info: Dict[str, Any] = {}

    def record(kind: str, name: str, family: str, run_dir: Path, manifest: Dict[str, Any], scalars: Dict[str, float]) -> None:
        mid = log_run_to_mlflow(run_dir, manifest, scalars, L.MLFLOW_EXPERIMENT_FINAL, None)
        write_json_once(run_dir / "mlflow_run.json", {"experiment": L.MLFLOW_EXPERIMENT_FINAL, "tracking_uri": "file:./mlruns", "mlflow_run_id": mid})
        runs.append({"kind": kind, "name": name, "family": family, "run_id": manifest["run_id"], "run_dir": str(run_dir.relative_to(L.REPO)), "mlflow_run_id": mid})
        git_info.update({k: manifest[k] for k in ("git_revision", "git_dirty") if k in manifest})

    for n in RANKING_ORDER:
        r = ev["ranking"][n]
        cfg = cfgs[("ranking", n)]
        seeds = {"global_seed": L.RANDOM_SEED, "bootstrap_seed": decl["bootstrap"]["seed"]}
        extra = {"status": "ok", "config_id": cfg.get("config_id", n), "timings_sec": {k: round(v, 4) for k, v in r["timings"].items()}, "peak_rss_bytes_at_end": L.peak_rss_bytes(), "runtime_warning_count": r["warnings"]}
        if n in ("als_explicit", "als_implicit"):
            role = "explicit_ranking" if n == "als_explicit" else "implicit"
            extra["training"] = bundle["als"][role]["train_manifest"]
        if n == "itemknn":
            extra["graph"] = bundle["graph_manifest"]
        run_dir, manifest = write_run(L.RUNS_ROOT, snap, run_type=RUN_BENCHMARK, benchmark_id=bid, model_family=n, model_config=cfg, seeds=seeds, timings_sec=r["timings"], ranking=r["ranking"], extra=extra,
                                      fp_warnings_observed=r["warnings"], repo_root=L.REPO)
        scalars = flatten_scalar_metrics(r["ranking"], None)
        scalars["lift.recent_pop.ndcg_at_10_abs_diff"] = r["ranking"]["lift_vs_baselines"]["recent_popularity_rule_b"]["ndcg_at_10_abs_diff"]
        for k, v in r["timings"].items():
            scalars[f"time.{k}"] = float(v)
        record("ranking", n, n, run_dir, manifest, scalars)
    for n in RATING_ORDER:
        cfg = cfgs[("rating", n)]
        extra = {"status": "ok", "config_id": cfg.get("config_id", n)}
        if n == "als_explicit":
            extra["training"] = bundle["als"]["explicit_rating"]["train_manifest"]
        if n == "user_item_bias":
            extra["bias_fit"] = bundle["bias_info"]
        run_dir, manifest = write_run(L.RUNS_ROOT, snap, run_type=RUN_BENCHMARK, benchmark_id=bid, model_family=n, model_config=cfg, seeds={"global_seed": L.RANDOM_SEED}, timings_sec={"evaluate": ev["rating"][n]["evaluate_seconds"]},
                                      rating=ev["rating"][n], extra=extra, fp_warnings_observed=0, repo_root=L.REPO)
        record("rating", n, n, run_dir, manifest, flatten_scalar_metrics(None, ev["rating"][n]))

    timings["total_driver"] = time.perf_counter() - t_start
    rep = L.guard_report()
    L.disarm_guard()
    summary.update({
        "runs": runs, "git": git_info, "checks": ev["checks"], "bootstrap": ev["bootstrap"], "isolation_stage_c": {k: rep[k] for k in ("blocked_attempts", "opened_under_dev_snapshot_or_dev_artifacts", "num_repo_paths_opened")},
        "ranking": {n: {"ranking": ev["ranking"][n]["ranking"], "timings_sec": ev["ranking"][n]["timings"]} for n in RANKING_ORDER}, "rating": ev["rating"],
        "timings_sec": timings, "peak_rss_bytes_by_stage": dict(STAGE_RSS), "peak_rss_bytes_end": L.peak_rss_bytes(), "arrays_manifest": arr_manifest, "finished_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "driver_sha256": L.sha256_file(Path(__file__)),
        "model_artifact_sizes_bytes": {"als_factors_npz": {r: bundle["als"][r]["train_manifest"]["artifact"]["factors_bytes"] for r in bundle["als"]}, "itemknn_graph_npz": bundle["graph_manifest"]["file_bytes"]},
    })
    if rep["blocked_attempts"] or rep["opened_under_dev_snapshot_or_dev_artifacts"]:
        raise SystemExit(f"Stage C read Development artifacts: {rep}")
    L.write_json_exclusive(L.RESULTS / "summary.json", summary)
    rb_nd = {n: ev["ranking"][n]["ranking"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"] for n in RANKING_ORDER}
    print(json.dumps({"rule_b_ndcg_at_10": rb_nd, "rating_rmse": {n: ev["rating"][n]["metrics"]["rmse"] for n in RATING_ORDER}, "bootstrap": {k: (v["observed_mean_diff"], v["ci95_low"], v["ci95_high"]) for k, v in ev["bootstrap"]["comparisons"].items()}, "total_sec": timings["total_driver"]}, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["replay-validation", "log-frozen", "final"])
    a = ap.parse_args()
    return {"replay-validation": replay_validation, "log-frozen": log_frozen, "final": final}[a.mode]()


if __name__ == "__main__":
    sys.exit(main())
