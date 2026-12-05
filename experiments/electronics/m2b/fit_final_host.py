"""M2b Stage B2 (host): final-history fitting of the non-Spark models and verification of every final artifact.

  PYTHONPATH=. uv run python experiments/electronics/m2b/fit_final_host.py                 # Stage B2 on the Final history (requires the declaration and the Docker ALS artifacts)
  PYTHONPATH=. uv run python experiments/electronics/m2b/fit_final_host.py --replay-dev    # harness gate: rebuild the DEVELOPMENT graph + bias into a scratch directory and compare with the stored M2a.3 / M1.2 artifacts

Stage B2 reads ONLY `final_trainval_to_test/history/` (history-only loaders). The isolation guard blocks every access to the Final
`evaluation/` directory and to Development snapshots/artifacts; stat fingerprints of the evaluation files are compared before and after.
"""

from __future__ import annotations

import json
import shutil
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


from types import SimpleNamespace
from typing import Any, Dict, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import m2b_lib as L  # noqa: E402

DIST_Q = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
DIST_N = ("min", "p05", "p25", "p50", "p75", "p95", "p99", "max")


def dist(x: np.ndarray) -> Dict[str, float]:
    if x.size == 0:
        return {}
    return {"mean": float(x.mean()), **{n: float(v) for n, v in zip(DIST_N, np.quantile(x, DIST_Q))}}


def graph_stats(graph: Any, c_keys: np.ndarray, c_data: np.ndarray, n_items: int) -> Dict[str, Any]:
    counts = graph.neighbor_counts
    rows = np.repeat(np.arange(n_items, dtype=np.int64), counts)
    keys = rows * n_items + graph.indices.astype(np.int64)
    pos = np.searchsorted(c_keys, keys)
    if graph.nnz and not np.array_equal(c_keys[pos], keys):
        raise RuntimeError("retained edge missing from the co-occurrence matrix")
    support = c_data[pos]
    asym = int(np.count_nonzero(~np.isin(graph.indices.astype(np.int64) * n_items + rows, keys)))
    return {
        "max_neighbors": graph.max_neighbors, "shrinkage": graph.shrinkage, "nnz": graph.nnz, "items_total": n_items,
        "items_with_at_least_one_neighbor": int((counts > 0).sum()), "items_without_neighbors": int((counts == 0).sum()), "items_at_neighbor_cap": int((counts == graph.max_neighbors).sum()),
        "neighbor_count_distribution": dist(counts[counts > 0].astype(np.float64)), "retained_edge_support_distribution": dist(support.astype(np.float64)),
        "retained_edge_support_share_eq1": float((support == 1).mean()), "retained_edge_support_share_ge3": float((support >= 3).mean()),
        "similarity_distribution": dist(graph.data), "sparsity_density_over_all_cells": float(graph.nnz / (n_items * n_items)),
        "in_memory_bytes": int(graph.indptr.nbytes + graph.indices.nbytes + graph.data.nbytes), "dense_equivalent_bytes_float64": int(n_items) ** 2 * 8,
        "asymmetric_edges_without_reverse_edge": asym, "asymmetric_edge_share": float(asym / graph.nnz) if graph.nnz else None,
    }


def build_knn(h: Any, out_dir: Path, extra: Dict[str, Any]) -> Tuple[Any, Any, Dict[str, Any]]:
    """History-only ItemKNN refit: positives -> exact co-occurrence -> shrunk cosine -> top-L graph (saved once, hashed)."""
    from src.evaluation.itemknn_benchmark import verify_graph_sample
    from src.models.itemknn import build_neighbor_graph, cooccurrence_counts, load_graph, load_positive_history, save_graph_once, similarity_edges

    t: Dict[str, float] = {}
    t0 = time.perf_counter()
    ph = load_positive_history(h)
    t["positive_history"] = time.perf_counter() - t0
    if ph.cutoff_unix != h.cutoff_unix or int(ph.timestamps.max()) >= h.cutoff_unix:
        raise SystemExit("positive history is not strictly before the snapshot cutoff")
    t0 = time.perf_counter()
    C, est = cooccurrence_counts(ph)
    t["cooccurrence"] = time.perf_counter() - t0
    coo = C.tocoo()
    n_items = ph.num_items
    c_keys, c_data = coo.row.astype(np.int64) * n_items + coo.col.astype(np.int64), coo.data
    t0 = time.perf_counter()
    r, c, s, _ = similarity_edges(C, L.KNN_GAMMA)
    t["similarity_edges"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    g = build_neighbor_graph(r, c, s, n_items, L.KNN_L, L.KNN_GAMMA)
    t["graph_build"] = time.perf_counter() - t0
    info = graph_stats(g, c_keys, c_data, n_items)
    info.update({"edges_before_truncation": int(r.size), "cooccurrence_estimate": est, "peak_rss_bytes_after_build": L.peak_rss_bytes()})
    t0 = time.perf_counter()
    manifest = save_graph_once(g, out_dir, extra={**extra, "config_id": L.KNN_GRAPH_CONFIG, "graph_stats": info})
    t["save"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    reloaded = load_graph(out_dir, n_items, L.KNN_L, L.KNN_GAMMA)  # sha256 + content fingerprint round trip
    if reloaded.fingerprint() != g.fingerprint():
        raise SystemExit("graph round trip changed the fingerprint")
    ver = verify_graph_sample(h, ph, reloaded)
    t["verify"] = time.perf_counter() - t0
    if ver["neighbor_list_mismatches"] or not ver["zero_support_items_have_no_neighbors"]:
        raise SystemExit(f"independent graph verification failed: {ver}")
    return ph, reloaded, {"manifest": manifest, "stats": info, "verification": ver, "timings_sec": t, "temporal_reference_cutoff_unix": ph.cutoff_unix, "positive_interactions": int(ph.indices.size)}


def fit_bias(h: Any) -> Tuple[float, Any, Dict[str, Any]]:
    from src.evaluation.baseline_benchmark import _Warnings
    from src.evaluation.baselines import fit_global_mean, fit_user_item_bias, load_history_ratings

    t: Dict[str, float] = {}
    t0 = time.perf_counter()
    u, i, r = load_history_ratings(h)
    t["load_ratings"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    mu = fit_global_mean(r)
    t["global_mean"] = time.perf_counter() - t0
    manifest_mu = h.manifest.get("global_mean_rating")
    t0 = time.perf_counter()
    with _Warnings() as w:
        model = fit_user_item_bias(u, i, r, h.num_users, h.num_items, mu, L.BIAS_LAMBDA, L.BIAS_MAX_ITER, L.BIAS_TOL)
    t["bias_fit"] = time.perf_counter() - t0
    if not (model.diagnostics["converged"] and model.diagnostics["objective_monotone_nonincreasing"]):
        raise SystemExit(f"bias fit did not converge monotonically: { {k: v for k, v in model.diagnostics.items() if k != 'objective_history'} }")
    info = {"num_history_ratings": int(r.size), "global_mean": mu, "history_manifest_global_mean": manifest_mu,
            "global_mean_matches_manifest": bool(manifest_mu is not None and abs(manifest_mu - mu) < 1e-9), "diagnostics": model.diagnostics,
            "fit_runtime_warnings": w.messages, "fit_runtime_warning_count": w.count, "timings_sec": t}
    if not info["global_mean_matches_manifest"]:
        raise SystemExit(f"global mean differs from the history manifest: {info}")
    return mu, model, info


def popularity_check(h: Any) -> Dict[str, Any]:
    from src.evaluation.baseline_benchmark import verify_frozen_popularity

    v = verify_frozen_popularity(SimpleNamespace(history=h))
    if not (v["historical_order_matches_frozen"] and v["recent_order_matches_frozen"] and v["history_max_timestamp_before_cutoff"]):
        raise SystemExit(f"popularity orders do not match the history: {v}")
    return v


# =====================================================================================================================
def replay_dev() -> int:
    from src.evaluation.snapshots import load_history_artifacts

    h = load_history_artifacts(L.DEV_DIR)
    scratch = L.HERE / "replay_scratch"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir()
    ph, graph, info = build_knn(h, scratch / "graph", {"replay": True})
    stored = json.loads((L.KNN_ROOT / L.DEV_ID / L.M2A3_BENCHMARK / L.KNN_GRAPH_CONFIG / "graph_manifest.json").read_text())
    mu, model, binfo = fit_bias(h)
    pop = popularity_check(h)
    out = {"graph_fingerprint_rebuilt": graph.fingerprint(), "graph_fingerprint_stored": stored["graph_fingerprint"], "graph_fingerprint_equal": graph.fingerprint() == stored["graph_fingerprint"],
           "nnz_equal": graph.nnz == stored["nnz"], "bias_diagnostics": binfo["diagnostics"], "global_mean": mu, "popularity": pop, "knn_timings": info["timings_sec"], "bias_timings": binfo["timings_sec"]}
    print(json.dumps(out, indent=1, default=str))
    L.write_json_exclusive(L.RESULTS / f"replay_dev_fit_host_{time.strftime('%Y%m%dT%H%M%S')}.json", out)
    shutil.rmtree(scratch)
    return 0 if out["graph_fingerprint_equal"] and out["nnz_equal"] else 1


def main() -> int:
    if "--replay-dev" in sys.argv:
        return replay_dev()
    t_start = time.perf_counter()
    decl = L.load_declaration()
    bid = decl["benchmark_id"]
    stat_before = L.stat_fingerprint(L.FINAL_EVAL_DIR)
    if stat_before != decl["provenance_at_declaration"]["final_evaluation_files_stat_at_declaration"]:
        raise SystemExit("Final evaluation files changed (size/mtime/ctime) since the declaration")
    L.install_guard([L.FINAL_EVAL_DIR, L.DEV_DIR, L.FACTORS_ROOT / L.DEV_ID, L.KNN_ROOT / L.DEV_ID])
    from src.evaluation.reporting import read_dataset_fingerprint
    from src.evaluation.scoring import validate_factors
    from src.evaluation.snapshots import load_history_artifacts
    from src.models.als_protocol import TRAIN_MANIFEST_FILE, check_factor_coverage, expected_factor_coverage, load_factors, read_training_arrays, validate_training_input
    from src.models.hybrid import check_artifact_alignment

    timings: Dict[str, float] = {}
    t0 = time.perf_counter()
    h = load_history_artifacts(L.FINAL_DIR)  # history-only loader (accepts the snapshot dir, reads <dir>/history)
    timings["load_history"] = time.perf_counter() - t0
    exp = L.EXPECTED_FINAL_HISTORY
    hm = h.manifest
    observed = {"num_interactions": hm["num_interactions"], "num_users": h.num_users, "num_items": h.num_items, "cutoff_unix": h.cutoff_unix, "cutoff_utc": hm["cutoff_utc"],
                "mapping_version": h.mapping_version, "num_positive_interactions": hm["num_positive_interactions"]}
    if observed != exp or int(h.seen_indices.size) != exp["num_interactions"]:
        raise SystemExit(f"final history differs from the expected population: {observed} vs {exp}")
    dataset_fp = read_dataset_fingerprint(L.FINAL_DIR)
    if dataset_fp != decl["dataset_fingerprint_sha256"] or h.mapping_version != decl["final_snapshot"]["mapping_version"]:
        raise SystemExit("dataset fingerprint / mapping version differ from the declaration")

    log: Dict[str, Any] = {"benchmark_id": bid, "declaration_sha256": decl["declaration_sha256"], "stage": "B2", "history_observed": observed, "timings_sec": timings}
    log["frozen_popularity_orders"] = popularity_check(h)  # recomputed from the final-history ratings; matches the stored orders

    mu, bias_model, binfo = fit_bias(h)
    bias_dir = L.BIAS_ROOT / L.FINAL_ID / bid
    bias_dir.mkdir(parents=True, exist_ok=False)
    with open(bias_dir / "bias_model.npz", "xb") as fh:
        np.savez(fh, mu=np.float64(mu), lam=np.float64(bias_model.lam), user_bias=bias_model.user_bias, item_bias=bias_model.item_bias, mapping_version=np.str_(h.mapping_version), snapshot_id=np.str_(L.FINAL_ID))
    bias_sha = L.sha256_file(bias_dir / "bias_model.npz")
    bz = np.load(bias_dir / "bias_model.npz", allow_pickle=False)
    if not (np.array_equal(bz["user_bias"], bias_model.user_bias) and np.array_equal(bz["item_bias"], bias_model.item_bias) and float(bz["mu"]) == mu
            and bz["user_bias"].size == h.num_users and bz["item_bias"].size == h.num_items and np.isfinite(bz["user_bias"]).all() and np.isfinite(bz["item_bias"]).all()):
        raise SystemExit("bias artifact round trip / shape check failed")
    bias_manifest = {"file": "bias_model.npz", "sha256": bias_sha, "bytes": (bias_dir / "bias_model.npz").stat().st_size, "lambda": L.BIAS_LAMBDA, "max_iter": L.BIAS_MAX_ITER, "tol": L.BIAS_TOL,
                     "snapshot_id": L.FINAL_ID, "mapping_version": h.mapping_version, "num_users": h.num_users, "num_items": h.num_items, **binfo}
    L.write_json_exclusive(bias_dir / "bias_manifest.json", bias_manifest)
    timings["bias_and_global_mean"] = sum(binfo["timings_sec"].values())

    knn_dir = L.KNN_ROOT / L.FINAL_ID / bid / L.KNN_GRAPH_CONFIG
    ph, graph, kinfo = build_knn(h, knn_dir, {"benchmark_id": bid, "snapshot_id": L.FINAL_ID, "mapping_version": h.mapping_version, "cutoff_unix": h.cutoff_unix, "half_life_days_applied_at_scoring": L.KNN_HALF_LIFE})
    timings["itemknn_graph_total"] = sum(kinfo["timings_sec"].values())
    log["bias"], log["itemknn"] = bias_manifest, kinfo

    # ------------------------------------------------------------------ ALS artifacts trained in Docker (Stage B1): identity and integrity
    factor_dir = L.FACTORS_ROOT / L.FINAL_ID / bid
    als_info: Dict[str, Any] = {}
    validated: Dict[str, Any] = {}
    for fit in decl["frozen_model_set"]["als_fits"]:
        cid = fit["config_id"]
        d = factor_dir / cid
        tm = json.loads((d / TRAIN_MANIFEST_FILE).read_text())
        cfg = tm["config"]
        problems = []
        if tm.get("status") != "ok":
            problems.append("status")
        if tm["benchmark_id"] != bid or tm["snapshot_id"] != L.FINAL_ID or tm["mapping_version"] != h.mapping_version or tm["dataset_fingerprint"] != dataset_fp or tm["cutoff_unix"] != h.cutoff_unix:
            problems.append("identity (benchmark / snapshot / mapping / dataset / cutoff)")
        for k, v in fit["config"].items():
            if cfg.get(k) != v:
                problems.append(f"config.{k}")
        eff = tm["effective_spark_params"]
        if (eff["rank"], eff["regParam"], eff["maxIter"], eff["seed"], eff["implicitPrefs"]) != (cfg["rank"], cfg["reg_param"], 10, 42, cfg["implicitPrefs"]):
            problems.append("effective Spark parameters")
        if cfg["implicitPrefs"] and eff["alpha"] != cfg["alpha"]:
            problems.append("alpha")
        if "history artifacts only" not in tm["trained_on"]:
            problems.append("trained_on")
        ti = tm["training_input"]
        if ti["history_rows_total"] != exp["num_interactions"] or ti["history_rows_positive"] != exp["num_positive_interactions"]:
            problems.append("training input does not describe the final history")
        if not cfg["implicitPrefs"] and ti["num_rows"] != exp["num_interactions"]:
            problems.append("explicit model must train on every historical rating")
        if cfg["implicitPrefs"] and (ti["num_rows"] != exp["num_positive_interactions"] or ti["num_low_rating_rows_included"] != 0):
            problems.append("implicit model must train on exactly the positives")
        art = load_factors(d / tm["artifact"]["factors_file"], tm["artifact"]["factors_sha256"])
        if art.snapshot_id != L.FINAL_ID or art.mapping_version != h.mapping_version:
            problems.append("factor file snapshot / mapping")
        family = "als_implicit" if cfg["implicitPrefs"] else "als_explicit"
        arrays = read_training_arrays(h, family)
        coverage = check_factor_coverage(art, expected_factor_coverage(h, arrays))
        tin = validate_training_input(h, family)
        if tin["num_rows"] != ti["num_rows"]:
            problems.append("training input recomputation")
        vf = validate_factors(art, h, L.FINAL_ID)
        info = {"config_id": cid, "directory": str(d.relative_to(L.REPO)), "factors_sha256": tm["artifact"]["factors_sha256"], "factors_bytes": tm["artifact"]["factors_bytes"],
                "train_manifest_sha256": L.sha256_file(d / TRAIN_MANIFEST_FILE), "rank": vf.dim, "users_with_factor": int(vf.user_has_factor.sum()), "items_with_factor": int(vf.item_has_factor.sum()),
                "coverage": coverage, "spark_prediction_agreement": tm["validation"]["spark_prediction_agreement"], "normal_equation_check": tm["validation"]["normal_equation_check"],
                "artifact_round_trip_exact": tm["validation"]["artifact_round_trip_exact"], "timings_sec": tm["timings_sec"], "resources_after_fit": tm["resources_after_fit"],
                "train_git_revision": tm.get("git_revision"), "train_git_dirty": tm.get("git_dirty"), "problems": problems}
        if cfg["implicitPrefs"]:
            info["artifact_alignment"] = check_artifact_alignment(h, vf, ph)
        als_info[cid] = info
        validated[cid] = vf
        if problems:
            raise SystemExit(f"{cid}: final artifact verification failed: {problems}")
    log["als"] = als_info
    log["verification"] = {"history_only_fitting": True, "factor_artifacts_sha256_verified": True, "frozen_config_propagation": "trainer, manifest and declaration agree field by field for every ALS fit; ItemKNN L/gamma and bias lambda taken from the declaration constants"}

    rep = L.guard_report()
    L.disarm_guard()
    stat_after = L.stat_fingerprint(L.FINAL_EVAL_DIR)
    log["isolation"] = {**rep, "final_evaluation_files_stat_unchanged_since_declaration": stat_after == stat_before, "num_final_evaluation_files": len(stat_after)}
    if rep["blocked_attempts"] or rep["opened_under_final_evaluation"] or rep["opened_under_dev_snapshot_or_dev_artifacts"] or stat_after != stat_before:
        raise SystemExit(f"isolation check failed: {log['isolation']}")

    models = {
        "benchmark_id": bid, "declaration_sha256": decl["declaration_sha256"], "snapshot_id": L.FINAL_ID, "mapping_version": h.mapping_version, "dataset_fingerprint": dataset_fp, "cutoff_unix": h.cutoff_unix,
        "als": {cid: {k: v[k] for k in ("directory", "factors_sha256", "factors_bytes", "train_manifest_sha256", "rank", "users_with_factor", "items_with_factor")} for cid, v in als_info.items()},
        "itemknn": {"directory": str(knn_dir.relative_to(L.REPO)), "file_sha256": kinfo["manifest"]["file_sha256"], "graph_fingerprint": kinfo["manifest"]["graph_fingerprint"], "file_bytes": kinfo["manifest"]["file_bytes"],
                    "max_neighbors": L.KNN_L, "shrinkage": L.KNN_GAMMA, "half_life_days": L.KNN_HALF_LIFE, "nnz": kinfo["manifest"]["nnz"]},
        "bias": {"directory": str(bias_dir.relative_to(L.REPO)), "file": "bias_model.npz", "sha256": bias_sha, "lambda": L.BIAS_LAMBDA, "global_mean": mu},
    }
    out_dir = L.FINAL_MODELS_ROOT / L.FINAL_ID / bid
    L.write_json_exclusive(out_dir / "models_manifest.json", models)
    timings["total_stage_b2"] = time.perf_counter() - t_start
    log["peak_rss_bytes"] = L.peak_rss_bytes()
    log["models_manifest"] = str((out_dir / "models_manifest.json").relative_to(L.REPO))
    log["models_manifest_sha256"] = L.sha256_file(out_dir / "models_manifest.json")
    L.write_json_exclusive(L.RESULTS / "stage_b2_host_fit_and_verification.json", log)
    print(json.dumps({"models_manifest": log["models_manifest"], "timings_sec": timings, "isolation": {k: log["isolation"][k] for k in ("blocked_attempts", "final_evaluation_files_stat_unchanged_since_declaration")}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
