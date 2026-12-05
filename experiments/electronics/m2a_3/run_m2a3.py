"""M2a.3 driver (host, Validation only).

  PYTHONPATH=. uv run python experiments/electronics/m2a_3/run_m2a3.py A        # Xt X once, four conventional graphs/runs
  PYTHONPATH=. uv run python experiments/electronics/m2a_3/run_m2a3.py anchor   # freeze the Stage A winner (stage_b_anchor.json)
  PYTHONPATH=. uv run python experiments/electronics/m2a_3/run_m2a3.py B        # two temporal runs on the anchor's exact graph

Every stage re-verifies the design declaration hash first. Outputs: results/stage_A.json, stage_B.json,
artifacts/protocol_v1/itemknn/dev_train_to_val/<benchmark_id>/<config_id>/ (graph + manifest), one run per
configuration under artifacts/protocol_v1/runs/dev_train_to_val/itemknn/<run_id>/.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from datetime import datetime, timezone

import numpy as np

from m2a3_lib import ANCHOR_FILE, GRAPH_ROOT, REPO, RESULTS, RUNS_ROOT, load_declaration, load_refs, load_snapshot

from src.evaluation.itemknn_benchmark import (
    evaluate_knn_config,
    knn_config_id,
    peak_rss_bytes,
    select_best_knn,
    verify_cold_equivalence,
    verify_graph_sample,
)
from src.evaluation.reporting import write_json_once
from src.models.itemknn import (
    NeighborGraph,
    build_neighbor_graph,
    cooccurrence_counts,
    load_graph,
    load_positive_history,
    save_graph_once,
    similarity_edges,
)

QUANTILES = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
QNAMES = ("min", "p05", "p25", "p50", "p75", "p95", "p99", "max")


def dist(x: np.ndarray) -> dict:
    if x.size == 0:
        return {}
    q = np.quantile(x, QUANTILES)
    return {"mean": float(x.mean()), **{n: float(v) for n, v in zip(QNAMES, q)}}


def graph_stats(graph: NeighborGraph, C_keys: np.ndarray, C_data: np.ndarray, n_items: int) -> dict:
    counts = graph.neighbor_counts
    rows = np.repeat(np.arange(n_items, dtype=np.int64), counts)
    keys = rows * n_items + graph.indices.astype(np.int64)
    pos = np.searchsorted(C_keys, keys)
    if graph.nnz and not np.array_equal(C_keys[pos], keys):
        raise RuntimeError("retained edge missing from the co-occurrence matrix")
    support = C_data[pos]
    nb_bytes = int(graph.indptr.nbytes + graph.indices.nbytes + graph.data.nbytes)
    asym = int(np.count_nonzero(~np.isin(graph.indices.astype(np.int64) * n_items + rows, keys)))
    return {
        "max_neighbors": graph.max_neighbors,
        "shrinkage": graph.shrinkage,
        "nnz": graph.nnz,
        "items_total": n_items,
        "items_with_at_least_one_neighbor": int((counts > 0).sum()),
        "items_without_neighbors": int((counts == 0).sum()),
        "items_at_neighbor_cap": int((counts == graph.max_neighbors).sum()),
        "neighbor_count_distribution": dist(counts[counts > 0].astype(np.float64)),
        "retained_edge_support_distribution": dist(support.astype(np.float64)),
        "retained_edge_support_share_eq1": float((support == 1).mean()),
        "retained_edge_support_share_ge3": float((support >= 3).mean()),
        "similarity_distribution": dist(graph.data),
        "sparsity_density_over_all_cells": float(graph.nnz / (n_items * n_items)),
        "in_memory_bytes": nb_bytes,
        "dense_equivalent_bytes_float64": int(n_items) ** 2 * 8,
        "asymmetric_edges_without_reverse_edge": asym,
        "asymmetric_edge_share": float(asym / graph.nnz) if graph.nnz else None,
    }


def stage_a(decl: dict) -> None:
    snap, refs = load_snapshot(), load_refs()
    h = snap.history
    bid = decl["benchmark_id"]
    out_path = RESULTS / "stage_A.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; Stage A already ran")
    log: dict = {"benchmark_id": bid, "declaration_sha256": decl["declaration_sha256"], "stage": "A", "timings_sec": {}, "rss": {}}
    t0 = time.perf_counter()
    ph = load_positive_history(h)
    log["timings_sec"]["positive_history_and_matrix_build"] = time.perf_counter() - t0
    log["rss"]["after_matrix_bytes"] = peak_rss_bytes()

    t0 = time.perf_counter()
    C, est = cooccurrence_counts(ph)
    log["timings_sec"]["cooccurrence"] = time.perf_counter() - t0
    log["rss"]["after_cooccurrence_bytes"] = peak_rss_bytes()
    n_items = ph.num_items
    coo = C.tocoo()
    c_keys = coo.row.astype(np.int64) * n_items + coo.col.astype(np.int64)
    c_data = coo.data
    off = coo.row != coo.col
    log["cooccurrence"] = {
        **est,
        "memory_bytes_csr": int(C.data.nbytes + C.indices.nbytes + C.indptr.nbytes),
        "off_diagonal_support_distribution": dist(coo.data[off].astype(np.float64)),
        "off_diagonal_support_share_eq1": float((coo.data[off] == 1).mean()),
        "off_diagonal_support_share_ge3": float((coo.data[off] >= 3).mean()),
        "off_diagonal_support_share_ge10": float((coo.data[off] >= 10).mean()),
        "max_off_diagonal_support": int(coo.data[off].max()),
    }

    graphs, graph_infos = {}, {}
    for gamma in sorted({c["shrinkage"] for c in decl["stage_a"]["configurations"]}):
        t0 = time.perf_counter()
        r, c, s, _ = similarity_edges(C, gamma)
        t_sim = time.perf_counter() - t0
        t0 = time.perf_counter()
        g200 = build_neighbor_graph(r, c, s, n_items, 200, gamma)
        t_build = time.perf_counter() - t0
        t0 = time.perf_counter()
        g50 = g200.truncate(50)
        t_trunc = time.perf_counter() - t0
        for g, tb in ((g50, t_build + t_trunc), (g200, t_build)):
            cid = knn_config_id(g.max_neighbors, gamma)
            info = graph_stats(g, c_keys, c_data, n_items)
            info.update({"similarity_edges_seconds": t_sim, "graph_build_seconds_from_edges": tb,
                         "derived_by_truncation_of_top200": g.max_neighbors == 50, "truncation_seconds": t_trunc if g.max_neighbors == 50 else None,
                         "edges_before_truncation": int(r.size), "peak_rss_bytes_after_build": peak_rss_bytes()})
            t0 = time.perf_counter()
            manifest = save_graph_once(g, GRAPH_ROOT / bid / cid, extra={"config_id": cid, "benchmark_id": bid})
            info["save_seconds"] = time.perf_counter() - t0
            info["artifact"] = {k: manifest[k] for k in ("file_sha256", "graph_fingerprint", "file_bytes")}
            info["artifact_dir"] = str((GRAPH_ROOT / bid / cid).relative_to(REPO))
            graphs[cid], graph_infos[cid] = g, info
        del r, c, s
    log["graphs"] = graph_infos
    log["rss"]["after_graphs_bytes"] = peak_rss_bytes()

    t0 = time.perf_counter()
    first = graphs[knn_config_id(50, 0.0)]
    log["graph_verification_L50_g0"] = verify_graph_sample(h, ph, first)
    log["graph_verification_L200_g10"] = verify_graph_sample(h, ph, graphs[knn_config_id(200, 10.0)])
    log["timings_sec"]["graph_sample_verification"] = time.perf_counter() - t0
    bad = {k: v for k, v in log.items() if k.startswith("graph_verification") and (v["neighbor_list_mismatches"] or not v["zero_support_items_have_no_neighbors"])}
    if bad:
        raise SystemExit(f"Independent graph verification failed: {bad}")
    log["cold_equivalence"] = verify_cold_equivalence(snap, ph, first, refs["historical_popularity"]["cohorts"]["cold_users"])

    rows = []
    for cfg in decl["stage_a"]["configurations"]:
        cid = cfg["config_id"]
        row = {"run": cfg["run"], "config_id": cid, "max_neighbors": cfg["max_neighbors"], "shrinkage": cfg["shrinkage"]}
        try:
            res = evaluate_knn_config(
                snap, ph, graphs[cid], RUNS_ROOT, bid, refs, config_id=cid, stage="A", graph_info=graph_infos[cid],
            )
            row.update(status="ok", run_id=res["run_id"], run_dir=str(res["run_dir"]), mlflow_run_id=res["mlflow_run_id"],
                       ndcg_at_10_rule_b=res["ndcg_at_10_rule_b"], timings_sec=res["timings"])
        except Exception as exc:  # recorded, never silently skipped
            row.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        rows.append(row)
        print(f"run {row['run']} {cid}: {row['status']}", row.get("ndcg_at_10_rule_b"), flush=True)
    log["runs"] = rows
    log["peak_rss_bytes_end"] = peak_rss_bytes()
    log["finished_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_json_once(out_path, log)


def anchor(decl: dict) -> None:
    sa = json.loads((RESULTS / "stage_A.json").read_text())
    sel = select_best_knn(sa["runs"])
    if sel["status"] != "selected":
        write_json_once(ANCHOR_FILE, {"declaration_sha256": decl["declaration_sha256"], "status": "stage_b_skipped_no_valid_stage_a_configuration"})
        raise SystemExit("No successful Stage A configuration: Stage B skipped")
    w = sel["winner"]
    info = sa["graphs"][w["config_id"]]
    payload = {
        "declaration_sha256": decl["declaration_sha256"], "benchmark_id": decl["benchmark_id"], "status": "anchor_selected",
        "anchor_run": w["run"], "anchor_config_id": w["config_id"], "anchor_max_neighbors": w["max_neighbors"],
        "anchor_shrinkage": w["shrinkage"], "anchor_ndcg_at_10_rule_b": w["ndcg_at_10_rule_b"],
        "exact_ties_with_runs": sel["exact_ties_with_runs"], "graph_artifact_dir": info["artifact_dir"],
        "graph_file_sha256": info["artifact"]["file_sha256"], "graph_fingerprint": info["artifact"]["graph_fingerprint"],
        "stage_a_table": [{k: r.get(k) for k in ("run", "config_id", "status", "ndcg_at_10_rule_b", "max_neighbors", "shrinkage")} for r in sa["runs"]],
        "temporal_config_ids": [knn_config_id(w["max_neighbors"], w["shrinkage"], hl["half_life_days"]) for hl in decl["stage_b"]["configurations"]],
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": "anchor fixed here; not to be redefined after observing Stage B",
    }
    write_json_once(ANCHOR_FILE, payload)
    print(json.dumps({k: payload[k] for k in ("anchor_run", "anchor_config_id", "anchor_ndcg_at_10_rule_b", "exact_ties_with_runs")}, indent=1))


def stage_b(decl: dict) -> None:
    snap, refs = load_snapshot(), load_refs()
    h = snap.history
    bid = decl["benchmark_id"]
    out_path = RESULTS / "stage_B.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; Stage B already ran")
    a = json.loads(ANCHOR_FILE.read_text())
    if a.get("status") != "anchor_selected" or a["declaration_sha256"] != decl["declaration_sha256"]:
        raise SystemExit("Stage B requires a frozen anchor for this declaration")
    ph = load_positive_history(h)
    graph = load_graph(REPO / a["graph_artifact_dir"], h.num_items, a["anchor_max_neighbors"], a["anchor_shrinkage"])
    if graph.fingerprint() != a["graph_fingerprint"]:
        raise SystemExit("Anchor graph fingerprint mismatch")
    sa = json.loads((RESULTS / "stage_A.json").read_text())
    graph_info = sa["graphs"][a["anchor_config_id"]]
    rows = []
    for cfg in decl["stage_b"]["configurations"]:
        hl = cfg["half_life_days"]
        cid = knn_config_id(a["anchor_max_neighbors"], a["anchor_shrinkage"], hl)
        row = {"run": cfg["run"], "config_id": cid, "half_life_days": hl, "anchor_config_id": a["anchor_config_id"],
               "max_neighbors": a["anchor_max_neighbors"], "shrinkage": a["anchor_shrinkage"]}
        try:
            res = evaluate_knn_config(
                snap, ph, graph, RUNS_ROOT, bid, refs, config_id=cid, stage="B", half_life_days=hl,
                graph_info=graph_info, anchor_config_id=a["anchor_config_id"],
            )
            row.update(status="ok", run_id=res["run_id"], run_dir=str(res["run_dir"]), mlflow_run_id=res["mlflow_run_id"],
                       ndcg_at_10_rule_b=res["ndcg_at_10_rule_b"], timings_sec=res["timings"])
        except Exception as exc:
            row.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        rows.append(row)
        print(f"run {row['run']} {cid}: {row['status']}", row.get("ndcg_at_10_rule_b"), flush=True)
    write_json_once(out_path, {"benchmark_id": bid, "declaration_sha256": decl["declaration_sha256"], "stage": "B",
                               "anchor": a, "runs": rows, "peak_rss_bytes_end": peak_rss_bytes(),
                               "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})


def main() -> int:
    decl = load_declaration()
    RESULTS.mkdir(parents=True, exist_ok=True)
    {"A": stage_a, "anchor": anchor, "B": stage_b}[sys.argv[1]](decl)
    return 0


if __name__ == "__main__":
    sys.exit(main())
