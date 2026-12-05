#!/usr/bin/env python3
"""Subsequent-round Final Test evaluation for frozen temporal demand estimators.

Writes ONLY under experiments/electronics/electronics_final_experimental_closure/.
Does not modify original M2b Test artifacts.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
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

from typing import Any, Dict

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib import (
    BOOTSTRAP_N,
    BOOTSTRAP_SEED,
    DECL_DIR,
    FINAL_SNAPSHOT_DIR,
    M2B_PER_USER_RULE_B,
    M2B_RECENT90_METRICS,
    REF_TEST_RECENT_90D_NDCG10,
    REPO,
    RESULTS_DIR,
    compute_final_demand_scores,
    demand_item_order,
    git_status_summary,
    guard_accessed_paths,
    guard_blocked_count,
    install_read_guard,
    paired_bootstrap_ci,
    peak_rss_bytes,
    sha256_file,
    write_json,
)
from src.evaluation.metrics import _per_user_metrics, _validate_recommendations, evaluate_ranking
from src.evaluation.scoring import recommend_static_cohort, select_cohort
from src.evaluation.snapshots import load_evaluation_snapshot


def _per_user_ndcg10(snapshot, recs) -> np.ndarray:
    cohort, hits = _validate_recommendations(snapshot, recs, (10,))
    rel = np.diff(cohort.target_indptr).astype(np.int64)
    return _per_user_metrics(hits, rel, (10,))["ndcg_at_10"]


def _metric_subset(block: Dict[str, Any]) -> Dict[str, Any]:
    """Keep headline metrics + segment/tier diagnostics without huge nested refs."""
    out = {
        "support": block.get("support"),
        "metrics": block.get("metrics"),
        "references": block.get("references"),
        "user_activity_segments": {},
        "zero_positive_history_segment": None,
        "item_popularity_tiers": block.get("item_popularity_tiers"),
    }
    segs = block.get("user_activity_segments") or {}
    for b, seg in segs.items():
        out["user_activity_segments"][b] = {
            "support": seg.get("support"),
            "metrics": seg.get("metrics"),
        }
    z = block.get("zero_positive_history_segment")
    if z is not None:
        out["zero_positive_history_segment"] = {
            "support": z.get("support"),
            "metrics": z.get("metrics"),
        }
    return out


def main() -> None:
    for _name in (
        "subsequent_round_test_results.json",
        "subsequent_round_test_summary.json",
        "per_user_ndcg10.npz",
        "demand_scores_final.npz",
    ):
        _refuse_overwrite(RESULTS_DIR / _name, kind="result")
    t0 = time.perf_counter()
    decl_path = DECL_DIR / "subsequent_round_evaluation_declaration.json"
    if not decl_path.exists():
        raise SystemExit("Declaration missing; run 01_make_declaration.py first")
    decl = json.loads(decl_path.read_text())
    if not decl.get("frozen_before_final_scoring"):
        raise SystemExit("Declaration not marked frozen_before_final_scoring")

    install_read_guard()

    snapshot = load_evaluation_snapshot(FINAL_SNAPSHOT_DIR)
    hist = snapshot.history
    if snapshot.snapshot_id != "final_trainval_to_test":
        raise RuntimeError(f"Unexpected snapshot_id={snapshot.snapshot_id}")
    if hist.mapping_version != decl["mapping_version"]:
        raise RuntimeError("Mapping version mismatch vs declaration")
    if int(hist.cutoff_unix) != int(decl["cutoff_unix"]):
        raise RuntimeError("Cutoff mismatch vs declaration")

    demand = compute_final_demand_scores(hist)
    hist_pos = demand["hist_pos_count_int"]

    # Integrity: reconstructed recent_90d order must match frozen HistoryArtifacts
    order_90 = demand_item_order(demand["recent_90d_pos"], hist_pos)
    if not np.array_equal(order_90, hist.recent_pop_order):
        raise RuntimeError(
            "Reconstructed recent_90d_pos order does not match HistoryArtifacts.recent_pop_order"
        )

    orders = {
        "recent_30d_pos": demand_item_order(demand["recent_30d_pos"], hist_pos),
        "exp_decay_hl30d_pos": demand_item_order(demand["exp_decay_hl30d_pos"], hist_pos),
        "recent_90d_pos": order_90,
    }

    rule_a = snapshot.cohorts["rule_a"]
    rule_b = snapshot.cohorts["rule_b"]
    cold = snapshot.cohorts["cold_users"]

    # Evaluate new estimators
    results: Dict[str, Any] = {}
    per_user: Dict[str, Dict[str, np.ndarray]] = {}
    top20_paths: Dict[str, str] = {}

    for eid in ("recent_30d_pos", "exp_decay_hl30d_pos"):
        ord_i = orders[eid]
        recs_a = recommend_static_cohort(hist, snapshot.snapshot_id, rule_a, ord_i, eid, k=20)
        recs_b = select_cohort(recs_a, rule_b)
        recs_c = recommend_static_cohort(hist, snapshot.snapshot_id, cold, ord_i, eid, k=20)

        ev_a = evaluate_ranking(snapshot, recs_a)
        ev_b = evaluate_ranking(snapshot, recs_b)
        ev_c = evaluate_ranking(snapshot, recs_c)

        ndcg_a = _per_user_ndcg10(snapshot, recs_a)
        ndcg_b = _per_user_ndcg10(snapshot, recs_b)
        ndcg_c = _per_user_ndcg10(snapshot, recs_c)
        per_user[eid] = {"rule_a": ndcg_a, "rule_b": ndcg_b, "cold_users": ndcg_c}

        # Activity-bin means
        act = {}
        for b in sorted(set(rule_b.activity_bins.tolist())):
            m = rule_b.activity_bins == b
            act[b] = {
                "num_users": int(m.sum()),
                "ndcg_at_10": float(ndcg_b[m].mean()) if m.any() else None,
            }

        score = demand[eid]
        results[eid] = {
            "score_summary": {
                "n_items": int(score.size),
                "n_nonzero": int((score > 0).sum()),
                "nonzero_share": float((score > 0).mean()),
                "sum": float(score.sum()),
                "max": float(score.max()),
            },
            "ranking": {
                "rule_b": _metric_subset(ev_b),
                "rule_a": _metric_subset(ev_a),
                "cold_users": _metric_subset(ev_c),
            },
            "rule_b_activity_bin_ndcg10": act,
            "top20_jaccard_vs_recent90_catalog": float(
                len(set(ord_i[:20].tolist()) & set(order_90[:20].tolist()))
                / len(set(ord_i[:20].tolist()) | set(order_90[:20].tolist()))
            ),
            "top10_jaccard_vs_recent90_catalog": float(
                len(set(ord_i[:10].tolist()) & set(order_90[:10].tolist()))
                / len(set(ord_i[:10].tolist()) | set(order_90[:10].tolist()))
            ),
        }

        npz_path = RESULTS_DIR / f"top20_{eid}.npz"
        np.savez_compressed(
            npz_path,
            eval_user_ids=recs_b.eval_user_ids,
            user_indices=recs_b.user_indices,
            items=recs_b.items,
            sources=recs_b.sources,
            model_name=np.array(eid),
            snapshot_id=np.array(snapshot.snapshot_id),
            mapping_version=np.array(hist.mapping_version),
            cohort_name=np.array("rule_b"),
        )
        top20_paths[eid] = str(npz_path.relative_to(REPO))

    # Preserved M2b recent_90d reference
    m2b_metrics = json.loads(M2B_RECENT90_METRICS.read_text())
    m2b_ndcg = float(m2b_metrics["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"])
    if abs(m2b_ndcg - REF_TEST_RECENT_90D_NDCG10) > 1e-12:
        raise RuntimeError("M2b recent_90d Test metric drifted from preserved reference")

    m2b_pu = np.load(M2B_PER_USER_RULE_B)
    if not np.array_equal(m2b_pu["eval_user_ids"], rule_b.eval_user_ids):
        raise RuntimeError("M2b per-user Rule B user identity mismatch vs Final snapshot")
    ref_ndcg_b = m2b_pu["recent_popularity__ndcg_at_10"].astype(np.float64)
    if abs(float(ref_ndcg_b.mean()) - m2b_ndcg) > 1e-12:
        raise RuntimeError("M2b per-user mean NDCG disagrees with ranking_metrics.json")

    # Also recompute recent_90d on Final for cold/Rule A paired arrays and integrity
    recs90_a = recommend_static_cohort(
        hist, snapshot.snapshot_id, rule_a, orders["recent_90d_pos"], "recent_90d_pos", k=20
    )
    recs90_b = select_cohort(recs90_a, rule_b)
    recs90_c = recommend_static_cohort(
        hist, snapshot.snapshot_id, cold, orders["recent_90d_pos"], "recent_90d_pos", k=20
    )
    ev90_b = evaluate_ranking(snapshot, recs90_b)
    recomputed_ndcg = float(ev90_b["metrics"]["ndcg_at_10"])
    if abs(recomputed_ndcg - m2b_ndcg) > 1e-12:
        raise RuntimeError(
            f"Recomputed recent_90d Test NDCG {recomputed_ndcg} != preserved {m2b_ndcg}"
        )
    ndcg90_a = _per_user_ndcg10(snapshot, recs90_a)
    ndcg90_b = _per_user_ndcg10(snapshot, recs90_b)
    ndcg90_c = _per_user_ndcg10(snapshot, recs90_c)
    if not np.allclose(ndcg90_b, ref_ndcg_b, rtol=0, atol=1e-15):
        # Allow tiny float path differences; require exact mean and near-exact arrays
        max_abs = float(np.max(np.abs(ndcg90_b - ref_ndcg_b)))
        if max_abs > 1e-12:
            raise RuntimeError(f"Per-user recent_90d NDCG mismatch max_abs={max_abs}")

    per_user["recent_90d_pos"] = {
        "rule_a": ndcg90_a,
        "rule_b": ndcg90_b,
        "cold_users": ndcg90_c,
    }

    # Paired comparisons
    comparisons: Dict[str, Any] = {}
    pairs = [
        ("recent_30d_pos", "recent_90d_pos", 0),
        ("exp_decay_hl30d_pos", "recent_90d_pos", 1),
        ("recent_30d_pos", "exp_decay_hl30d_pos", 2),
    ]
    for a_name, b_name, seed_off in pairs:
        comparisons[f"{a_name}__vs__{b_name}"] = {
            "rule_b": paired_bootstrap_ci(
                per_user[a_name]["rule_b"],
                per_user[b_name]["rule_b"],
                BOOTSTRAP_N,
                BOOTSTRAP_SEED + seed_off,
            ),
            "rule_a": paired_bootstrap_ci(
                per_user[a_name]["rule_a"],
                per_user[b_name]["rule_a"],
                BOOTSTRAP_N,
                BOOTSTRAP_SEED + 10 + seed_off,
            ),
            "cold_users": paired_bootstrap_ci(
                per_user[a_name]["cold_users"],
                per_user[b_name]["cold_users"],
                BOOTSTRAP_N,
                BOOTSTRAP_SEED + 20 + seed_off,
            ),
        }
        # Activity-bin paired diffs on Rule B
        act_diff = {}
        for b in sorted(set(rule_b.activity_bins.tolist())):
            m = rule_b.activity_bins == b
            da = per_user[a_name]["rule_b"][m]
            db = per_user[b_name]["rule_b"][m]
            d = da - db
            act_diff[b] = {
                "num_users": int(m.sum()),
                "mean_a": float(da.mean()),
                "mean_b": float(db.mean()),
                "mean_diff": float(d.mean()),
                "rel_diff": float(d.mean() / db.mean()) if db.mean() != 0 else None,
            }
        comparisons[f"{a_name}__vs__{b_name}"]["rule_b_by_activity"] = act_diff

    # Persist per-user arrays for later engineering / paired reuse
    pu_path = RESULTS_DIR / "per_user_ndcg10.npz"
    np.savez_compressed(
        pu_path,
        eval_user_ids_rule_b=rule_b.eval_user_ids,
        user_indices_rule_b=rule_b.user_indices,
        activity_bins_rule_b=rule_b.activity_bins,
        recent_30d_pos__rule_b=per_user["recent_30d_pos"]["rule_b"],
        exp_decay_hl30d_pos__rule_b=per_user["exp_decay_hl30d_pos"]["rule_b"],
        recent_90d_pos__rule_b=per_user["recent_90d_pos"]["rule_b"],
        recent_30d_pos__rule_a=per_user["recent_30d_pos"]["rule_a"],
        exp_decay_hl30d_pos__rule_a=per_user["exp_decay_hl30d_pos"]["rule_a"],
        recent_90d_pos__rule_a=per_user["recent_90d_pos"]["rule_a"],
        recent_30d_pos__cold=per_user["recent_30d_pos"]["cold_users"],
        exp_decay_hl30d_pos__cold=per_user["exp_decay_hl30d_pos"]["cold_users"],
        recent_90d_pos__cold=per_user["recent_90d_pos"]["cold_users"],
        eval_user_ids_rule_a=rule_a.eval_user_ids,
        eval_user_ids_cold=cold.eval_user_ids,
    )

    # Demand score artifacts (item-level)
    scores_path = RESULTS_DIR / "demand_scores_final.npz"
    np.savez_compressed(
        scores_path,
        recent_30d_pos=demand["recent_30d_pos"],
        exp_decay_hl30d_pos=demand["exp_decay_hl30d_pos"],
        recent_90d_pos=demand["recent_90d_pos"],
        hist_pos_count=hist_pos,
        order_recent_30d_pos=orders["recent_30d_pos"],
        order_exp_decay_hl30d_pos=orders["exp_decay_hl30d_pos"],
        order_recent_90d_pos=orders["recent_90d_pos"],
        cutoff_unix=np.array(hist.cutoff_unix, dtype=np.int64),
        mapping_version=np.array(hist.mapping_version),
    )

    headline = {
        "recent_30d_pos": {
            "rule_b_ndcg_at_10": results["recent_30d_pos"]["ranking"]["rule_b"]["metrics"]["ndcg_at_10"],
            "rule_a_ndcg_at_10": results["recent_30d_pos"]["ranking"]["rule_a"]["metrics"]["ndcg_at_10"],
            "cold_ndcg_at_10": results["recent_30d_pos"]["ranking"]["cold_users"]["metrics"]["ndcg_at_10"],
        },
        "exp_decay_hl30d_pos": {
            "rule_b_ndcg_at_10": results["exp_decay_hl30d_pos"]["ranking"]["rule_b"]["metrics"]["ndcg_at_10"],
            "rule_a_ndcg_at_10": results["exp_decay_hl30d_pos"]["ranking"]["rule_a"]["metrics"]["ndcg_at_10"],
            "cold_ndcg_at_10": results["exp_decay_hl30d_pos"]["ranking"]["cold_users"]["metrics"]["ndcg_at_10"],
        },
        "recent_90d_pos_preserved_m2b": {
            "rule_b_ndcg_at_10": m2b_ndcg,
            "rule_a_ndcg_at_10": float(m2b_metrics["cohorts"]["rule_a"]["metrics"]["ndcg_at_10"]),
            "source": str(M2B_RECENT90_METRICS),
            "sha256": sha256_file(M2B_RECENT90_METRICS),
            "recomputed_integrity_match": True,
        },
    }

    out_obj = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "declaration_sha256": decl["declaration_sha256"],
        "git": git_status_summary(),
        "snapshot_id": snapshot.snapshot_id,
        "cutoff_unix": int(hist.cutoff_unix),
        "mapping_version": hist.mapping_version,
        "populations": {
            "rule_b_users": int(rule_b.eval_user_ids.size),
            "rule_a_users": int(rule_a.eval_user_ids.size),
            "cold_users": int(cold.eval_user_ids.size),
            "catalog_size": int(hist.num_items),
            "history_positives": int(demand["n_positives_total"]),
            "history_positives_in_30d_window": int(demand["n_positives_30d"]),
        },
        "demand_construction": {
            "recent_30d_window_start_unix": demand["window_30d_start_unix"],
            "recent_30d_window_end_unix_exclusive": demand["window_30d_end_unix_exclusive"],
            "exp_decay_half_life_days": demand["half_life_days"],
            "positive_only": True,
            "tie_break": "(-D_i, -hist_pos_count, item_idx)",
            "recent_90d_order_matches_frozen_history": True,
        },
        "estimators": results,
        "headline": headline,
        "paired_comparisons": comparisons,
        "artifacts": {
            "per_user_ndcg10": str(pu_path),
            "demand_scores_final": str(scores_path),
            "top20": top20_paths,
        },
        "data_access_log": {
            "guard_blocked_count": guard_blocked_count(),
            "accessed_paths": guard_accessed_paths(),
            "movielens_blocked": True,
            "wrote_into_m2b_artifacts": False,
            "results_namespace": str(RESULTS_DIR),
        },
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "peak_rss_mib": round(peak_rss_bytes() / (1024 * 1024), 2),
    }

    out = RESULTS_DIR / "subsequent_round_test_results.json"
    write_json(out, out_obj, overwrite=False)

    # Compact summary for quick reading / manifest
    summary = {
        "declaration_sha256": decl["declaration_sha256"],
        "snapshot_id": snapshot.snapshot_id,
        "primary_metric": "rule_b_macro_binary_ndcg_at_10",
        "headline_rule_b_ndcg_at_10": {
            "recent_30d_pos": headline["recent_30d_pos"]["rule_b_ndcg_at_10"],
            "exp_decay_hl30d_pos": headline["exp_decay_hl30d_pos"]["rule_b_ndcg_at_10"],
            "recent_90d_pos_m2b_preserved": headline["recent_90d_pos_preserved_m2b"]["rule_b_ndcg_at_10"],
        },
        "paired_rule_b": {
            k: {
                "obs_diff": v["rule_b"]["obs_diff"],
                "obs_rel_diff": v["rule_b"]["obs_rel_diff"],
                "ci95_diff": v["rule_b"]["ci95_diff"],
                "ci95_rel_diff": v["rule_b"]["ci95_rel_diff"],
            }
            for k, v in comparisons.items()
        },
        "full_results_path": str(out),
    }
    write_json(RESULTS_DIR / "subsequent_round_test_summary.json", summary, overwrite=False)

    print(json.dumps(summary["headline_rule_b_ndcg_at_10"], indent=2))
    print("paired_rule_b:")
    print(json.dumps(summary["paired_rule_b"], indent=2))
    print(f"Wrote {out} in {out_obj['runtime_sec']}s | peak_rss={out_obj['peak_rss_mib']} MiB")
    print(f"guard_blocked={out_obj['data_access_log']['guard_blocked_count']}")


if __name__ == "__main__":
    main()
