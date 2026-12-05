"""M1.1b smoke verification of scoring + metrics on the Development snapshot ONLY.

Synthetic, deterministic random factors -> NOT real model performance. Outputs must never
appear in experimental benchmark tables.

Run:  uv run python experiments/electronics/m1_1b/smoke_dev_snapshot.py
Writes: experiments/electronics/m1_1b/smoke_dev_snapshot.json
"""

from __future__ import annotations

import json
import resource
import sys
import time
import warnings
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/."
        )


import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.evaluation import (  # noqa: E402
    FactorArtifacts,
    evaluate_ranking,
    evaluate_rating_predictions,
    load_evaluation_snapshot,
    rank_static_order,
    rank_users,
    recommend_cohort,
    score_pairs,
    select_cohort,
    validate_factors,
)

SNAP_DIR = ROOT / "data/processed/protocol_v1/snapshots/dev_train_to_val"  # Dev ONLY
OUT = Path(__file__).with_name("smoke_dev_snapshot.json")
DIM, SEED = 32, 20240601


def peak_rss_mb() -> float:
    """Process peak RSS so far (ru_maxrss: bytes on macOS, KiB on Linux)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024.0 * 1024.0) if sys.platform == "darwin" else peak / 1024.0


rss_mb = peak_rss_mb


def main() -> None:
    report: dict = {"synthetic_smoke_test_not_model_performance": True, "snapshot_dir": str(SNAP_DIR.relative_to(ROOT))}
    t0 = time.perf_counter()
    snap = load_evaluation_snapshot(SNAP_DIR)
    assert snap.snapshot_id == "dev_train_to_val", "smoke test is restricted to the Development snapshot"
    h = snap.history
    report["load_snapshot_seconds"] = round(time.perf_counter() - t0, 3)
    rss_after_load = rss_mb()
    report["peak_rss_mb_after_snapshot_load"] = round(rss_after_load, 1)

    # ---- deterministic synthetic factors aligned with the historical mappings -------------
    rng = np.random.default_rng(SEED)
    pop = pq.read_table(SNAP_DIR / "history/item_popularity.parquet").to_pandas().sort_values("item_idx")
    item_has = pop["hist_pos_count"].to_numpy() >= 1  # implicit-ALS-like: positives needed
    user_has = h.user_hist_pos >= 1
    user_has &= rng.random(h.num_users) > 0.03  # extra random user dropout
    zero_users = rng.choice(np.flatnonzero(user_has), size=5, replace=False)
    u_rows = rng.permutation(np.flatnonzero(user_has))  # arbitrary artifact order
    i_rows = rng.permutation(np.flatnonzero(item_has))
    u_fac = (rng.standard_normal((u_rows.size, DIM)) * 0.3).astype(np.float32)
    i_fac = (rng.standard_normal((i_rows.size, DIM)) * 0.3).astype(np.float32)
    u_fac[np.isin(u_rows, zero_users)] = 0.0  # valid zero-valued factors
    art = FactorArtifacts(
        snapshot_id=snap.snapshot_id,
        mapping_version=h.mapping_version,
        user_indices=u_rows.astype(np.int32),
        user_factors=u_fac,
        item_indices=i_rows.astype(np.int32),
        item_factors=i_fac,
    )
    vf = validate_factors(art, h, snap.snapshot_id)
    report["factors"] = {
        "dim": DIM,
        "users_with_factor": int(vf.user_has_factor.sum()),
        "items_with_factor": int(vf.item_has_factor.sum()),
        "zero_valued_user_factors": int(zero_users.size),
        "num_users_history": h.num_users,
        "num_items_history": h.num_items,
    }

    # ---- scoring: Rule A (superset), Rule B derived, Rule B direct, cold ------------------
    t0 = time.perf_counter()
    rec_a = recommend_cohort(h, snap.snapshot_id, snap.cohorts["rule_a"], vf, "synthetic_random_factors")
    t_rule_a = time.perf_counter() - t0
    rss_after_a = rss_mb()
    rec_b = select_cohort(rec_a, snap.cohorts["rule_b"])
    t0 = time.perf_counter()
    rec_b_direct = recommend_cohort(h, snap.snapshot_id, snap.cohorts["rule_b"], vf, "synthetic_random_factors")
    t_rule_b_direct = time.perf_counter() - t0
    rows_differ = int((rec_b.items != rec_b_direct.items).any(axis=1).sum())
    t0 = time.perf_counter()
    rec_c = recommend_cohort(h, snap.snapshot_id, snap.cohorts["cold_users"], vf, "synthetic_random_factors")
    t_cold = time.perf_counter() - t0
    report["scoring"] = {
        "rule_a_seconds": round(t_rule_a, 2),
        "rule_b_direct_seconds": round(t_rule_b_direct, 2),
        "cold_seconds": round(t_cold, 2),
        "rule_a_stats": rec_a.stats,
        "rule_b_direct_stats": rec_b_direct.stats,
        "rule_b_selected_vs_direct_rows_differing": rows_differ,
        "rule_b_users": int(rec_b.items.shape[0]),
    }

    # ---- evaluation + validity/range checks ----------------------------------------------
    t0 = time.perf_counter()
    results = {
        "rule_a": evaluate_ranking(snap, rec_a),
        "rule_b": evaluate_ranking(snap, rec_b),
        "cold_users": evaluate_ranking(snap, rec_c),
    }
    report["evaluation_seconds"] = round(time.perf_counter() - t0, 2)
    checks = {}
    for name, res in results.items():
        m, refs = res["metrics"], res["references"]
        ok = all(0.0 <= v <= 1.0 and np.isfinite(v) for v in m.values())
        for k in (5, 10, 20):
            ok &= m[f"precision_at_{k}"] <= refs[f"oracle_precision_at_{k}"] + 1e-12
        checks[name] = {"all_metrics_finite_in_[0,1]": bool(ok)}
        cohort = snap.cohorts[name]
        checks[name]["population_preserved"] = bool(
            res["support"]["num_users"] == cohort.eval_user_ids.size
            and res["support"]["total_relevant_targets"] == cohort.target_item_indices.size
        )
    report["checks"] = checks
    peak_after_eval = peak_rss_mb()
    report["results"] = results

    # ---- sanity: random factors should score like random ranking on factor-backed users ---
    cohort = snap.cohorts["rule_a"]
    fac = rec_a.user_has_factor
    hit10 = np.zeros(cohort.eval_user_ids.size)
    exp_rand = np.zeros_like(hit10)
    for r in np.flatnonzero(fac):
        tg = cohort.target_item_indices[cohort.target_indptr[r] : cohort.target_indptr[r + 1]]
        hit10[r] = np.isin(rec_a.items[r, :10], tg).sum() / 10.0
        u = int(cohort.user_indices[r])
        seen = h.seen_indices[h.seen_indptr[u] : h.seen_indptr[u + 1]]
        backed_unseen = int(vf.item_has_factor.sum() - vf.item_has_factor[seen].sum())
        exp_rand[r] = vf.item_has_factor[tg].sum() / backed_unseen  # hit probability per slot
    report["random_factor_sanity_rule_a_factor_users"] = {
        "observed_precision_at_10": float(hit10[fac].mean()),
        "expected_precision_at_10_if_random_over_factor_backed_candidates": float(exp_rand[fac].mean()),
        "num_users": int(fac.sum()),
    }

    # ---- independent float64 reference on sampled users ----------------------------------
    sample = rng.choice(np.flatnonzero(rec_a.user_has_factor), size=40, replace=False)
    v64 = vf.item_factors.astype(np.float64)
    ref_warn_ctx = warnings.catch_warnings(record=True)
    ref_warnings = ref_warn_ctx.__enter__()
    warnings.simplefilter("always")
    n_set_mismatch = n_order_mismatch = 0
    worst_boundary_gap = 0.0
    max_abs_err = max_rel_err = 0.0
    for r in sample:
        u = int(rec_a.user_indices[r])
        s64 = v64 @ vf.user_factors[vf.user_factor_row[u]].astype(np.float64)
        seen_cols = vf.item_to_col[h.seen_indices[h.seen_indptr[u] : h.seen_indptr[u + 1]]]
        seen_cols = seen_cols[seen_cols >= 0]
        s64m = s64.copy()
        s64m[seen_cols] = -np.inf
        order = np.lexsort((np.arange(s64m.size), -s64m))[:20]
        ref_items = vf.item_cols[order]
        eng = rec_a.items[r]
        assert (rec_a.sources[r] == 0).all()
        if set(eng.tolist()) != set(ref_items.tolist()):
            n_set_mismatch += 1
            diff = set(eng.tolist()) ^ set(ref_items.tolist())
            gap = max(abs(s64[vf.item_to_col[i]] - s64m[order[-1]]) for i in diff)
            worst_boundary_gap = max(worst_boundary_gap, float(gap))
        elif not np.array_equal(eng, ref_items):
            n_order_mismatch += 1
        assert not set(eng.tolist()) & set(h.seen_indices[h.seen_indptr[u] : h.seen_indptr[u + 1]].tolist())
        s32 = (vf.user_factors[vf.user_factor_row[u]][None, :] @ vf.item_factors_t)[0].astype(np.float64)
        err = np.abs(s32 - s64)
        max_abs_err = max(max_abs_err, float(err.max()))
        max_rel_err = max(max_rel_err, float(err.max() / np.abs(s64).max()))
    ref_warn_ctx.__exit__(None, None, None)
    report["independent_float64_reference"] = {
        "sampled_users": int(sample.size),
        "top20_set_mismatches": n_set_mismatch,
        "top20_order_only_mismatches": n_order_mismatch,
        "worst_score_gap_at_set_mismatch": worst_boundary_gap,
        "max_abs_score_error_float32_vs_float64": max_abs_err,
        "max_abs_error_relative_to_max_abs_score": max_rel_err,
        "reference_matmul_fp_warnings_captured": len(ref_warnings),
    }

    # ---- batch-level float32 numerical check + FP-warning investigation -------------------
    batch_users = rec_a.user_indices[rec_a.user_has_factor][:512]
    ub = vf.user_factors[vf.user_factor_row[batch_users]]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s32 = ub @ vf.item_factors_t
    s64 = ub.astype(np.float64) @ vf.item_factors.astype(np.float64).T
    report["batch_matmul_check"] = {
        "shape": list(s32.shape),
        "all_finite": bool(np.isfinite(s32).all()),
        "max_abs_err_vs_float64": float(np.abs(s32 - s64).max()),
        "warnings_raised": [f"{w.category.__name__}: {w.message}" for w in caught],
        "numpy": np.__version__,
    }

    # ---- pairwise dot products (explicit-ALS support) on real warm pairs ------------------
    pairs = score_pairs(vf, snap.warm_rating_user_idx, snap.warm_rating_item_idx)
    n_missing = int(np.isnan(pairs).sum())
    report["pairwise"] = {
        "num_warm_pairs": int(pairs.size),
        "pairs_with_missing_factor": n_missing,
        "rating_eval_rejects_missing": False,
    }
    try:
        evaluate_rating_predictions(snap, pairs)
    except ValueError:
        report["pairwise"]["rating_eval_rejects_missing"] = True
    filled = np.where(np.isnan(pairs), snap.warm_rating_true.mean(), pairs)  # smoke only
    report["pairwise"]["rating_metrics_on_filled_synthetic_predictions"] = evaluate_rating_predictions(
        snap, filled, snap.warm_rating_user_idx, snap.warm_rating_item_idx
    )

    # ---- static first-K-unseen helper: validity only, no model metrics --------------------
    users = snap.cohorts["rule_a"].user_indices[:300]
    static = rank_static_order(h, h.hist_pop_order, users, 20)
    ok = True
    for row, u in zip(static, users):
        seen = set(h.seen_indices[h.seen_indptr[u] : h.seen_indptr[u + 1]].tolist())
        ref = [i for i in h.hist_pop_order.tolist() if i not in seen][:20]
        ok &= row.tolist() == ref
    report["static_helper_matches_reference_on_300_users"] = bool(ok)

    # ---- single-user path (serving-style call) is identical to the cohort path ------------
    r = int(np.flatnonzero(rec_a.user_has_factor)[7])
    one_items, one_src, _, _ = rank_users(h, rec_a.user_indices[r : r + 1], vf, 20, 512)
    report["single_user_call_equals_cohort_row"] = bool(np.array_equal(one_items[0], rec_a.items[r]))

    report["memory_mb"] = {
        "peak_rss_after_snapshot_load": round(rss_after_load, 1),
        "peak_rss_after_rule_a_scoring": round(rss_after_a, 1),
        "peak_rss_after_evaluation": round(peak_after_eval, 1),
        "process_peak_rss": round(peak_rss_mb(), 1),
    }
    _refuse_overwrite(OUT, kind="file")
    OUT.write_text(json.dumps(report, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(json.dumps({k: report[k] for k in ("scoring", "checks", "independent_float64_reference", "batch_matmul_check", "memory_mb", "pairwise", "static_helper_matches_reference_on_300_users", "single_user_call_equals_cohort_row")}, indent=2, default=str))


if __name__ == "__main__":
    main()
