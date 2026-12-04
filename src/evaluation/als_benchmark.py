"""M2a Validation benchmark of collaborative filtering (ALS) on the Development snapshot ONLY.

Stage 2 of M2a (plain NumPy, no Spark): load the factors exported by
`src.models.als_protocol.train_and_export_one`, score the common candidate set with the exact
full-catalog engine, and report ranking (Rule A generated once, Rule B derived by
`select_cohort`) and, for Explicit ALS, rating metrics on the exact warm-pair population.

Cold users cannot be personalized by either family (no factor): their lists equal the
Historical Popularity fallback. They are therefore *not* re-evaluated for every configuration;
the stored M1.2 Historical Popularity cold-user result is the reference, and the equivalence of the
ALS engine path with that reference is verified once per family (`verify_cold_fallback_equivalence`).
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from loguru import logger

from src.evaluation.baseline_benchmark import (
    DEV_SNAPSHOT_ID,
    EXPECTED_DEV_POPULATIONS,
    _Warnings,
    population_check,
    verify_frozen_popularity,
)
from src.evaluation.metrics import K_VALUES, EvaluationInputError, evaluate_ranking
from src.evaluation.reporting import (
    MLFLOW_EXPERIMENT,
    PRIMARY_COHORT,
    PRIMARY_METRIC,
    RUN_BENCHMARK,
    RUN_SMOKE,
    evaluate_rating_boundary,
    flatten_scalar_metrics,
    fp_warning_total,
    log_run_to_mlflow,
    ndcg10_lift,
    read_dataset_fingerprint,
    write_json_once,
    write_run,
)
from src.evaluation.scoring import (
    SOURCE_MODEL,
    SOURCE_USER_FALLBACK,
    FactorArtifacts,
    ModelValidationError,
    recommend_cohort,
    score_pairs,
    select_cohort,
    validate_factors,
)
from src.evaluation.snapshots import EvaluationSnapshot
from src.models.als_protocol import (
    FACTORS_FILE,
    FAMILIES,
    FAMILY_EXPLICIT,
    FAMILY_IMPLICIT,
    GLOBAL_SEED,
    TRAIN_MANIFEST_FILE,
    AlsConfig,
    assert_dev_snapshot,
    declared_grid,
    factor_row_lookup,
    grid_declaration,
    load_factors,
)

CANONICAL_BASELINE_SUMMARY_ID = "20261203T222723Z_60db58f1"
CANONICAL_BASELINE_BENCHMARK_ID = "20261203T222701Z_42e47b17"
ALS_SUMMARY_FAMILY = "als_benchmark"
FROZEN_REFERENCE_ROUNDED = {
    "recent_popularity_rule_b_ndcg_at_10": 0.02381,
    "global_mean_rmse": 1.15689,
    "user_item_bias_lambda5_rmse": 1.08466,
}
VERIFY_USERS = 60
SCORE_REL_TOL = 1e-5  # relative tolerance for float32-vs-float64 score agreement / near-tie tolerance


def new_benchmark_id(smoke: bool = False) -> str:
    return ("SMOKE_" if smoke else "M2A_") + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]


def assert_benchmark_namespace_isolated(
    snapshot_id: str, runs_root: Path, factors_root: Optional[Path] = None
) -> None:
    r_parts = Path(runs_root).resolve().parts
    f_parts = Path(factors_root).resolve().parts if factors_root is not None else ()
    if snapshot_id.startswith("ml1m_") and ("protocol_v1" in r_parts or "protocol_v1" in f_parts):
        raise ValueError(
            f"Refusing to mix MovieLens snapshot {snapshot_id!r} with protocol_v1 path"
        )
    if snapshot_id == DEV_SNAPSHOT_ID and ("movielens_1m" in r_parts or "movielens_1m" in f_parts):
        raise ValueError(
            f"Refusing to mix Electronics snapshot {snapshot_id!r} with movielens_1m path"
        )


# --------------------------------------------------------------------------------------
# Frozen references (stored M1.2 results, full precision)
# --------------------------------------------------------------------------------------
def load_baseline_references(
    runs_root: Path, snapshot_id: str = DEV_SNAPSHOT_ID, summary_id: str = CANONICAL_BASELINE_SUMMARY_ID,
    check_frozen_values: bool = True, ranking_only: bool = False,
) -> Dict[str, Any]:
    """Load the canonical reference runs (full-precision) and optionally verify Electronics frozen values."""
    assert_benchmark_namespace_isolated(snapshot_id, runs_root)
    base = Path(runs_root) / snapshot_id
    extra = json.loads((base / "baseline_benchmark" / summary_id / "extra.json").read_text())
    child = extra["child_runs"]
    selection = extra["selection"]

    def ranking(family: str) -> Dict[str, Any]:
        d = base / family / child[family]["run_id"]
        return json.loads((d / "ranking_metrics.json").read_text())

    def rating(family: str, run_id: str) -> Dict[str, Any]:
        return json.loads((base / family / run_id / "rating_metrics.json").read_text())

    refs: Dict[str, Any] = {
        "baseline_summary_run_id": summary_id,
        "run_ids": {
            "recent_popularity": child["recent_popularity"]["run_id"],
            "historical_popularity": child["historical_popularity"]["run_id"],
        },
        "recent_popularity": ranking("recent_popularity"),
        "historical_popularity": ranking("historical_popularity"),
        "ranking_reference_baseline": selection["ranking_reference_baseline"]["model"],
    }
    if not ranking_only and "global_mean" in child and "user_item_bias" in child:
        bias_lambda = float(selection["user_item_bias_configuration"]["lambda"])
        bias_run = next(r for r in child["user_item_bias"] if float(r["lambda"]) == bias_lambda)
        refs["run_ids"]["global_mean"] = child["global_mean"]["run_id"]
        refs["run_ids"]["user_item_bias"] = bias_run["run_id"]
        refs["global_mean"] = rating("global_mean", child["global_mean"]["run_id"])
        refs["user_item_bias"] = rating("user_item_bias", bias_run["run_id"])
        refs["bias_lambda"] = bias_lambda
    if check_frozen_values:
        got = {
            "recent_popularity_rule_b_ndcg_at_10": round(refs["recent_popularity"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"], 5),
            "global_mean_rmse": round(refs["global_mean"]["metrics"]["rmse"], 5),
            "user_item_bias_lambda5_rmse": round(refs["user_item_bias"]["metrics"]["rmse"], 5),
        }
        if got != FROZEN_REFERENCE_ROUNDED or refs.get("bias_lambda") != 5.0 or refs["ranking_reference_baseline"] != "recent_popularity":
            raise ValueError(f"Stored baseline references differ from the frozen values: {got}")
    return refs


def _diff(a: float, b: float) -> Dict[str, Optional[float]]:
    return {"abs_diff": float(a - b), "rel_diff": float((a - b) / b) if b else None}


# --------------------------------------------------------------------------------------
# Verification helpers
# --------------------------------------------------------------------------------------
def verify_against_float64(
    snapshot: EvaluationSnapshot,
    factors: FactorArtifacts,
    recs_rule_a: Any,
    n_users: int = VERIFY_USERS,
    seed: int = GLOBAL_SEED,
    k: int = 20,
) -> Dict[str, Any]:
    """Independent float64 check of the engine on real factors (Accelerate/OpenBLAS independent).

    For a seeded sample of Rule A users that have a factor: recompute all item scores in float64
    (explicit loops-free `einsum`), mask seen items, rank with an exhaustive stable lexsort
    `(-score, item_idx)` and compare the Top-K lists with the engine's model slots. Also reports
    the float32-vs-float64 score error on the same users. Mismatched positions are classified:
    a near-tie (float64 score gap <= SCORE_REL_TOL * scale) is float32 rounding, anything larger is
    a failure. Nothing is suppressed.
    """
    h = snapshot.history
    cohort = snapshot.cohorts["rule_a"]
    if recs_rule_a.cohort_name != "rule_a":
        raise ValueError("float64 verification expects the Rule A recommendations")
    has_factor = np.asarray(recs_rule_a.user_has_factor, dtype=bool)
    candidates = np.flatnonzero(has_factor)
    if candidates.size == 0:
        raise ModelValidationError("No Rule A user has a factor; nothing to verify")
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(candidates, size=min(n_users, candidates.size), replace=False))

    urow = factor_row_lookup(factors.user_indices, h.num_users)
    item_idx = np.asarray(factors.item_indices, dtype=np.int64)
    order = np.argsort(item_idx, kind="stable")
    cols = item_idx[order]  # factor-backed item_idx ascending
    v64 = np.asarray(factors.item_factors, dtype=np.float64)[order]
    v32 = np.asarray(factors.item_factors, dtype=np.float32)[order]

    n_list_mismatch = 0
    n_order_mismatch_slots = 0
    n_set_mismatch = 0
    max_gap_at_mismatch = 0.0
    max_abs_err = 0.0
    max_rel_err = 0.0
    score_scale = 0.0
    unexplained = 0
    for r in rows.tolist():
        u = int(cohort.user_indices[r])
        x64 = np.asarray(factors.user_factors, dtype=np.float64)[urow[u]]
        x32 = np.asarray(factors.user_factors, dtype=np.float32)[urow[u]]
        s64 = v64 @ x64
        s32 = (v32 @ x32).astype(np.float64)
        seen = h.seen_indices[h.seen_indptr[u] : h.seen_indptr[u + 1]].astype(np.int64)
        elig = ~np.isin(cols, seen)
        err = np.abs(s32[elig] - s64[elig])
        scale = float(np.abs(s64[elig]).max()) if elig.any() else 0.0
        score_scale = max(score_scale, scale)
        max_abs_err = max(max_abs_err, float(err.max()) if err.size else 0.0)
        max_rel_err = max(max_rel_err, float(err.max() / scale) if err.size and scale > 0 else 0.0)
        ec = np.flatnonzero(elig)
        top = ec[np.lexsort((cols[ec], -s64[ec]))][:k]
        ref_items = cols[top]
        got = recs_rule_a.items[r][recs_rule_a.sources[r] == SOURCE_MODEL][:k].astype(np.int64)
        if np.array_equal(ref_items, got):
            continue
        n_list_mismatch += 1
        if set(ref_items.tolist()) != set(got.tolist()):
            n_set_mismatch += 1
        lookup = {int(c): float(s) for c, s in zip(cols.tolist(), s64.tolist())}
        for a, b in zip(ref_items.tolist(), got.tolist()):
            if a != b:
                n_order_mismatch_slots += 1
                gap = abs(lookup[a] - lookup[b]) if b in lookup else float("inf")
                max_gap_at_mismatch = max(max_gap_at_mismatch, gap)
                if not gap <= SCORE_REL_TOL * max(scale, 1e-12):
                    unexplained += 1
    out = {
        "num_users_checked": int(rows.size),
        "num_users_with_list_mismatch": int(n_list_mismatch),
        "num_users_with_set_mismatch": int(n_set_mismatch),
        "num_mismatched_slots": int(n_order_mismatch_slots),
        "max_score_gap_at_mismatched_slots": max_gap_at_mismatch,
        "num_mismatches_not_explained_by_float32_rounding": int(unexplained),
        "max_abs_score_error_f32_vs_f64": max_abs_err,
        "max_rel_score_error_f32_vs_f64": max_rel_err,
        "max_abs_score": score_scale,
        "relative_tolerance": SCORE_REL_TOL,
    }
    if unexplained or max_rel_err > 1e-4:
        raise ModelValidationError(f"Engine disagrees with the independent float64 reference: {out}")
    return out


def verify_cold_fallback_equivalence(
    snapshot: EvaluationSnapshot, validated: Any, family: str, reference_cold: Dict[str, Any]
) -> Dict[str, Any]:
    """One-off check that the ALS engine path for cold users equals the stored Historical Popularity result."""
    recs = recommend_cohort(
        snapshot.history, snapshot.snapshot_id, snapshot.cohorts["cold_users"], validated, f"{family}_cold_check"
    )
    res = evaluate_ranking(snapshot, recs)
    all_fallback = bool(np.all(recs.sources[recs.items >= 0] == SOURCE_USER_FALLBACK))
    max_diff = max(abs(res["metrics"][m] - reference_cold["metrics"][m]) for m in reference_cold["metrics"])
    out = {
        "family": family,
        "all_slots_are_user_fallback": all_fallback,
        "max_abs_metric_difference_vs_stored_historical_popularity": float(max_diff),
        "users": int(res["support"]["num_users"]),
        "users_without_factor": res["fallback"]["users_without_factor"],
        "reused_reference_run": reference_cold.get("run_id"),
    }
    if not all_fallback or max_diff > 1e-12:
        raise ModelValidationError(f"Cold-user path does not equal the Historical Popularity fallback: {out}")
    return out


def check_train_manifest_compatibility(snapshot: EvaluationSnapshot, manifest: Dict[str, Any], smoke: bool) -> None:
    """Reject manifests/factors from another snapshot, mapping or dataset."""
    assert_dev_snapshot(snapshot.snapshot_id)
    if manifest.get("snapshot_id") != snapshot.snapshot_id:
        raise ModelValidationError(f"Training snapshot {manifest.get('snapshot_id')!r} != {snapshot.snapshot_id!r}")
    if manifest.get("mapping_version") != snapshot.history.mapping_version:
        raise ModelValidationError("Training mapping fingerprint differs from the snapshot mapping")
    fp = read_dataset_fingerprint(snapshot.snapshot_dir)
    if not smoke and manifest.get("dataset_fingerprint") != fp:
        raise ModelValidationError("Training dataset fingerprint differs from the snapshot dataset")


# --------------------------------------------------------------------------------------
# One configuration
# --------------------------------------------------------------------------------------
def _config_model_config(cfg: Dict[str, Any], fixed: Dict[str, Any]) -> Dict[str, Any]:
    return {**{k: v for k, v in cfg.items()}, "fixed_settings": fixed}


def evaluate_trained_config(
    snapshot: EvaluationSnapshot,
    config_dir: Path,
    runs_root: Path,
    benchmark_id: str,
    refs: Dict[str, Any],
    *,
    run_type: str = RUN_BENCHMARK,
    log_to_mlflow: bool = True,
    experiment: str = MLFLOW_EXPERIMENT,
    tracking_uri: Optional[str] = None,
    verify_users: int = VERIFY_USERS,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluate one exported configuration on Validation and write one non-overwriting run."""
    assert_dev_snapshot(snapshot.snapshot_id)
    assert_benchmark_namespace_isolated(snapshot.snapshot_id, runs_root, Path(config_dir))
    smoke = run_type == RUN_SMOKE
    manifest_t = json.loads((Path(config_dir) / TRAIN_MANIFEST_FILE).read_text())
    cfg = manifest_t["config"]
    family, config_id = cfg["family"], cfg["config_id"]
    if manifest_t.get("status") != "ok":
        return write_failed_run(snapshot, manifest_t, runs_root, benchmark_id, run_type, repo_root)
    if manifest_t.get("benchmark_id") != benchmark_id:
        raise ModelValidationError("Training manifest belongs to a different benchmark id")
    check_train_manifest_compatibility(snapshot, manifest_t, smoke)
    for existing in sorted((Path(runs_root) / snapshot.snapshot_id / family).glob("*/run_manifest.json")):
        m = json.loads(existing.read_text())
        if m.get("benchmark_id") == benchmark_id and m.get("model_config", {}).get("config_id") == config_id:
            raise FileExistsError(f"{config_id} was already evaluated in benchmark {benchmark_id}: {existing.parent}")

    h = snapshot.history
    factors = load_factors(Path(config_dir) / manifest_t["artifact"]["factors_file"], manifest_t["artifact"]["factors_sha256"])
    validated = validate_factors(factors, h, snapshot.snapshot_id)
    timings: Dict[str, float] = {
        "train_fit": float(manifest_t["timings_sec"]["fit"]),
        "train_export": float(manifest_t["timings_sec"]["export"]),
        "train_total": float(manifest_t["timings_sec"]["total"]),
    }

    # ---- ranking: Rule A once, Rule B derived -------------------------------------------------
    with _Warnings() as w:
        t0 = time.perf_counter()
        rec_a = recommend_cohort(h, snapshot.snapshot_id, snapshot.cohorts["rule_a"], validated, config_id, k=20)
        timings["recommend_rule_a"] = time.perf_counter() - t0
        rec_b = select_cohort(rec_a, snapshot.cohorts["rule_b"])
        t0 = time.perf_counter()
        res_a = evaluate_ranking(snapshot, rec_a)
        res_b = evaluate_ranking(snapshot, rec_b)
        timings["evaluate_ranking"] = time.perf_counter() - t0
    eval_warnings = w.count
    ranking_lift = {
        "recent_popularity_rule_b": ndcg10_lift(res_b, refs["recent_popularity"]["cohorts"]["rule_b"]),
        "historical_popularity_rule_b": ndcg10_lift(res_b, refs["historical_popularity"]["cohorts"]["rule_b"]),
    }
    t0 = time.perf_counter()
    float64_check = verify_against_float64(snapshot, factors, rec_a, verify_users)
    timings["verify_float64"] = time.perf_counter() - t0

    ranking = {
        "model": config_id,
        "k_values": list(K_VALUES),
        "primary_cohort": PRIMARY_COHORT,
        "primary_metric": PRIMARY_METRIC,
        "cohorts": {"rule_b": res_b, "rule_a": res_a},
        "cold_users": {
            "evaluated_here": False,
            "reason": "no user factor exists for cold users; lists equal the Historical Popularity fallback",
            "reference_run_id": refs["run_ids"]["historical_popularity"],
            "reference_metrics": refs["historical_popularity"]["cohorts"]["cold_users"]["metrics"],
        },
        "lift_vs_baselines": ranking_lift,
        "checks": {
            "rule_b_derived_from_rule_a": True,
            "float64_verification": float64_check,
            "rule_a_recommendation_stats": {k: v for k, v in rec_a.stats.items() if k != "fp_warning_messages"},
        },
        "runtime_warnings": sorted(set(rec_a.stats.get("fp_warning_messages", []))),
    }

    # ---- rating (Explicit ALS only) -------------------------------------------------------------
    rating = None
    rating_comparison = None
    if family == FAMILY_EXPLICIT:
        t0 = time.perf_counter()
        preds = score_pairs(validated, snapshot.warm_rating_user_idx, snapshot.warm_rating_item_idx)
        n_missing = int(np.isnan(preds).sum())
        if n_missing or not np.isfinite(preds).all():
            raise ModelValidationError(
                f"{n_missing} missing / {int((~np.isfinite(preds)).sum())} non-finite explicit predictions on the warm-pair population"
            )
        metrics = evaluate_rating_boundary(snapshot, preds, snapshot.warm_rating_user_idx, snapshot.warm_rating_item_idx)
        metrics["missing_predictions_count"] = n_missing
        timings["evaluate_rating"] = time.perf_counter() - t0
        # independent float64 recomputation over every pair (different arithmetic path)
        ur = factor_row_lookup(factors.user_indices, h.num_users)[snapshot.warm_rating_user_idx]
        ir = factor_row_lookup(factors.item_indices, h.num_items)[snapshot.warm_rating_item_idx]
        ind = (np.asarray(factors.user_factors, dtype=np.float64)[ur] * np.asarray(factors.item_factors, dtype=np.float64)[ir]).sum(axis=1)
        gm, bias = refs["global_mean"]["metrics"], refs["user_item_bias"]["metrics"]
        rating_comparison = {
            "vs_global_mean": {"rmse": _diff(metrics["rmse"], gm["rmse"]), "mae": _diff(metrics["mae"], gm["mae"])},
            "vs_user_item_bias": {
                "lambda": refs["bias_lambda"],
                "rmse": _diff(metrics["rmse"], bias["rmse"]),
                "mae": _diff(metrics["mae"], bias["mae"]),
            },
        }
        rating = {
            "model": config_id,
            "metrics": metrics,
            "train_seconds": timings["train_fit"],
            "evaluate_seconds": timings["evaluate_rating"],
            "comparison": rating_comparison,
            "prediction_summary": {
                "mean": float(preds.mean()), "std": float(preds.std()), "min": float(preds.min()), "max": float(preds.max()),
                "fraction_below_1": float((preds < 1).mean()), "fraction_above_5": float((preds > 5).mean()),
            },
            "independent_float64_max_abs_diff": float(np.abs(ind - preds).max()),
            "reference_run_ids": {"global_mean": refs["run_ids"]["global_mean"], "user_item_bias": refs["run_ids"]["user_item_bias"]},
            "training_rmse": manifest_t["validation"].get("train_fit"),
        }

    extra = {
        "status": "ok",
        "config_id": config_id,
        "training": manifest_t,
        "factor_artifact": {"directory": str(config_dir), **manifest_t["artifact"]},
        "evaluation_timings_sec": {k: round(v, 4) for k, v in timings.items()},
        "evaluation_runtime_warning_count": eval_warnings,
        "scoring_fp_warning_count": rec_a.stats.get("fp_warning_count"),
    }
    model_config = _config_model_config(cfg, manifest_t["fixed_settings"])
    run_dir, run_manifest = write_run(
        runs_root, snapshot, run_type=run_type, benchmark_id=benchmark_id, model_family=family,
        model_config=model_config, seeds={"global_seed": GLOBAL_SEED, "als_seed": cfg["seed"]},
        timings_sec=timings, ranking=ranking, rating=rating, extra=extra,
        fp_warnings_observed=(fp_warning_total(rec_a.stats) or 0) + eval_warnings, repo_root=repo_root,
    )
    mlflow_id = None
    if log_to_mlflow:
        scalars = flatten_scalar_metrics(ranking, rating)
        scalars["lift.recent_pop.ndcg_at_10_abs_diff"] = ranking_lift["recent_popularity_rule_b"]["ndcg_at_10_abs_diff"]
        if ranking_lift["recent_popularity_rule_b"]["ndcg_at_10_rel_lift"] is not None:
            scalars["lift.recent_pop.ndcg_at_10_rel_lift"] = ranking_lift["recent_popularity_rule_b"]["ndcg_at_10_rel_lift"]
        for k_, v_ in (("train_fit_sec", timings["train_fit"]), ("train_export_sec", timings["train_export"]),
                       ("recommend_rule_a_sec", timings["recommend_rule_a"])):
            scalars[k_] = float(v_)
        mlflow_id = log_run_to_mlflow(run_dir, run_manifest, scalars, experiment, tracking_uri)
        write_json_once(run_dir / "mlflow_run.json",
                        {"experiment": experiment, "tracking_uri": tracking_uri or "file:./mlruns", "mlflow_run_id": mlflow_id})
    logger.info(
        f"{config_id}: Rule B NDCG@10={res_b['metrics']['ndcg_at_10']:.5f}"
        + (f" RMSE={rating['metrics']['rmse']:.5f}" if rating else "") + f" -> {run_dir}"
    )
    return {
        "status": "ok", "config_id": config_id, "family": family, "run_id": run_manifest["run_id"], "run_dir": str(run_dir),
        "mlflow_run_id": mlflow_id, "config": cfg, "ranking": ranking, "rating": rating, "train_manifest": manifest_t,
        "timings": timings,
    }


def write_failed_run(
    snapshot: EvaluationSnapshot, manifest_t: Dict[str, Any], runs_root: Path, benchmark_id: str, run_type: str,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    cfg = manifest_t["config"]
    run_dir, m = write_run(
        runs_root, snapshot, run_type=run_type, benchmark_id=benchmark_id, model_family=cfg["family"],
        model_config=_config_model_config(cfg, {}), seeds={"global_seed": GLOBAL_SEED}, timings_sec={},
        extra={"status": "failed", "config_id": cfg["config_id"], "failure": manifest_t.get("failure"), "training": manifest_t},
        repo_root=repo_root,
    )
    return {"status": "failed", "config_id": cfg["config_id"], "family": cfg["family"], "run_id": m["run_id"],
            "run_dir": str(run_dir), "config": cfg, "failure": manifest_t.get("failure")}


# --------------------------------------------------------------------------------------
# Selection and summary
# --------------------------------------------------------------------------------------
def _selection_key(order_index: Dict[str, int], config_id: str, rank: int, value: float, maximize: bool) -> Tuple:
    return (-value if maximize else value, rank, order_index[config_id])


def select_best(
    entries: Sequence[Dict[str, Any]], value_of: Any, maximize: bool, order_index: Dict[str, int]
) -> Optional[Dict[str, Any]]:
    """Best entry; exact ties -> lower rank -> predeclared configuration order."""
    ok = [e for e in entries if e.get("status") == "ok"]
    if not ok:
        return None
    return min(ok, key=lambda e: _selection_key(order_index, e["config_id"], e["config"]["rank"], value_of(e), maximize))


def grid_boundary_flags(config: Dict[str, Any], family: str) -> Dict[str, Any]:
    """Which tuned hyper-parameters of a config sit at the edge of the declared grid."""
    from src.models import als_protocol as ap

    dims = {"rank": (config["rank"], ap.EXPLICIT_RANKS if family == FAMILY_EXPLICIT else ap.IMPLICIT_RANKS),
            "regParam": (config["reg_param"], ap.EXPLICIT_REGS if family == FAMILY_EXPLICIT else ap.IMPLICIT_REGS)}
    if family == FAMILY_IMPLICIT:
        dims["alpha"] = (config["alpha"], ap.IMPLICIT_ALPHAS)
    out = {}
    for name, (val, values) in dims.items():
        out[name] = {
            "value": val,
            "declared_values": list(values),
            "at_lower_edge": bool(val == min(values)),
            "at_upper_edge": bool(val == max(values)),
            "at_boundary": bool(val in (min(values), max(values))),
            "two_valued_dimension": len(values) == 2,
        }
    return out


def summarize_benchmark(
    snapshot: EvaluationSnapshot,
    runs_root: Path,
    factors_root: Path,
    benchmark_id: str,
    refs: Dict[str, Any],
    *,
    cold_checks: Optional[Dict[str, Any]] = None,
    run_type: str = RUN_BENCHMARK,
    log_to_mlflow: bool = True,
    experiment: str = MLFLOW_EXPERIMENT,
    tracking_uri: Optional[str] = None,
    declaration_path: Optional[Path] = None,
    repo_root: Optional[Path] = None,
    grid: Optional[Sequence[AlsConfig]] = None,
    expected_populations: Optional[Dict[str, int]] = None,
    families: Sequence[str] = FAMILIES,
    declaration_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Consolidate every attempted configuration of a benchmark id into one summary run."""
    assert_dev_snapshot(snapshot.snapshot_id)
    assert_benchmark_namespace_isolated(snapshot.snapshot_id, runs_root, factors_root)
    grid = list(grid) if grid is not None else declared_grid()
    order_index = {c.config_id: i for i, c in enumerate(grid)}
    base = Path(runs_root) / snapshot.snapshot_id
    entries: List[Dict[str, Any]] = []
    for c in grid:
        ledger: Dict[str, Any] = {"config_id": c.config_id, "family": c.family, "config": c.to_dict(), "declared_index": order_index[c.config_id]}
        tdir = Path(factors_root) / snapshot.snapshot_id / benchmark_id / c.config_id
        run = None
        for p in sorted((base / c.family).glob("*/run_manifest.json")):
            m = json.loads(p.read_text())
            if m.get("benchmark_id") == benchmark_id and m.get("model_config", {}).get("config_id") == c.config_id:
                run = (p.parent, m)
        if run is None:
            ledger["status"] = "failed" if (tdir / TRAIN_MANIFEST_FILE).exists() else "not_run"
            ledger["reason"] = "no evaluation run recorded" if ledger["status"] == "not_run" else "training failed (see train manifest)"
            entries.append(ledger)
            continue
        d, m = run
        extra = json.loads((d / "extra.json").read_text())
        ledger.update(status=extra["status"], run_id=m["run_id"], run_dir=str(d), failure=extra.get("failure"))
        if extra["status"] == "ok":
            rk = json.loads((d / "ranking_metrics.json").read_text())
            ledger["rule_b"] = rk["cohorts"]["rule_b"]["metrics"]
            ledger["rule_a"] = rk["cohorts"]["rule_a"]["metrics"]
            ledger["lift_vs_recent_popularity"] = rk["lift_vs_baselines"]["recent_popularity_rule_b"]
            ledger["timings"] = m["timings_sec"]
            if (d / "rating_metrics.json").exists():
                rt = json.loads((d / "rating_metrics.json").read_text())
                ledger["rating"] = rt["metrics"]
                ledger["rating_comparison"] = rt["comparison"]
            ml = d / "mlflow_run.json"
            ledger["mlflow_run_id"] = json.loads(ml.read_text())["mlflow_run_id"] if ml.exists() else None
        entries.append(ledger)

    for e in entries:
        if e["status"] == "ok":
            e["ndcg_at_10_rule_b"] = e["rule_b"]["ndcg_at_10"]
            e["rmse"] = e.get("rating", {}).get("rmse")

    selections: Dict[str, Any] = {"basis": f"Validation only ({snapshot.snapshot_id}); provisional pending review"}
    best_rank_by_family: Dict[str, Any] = {}
    for fam in families:
        fam_entries = [e for e in entries if e["family"] == fam]
        b = select_best(fam_entries, lambda e: e["ndcg_at_10_rule_b"], True, order_index)
        if b is not None:
            best_rank_by_family[fam] = {
                "config_id": b["config_id"], "run_id": b["run_id"], "rule_b_ndcg_at_10": b["ndcg_at_10_rule_b"],
                "abs_diff_vs_recent_popularity": b["lift_vs_recent_popularity"]["ndcg_at_10_abs_diff"],
                "rel_lift_vs_recent_popularity": b["lift_vs_recent_popularity"]["ndcg_at_10_rel_lift"],
                "config": b["config"],
                "grid_boundary": grid_boundary_flags(b["config"], fam) if snapshot.snapshot_id == DEV_SNAPSHOT_ID else None,
                "num_configs_considered": len([e for e in fam_entries if e["status"] == "ok"]),
            }
    selections["ranking_by_family"] = best_rank_by_family
    ex = [e for e in entries if e["family"] == FAMILY_EXPLICIT]
    br = select_best(ex, lambda e: e["rmse"], False, order_index)
    selections["explicit_rating"] = None if br is None else {
        "config_id": br["config_id"], "run_id": br["run_id"], "rmse": br["rmse"], "mae": br["rating"]["mae"],
        "vs_global_mean": br["rating_comparison"]["vs_global_mean"], "vs_user_item_bias": br["rating_comparison"]["vs_user_item_bias"],
        "config": br["config"], "grid_boundary": grid_boundary_flags(br["config"], FAMILY_EXPLICIT),
        "same_as_explicit_ranking_selection": bool(best_rank_by_family.get(FAMILY_EXPLICIT, {}).get("config_id") == br["config_id"]),
    }
    selections["rules"] = {
        "ranking": "max Rule B macro NDCG@10; exact ties -> lower rank -> predeclared order",
        "rating": "min clipped Validation RMSE over the common warm pairs; exact ties -> lower rank -> predeclared order",
        "labels": "ranking and rating selections are separate and not jointly optimized",
    }

    if cold_checks is None:
        cold_checks = {}
        for fam in families:
            cf = Path(factors_root) / snapshot.snapshot_id / benchmark_id / f"cold_fallback_check_{fam}.json"
            if cf.exists():
                cold_checks[fam] = json.loads(cf.read_text())
    decl = grid_declaration() if declaration_sha256 is None else {"declaration_sha256": declaration_sha256}
    decl_file = None
    if declaration_path is not None and Path(declaration_path).exists():
        decl_file = json.loads(Path(declaration_path).read_text()).get("declaration_sha256")
    pop = population_check(snapshot, expected_populations)
    ref_summary: Dict[str, Any] = {
        "baseline_summary_run_id": refs["baseline_summary_run_id"],
        "run_ids": refs["run_ids"],
        "recent_popularity_rule_b_ndcg_at_10": refs["recent_popularity"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"],
        "historical_popularity_rule_b_ndcg_at_10": refs["historical_popularity"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"],
    }
    if "global_mean" in refs:
        ref_summary["global_mean_rmse"] = refs["global_mean"]["metrics"]["rmse"]
    if "user_item_bias" in refs:
        ref_summary["user_item_bias_rmse"] = refs["user_item_bias"]["metrics"]["rmse"]
        ref_summary["user_item_bias_lambda"] = refs["bias_lambda"]
    summary_extra = {
        "status": "ok",
        "benchmark_id": benchmark_id,
        "selection": selections,
        "ledger": entries,
        "attempt_counts": {
            "declared": len(grid),
            "ok": sum(e["status"] == "ok" for e in entries),
            "failed": sum(e["status"] == "failed" for e in entries),
            "not_run": sum(e["status"] == "not_run" for e in entries),
        },
        "search_space": {
            "declaration_sha256_in_code": decl["declaration_sha256"],
            "declaration_sha256_in_file": decl_file,
            "matches_declaration_file": decl_file == decl["declaration_sha256"] if decl_file else None,
        },
        "references": ref_summary,
        "population_check": pop,
        "cold_fallback_checks": cold_checks,
        "validation_only": True,
    }
    summary_dir, summary_manifest = write_run(
        runs_root, snapshot, run_type=run_type, benchmark_id=benchmark_id, model_family=ALS_SUMMARY_FAMILY,
        model_config={"grid_total": len(grid), "families": list(families), "declaration_sha256": decl["declaration_sha256"]},
        seeds={"global_seed": GLOBAL_SEED}, timings_sec={}, extra=summary_extra, repo_root=repo_root,
    )
    mlflow_id = None
    if log_to_mlflow:
        mlflow_id = log_run_to_mlflow(summary_dir, summary_manifest, {"num_ok": float(summary_extra["attempt_counts"]["ok"])}, experiment, tracking_uri)
        write_json_once(summary_dir / "mlflow_run.json", {"experiment": experiment, "mlflow_run_id": mlflow_id})
    return {"summary_dir": str(summary_dir), "summary_run_id": summary_manifest["run_id"], "selection": selections, "ledger": entries,
            "mlflow_run_id": mlflow_id}


def evaluate_benchmark(
    snapshot: EvaluationSnapshot,
    runs_root: Path,
    factors_root: Path,
    benchmark_id: str,
    config_ids: Optional[Sequence[str]] = None,
    *,
    smoke: bool = False,
    log_to_mlflow: bool = True,
    experiment: Optional[str] = None,
    tracking_uri: Optional[str] = None,
    baseline_summary_id: str = CANONICAL_BASELINE_SUMMARY_ID,
    repo_root: Optional[Path] = None,
    expected_populations: Optional[Dict[str, int]] = None,
    check_frozen_values: Optional[bool] = None,
    ranking_only: bool = False,
    configs: Optional[Sequence[AlsConfig]] = None,
) -> Dict[str, Any]:
    """Evaluate the requested (default: all trained) configurations of a benchmark id."""
    assert_dev_snapshot(snapshot.snapshot_id)
    assert_benchmark_namespace_isolated(snapshot.snapshot_id, runs_root, factors_root)
    run_type = RUN_SMOKE if smoke else RUN_BENCHMARK
    experiment = experiment or (MLFLOW_EXPERIMENT if not smoke else "protocol_v1_smoke_test")
    if not smoke:
        exp_pop = expected_populations if expected_populations is not None else (
            EXPECTED_DEV_POPULATIONS if snapshot.snapshot_id == DEV_SNAPSHOT_ID else None
        )
        if exp_pop is None:
            raise ValueError(f"Benchmark mode for {snapshot.snapshot_id!r} requires expected_populations")
        pop = population_check(snapshot, exp_pop)
        if not pop["matches"]:
            raise ValueError(f"Unexpected Development populations: {pop}")
        if read_dataset_fingerprint(snapshot.snapshot_dir) is None:
            raise ValueError("Benchmark mode requires the real protocol dataset manifest (fingerprint)")
    chk_frozen = (snapshot.snapshot_id == DEV_SNAPSHOT_ID and not smoke) if check_frozen_values is None else check_frozen_values
    refs = load_baseline_references(
        runs_root, snapshot.snapshot_id, baseline_summary_id, check_frozen_values=chk_frozen, ranking_only=ranking_only
    )
    wanted = list(config_ids) if config_ids else [c.config_id for c in (configs if configs is not None else declared_grid())]
    results: List[Dict[str, Any]] = []
    cold_checks: Dict[str, Any] = {}
    cold_ref = refs["historical_popularity"]["cohorts"]["cold_users"]
    cold_ref = {**cold_ref, "run_id": refs["run_ids"]["historical_popularity"]}
    for cid in wanted:
        cdir = Path(factors_root) / snapshot.snapshot_id / benchmark_id / cid
        if not (cdir / TRAIN_MANIFEST_FILE).exists():
            logger.warning(f"{cid}: no training manifest in {cdir}; skipped")
            continue
        r = evaluate_trained_config(snapshot, cdir, runs_root, benchmark_id, refs, run_type=run_type,
                                    log_to_mlflow=log_to_mlflow, experiment=experiment, tracking_uri=tracking_uri,
                                    repo_root=repo_root)
        results.append(r)
        fam = r["family"]
        check_file = Path(factors_root) / snapshot.snapshot_id / benchmark_id / f"cold_fallback_check_{fam}.json"
        if r["status"] == "ok" and not check_file.exists():  # once per family, not per configuration
            validated = validate_factors(
                load_factors(Path(cdir) / r["train_manifest"]["artifact"]["factors_file"]), snapshot.history, snapshot.snapshot_id
            )
            cold_checks[fam] = {**verify_cold_fallback_equivalence(snapshot, validated, fam, cold_ref), "checked_with_config": cid}
            write_json_once(check_file, cold_checks[fam])
    return {"benchmark_id": benchmark_id, "results": results, "cold_checks": cold_checks, "references": refs}


__all__ = [
    "ALS_SUMMARY_FAMILY",
    "CANONICAL_BASELINE_SUMMARY_ID",
    "assert_benchmark_namespace_isolated",
    "evaluate_benchmark",
    "evaluate_trained_config",
    "grid_boundary_flags",
    "load_baseline_references",
    "new_benchmark_id",
    "select_best",
    "summarize_benchmark",
    "verify_against_float64",
    "verify_cold_fallback_equivalence",
]
