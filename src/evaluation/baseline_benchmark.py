"""M1.2 Validation baseline benchmark on the Development snapshot (dev_train_to_val) ONLY.

Runs Random, Historical Popularity and Recent Popularity ranking baselines and the Global Mean
and regularized User + Item Bias rating baselines, writes one non-overwriting run directory per
model under `artifacts/protocol_v1/runs/`, logs each run to MLflow (experiment
`protocol_v1_benchmark`) and records the Validation-only selection decisions in a summary run.

Smoke mode (`smoke=True`) is for synthetic/integration tests: runs are labelled `smoke_test`
and can never be mistaken for benchmark results.
"""

from __future__ import annotations

import time
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from loguru import logger

from src.evaluation.baselines import (
    GLOBAL_SEED,
    fit_global_mean,
    fit_user_item_bias,
    load_history_ratings,
    predict_bias,
    predict_global_mean,
    random_hit_sanity,
    recommend_popularity_cohort,
    recommend_random_cohort,
)
from src.evaluation.metrics import K_VALUES, evaluate_ranking
from src.evaluation.reporting import (
    MLFLOW_EXPERIMENT,
    PRIMARY_COHORT,
    PRIMARY_METRIC,
    RUN_BENCHMARK,
    RUN_SMOKE,
    evaluate_rating_boundary,
    evaluate_ranking_cohorts,
    flatten_scalar_metrics,
    log_run_to_mlflow,
    read_dataset_fingerprint,
    write_json_once,
    write_run,
)
from src.evaluation.scoring import select_cohort
from src.evaluation.snapshots import POSITIVE_RATING_THRESHOLD, RECENT_WINDOW_DAYS, EvaluationSnapshot

DEV_SNAPSHOT_ID = "dev_train_to_val"
RANKING_MODELS = ("random", "historical_popularity", "recent_popularity")
SELECTION_ORDER = ("historical_popularity", "recent_popularity", "random")  # predeclared tie order
BIAS_GRID = (1.0, 5.0, 20.0, 50.0)
BIAS_MAX_ITER = 500
BIAS_TOL = 1e-6
SENSITIVITY_SEEDS = tuple(range(1, 21))  # diagnostic only; the benchmark result uses seed 42

EXPECTED_DEV_POPULATIONS = {
    "rule_a": 51_086,
    "rule_b": 49_584,
    "cold_users": 5_261,
    "warm_rating_pairs": 139_795,
    "catalog_size": 61_195,
}


class _Warnings:
    """Record (never suppress globally) runtime warnings raised inside a block."""

    def __enter__(self) -> "_Warnings":
        self._ctx = warnings.catch_warnings(record=True)
        self._caught = self._ctx.__enter__()
        warnings.simplefilter("always")
        return self

    def __exit__(self, *exc: Any) -> None:
        self._ctx.__exit__(*exc)

    @property
    def messages(self) -> List[str]:
        return sorted({f"{w.category.__name__}: {w.message}" for w in self._caught})

    @property
    def count(self) -> int:
        return len(self._caught)


def population_check(
    snapshot: EvaluationSnapshot, expected_populations: Optional[Dict[str, int]] = None
) -> Dict[str, Any]:
    exp = EXPECTED_DEV_POPULATIONS if expected_populations is None else dict(expected_populations)
    observed = {
        "rule_a": int(snapshot.cohorts["rule_a"].eval_user_ids.size),
        "rule_b": int(snapshot.cohorts["rule_b"].eval_user_ids.size),
        "cold_users": int(snapshot.cohorts["cold_users"].eval_user_ids.size),
        "warm_rating_pairs": int(snapshot.warm_rating_true.size),
        "catalog_size": int(snapshot.history.num_items),
    }
    return {
        "expected": exp,
        "observed": observed,
        "matches": observed == exp,
    }


def verify_frozen_popularity(snapshot: EvaluationSnapshot) -> Dict[str, Any]:
    """Recompute popularity orders from the Train history ratings and compare with the frozen ones."""
    import pyarrow.parquet as pq

    h = snapshot.history
    t = pq.read_table(h.history_interactions_path, columns=["item_idx", "rating", "unix_timestamp"])
    item = t.column("item_idx").to_numpy().astype(np.int64)
    rating = t.column("rating").to_numpy()
    ts = t.column("unix_timestamp").to_numpy()
    pos = rating >= POSITIVE_RATING_THRESHOLD
    hist = np.bincount(item[pos], minlength=h.num_items)
    start = h.cutoff_unix - RECENT_WINDOW_DAYS * 86_400
    recent = np.bincount(item[pos & (ts >= start) & (ts < h.cutoff_unix)], minlength=h.num_items)
    idx = np.arange(h.num_items)
    return {
        "history_max_timestamp_before_cutoff": bool(ts.max() < h.cutoff_unix),
        "historical_order_matches_frozen": bool(np.array_equal(np.lexsort((idx, -hist)), h.hist_pop_order)),
        "recent_order_matches_frozen": bool(
            np.array_equal(np.lexsort((idx, -hist, -recent)), h.recent_pop_order)
        ),
        "recent_window_start_unix": int(start),
        "recent_window_end_unix": int(h.cutoff_unix),
        "num_history_ratings": int(rating.size),
        "num_positive_ratings": int(pos.sum()),
        "num_recent_positive_ratings": int(recent.sum()),
    }


def _mlflow_log(run_dir: Path, manifest: Dict[str, Any], ranking, rating, enabled: bool, experiment: str, uri):
    if not enabled:
        return None
    run_id = log_run_to_mlflow(run_dir, manifest, flatten_scalar_metrics(ranking, rating), experiment, uri)
    write_json_once(
        run_dir / "mlflow_run.json",
        {"experiment": experiment, "tracking_uri": uri or "file:./mlruns", "mlflow_run_id": run_id},
    )
    return run_id


def _ranking_model_run(snapshot, kind, seed, k, run_type, benchmark_id, runs_root, mlflow_on, experiment, uri):
    h, sid = snapshot.history, snapshot.snapshot_id
    cohorts = snapshot.cohorts
    timings: Dict[str, float] = {}
    with _Warnings() as w:
        t0 = time.perf_counter()
        if kind == "random":
            rec_a = recommend_random_cohort(h, sid, cohorts["rule_a"], seed, k)
            rec_c = recommend_random_cohort(h, sid, cohorts["cold_users"], seed, k)
            rec_b_direct = recommend_random_cohort(h, sid, cohorts["rule_b"], seed, k)
        else:
            rec_a = recommend_popularity_cohort(h, sid, cohorts["rule_a"], kind, k)
            rec_c = recommend_popularity_cohort(h, sid, cohorts["cold_users"], kind, k)
            rec_b_direct = recommend_popularity_cohort(h, sid, cohorts["rule_b"], kind, k)
        timings["recommend"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        results, recs = evaluate_ranking_cohorts(snapshot, rec_a, rec_c)
        timings["evaluate"] = time.perf_counter() - t0
    shared_identical = bool(
        np.array_equal(recs["rule_b"].items, rec_b_direct.items)
        and np.array_equal(recs["rule_b"].sources, rec_b_direct.sources)
    )
    ranking: Dict[str, Any] = {
        "model": kind,
        "k_values": list(K_VALUES),
        "primary_cohort": PRIMARY_COHORT,
        "primary_metric": PRIMARY_METRIC,
        "cohorts": results,
        "checks": {
            "rule_b_derived_from_rule_a_equals_direct_generation": shared_identical,
            "recommendation_source_is_model_slot_only": bool(
                all(int((r.sources[r.items >= 0] != 0).sum()) == 0 for r in recs.values())
            ),
        },
        "runtime_warnings": w.messages,
    }
    extra = None
    if kind == "random":
        ranking["random_sanity"] = {
            name: {
                str(kk): random_hit_sanity(
                    snapshot.cohorts[name], results[name]["metrics"][f"precision_at_{kk}"], kk,
                    results[name]["support"]["num_users"],
                )
                for kk in K_VALUES
            }
            for name in ("rule_b", "rule_a", "cold_users")
        }
        extra = {"seed_sensitivity": _random_seed_sensitivity(snapshot, k)}
    run_dir, manifest = write_run(
        runs_root, snapshot, run_type=run_type, benchmark_id=benchmark_id, model_family=kind,
        model_config={"model": kind, "k": k, "tie_break": "canonical_item_idx",
                      **({"sampling": "per_user_sha256_seed_uniform_without_replacement"} if kind == "random" else
                         {"order": "(-hist_pos_count, item_idx)" if kind == "historical_popularity"
                          else f"(-recent_{RECENT_WINDOW_DAYS}d_pos_count, -hist_pos_count, item_idx)"})},
        seeds={"global_seed": seed} if kind == "random" else {},
        timings_sec=timings, ranking=ranking, extra=extra, fp_warnings_observed=w.count,
    )
    mlflow_id = _mlflow_log(run_dir, manifest, ranking, None, mlflow_on, experiment, uri)
    logger.info(f"{kind}: NDCG@10 rule_b={results['rule_b']['metrics']['ndcg_at_10']:.5f} -> {run_dir}")
    return {"run_dir": str(run_dir), "run_id": manifest["run_id"], "mlflow_run_id": mlflow_id, "ranking": ranking}


def _random_seed_sensitivity(snapshot: EvaluationSnapshot, k: int) -> Dict[str, Any]:
    """Diagnostic only: Random hit counts over extra seeds vs. the analytical expectation."""
    h, sid = snapshot.history, snapshot.snapshot_id
    totals: Dict[str, Dict[str, List[float]]] = {c: {str(kk): [] for kk in K_VALUES} for c in ("rule_a", "rule_b", "cold_users")}
    for s in SENSITIVITY_SEEDS:
        rec_a = recommend_random_cohort(h, sid, snapshot.cohorts["rule_a"], s, k)
        rec_c = recommend_random_cohort(h, sid, snapshot.cohorts["cold_users"], s, k)
        recs = {"rule_a": rec_a, "rule_b": select_cohort(rec_a, snapshot.cohorts["rule_b"]), "cold_users": rec_c}
        for name, rec in recs.items():
            res = evaluate_ranking(snapshot, rec)
            n = res["support"]["num_users"]
            for kk in K_VALUES:
                totals[name][str(kk)].append(round(res["metrics"][f"precision_at_{kk}"] * kk * n))
    out: Dict[str, Any] = {"seeds": list(SENSITIVITY_SEEDS), "note": "diagnostic; not part of the benchmark tables", "cohorts": {}}
    for name, per_k in totals.items():
        out["cohorts"][name] = {}
        for kk, hits in per_k.items():
            hits_arr = np.asarray(hits, dtype=float)
            ref = random_hit_sanity(snapshot.cohorts[name], 0.0, int(kk), 1)
            expected, sd = ref["expected_hits"], ref["sd_hits"]
            out["cohorts"][name][kk] = {
                "hits_per_seed": hits_arr.astype(int).tolist(),
                "mean_hits": float(hits_arr.mean()),
                "empirical_sd_hits": float(hits_arr.std(ddof=1)),
                "expected_hits": expected,
                "analytical_sd_hits": sd,
                "z_of_mean": float((hits_arr.mean() - expected) / (sd / np.sqrt(hits_arr.size))) if sd > 0 else None,
            }
    return out


def _rating_model_run(snapshot, family, config, predictor, run_type, benchmark_id, runs_root, mlflow_on, experiment, uri, train_seconds, extra_rating, fit_warnings=None):
    t0 = time.perf_counter()
    with _Warnings() as w:
        preds = predictor(snapshot.warm_rating_user_idx, snapshot.warm_rating_item_idx)
        metrics = evaluate_rating_boundary(
            snapshot, preds, snapshot.warm_rating_user_idx, snapshot.warm_rating_item_idx
        )
    eval_seconds = time.perf_counter() - t0
    fit_msgs = fit_warnings.messages if fit_warnings is not None else []
    fit_count = fit_warnings.count if fit_warnings is not None else 0
    rating = {
        "model": family, "metrics": metrics, "train_seconds": train_seconds,
        "evaluate_seconds": eval_seconds, "runtime_warnings": w.messages,
        "fit_runtime_warnings": fit_msgs, "fit_runtime_warning_count": fit_count, **extra_rating,
    }
    run_dir, manifest = write_run(
        runs_root, snapshot, run_type=run_type, benchmark_id=benchmark_id, model_family=family,
        model_config=config, seeds={}, timings_sec={"train": train_seconds, "evaluate": eval_seconds},
        rating=rating, fp_warnings_observed=w.count + fit_count,
    )
    mlflow_id = _mlflow_log(run_dir, manifest, None, rating, mlflow_on, experiment, uri)
    logger.info(f"{family} {config}: clipped RMSE={metrics['rmse']:.5f} -> {run_dir}")
    return {"run_dir": str(run_dir), "run_id": manifest["run_id"], "mlflow_run_id": mlflow_id, "rating": rating, "config": config}


def run_validation_baselines(
    snapshot: EvaluationSnapshot,
    runs_root: Path,
    *,
    smoke: bool = False,
    log_to_mlflow: bool = True,
    mlflow_experiment: Optional[str] = None,
    tracking_uri: Optional[str] = None,
    seed: int = GLOBAL_SEED,
    bias_grid: Sequence[float] = BIAS_GRID,
    k: int = 20,
) -> Dict[str, Any]:
    """Run all M1.2 baselines on the Development snapshot; returns the summary (also written)."""
    if snapshot.snapshot_id != DEV_SNAPSHOT_ID:
        raise ValueError(f"M1.2 benchmarks only the Development snapshot {DEV_SNAPSHOT_ID!r}, got {snapshot.snapshot_id!r}")
    run_type = RUN_SMOKE if smoke else RUN_BENCHMARK
    pop_check = population_check(snapshot)
    if not smoke:
        if read_dataset_fingerprint(snapshot.snapshot_dir) is None:
            raise ValueError("Benchmark mode requires the real protocol dataset manifest (fingerprint)")
        if not pop_check["matches"]:
            raise ValueError(f"Unexpected Development populations: {pop_check}")
    experiment = mlflow_experiment or (MLFLOW_EXPERIMENT if not smoke else "protocol_v1_smoke_test")
    benchmark_id = ("SMOKE_" if smoke else "") + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    runs_root = Path(runs_root)
    t_start = time.perf_counter()

    popularity_check = verify_frozen_popularity(snapshot)
    if not (popularity_check["historical_order_matches_frozen"] and popularity_check["recent_order_matches_frozen"]
            and popularity_check["history_max_timestamp_before_cutoff"]):
        raise RuntimeError(f"Frozen popularity orders do not match the Train history: {popularity_check}")

    ranking_runs = {
        kind: _ranking_model_run(snapshot, kind, seed, k, run_type, benchmark_id, runs_root, log_to_mlflow, experiment, tracking_uri)
        for kind in RANKING_MODELS
    }

    # ---- rating baselines: fit on ALL historical ratings (including < 4) ------------------
    h = snapshot.history
    t0 = time.perf_counter()
    u_hist, i_hist, r_hist = load_history_ratings(h)
    mu = fit_global_mean(r_hist)
    t_mean = time.perf_counter() - t0
    manifest_mean = snapshot.history.manifest.get("global_mean_rating")
    mean_check = {"history_manifest_global_mean": manifest_mean,
                  "matches_manifest": bool(manifest_mean is not None and abs(manifest_mean - mu) < 1e-9)}
    rating_runs: Dict[str, Dict[str, Any]] = {
        "global_mean": _rating_model_run(
            snapshot, "global_mean", {"model": "global_mean", "mu_H": mu, "num_history_ratings": int(r_hist.size)},
            lambda u, i: predict_global_mean(mu, u, i), run_type, benchmark_id, runs_root, log_to_mlflow,
            experiment, tracking_uri, t_mean, {"historical_global_mean": mu, "global_mean_check": mean_check},
        )
    }
    bias_runs: List[Dict[str, Any]] = []
    for lam in bias_grid:
        t0 = time.perf_counter()
        with _Warnings() as fit_w:
            model = fit_user_item_bias(u_hist, i_hist, r_hist, h.num_users, h.num_items, mu, lam, BIAS_MAX_ITER, BIAS_TOL)
        t_fit = time.perf_counter() - t0
        run = _rating_model_run(
            snapshot, "user_item_bias",
            {"model": "user_item_bias", "lambda": lam, "mu_H": mu, "max_iter": BIAS_MAX_ITER, "tol": BIAS_TOL,
             "init": "zeros", "update": "alternating_closed_form"},
            lambda u, i, m=model: predict_bias(m, u, i), run_type, benchmark_id, runs_root, log_to_mlflow,
            experiment, tracking_uri, t_fit,
            {"lambda": lam, "iterations": model.diagnostics["iterations"], "diagnostics": model.diagnostics},
            fit_warnings=fit_w,
        )
        bias_runs.append(run)

    # ---- Validation-only selections ---------------------------------------------------------
    scores = {m: ranking_runs[m]["ranking"]["cohorts"][PRIMARY_COHORT]["metrics"][PRIMARY_METRIC] for m in SELECTION_ORDER}
    best = SELECTION_ORDER[0]
    for m in SELECTION_ORDER[1:]:
        if scores[m] > scores[best]:  # strict: exact ties keep the earlier predeclared model
            best = m
    rmses = [r["rating"]["metrics"]["rmse"] for r in bias_runs]
    best_bias = bias_runs[int(np.argmin(rmses))]  # first minimum in grid order on exact ties
    selection = {
        "basis": "Validation only (dev_train_to_val); no Test data used",
        "ranking_reference_baseline": {
            "model": best,
            "criterion": f"macro {PRIMARY_METRIC} on Validation {PRIMARY_COHORT}",
            "scores": scores,
            "tie_rule": f"exact ties resolved by predeclared order {list(SELECTION_ORDER)}",
            "run_id": ranking_runs[best]["run_id"],
        },
        "user_item_bias_configuration": {
            "lambda": best_bias["config"]["lambda"],
            "criterion": "Validation clipped RMSE over the common warm-pair population",
            "validation_rmse_by_lambda": {str(r["config"]["lambda"]): r["rating"]["metrics"]["rmse"] for r in bias_runs},
            "tie_rule": "first minimum in grid order",
            "run_id": best_bias["run_id"],
        },
        "missing_factor_fallback": "historical_popularity (fixed by protocol regardless of the reference baseline)",
        "labels": "ranking reference and rating configuration are selected separately for separate tasks",
    }
    summary_extra = {
        "selection": selection,
        "population_check": pop_check,
        "frozen_popularity_verification": popularity_check,
        "child_runs": {
            **{m: {"run_id": r["run_id"], "run_dir": r["run_dir"], "mlflow_run_id": r["mlflow_run_id"]} for m, r in ranking_runs.items()},
            "global_mean": {k_: rating_runs["global_mean"][k_] for k_ in ("run_id", "run_dir", "mlflow_run_id")},
            "user_item_bias": [{"lambda": r["config"]["lambda"], **{k_: r[k_] for k_ in ("run_id", "run_dir", "mlflow_run_id")}} for r in bias_runs],
        },
    }
    summary_dir, summary_manifest = write_run(
        runs_root, snapshot, run_type=run_type, benchmark_id=benchmark_id, model_family="baseline_benchmark",
        model_config={"ranking_models": list(RANKING_MODELS), "bias_grid": list(bias_grid), "k": k},
        seeds={"global_seed": seed}, timings_sec={"total": time.perf_counter() - t_start}, extra=summary_extra,
    )
    summary_mlflow = _mlflow_log(summary_dir, summary_manifest, None, None, log_to_mlflow, experiment, tracking_uri)
    logger.info(f"Reference ranking baseline: {best}; selected bias lambda: {selection['user_item_bias_configuration']['lambda']}")
    return {
        "benchmark_id": benchmark_id,
        "run_type": run_type,
        "summary_dir": str(summary_dir),
        "summary_mlflow_run_id": summary_mlflow,
        "selection": selection,
        "ranking_runs": ranking_runs,
        "rating_runs": {"global_mean": rating_runs["global_mean"], "user_item_bias": bias_runs},
    }


def _assert_baseline_namespace_isolated(snapshot_id: str, runs_root: Path) -> None:
    parts = Path(runs_root).resolve().parts
    if snapshot_id.startswith("ml1m_") and "protocol_v1" in parts:
        raise ValueError(f"Refusing to write MovieLens baseline run {snapshot_id!r} under protocol_v1 path: {runs_root}")
    if snapshot_id == DEV_SNAPSHOT_ID and "movielens_1m" in parts:
        raise ValueError(f"Refusing to write Electronics baseline run {snapshot_id!r} under movielens_1m path: {runs_root}")


def run_ranking_baselines(
    snapshot: EvaluationSnapshot,
    runs_root: Path,
    *,
    allowed_snapshot_ids: Sequence[str] = (DEV_SNAPSHOT_ID, "ml1m_dev_train_to_val"),
    expected_populations: Optional[Dict[str, int]] = None,
    smoke: bool = False,
    log_to_mlflow: bool = True,
    mlflow_experiment: Optional[str] = None,
    tracking_uri: Optional[str] = None,
    seed: int = GLOBAL_SEED,
    k: int = 20,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run ranking-only baselines (Random, Historical Popularity, Recent Popularity 90d) on a Dev snapshot."""
    if snapshot.snapshot_id not in allowed_snapshot_ids:
        raise ValueError(
            f"Ranking baseline benchmark allows only {tuple(allowed_snapshot_ids)!r}, got {snapshot.snapshot_id!r}"
        )
    runs_root = Path(runs_root)
    _assert_baseline_namespace_isolated(snapshot.snapshot_id, runs_root)
    run_type = RUN_SMOKE if smoke else RUN_BENCHMARK
    exp_pop = expected_populations
    if exp_pop is None and snapshot.snapshot_id == DEV_SNAPSHOT_ID:
        exp_pop = EXPECTED_DEV_POPULATIONS
    pop_check = population_check(snapshot, exp_pop) if exp_pop is not None else None
    if not smoke:
        if read_dataset_fingerprint(snapshot.snapshot_dir) is None:
            raise ValueError("Benchmark mode requires the real protocol dataset manifest (fingerprint)")
        if pop_check is None:
            raise ValueError(f"Benchmark mode for {snapshot.snapshot_id!r} requires expected_populations")
        if not pop_check["matches"]:
            raise ValueError(f"Unexpected Development populations: {pop_check}")
    experiment = mlflow_experiment or (MLFLOW_EXPERIMENT if not smoke else "protocol_v1_smoke_test")
    benchmark_id = ("SMOKE_" if smoke else "") + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    t_start = time.perf_counter()

    popularity_check = verify_frozen_popularity(snapshot)
    if not (
        popularity_check["historical_order_matches_frozen"]
        and popularity_check["recent_order_matches_frozen"]
        and popularity_check["history_max_timestamp_before_cutoff"]
    ):
        raise RuntimeError(f"Frozen popularity orders do not match the Train history: {popularity_check}")

    ranking_runs = {
        kind: _ranking_model_run(
            snapshot, kind, seed, k, run_type, benchmark_id, runs_root, log_to_mlflow, experiment, tracking_uri
        )
        for kind in RANKING_MODELS
    }

    scores = {m: ranking_runs[m]["ranking"]["cohorts"][PRIMARY_COHORT]["metrics"][PRIMARY_METRIC] for m in SELECTION_ORDER}
    best = SELECTION_ORDER[0]
    for m in SELECTION_ORDER[1:]:
        if scores[m] > scores[best]:
            best = m
    selection = {
        "basis": f"Validation only ({snapshot.snapshot_id}); no Test data used",
        "ranking_reference_baseline": {
            "model": best,
            "criterion": f"macro {PRIMARY_METRIC} on Validation {PRIMARY_COHORT}",
            "scores": scores,
            "tie_rule": f"exact ties resolved by predeclared order {list(SELECTION_ORDER)}",
            "run_id": ranking_runs[best]["run_id"],
        },
        "missing_factor_fallback": "historical_popularity (fixed by protocol regardless of the reference baseline)",
    }
    summary_extra = {
        "ranking_only": True,
        "selection": selection,
        "population_check": pop_check,
        "frozen_popularity_verification": popularity_check,
        "child_runs": {
            m: {"run_id": r["run_id"], "run_dir": r["run_dir"], "mlflow_run_id": r["mlflow_run_id"]}
            for m, r in ranking_runs.items()
        },
    }
    summary_dir, summary_manifest = write_run(
        runs_root,
        snapshot,
        run_type=run_type,
        benchmark_id=benchmark_id,
        model_family="baseline_benchmark",
        model_config={"ranking_models": list(RANKING_MODELS), "ranking_only": True, "k": k},
        seeds={"global_seed": seed},
        timings_sec={"total": time.perf_counter() - t_start},
        extra=summary_extra,
        repo_root=repo_root,
    )
    summary_mlflow = _mlflow_log(summary_dir, summary_manifest, None, None, log_to_mlflow, experiment, tracking_uri)
    logger.info(f"Reference ranking baseline ({snapshot.snapshot_id}): {best} -> {summary_dir}")
    return {
        "benchmark_id": benchmark_id,
        "run_type": run_type,
        "summary_dir": str(summary_dir),
        "summary_run_id": summary_manifest["run_id"],
        "summary_mlflow_run_id": summary_mlflow,
        "selection": selection,
        "ranking_runs": ranking_runs,
    }


__all__ = [
    "BIAS_GRID",
    "DEV_SNAPSHOT_ID",
    "EXPECTED_DEV_POPULATIONS",
    "RANKING_MODELS",
    "population_check",
    "run_ranking_baselines",
    "run_validation_baselines",
    "verify_frozen_popularity",
]
