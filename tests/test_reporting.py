"""Stage A acceptance: reporting, provenance, non-overwriting runs, MLflow and benchmark guards."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.evaluation import reporting
from src.evaluation.baseline_benchmark import (
    DEV_SNAPSHOT_ID,
    EXPECTED_DEV_POPULATIONS,
    population_check,
    run_validation_baselines,
    verify_frozen_popularity,
)
from src.evaluation.metrics import EvaluationInputError
from src.evaluation.reporting import (
    RUN_BENCHMARK,
    RUN_SMOKE,
    create_run_dir,
    evaluate_ranking_cohorts,
    flatten_scalar_metrics,
    load_benchmark_runs,
    ndcg10_lift,
    write_json_once,
    write_run,
)
from src.evaluation.baselines import recommend_random_cohort


def _smoke(snapshot, tmp_path: Path, **kw):
    return run_validation_baselines(
        snapshot,
        tmp_path / "runs",
        smoke=True,
        tracking_uri=f"file:{tmp_path / 'mlruns'}",
        **kw,
    )


@pytest.fixture(scope="module")
def smoke_result(tiny_snapshot, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("smoke_bench")
    return tmp, _smoke(tiny_snapshot, tmp)


def test_synthetic_integration_writes_complete_labelled_run_set(tiny_snapshot, smoke_result):
    tmp, res = smoke_result
    assert res["run_type"] == RUN_SMOKE and res["benchmark_id"].startswith("SMOKE_")
    assert set(res["ranking_runs"]) == {"random", "historical_popularity", "recent_popularity"}
    assert len(res["rating_runs"]["user_item_bias"]) == 4 and "global_mean" in res["rating_runs"]

    run_dirs = [Path(r["run_dir"]) for r in res["ranking_runs"].values()]
    run_dirs += [Path(res["rating_runs"]["global_mean"]["run_dir"])]
    run_dirs += [Path(r["run_dir"]) for r in res["rating_runs"]["user_item_bias"]] + [Path(res["summary_dir"])]
    for d in run_dirs:
        m = json.loads((d / "run_manifest.json").read_text())
        # Provenance and synthetic labelling.
        assert m["run_type"] == RUN_SMOKE and m["synthetic"] is True and m["run_id"].startswith("SMOKE_")
        assert m["protocol_version"] == "v1.0" and m["snapshot_id"] == tiny_snapshot.snapshot_id
        assert m["mapping_version"] == tiny_snapshot.history.mapping_version
        assert m["dataset_fingerprint"] is None  # synthetic data has no real dataset fingerprint
        assert {"git_revision", "git_dirty", "software_versions", "timings_sec", "model_config", "seeds"} <= set(m)
        assert m["software_versions"]["numpy"] and isinstance(m["fp_warnings_observed"], (int, type(None)))
        assert all((d / f).exists() for f in m["files"])
        assert (d / "mlflow_run.json").exists()

    # Ranking report: cohorts, support, alignment checks, Random sanity and diagnostics.
    rnd = json.loads((Path(res["ranking_runs"]["random"]["run_dir"]) / "ranking_metrics.json").read_text())
    assert set(rnd["cohorts"]) == {"rule_b", "rule_a", "cold_users"} and rnd["primary_cohort"] == "rule_b"
    assert rnd["cohorts"]["rule_b"]["support"]["num_users"] == 3 and rnd["cohorts"]["rule_a"]["support"]["num_users"] == 4
    assert rnd["checks"]["rule_b_derived_from_rule_a_equals_direct_generation"] is True
    assert rnd["checks"]["recommendation_source_is_model_slot_only"] is True
    assert rnd["random_sanity"]["rule_a"]["10"]["expected_hits"] > 0
    assert (Path(res["ranking_runs"]["random"]["run_dir"]) / "extra.json").exists()
    for fam in ("historical_popularity", "recent_popularity"):
        pop = json.loads((Path(res["ranking_runs"][fam]["run_dir"]) / "ranking_metrics.json").read_text())
        assert pop["checks"]["rule_b_derived_from_rule_a_equals_direct_generation"] is True
        assert pop["cohorts"]["rule_a"]["fallback"]["per_k"]["20"]["popularity_filled_slots"] == 0

    # Rating reports share the exact warm-pair population; bias diagnostics are recorded.
    for r in res["rating_runs"]["user_item_bias"]:
        rating = json.loads((Path(r["run_dir"]) / "rating_metrics.json").read_text())
        assert rating["metrics"]["num_pairs"] == 7 and rating["metrics"]["missing_predictions_count"] == 0
        assert rating["diagnostics"]["converged"] is True and rating["diagnostics"]["objective_monotone_nonincreasing"]
    gm = json.loads((Path(res["rating_runs"]["global_mean"]["run_dir"]) / "rating_metrics.json").read_text())
    assert gm["historical_global_mean"] == pytest.approx(124 / 27) and gm["global_mean_check"]["matches_manifest"]

    # Validation-only selections are recorded in the summary run.
    summary = json.loads((Path(res["summary_dir"]) / "extra.json").read_text())
    assert summary["selection"]["ranking_reference_baseline"]["model"] in {"historical_popularity", "recent_popularity", "random"}
    assert "fallback" in summary["selection"]["missing_factor_fallback"] or "historical" in summary["selection"]["missing_factor_fallback"]
    assert summary["frozen_popularity_verification"]["historical_order_matches_frozen"] is True

    # Smoke output is never returned as benchmark output.
    assert load_benchmark_runs(tmp / "runs") == []


def test_runs_are_never_overwritten(tiny_snapshot, smoke_result, tmp_path):
    tmp, first = smoke_result
    first_dirs = {Path(r["run_dir"]) for r in first["ranking_runs"].values()}
    before = {d: (d / "run_manifest.json").read_text() for d in first_dirs}
    second = _smoke(tiny_snapshot, tmp, log_to_mlflow=False)  # same runs root
    assert second["benchmark_id"] != first["benchmark_id"]
    second_dirs = {Path(r["run_dir"]) for r in second["ranking_runs"].values()}
    assert not (first_dirs & second_dirs)
    assert all((d / "run_manifest.json").read_text() == text for d, text in before.items())
    # Low-level guards: exclusive file creation and exclusive run directory creation.
    existing = next(iter(first_dirs))
    with pytest.raises(FileExistsError):
        write_json_once(existing / "run_manifest.json", {"x": 1})
    with pytest.raises(FileExistsError):
        create_run_dir(tmp / "runs", tiny_snapshot.snapshot_id, existing.parent.name, existing.name)
    with pytest.raises(ValueError):  # NaN/Inf never silently written
        write_json_once(tmp_path / "bad.json", {"v": float("nan")})


def test_mlflow_runs_are_logged_in_a_dedicated_experiment(smoke_result):
    import mlflow

    tmp, res = smoke_result
    client = mlflow.MlflowClient(tracking_uri=f"file:{tmp / 'mlruns'}")
    exp = client.get_experiment_by_name("protocol_v1_smoke_test")
    assert exp is not None
    runs = client.search_runs([exp.experiment_id], max_results=100)
    assert len(runs) == 9  # 3 ranking + global mean + 4 bias + 1 summary
    ids = {r.info.run_id for r in runs}
    logged = [r["mlflow_run_id"] for r in res["ranking_runs"].values()]
    assert set(logged) <= ids and all(logged)
    rnd = client.get_run(res["ranking_runs"]["random"]["mlflow_run_id"])
    assert "rule_b.ndcg_at_10" in rnd.data.metrics and rnd.data.tags["synthetic"] == "true"
    assert rnd.data.params["seed.global_seed"] == "42"
    artifacts = [a.path for a in client.list_artifacts(rnd.info.run_id)]
    assert "ranking_metrics.json" in artifacts and "run_manifest.json" in artifacts


def test_benchmark_mode_requires_real_dataset_and_development_snapshot_only(tiny_snapshot, tmp_path):
    # Synthetic data cannot be labelled as a benchmark run.
    with pytest.raises(ValueError, match="dataset fingerprint|dataset manifest"):
        run_validation_baselines(tiny_snapshot, tmp_path / "runs", smoke=False, log_to_mlflow=False)
    with pytest.raises(ValueError, match="fingerprint"):
        write_run(
            tmp_path / "runs", tiny_snapshot, run_type=RUN_BENCHMARK, benchmark_id="b", model_family="x",
            model_config={}, seeds={}, timings_sec={},
        )
    # The Final snapshot (or any non-Development snapshot) is rejected, even in smoke mode.
    final = replace(tiny_snapshot, snapshot_id="final_trainval_to_test")
    for smoke in (True, False):
        with pytest.raises(ValueError, match=DEV_SNAPSHOT_ID):
            run_validation_baselines(final, tmp_path / "runs", smoke=smoke, log_to_mlflow=False)
    assert not (tmp_path / "runs").exists()
    check = population_check(tiny_snapshot)
    assert check["matches"] is False and check["expected"] == EXPECTED_DEV_POPULATIONS


def test_benchmark_runs_are_collected_but_smoke_runs_are_not(tiny_snapshot, tmp_path, monkeypatch):
    monkeypatch.setattr(reporting, "read_dataset_fingerprint", lambda _p: "f" * 64)
    kw = dict(benchmark_id="b", model_family="m", model_config={"a": 1}, seeds={}, timings_sec={"t": 1.0})
    bench_dir, manifest = write_run(tmp_path / "runs", tiny_snapshot, run_type=RUN_BENCHMARK, **kw)
    write_run(tmp_path / "runs", tiny_snapshot, run_type=RUN_SMOKE, **kw)
    assert manifest["dataset_fingerprint"] == "f" * 64 and manifest["synthetic"] is False
    assert not manifest["run_id"].startswith("SMOKE_")
    loaded = load_benchmark_runs(tmp_path / "runs")
    assert [m["run_id"] for m in loaded] == [manifest["run_id"]]
    with pytest.raises(ValueError):
        write_run(tmp_path / "runs", tiny_snapshot, run_type="other", **kw)


def test_frozen_popularity_matches_recomputation_from_history(tiny_snapshot):
    v = verify_frozen_popularity(tiny_snapshot)
    assert v["historical_order_matches_frozen"] and v["recent_order_matches_frozen"]
    assert v["history_max_timestamp_before_cutoff"] and v["num_history_ratings"] == 27


def test_ranking_cohort_integration_alignment_and_lift(tiny_snapshot):
    snap, h = tiny_snapshot, tiny_snapshot.history
    rec_a = recommend_random_cohort(h, snap.snapshot_id, snap.cohorts["rule_a"], 42)
    rec_c = recommend_random_cohort(h, snap.snapshot_id, snap.cohorts["cold_users"], 42)
    results, recs = evaluate_ranking_cohorts(snap, rec_a, rec_c)
    assert list(results) == ["rule_b", "rule_a", "cold_users"]
    np.testing.assert_array_equal(recs["rule_b"].items, rec_a.items[:3])  # identical lists for shared users
    assert recs["rule_b"].eval_user_ids.tolist() == ["u1", "u2", "u3"]
    with pytest.raises(EvaluationInputError):  # cohorts must be passed in the right slots
        evaluate_ranking_cohorts(snap, rec_c, rec_a)

    lift = ndcg10_lift(
        {"cohort_name": "rule_b", "snapshot_id": "s", "model_name": "x", "metrics": {"ndcg_at_10": 0.03}},
        {"cohort_name": "rule_b", "snapshot_id": "s", "model_name": "pop", "metrics": {"ndcg_at_10": 0.02}},
    )
    assert lift["ndcg_at_10_abs_diff"] == pytest.approx(0.01) and lift["ndcg_at_10_rel_lift"] == pytest.approx(0.5)
    zero = ndcg10_lift(
        {"cohort_name": "c", "snapshot_id": "s", "model_name": "x", "metrics": {"ndcg_at_10": 0.1}},
        {"cohort_name": "c", "snapshot_id": "s", "model_name": "r", "metrics": {"ndcg_at_10": 0.0}},
    )
    assert zero["ndcg_at_10_rel_lift"] is None  # undefined, not infinite
    with pytest.raises(EvaluationInputError):
        ndcg10_lift(
            {"cohort_name": "a", "snapshot_id": "s", "model_name": "x", "metrics": {"ndcg_at_10": 1}},
            {"cohort_name": "b", "snapshot_id": "s", "model_name": "y", "metrics": {"ndcg_at_10": 1}},
        )

    flat = flatten_scalar_metrics(ranking={"cohorts": results})
    assert "rule_b.ndcg_at_10" in flat and flat["rule_a.num_users"] == 4.0
