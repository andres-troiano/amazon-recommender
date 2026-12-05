"""M2b Stage A: freeze the experimental design BEFORE any Test target is loaded or any Test metric exists.

  PYTHONPATH=. uv run python experiments/electronics/m2b/make_declaration.py

Reads only: history artifacts of the Final snapshot (history-only loader), stored Development/Validation runs and reports, and `stat`
of the Final `evaluation/` files. Nothing under the Final `evaluation/` directory is opened (the isolation guard enforces it).
Exclusive creation; the embedded `declaration_sha256` and the source/script hashes are re-verified by every later stage.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import uuid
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import m2b_lib as L  # noqa: E402

M2A3_CHECKPOINT_SHA256 = {
    "src/models/itemknn.py": "b7c4382bd3b36f6301e03b453c45f95b5c3a7bde7b9c4357c9cfcd3304682c0e",
    "src/evaluation/itemknn_benchmark.py": "561b46e13b20a3b6c04e2fc420981a33e78edcf3c8b5e5176e7481ebb8f7ec29",
    "tests/test_itemknn.py": "c0d94e4f3218c67bcb30eb5299d10baa7ea1366c15ce06495927c78065dfe7d9",
}
SHARED_CODE_FILES = ["src/models/als_protocol.py", "tests/test_als_protocol.py"]


def run(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(args, cwd=L.REPO, capture_output=True, text=True, check=check)


def read(p: Path) -> Any:
    return json.loads(p.read_text())


def stored_run(family: str, run_id: str) -> Dict[str, Any]:
    d = L.RUNS_ROOT / L.DEV_ID / family / run_id
    return {"manifest": read(d / "run_manifest.json"), "dir": str(d.relative_to(L.REPO)),
            "ranking": read(d / "ranking_metrics.json") if (d / "ranking_metrics.json").exists() else None,
            "rating": read(d / "rating_metrics.json") if (d / "rating_metrics.json").exists() else None}


def select(entries: List[Dict[str, Any]], key_fn: Any) -> Dict[str, Any]:
    ok = [e for e in entries if e["status"] == "ok"]
    return min(ok, key=key_fn)


def main() -> None:
    if L.DECLARATION.exists():
        raise SystemExit("declaration already exists")
    L.install_guard([L.FINAL_EVAL_DIR])
    from src.evaluation.reporting import read_dataset_fingerprint, software_versions
    from src.evaluation.snapshots import load_history_artifacts

    # ------------------------------------------------------------------ git and code state
    head, subject = run("git", "rev-parse", "HEAD").stdout.strip(), run("git", "log", "-1", "--format=%s").stdout.strip()
    porcelain = run("git", "status", "--porcelain").stdout.rstrip("\n")
    changed = sorted(line[3:] for line in porcelain.splitlines())
    if changed != sorted(SHARED_CODE_FILES):
        raise SystemExit(f"working tree differs from HEAD in unexpected files: {porcelain!r}")
    cs_dir = L.RESULTS / "code_state"
    cs_dir.mkdir(parents=True, exist_ok=False)
    patch = run("git", "diff", "HEAD", "--", *SHARED_CODE_FILES).stdout
    patch_path = cs_dir / "shared_code_change.patch"
    with open(patch_path, "x") as fh:
        fh.write(patch)
    src_hashes, script_hashes = L.src_code_hashes(), L.script_hashes()
    with open(cs_dir / "code_state_sha256.txt", "x") as fh:
        fh.write("\n".join(f"{v}  {k}" for k, v in {**src_hashes, **{f'tests/{p.name}': L.sha256_file(p) for p in sorted((L.REPO / 'tests').glob('*.py'))}}.items()) + "\n")
    shared_change = {"files": SHARED_CODE_FILES, "patch": str(patch_path.relative_to(L.REPO)), "patch_sha256": L.sha256_file(patch_path),
                     "description": "opt-in `allow_final` (default False) in src/models/als_protocol.py so the existing trainer can fit the frozen configurations on the Final history; default behaviour and error message unchanged; focused tests added",
                     "head_version_sha256": {f: hashlib.sha256(subprocess.run(["git", "show", f"HEAD:{f}"], cwd=L.REPO, capture_output=True).stdout).hexdigest() for f in SHARED_CODE_FILES},
                     "working_version_sha256": {f: L.sha256_file(L.REPO / f) for f in SHARED_CODE_FILES}, "verification": "tests/test_als_protocol.py: 20 passed 6 skipped on host; full host 155 passed 22 skipped; full Docker 177 passed"}

    # ------------------------------------------------------------------ checkpoints (M2a.4 hashes recorded in its declaration; M2a.3 hashes recorded in its checkpoint)
    m2a4_decl = read(L.REPO / "experiments/electronics/m2a_4/design_declaration.json")
    m2a4_summary = read(L.REPO / "experiments/electronics/m2a_4/results/summary.json")
    m2a4 = {"declaration_file_sha256": L.sha256_file(L.REPO / "experiments/electronics/m2a_4/design_declaration.json"), "declaration_embedded_sha256": m2a4_decl["declaration_sha256"],
            "declaration_embedded_hash_recomputes": L.declaration_hash(m2a4_decl) == m2a4_decl["declaration_sha256"], "expected_declaration_sha256": L.M2A4_DECLARATION_SHA256,
            "benchmark_id": m2a4_decl["benchmark_id"], "summary_benchmark_id": m2a4_summary["benchmark_id"], "summary_declaration_sha256": m2a4_summary["declaration_sha256"],
            "driver_sha256_recorded_in_summary": m2a4_summary["driver_sha256"], "driver_sha256_current": L.sha256_file(L.REPO / "experiments/electronics/m2a_4/run_m2a4.py"), "files": {}}
    for rel, sha in m2a4_decl["provenance_at_declaration"]["new_model_code_sha256"].items():
        m2a4["files"][rel] = {"recorded": sha, "current": L.sha256_file(L.REPO / rel), "unmodified_vs_head": run("git", "diff", "--quiet", "HEAD", "--", rel, check=False).returncode == 0, "committed_in_head": run("git", "cat-file", "-e", f"HEAD:{rel}", check=False).returncode == 0}
    m2a3 = {rel: {"recorded": sha, "current": L.sha256_file(L.REPO / rel), "unmodified_vs_head": run("git", "diff", "--quiet", "HEAD", "--", rel, check=False).returncode == 0} for rel, sha in M2A3_CHECKPOINT_SHA256.items()}
    m2a4["verified"] = bool(m2a4["declaration_embedded_hash_recomputes"] and m2a4["declaration_embedded_sha256"] == L.M2A4_DECLARATION_SHA256 == m2a4["summary_declaration_sha256"] and m2a4["benchmark_id"] == L.M2A4_BENCHMARK == m2a4["summary_benchmark_id"]
                            and m2a4["driver_sha256_recorded_in_summary"] == m2a4["driver_sha256_current"] and all(v["recorded"] == v["current"] and v["unmodified_vs_head"] and v["committed_in_head"] for v in m2a4["files"].values())
                            and all(v["recorded"] == v["current"] and v["unmodified_vs_head"] for v in m2a3.values()))
    if not m2a4["verified"]:
        raise SystemExit(f"M2a.4 / M2a.3 checkpoint verification failed: {m2a4} {m2a3}")
    m2a_state = {}
    for line in (L.REPO / "experiments/electronics/m2a/code_state_sha256.txt").read_text().splitlines():
        sha, rel = line.split()
        if rel.startswith(("src/", "tests/")):
            m2a_state[rel] = {"recorded_at_m2a": sha, "current": L.sha256_file(L.REPO / rel)}

    # ------------------------------------------------------------------ canonical Validation references, re-derived from the stored runs (full precision)
    base_extra = read(L.RUNS_ROOT / L.DEV_ID / "baseline_benchmark" / L.M1_BASELINE_SUMMARY_RUN / "extra.json")
    if read(L.RUNS_ROOT / L.DEV_ID / "baseline_benchmark" / L.M1_BASELINE_SUMMARY_RUN / "run_manifest.json")["benchmark_id"] != L.M1_BASELINE_BENCHMARK:
        raise SystemExit("M1.2 summary run belongs to a different benchmark")
    child = base_extra["child_runs"]
    bias_run = next(r for r in child["user_item_bias"] if float(r["lambda"]) == L.BIAS_LAMBDA)
    if base_extra["selection"]["ranking_reference_baseline"]["model"] != "recent_popularity" or float(base_extra["selection"]["user_item_bias_configuration"]["lambda"]) != L.BIAS_LAMBDA:
        raise SystemExit("M1.2 selections differ from the frozen preferred baselines")
    runs = {"random": stored_run("random", child["random"]["run_id"]), "historical_popularity": stored_run("historical_popularity", child["historical_popularity"]["run_id"]),
            "recent_popularity": stored_run("recent_popularity", child["recent_popularity"]["run_id"]), "global_mean": stored_run("global_mean", child["global_mean"]["run_id"]),
            "user_item_bias": stored_run("user_item_bias", bias_run["run_id"])}
    m2a_summary = read(L.RUNS_ROOT / L.DEV_ID / "als_benchmark" / L.M2A_SUMMARY_RUN / "extra.json")
    if read(L.RUNS_ROOT / L.DEV_ID / "als_benchmark" / L.M2A_SUMMARY_RUN / "run_manifest.json")["benchmark_id"] != L.M2A_BENCHMARK or m2a_summary["benchmark_id"] != L.M2A_BENCHMARK:
        raise SystemExit("M2a summary run belongs to a different benchmark")
    ledger = m2a_summary["ledger"]
    for e in ledger:
        e["rank"] = e["config"]["rank"]
    expl = [e for e in ledger if e["family"] == "als_explicit"]
    impl = [e for e in ledger if e["family"] == "als_implicit"]
    best_rank_expl = select(expl, lambda e: (-e["ndcg_at_10_rule_b"], e["rank"], e["declared_index"]))
    best_rate_expl = select(expl, lambda e: (e["rmse"], e["rank"], e["declared_index"]))
    best_impl = select(impl, lambda e: (-e["ndcg_at_10_rule_b"], e["rank"], e["declared_index"]))
    sel = m2a_summary["selection"]
    derived = {"explicit_ranking": best_rank_expl["config_id"], "explicit_rating": best_rate_expl["config_id"], "implicit": best_impl["config_id"]}
    stored_sel = {"explicit_ranking": sel["ranking_by_family"]["als_explicit"]["config_id"], "explicit_rating": sel["explicit_rating"]["config_id"], "implicit": sel["ranking_by_family"]["als_implicit"]["config_id"]}
    if derived != stored_sel or derived != {"explicit_ranking": L.EXPLICIT_RANKING_CONFIG, "explicit_rating": L.EXPLICIT_RATING_CONFIG, "implicit": L.IMPLICIT_CONFIG}:
        raise SystemExit(f"re-derived M2a selections differ: {derived} vs stored {stored_sel}")
    for role, e in (("explicit_ranking", best_rank_expl), ("explicit_rating", best_rate_expl), ("implicit", best_impl)):
        runner_up = sorted((x for x in (expl if role != "implicit" else impl) if x["status"] == "ok"), key=(lambda x: (-x["ndcg_at_10_rule_b"], x["rank"], x["declared_index"])) if role != "explicit_rating" else (lambda x: (x["rmse"], x["rank"], x["declared_index"])))[1]
        e["margin_to_runner_up"] = {"runner_up": runner_up["config_id"], "ndcg_at_10_rule_b": runner_up["ndcg_at_10_rule_b"], "rmse": runner_up["rmse"]}
    als_runs = {role: stored_run("als_explicit" if role != "implicit" else "als_implicit", e["run_id"]) for role, e in (("explicit_ranking", best_rank_expl), ("explicit_rating", best_rate_expl), ("implicit", best_impl))}
    knn_run = stored_run("itemknn", L.M2A3_KNN_RUN)
    m2a3_sel = read(L.REPO / "experiments/electronics/m2a_3/results/summary.json")["best_selection"]
    knn_cfg = knn_run["manifest"]["model_config"]
    if (m2a3_sel["best_config_id"], knn_cfg["config_id"], knn_cfg["max_neighbors"], knn_cfg["shrinkage"], knn_cfg["half_life_days"], knn_run["manifest"]["benchmark_id"]) != (L.KNN_CONFIG, L.KNN_CONFIG, L.KNN_L, L.KNN_GAMMA, L.KNN_HALF_LIFE, L.M2A3_BENCHMARK):
        raise SystemExit("stored ItemKNN run is not the declared configuration")
    hyb_run = stored_run("hybrid", L.M2A4_HYBRID_RUN)
    hyb_sel = m2a4_summary["selection"]
    hcfg = hyb_run["manifest"]["model_config"]
    if (hyb_sel["best_config_id"], hyb_sel["best_beta"], hcfg["beta"], hcfg["depth"], hcfg["collaborative_weights"], hcfg["als"], hcfg["itemknn"]) != (L.HYBRID_CONFIG, L.HYBRID_BETA, L.HYBRID_BETA, 200, {"als": 0.5, "itemknn": 0.5}, L.IMPLICIT_CONFIG, L.KNN_CONFIG) or hyb_sel["any_hybrid_beats_recent_popularity"]:
        raise SystemExit("stored hybrid run / selection differ from the declared configuration")
    nd = lambda r: r["ranking"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"]  # noqa: E731
    val = {"random": nd(runs["random"]), "historical_popularity": nd(runs["historical_popularity"]), "recent_popularity": nd(runs["recent_popularity"]), "als_explicit": nd(als_runs["explicit_ranking"]),
           "als_implicit": nd(als_runs["implicit"]), "itemknn": nd(knn_run), "hybrid": nd(hyb_run)}
    stated = {"recent_popularity": 0.023814912791, "historical_popularity": 0.014682804477, "als_implicit": 0.012813747025}
    if any(round(val[k], 12) != v for k, v in stated.items()) or val["hybrid"] != hyb_sel["best_ndcg_at_10_rule_b"] or val["hybrid"] != 0.021559860456168613 or round(val["itemknn"], 6) != 0.010734:
        raise SystemExit(f"stored Validation values differ from the values stated in M2a.x reports: {val}")
    rmse = {"global_mean": runs["global_mean"]["rating"]["metrics"]["rmse"], "user_item_bias": runs["user_item_bias"]["rating"]["metrics"]["rmse"], "als_explicit": als_runs["explicit_rating"]["rating"]["metrics"]["rmse"]}
    if round(rmse["global_mean"], 5) != 1.15689 or round(rmse["user_item_bias"], 5) != 1.08466 or rmse["als_explicit"] != best_rate_expl["rmse"]:
        raise SystemExit(f"stored Validation RMSE differ from the reported values: {rmse}")

    def als_cfg(role: str) -> Dict[str, Any]:
        tm = read(L.FACTORS_ROOT / L.DEV_ID / L.M2A_BENCHMARK / derived[role] / "train_manifest.json")
        if tm["benchmark_id"] != L.M2A_BENCHMARK or tm["config"]["config_id"] != derived[role] or tm["config"]["max_iter"] != 10 or tm["config"]["seed"] != 42:
            raise SystemExit(f"{derived[role]}: original train manifest does not match")
        return {**tm["config"], "fixed_settings": tm["fixed_settings"], "dev_factors_sha256_reference_only": tm["artifact"]["factors_sha256"]}

    cfg_ex_rank, cfg_ex_rate, cfg_impl = als_cfg("explicit_ranking"), als_cfg("explicit_rating"), als_cfg("implicit")
    if (cfg_impl["rank"], cfg_impl["reg_param"], cfg_impl["alpha"]) != (64, 0.05, 40.0):
        raise SystemExit("implicit configuration differs from the task")

    def fit_cfg(c: Dict[str, Any]) -> Dict[str, Any]:
        return {k: c[k] for k in ("family", "rank", "reg_param", "alpha", "max_iter", "seed", "config_id", "implicitPrefs", "alpha_active")}

    # ------------------------------------------------------------------ Final snapshot: history only
    h = load_history_artifacts(L.FINAL_DIR)
    hm = h.manifest
    observed = {"num_interactions": hm["num_interactions"], "num_users": h.num_users, "num_items": h.num_items, "cutoff_unix": h.cutoff_unix, "cutoff_utc": hm["cutoff_utc"], "mapping_version": h.mapping_version, "num_positive_interactions": hm["num_positive_interactions"]}
    if observed != L.EXPECTED_FINAL_HISTORY:
        raise SystemExit(f"final history differs from expected: {observed}")
    dev_fp, final_fp = read_dataset_fingerprint(L.DEV_DIR), read_dataset_fingerprint(L.FINAL_DIR)
    if dev_fp != final_fp:
        raise SystemExit("dataset fingerprints differ between the Development and Final snapshots")
    stat_eval = L.stat_fingerprint(L.FINAL_EVAL_DIR)
    stat_manifest = {str((L.FINAL_DIR / "snapshot_manifest.json").relative_to(L.REPO)): {"bytes": (L.FINAL_DIR / "snapshot_manifest.json").stat().st_size, "mtime_ns": (L.FINAL_DIR / "snapshot_manifest.json").stat().st_mtime_ns}}
    guard = L.guard_report()
    L.disarm_guard()
    if guard["opened_under_final_evaluation"] or guard["blocked_attempts"] or L.stat_fingerprint(L.FINAL_EVAL_DIR) != stat_eval:
        raise SystemExit(f"Stage A touched the Final evaluation component: {guard}")
    m1_1a = (L.REPO / "docs/local/m1_1a_completion_report.md").read_text()
    evidence = {k: all(s in m1_1a for s in ((f"{v:,}",) if isinstance(v, int) else (f"{v}",))) for k, v in {**{k: v for k, v in L.EXPECTED_FINAL_EVAL.items() if isinstance(v, int)}, "history_interactions": 1_521_110, "history_users": 188_872}.items()}
    evidence.update({"rule_b_oracle_precision_at_10_0.215916": "0.215916" in m1_1a, "rule_a_oracle_precision_at_10_0.218284": "0.218284" in m1_1a, "rule_b_expected_random_precision_at_10_3.535277e-5": "3.535277" in m1_1a})
    if not all(evidence.values()):
        raise SystemExit(f"expected populations not all found in the M1.1a report: {evidence}")

    bid = "M2B_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    rank_cfg = {
        "random": {**{k: runs["random"]["manifest"]["model_config"][k] for k in ("model", "k", "tie_break", "sampling")}, "seed": L.RANDOM_SEED},
        "historical_popularity": runs["historical_popularity"]["manifest"]["model_config"], "recent_popularity": {**runs["recent_popularity"]["manifest"]["model_config"], "window_days": 90, "window": "[cutoff - 90 days, cutoff)"},
        "als_explicit": fit_cfg(cfg_ex_rank), "als_implicit": fit_cfg(cfg_impl),
        "itemknn": {"config_id": L.KNN_CONFIG, "family": "itemknn", "graph_config_id": L.KNN_GRAPH_CONFIG, "max_neighbors": L.KNN_L, "shrinkage": L.KNN_GAMMA, "half_life_days": L.KNN_HALF_LIFE,
                    "similarity": knn_cfg["similarity"], "feedback": knn_cfg["feedback"]},
        "hybrid": {k: hcfg[k] for k in ("config_id", "family", "beta", "depth", "collaborative_weights", "als", "itemknn", "normalisation", "tie_break")},
    }
    sources = {"random": runs["random"], "historical_popularity": runs["historical_popularity"], "recent_popularity": runs["recent_popularity"], "als_explicit": als_runs["explicit_ranking"], "als_implicit": als_runs["implicit"], "itemknn": knn_run, "hybrid": hyb_run}
    ranking_models = [{"order": i + 1, "name": n, "role": ("preferred_ranker" if n == "recent_popularity" else "comparison_reference" if n in ("random", "historical_popularity") else "comparative_reference_not_newly_selected"), "config": rank_cfg[n],
                       "validation_rule_b_ndcg_at_10": val[n], "source_run_id": sources[n]["manifest"]["run_id"], "source_benchmark_id": sources[n]["manifest"]["benchmark_id"], "source_run_dir": sources[n]["dir"]}
                      for i, n in enumerate(["random", "historical_popularity", "recent_popularity", "als_explicit", "als_implicit", "itemknn", "hybrid"])]
    rating_models = [
        {"order": 1, "name": "global_mean", "role": "comparison_reference", "config": {"model": "global_mean", "mu": "mean of every rating of the Final history (verified against the history manifest)"}, "validation_rmse": rmse["global_mean"], "source_run_id": runs["global_mean"]["manifest"]["run_id"]},
        {"order": 2, "name": "user_item_bias", "role": "preferred_rating_predictor", "config": {"model": "user_item_bias", "lambda": L.BIAS_LAMBDA, "max_iter": L.BIAS_MAX_ITER, "tol": L.BIAS_TOL, "init": "zeros", "update": "alternating_closed_form"},
         "validation_rmse": rmse["user_item_bias"], "source_run_id": runs["user_item_bias"]["manifest"]["run_id"]},
        {"order": 3, "name": "als_explicit", "role": "comparative_reference_not_newly_selected", "config": fit_cfg(cfg_ex_rate), "validation_rmse": rmse["als_explicit"], "source_run_id": als_runs["explicit_rating"]["manifest"]["run_id"]},
    ]
    als_fits = [{"order": i + 1, "role": role, "config_id": c["config_id"], "config": fit_cfg(c), "source_benchmark_id": L.M2A_BENCHMARK, "source_run_id": als_runs[role]["manifest"]["run_id"], "used_for": used}
                for i, (role, c, used) in enumerate((("explicit_ranking", cfg_ex_rank, "ranking (Explicit ALS reference)"), ("explicit_rating", cfg_ex_rate, "rating prediction"), ("implicit", cfg_impl, "ranking and hybrid")))]
    img = (L.RESULTS / "docker_image_id.txt").read_text().strip()
    decl: Dict[str, Any] = {
        "milestone": "M2b", "title": "Model freezing, final-history refit and held-out Test evaluation of the Amazon Electronics benchmark", "benchmark_id": bid,
        "declared_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "discipline": ["Modelling on this dataset is closed: no tuning, no new model family, no BPR / residual ALS / learning-to-rank, no additional hybrid, no changes to feedback or relevance definitions.",
                       "The Test evaluation measures the frozen set; it is not used to select, tune or improve anything. If a previously inferior model beats Recent Popularity on Test it is reported transparently and the frozen selection is NOT changed.",
                       "Preferred models were selected on Validation before this declaration: ranking = Recent Popularity, rating = Regularized User + Item Bias (lambda=5)."],
        "dataset_fingerprint_sha256": final_fp, "mapping_version": h.mapping_version,
        "final_snapshot": {"path": "data/processed/protocol_v1/snapshots/final_trainval_to_test/", "snapshot_id": L.FINAL_ID, "mapping_version": h.mapping_version, "history_observed": observed, "history_expected": L.EXPECTED_FINAL_HISTORY,
                           "history_manifest_sha256": L.sha256_file(L.FINAL_HISTORY_DIR / "history_manifest.json"), "users_with_zero_positives": hm["num_users_with_zero_positives"], "recent_positives_in_window": hm["num_recent_positive_interactions"],
                           "recent_window": [hm["recent_window_start_utc"], hm["recent_window_end_utc"]], "evaluation_component": "not opened at declaration time (stat only); first read in Stage C after the artifacts are frozen"},
        "development_snapshot_for_reference": {"snapshot_id": L.DEV_ID, "mapping_version": read(L.DEV_DIR / "snapshot_manifest.json")["mapping_version"], "used_in_M2b": "never read by Stage B or C (guard); only the stored Validation runs are referenced by the analysis"},
        "provenance_at_declaration": {
            "git_head": head, "git_head_subject": subject, "git_status_porcelain": porcelain, "git_dirty": True, "git_dirty_explained_by": "only the declared shared-code change (opt-in Final-history training in src/models/als_protocol.py) and its focused tests",
            "code_state": {"src_sha256": src_hashes, "m2b_scripts_sha256": script_hashes, "enforced_scripts": L.ENFORCED_SCRIPTS, "shared_code_change": shared_change, "code_state_sha256_file": "experiments/electronics/m2b/results/code_state/code_state_sha256.txt",
                           "m2a_recorded_vs_current_informational": m2a_state, "note": "the M2a record of als_protocol.py predates the M2a.2 `configs` extension that is already committed at HEAD"},
            "m2a4_checkpoint": m2a4, "m2a3_checkpoint": m2a3,
            "final_evaluation_files_stat_at_declaration": stat_eval, "final_snapshot_manifest_stat_at_declaration": stat_manifest, "stage_a_isolation": guard,
            "originals_fingerprint_before": {"file": "experiments/electronics/m2b/results/original_fingerprints_before.json", "sha256": L.sha256_file(L.RESULTS / "original_fingerprints_before.json")},
            "software": software_versions(), "platform": platform.platform(), "docker_image": img, "m1_1a_expected_population_evidence": evidence,
            "regression_before_test": {"host": "155 passed, 22 skipped", "docker": "177 passed", "baseline_before_m2b": {"host": "153 passed, 22 skipped", "docker": "175 passed"}},
            "replay_validation_gate": {"file": sorted(p.name for p in L.RESULTS.glob("replay_validation_*.json"))[-1], "result": "all 7 ranking models x all cohorts and all 3 rating models reproduce the stored Validation results bit-exactly with the same evaluation code path; Development graph rebuild reproduces the stored fingerprint"},
        },
        "validation_references": {"rule_b_ndcg_at_10_full_precision": val, "rmse_clipped_full_precision": rmse, "stated_values_verified": {k: v for k, v in stated.items()},
                                  "benchmarks": {"m1_2": L.M1_BASELINE_BENCHMARK, "m2a": L.M2A_BENCHMARK, "m2a3": L.M2A3_BENCHMARK, "m2a4": L.M2A4_BENCHMARK},
                                  "selections_rederived_from_stored_ledger": {"rule": "ranking: max Rule B NDCG@10, ties -> lower rank -> declared order; rating: min clipped Validation RMSE, same tie rules", "derived": derived, "stored": stored_sel,
                                                                              "winner_margins": {"explicit_ranking": best_rank_expl["margin_to_runner_up"], "explicit_rating": best_rate_expl["margin_to_runner_up"], "implicit": best_impl["margin_to_runner_up"]}},
                                  "m2a3_selection": m2a3_sel, "m2a4_selection": {k: hyb_sel[k] for k in ("best_beta", "best_config_id", "best_ndcg_at_10_rule_b", "any_hybrid_beats_recent_popularity", "provisional_preferred_ranker")}},
        "frozen_model_set": {"ranking_models": ranking_models, "rating_models": rating_models, "als_fits": als_fits,
                             "preferred": {"ranking": "recent_popularity", "rating": "user_item_bias (lambda=5)"},
                             "two_explicit_configurations": "the ranking pick (r64_reg0.05) and the rating pick (r64_reg0.2) differ, so both are refit; the ranking pick is evaluated only for ranking and the rating pick only for rating"},
        "refit_procedure": {
            "inputs": "history component of final_trainval_to_test only (history-only loaders; nothing from evaluation/, nothing from Development)",
            "recomputed": ["popularity statistics and orders (verified by recomputation from the history ratings)", "seen-item histories and mappings (loaded from the Final history artifacts, never reused from Development)", "Global Mean and regularized biases (lambda=5, tol 1e-6, max_iter 500)",
                           "Explicit ALS (two configurations) and Implicit ALS in Spark (Docker), maxIter 10, seed 42, existing trainer with the declared opt-in", "ItemKNN co-occurrence, shrunk-cosine similarity (gamma 10) and top-200 graph", "temporal ItemKNN weights relative to the Final cutoff (half-life 365 days)"],
            "hybrid": "built from the newly fitted Final Implicit ALS factors and Final ItemKNN graph; beta 0.10, equal collaborative weights, depth 200 per source, unchanged rank normalisation and fusion",
            "validation": ["artifact identity: benchmark id, snapshot id, mapping version, dataset fingerprint, cutoff and sha256 of every artifact", "configuration propagation: trainer config == declared config == train manifest field by field",
                           "factor coverage equals the users/items of the training input; validate_factors; implicit factors exist exactly for positive-history users", "Spark prediction agreement, normal-equation residuals and exact artifact round trip (existing checks)",
                           "ItemKNN graph round trip (sha256 + content fingerprint) and independent plain-Python neighbour-list check", "global mean equals the history manifest; bias fit converged with a monotone objective"],
            "development_artifacts": "preserved; fingerprinted before and verified after (experiments/electronics/m2b/results/original_fingerprints_before.json)"},
        "evaluation_procedure": {
            "cohorts": "Rule B primary, Rule A secondary, cold users separate; Rule A Top-20 generated once and Rule B derived with select_cohort (also checked equal to direct generation); every historical interaction masked (all ratings); model-independent candidate universe and relevance denominators",
            "metrics": "macro-user P/R/NDCG@5/10/20, Catalog Coverage@10, activity segments (total historical interactions), item-tier target recall and slot share, model-specific coverage and fallback diagnostics, oracle precision and analytical random references",
            "primary": "Rule B macro NDCG@10", "random": "existing deterministic per-user sha256 seed-42 procedure; no seed-sensitivity re-runs on Test",
            "popularity": "standalone Recent and Historical Popularity keep their original baseline semantics for every cohort including cold users and users without positive history",
            "collaborative_fallback": "Historical Popularity for users lacking history/factors (checked: cold users' lists and metrics equal Historical Popularity exactly)",
            "hybrid": "pools of 200 per source on Rule B users; Rule A through the protocol fallback; candidate recall and size-matched Recent Popularity pool reported as descriptive diagnostics only",
            "beta_zero_control": "beta=0 hybrid on the Final snapshot must equal Recent Popularity on Rule B exactly (Rule A: Recent Popularity with the Historical fallback for users without positive history)",
            "rating": "exact common warm-pair population with explicit aligned indices; clipped and unclipped RMSE/MAE, clipped fraction, missing counts (any missing/non-finite prediction raises), absolute and relative differences versus Global Mean and versus User + Item Bias; independent float64 recomputation",
            "verification": ["float64 score verification (ALS), independent plain-Python recommendation checks (ItemKNN, hybrid), per-user NDCG mean == evaluate_ranking, cohort alignment, complete relevance denominators, warm-pair alignment, beta-zero control"],
            "outputs": "non-overwriting run directories under artifacts/protocol_v1/runs/final_trainval_to_test/, arrays under artifacts/protocol_v1/final_eval/ (internal, gitignored), MLflow experiment protocol_v1_final_test (frozen model set logged BEFORE Test is read)"},
        "expected_populations": {"expected": L.EXPECTED_FINAL_EVAL, "source": "docs/local/m1_1a_completion_report.md (all strings found)", "on_mismatch": "abort before any metric is computed"},
        "bootstrap": {"replicates": L.BOOTSTRAP_REPLICATES, "seed": L.BOOTSTRAP_SEED, "unit": "Rule B users (paired per-user NDCG@10), percentile 95% interval, same resampled users applied to every model",
                      "comparisons": [{"label": "hybrid_vs_recent_popularity", "a": "hybrid", "b": "recent_popularity", "status": "predeclared_primary"},
                                      {"label": "als_implicit_vs_recent_popularity", "a": "als_implicit", "b": "recent_popularity", "status": "predeclared_primary"},
                                      {"label": "itemknn_vs_recent_popularity", "a": "itemknn", "b": "recent_popularity", "status": "predeclared_primary"},
                                      {"label": "recent_vs_historical_popularity", "a": "recent_popularity", "b": "historical_popularity", "status": "declared_supplementary"}],
                      "marginal_model_intervals": "individual 95% interval of every model's Rule B macro NDCG@10 (descriptive)",
                      "supplementary_in_analysis": "segment-level paired intervals with the same seed (descriptive)",
                      "limitations": ["three primary comparisons were not corrected for multiplicity; individual 95% intervals only, no claim of simultaneous significance", "intervals reflect user sampling only, not model-fitting or temporal-window variability", "offline temporal hold-out; no claim of online causal improvement"]},
        "analysis_plan": {"questions": {
            "Q1": "Recent Popularity retains its advantage over Historical Popularity iff Test Rule B NDCG@10 (RP) > (HP); reported with absolute/relative difference and the paired bootstrap interval",
            "Q2": "Implicit ALS remains below the popularity baselines iff its Test Rule B NDCG@10 is below both RP and HP",
            "Q3": "Temporal ItemKNN retains its retrieval behaviour iff its Test mid-tail and tail target-level recall@10 are positive and exceed those of RP and HP, and it recommends mid-tail/tail items (slot share > 0)",
            "Q4": "the hybrid retains its Validation relationship iff it stays below Recent Popularity on Rule B NDCG@10; the Validation relative gap (-9.47%) is compared with the Test relative gap",
            "Q5": "segment findings are compared segment by segment (sign and order of model differences vs RP) with descriptive paired intervals",
            "Q6": "User + Item Bias remains preferable iff its Test clipped RMSE is below both raw Explicit ALS and Global Mean",
            "Q7": "model ranking by Rule B NDCG@10 on Validation and Test, rank correlation and every pairwise order reversal"},
            "confounders_to_distinguish": ["temporal windows (Validation 2014-01-01..2014-03-31 vs Test following quarter)", "catalog size and cohort composition", "relevant-target density (targets per user, oracle precision)", "macro-user versus target-level micro metrics", "Validation selection (selection effect) versus held-out evaluation"],
            "attribution_rule": "differences are described, not attributed to temporal drift without direct evidence"},
        "failure_policy": "a model that fails is documented and the successes preserved; a correctness rerun (same frozen configuration, defect fixed) is distinguished from an exploratory experiment (not allowed); nothing is silently changed",
        "hard_constraints": ["no tuning, new model, BPR, residual ALS, learning-to-rank, extra hybrid", "no change to feedback/relevance definitions or the dataset", "no Test-driven selection", "no serving refactor, no MovieLens, no new dependencies", "no automatic commit", "Development artifacts preserved"],
        "isolation_design": {"guard": "audit hook on open() plus wrapped pyarrow.parquet.read_table, forbidding the Final evaluation directory in Stages A/B and all Development snapshots/artifacts in B/C; reports opened paths", "stat_evidence": "size/mtime/ctime of every Final evaluation file recorded here and re-checked before Stage B and Stage C and after Stage B",
                             "coverage_note": "Spark (JVM) is outside the Python guard but only receives history paths from run_training"},
        "commands": {"stage_a": "PYTHONPATH=. uv run python experiments/electronics/m2b/make_declaration.py", "stage_b1": "docker run --rm -v \"$PWD\":/app -w /app -e PYTHONDONTWRITEBYTECODE=1 -e JAVA_HOME=/usr/lib/jvm/java-21-openjdk -e PATH=/opt/venv/bin:/usr/lib/jvm/java-21-openjdk/bin:/usr/local/bin:/usr/bin:/bin amazon-recommender:dev python experiments/electronics/m2b/fit_final_als.py",
                     "stage_b2": "PYTHONPATH=. uv run python experiments/electronics/m2b/fit_final_host.py", "log_frozen": "PYTHONPATH=. uv run python experiments/electronics/m2b/run_m2b.py --mode log-frozen", "stage_c": "PYTHONPATH=. uv run python experiments/electronics/m2b/run_m2b.py --mode final"},
    }
    decl["declaration_sha256"] = L.declaration_hash(decl)
    with open(L.DECLARATION, "x", encoding="utf-8") as fh:
        json.dump(decl, fh, indent=2)
        fh.write("\n")
    print(f"declared {bid} sha256={decl['declaration_sha256']}")


if __name__ == "__main__":
    main()
