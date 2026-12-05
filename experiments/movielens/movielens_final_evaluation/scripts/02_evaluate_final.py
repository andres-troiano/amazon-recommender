#!/usr/bin/env python3
"""Phase C: held-out evaluation on full Test and matched 28-day horizon."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/movielens/<namespace>/<run_id>/ "
            "(guidance only; alternate output roots are not implemented)."
        )

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib_fe import (  # noqa: E402
    ML1M_DATA_DIR,
    ML1M_FINAL_SNAPSHOT_DIR,
    REPO,
    RESULTS_DIR,
    artifact_factor_dir,
    install_final_eval_guard,
    load_declaration,
    load_final_snap,
    load_validated,
    paired_bootstrap_ci,
    user_clustered_rmse_bootstrap,
    write_json,
)

from src.evaluation.baselines import (  # noqa: E402
    BiasModel,
    predict_bias,
    predict_global_mean,
    recommend_popularity_cohort,
)
from src.evaluation.bias_scoring import bias_factor_pair_scores, recommend_bias_cohort  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    _per_user_metrics,
    _validate_recommendations,
    evaluate_ranking,
    evaluate_rating_predictions,
)
from src.evaluation.preference_auc import (  # noqa: E402
    build_pos_neg_by_user,
    eligible_users,
    freeze_common_cohort,
    macro_preference_auc,
)
from src.evaluation.scoring import (  # noqa: E402
    DEFAULT_TOP_K,
    recommend_cohort,
    score_pairs,
    select_cohort,
)
from src.evaluation.shrinkage import shrink_validated_factors  # noqa: E402
from src.evaluation.snapshots import (  # noqa: E402
    EvaluationSnapshot,
    build_evaluation_artifacts,
    load_evaluation_snapshot,
)
from src.models.als_protocol import FACTORS_FILE  # noqa: E402


def _per_user_ndcg10(snapshot, recs) -> np.ndarray:
    cohort, hits = _validate_recommendations(snapshot, recs, (10,))
    rel = np.diff(cohort.target_indptr).astype(np.int64)
    return _per_user_metrics(hits, rel, (10,))["ndcg_at_10"]


def _overlap(recs_a, recs_b, k: int = 10) -> float:
    n = recs_a.items.shape[0]
    if n == 0:
        return float("nan")
    vals = []
    for i in range(n):
        sa = set(recs_a.items[i, :k][recs_a.items[i, :k] >= 0].tolist())
        sb = set(recs_b.items[i, :k][recs_b.items[i, :k] >= 0].tolist())
        vals.append(len(sa & sb) / float(k))
    return float(np.mean(vals))


def _load_bias(decl) -> BiasModel:
    path = (
        REPO
        / decl["namespaces"]["bias_root"]
        / decl["dataset"]["snapshot_id"]
        / decl["experiment_id"]
        / "E0_bias.npz"
    )
    d = np.load(path, allow_pickle=False)
    return BiasModel(
        mu=float(d["mu"]),
        lam=float(d["lam"]),
        user_bias=d["user_bias"],
        item_bias=d["item_bias"],
        diagnostics={"source": str(path)},
    )


def _build_secondary_horizon(decl, snap_full: EvaluationSnapshot) -> EvaluationSnapshot:
    """Reconstruct evaluation artifacts for the exclusive-end 28-day Test window."""
    end_unix = int(decl["horizons"]["secondary"]["end_unix_exclusive"])
    start_unix = int(decl["dataset"]["cutoff_unix"])
    out_dir = (
        REPO
        / decl["namespaces"]["horizons_root"]
        / decl["experiment_id"]
        / "matched_28d"
    )
    eval_out = out_dir / "evaluation"
    marker = out_dir / "horizon_manifest.json"
    if not marker.exists():
        test_path = ML1M_DATA_DIR / "splits" / "ml1m_g1" / "test.parquet"
        df = pq.read_table(test_path).to_pandas()
        ts = df["unix_timestamp"].to_numpy(dtype=np.int64)
        mask = (ts >= start_unix) & (ts < end_unix)
        sub = df.loc[mask].reset_index(drop=True)
        if eval_out.exists():
            import shutil

            shutil.rmtree(eval_out)
        build_evaluation_artifacts(snap_full.history.history_dir, sub, eval_out, force=True)
        write_json(
            marker,
            {
                "horizon": "matched_28d",
                "start_unix": start_unix,
                "end_unix_exclusive": end_unix,
                "n_test_rows_in_window": int(mask.sum()),
                "n_test_rows_total": int(len(df)),
            },
        )
    # Load as a synthetic snapshot dir layout: history symlink/copy pointer via full snap history
    # load_evaluation_snapshot expects snapshot_manifest + history/ + evaluation/
    # Build a thin wrapper directory with history pointing at final history.
    wrap = out_dir / "snapshot_wrap"
    if not (wrap / "snapshot_manifest.json").exists():
        wrap.mkdir(parents=True, exist_ok=True)
        hist_link = wrap / "history"
        if not hist_link.exists():
            hist_link.symlink_to(ML1M_FINAL_SNAPSHOT_DIR / "history", target_is_directory=True)
        eval_link = wrap / "evaluation"
        if not eval_link.exists():
            eval_link.symlink_to(eval_out, target_is_directory=True)
        man = json.loads((ML1M_FINAL_SNAPSHOT_DIR / "snapshot_manifest.json").read_text())
        man = dict(man)
        man["snapshot_id"] = snap_full.snapshot_id  # keep factor compatibility
        man["horizon"] = "matched_28d"
        _refuse_overwrite((wrap / "snapshot_manifest.json"), kind="file")
        (wrap / "snapshot_manifest.json").write_text(json.dumps(man, indent=2))
    return load_evaluation_snapshot(wrap)


def _pop_summary(snap: EvaluationSnapshot) -> Dict[str, Any]:
    rb = snap.cohorts["rule_b"]
    ra = snap.cohorts["rule_a"]
    cold = snap.cohorts["cold_users"]
    rel = np.diff(rb.target_indptr)
    return {
        "rule_a_users": int(ra.eval_user_ids.size),
        "rule_a_targets": int(np.diff(ra.target_indptr).sum()),
        "rule_b_users": int(rb.eval_user_ids.size),
        "rule_b_targets": int(rel.sum()),
        "cold_users": int(cold.eval_user_ids.size),
        "cold_targets": int(np.diff(cold.target_indptr).sum()),
        "warm_pairs": int(snap.warm_rating_true.size),
        "rule_b_targets_per_user": {
            "mean": float(rel.mean()) if rel.size else None,
            "median": float(np.median(rel)) if rel.size else None,
            "p90": float(np.quantile(rel, 0.9)) if rel.size else None,
            "max": int(rel.max()) if rel.size else None,
        },
        "catalog_items": int(snap.history.num_items),
        "history_users": int(snap.history.num_users),
    }


def _save_top20(runs_root: Path, name: str, horizon: str, recs, run_ts: str) -> Path:
    runs_root.mkdir(parents=True, exist_ok=True)
    out = runs_root / f"{horizon}_{name}_{run_ts}_top20.npz"
    np.savez(
        out,
        snapshot_id=np.array(recs.snapshot_id),
        model_name=np.array(name),
        horizon=np.array(horizon),
        cohort_name=np.array(recs.cohort_name),
        eval_user_ids=recs.eval_user_ids,
        user_indices=recs.user_indices,
        items=recs.items[:, :20],
        sources=recs.sources[:, :20],
    )
    return out


def _evaluate_horizon(
    decl: Dict[str, Any],
    snap: EvaluationSnapshot,
    horizon_id: str,
    bias: BiasModel,
    mu_global: float,
    models: Dict[str, Any],
    run_ts: str,
) -> Dict[str, Any]:
    history = snap.history
    k = DEFAULT_TOP_K
    rule_a = snap.cohorts["rule_a"]
    rule_b = snap.cohorts["rule_b"]
    cold = snap.cohorts["cold_users"]
    reps = int(decl["metrics"]["bootstrap_reps"])
    seed = int(decl["metrics"]["bootstrap_seed"])
    runs_root = REPO / decl["namespaces"]["runs_root"] / decl["experiment_id"] / horizon_id

    pop = _pop_summary(snap)

    # Task A
    rankings: Dict[str, Any] = {}
    recs_b: Dict[str, Any] = {}
    per_ndcg: Dict[str, np.ndarray] = {}

    rec_rp_a = recommend_popularity_cohort(history, snap.snapshot_id, rule_a, "recent_popularity", k)
    rec_rp = select_cohort(rec_rp_a, rule_b)
    rankings["recent_popularity"] = {
        "rule_b": evaluate_ranking(snap, rec_rp),
        "rule_a": evaluate_ranking(snap, rec_rp_a),
        "cold_users": evaluate_ranking(
            snap, recommend_popularity_cohort(history, snap.snapshot_id, cold, "recent_popularity", k)
        ),
    }
    recs_b["recent_popularity"] = rec_rp
    per_ndcg["recent_popularity"] = _per_user_ndcg10(snap, rec_rp)

    for mid in ("B0", "B1", "S1", "S1-G000", "S1-G025"):
        vf = models[mid]
        rec_a = recommend_cohort(history, snap.snapshot_id, rule_a, vf, mid, k)
        rec_b = select_cohort(rec_a, rule_b)
        rankings[mid] = {
            "rule_b": evaluate_ranking(snap, rec_b),
            "rule_a": evaluate_ranking(snap, rec_a),
            "cold_users": evaluate_ranking(
                snap, recommend_cohort(history, snap.snapshot_id, cold, vf, mid, k)
            ),
        }
        recs_b[mid] = rec_b
        per_ndcg[mid] = _per_user_ndcg10(snap, rec_b)
        _save_top20(runs_root, mid, horizon_id, rec_b, run_ts)

    for mid, vf in (("E0", None), ("E2", models["E2"])):
        rec_a = recommend_bias_cohort(history, snap.snapshot_id, rule_a, bias, mid, k, factors=vf)
        rec_b = select_cohort(rec_a, rule_b)
        rankings[mid] = {
            "rule_b": evaluate_ranking(snap, rec_b),
            "rule_a": evaluate_ranking(snap, rec_a),
            "cold_users": evaluate_ranking(
                snap,
                recommend_bias_cohort(history, snap.snapshot_id, cold, bias, mid, k, factors=vf),
            ),
        }
        recs_b[mid] = rec_b
        per_ndcg[mid] = _per_user_ndcg10(snap, rec_b)
        _save_top20(runs_root, mid, horizon_id, rec_b, run_ts)

    for mid in rankings:
        rankings[mid]["overlap_rp90_at_10"] = _overlap(recs_b[mid], recs_b["recent_popularity"], 10)
        if mid != "S1":
            rankings[mid]["overlap_S1_at_10"] = _overlap(recs_b[mid], recs_b["S1"], 10)

    # Task B
    by_user = build_pos_neg_by_user(
        snap.warm_rating_user_idx, snap.warm_rating_item_idx, snap.warm_rating_true
    )
    elig = eligible_users(by_user)

    def b0_fn(u: int, items: List[int]) -> np.ndarray:
        return score_pairs(models["B0"], np.full(len(items), u, dtype=np.int64), np.asarray(items, dtype=np.int64))

    cohort = freeze_common_cohort(by_user, elig, b0_fn)
    common = cohort["user_indices"]
    write_json(RESULTS_DIR / f"preference_cohort_{horizon_id}.json", cohort)

    hist_pop = pq.read_table(history.history_dir / "item_popularity.parquet").column("hist_pos_count").to_numpy().astype(
        np.float64
    )
    recent_pop = (
        pq.read_table(history.history_dir / "item_popularity.parquet")
        .column("recent_90d_pos_count")
        .to_numpy()
        .astype(np.float64)
    )

    def make_imp(vf):
        def fn(u, items):
            return score_pairs(vf, np.full(len(items), u, dtype=np.int64), np.asarray(items, dtype=np.int64))

        return fn

    def make_pop(counts):
        def fn(u, items):
            return counts[np.asarray(items, dtype=np.int64)]

        return fn

    def make_exp(vf):
        def fn(u, items):
            return bias_factor_pair_scores(
                bias, vf, np.full(len(items), u, dtype=np.int64), np.asarray(items, dtype=np.int64)
            )

        return fn

    auc_models = {
        "recent_popularity": make_pop(recent_pop),
        "B0": make_imp(models["B0"]),
        "B1": make_imp(models["B1"]),
        "S1": make_imp(models["S1"]),
        "S1-G000": make_imp(models["S1-G000"]),
        "S1-G025": make_imp(models["S1-G025"]),
        "E0": make_exp(None),
        "E2": make_exp(models["E2"]),
    }
    # also hist pop for completeness in secondary table? not in slate for Task B as primary — slate says RP90 yes
    task_b: Dict[str, Any] = {"eligible_n": len(elig), "common_n": cohort["n_users"], "models": {}}
    per_auc: Dict[str, Dict[str, float]] = {}
    for name, fn in auc_models.items():
        common_m = macro_preference_auc(by_user, common, fn)
        full_m = macro_preference_auc(by_user, elig, fn)
        task_b["models"][name] = {
            "common_cohort": {k: v for k, v in common_m.items() if k != "per_user_auc"},
            "full_eligible": {k: v for k, v in full_m.items() if k != "per_user_auc"},
        }
        per_auc[name] = common_m.get("per_user_auc") or {}

    # Task C
    wu, wi, wy = snap.warm_rating_user_idx, snap.warm_rating_item_idx, snap.warm_rating_true
    preds = {
        "global_mean": predict_global_mean(mu_global, wu, wi),
        "E0": predict_bias(bias, wu, wi),
        "E2": bias_factor_pair_scores(bias, models["E2"], wu, wi),
    }
    task_c = {m: evaluate_rating_predictions(snap, p, wu, wi) for m, p in preds.items()}

    # Paired contrasts
    rp = per_ndcg["recent_popularity"]
    paired_ndcg = {
        "S1-G025_vs_RP90": paired_bootstrap_ci(per_ndcg["S1-G025"], rp, reps, seed),
        "S1-G025_vs_S1": paired_bootstrap_ci(per_ndcg["S1-G025"], per_ndcg["S1"], reps, seed),
        "S1-G025_vs_G000": paired_bootstrap_ci(per_ndcg["S1-G025"], per_ndcg["S1-G000"], reps, seed),
        "S1_vs_B0": paired_bootstrap_ci(per_ndcg["S1"], per_ndcg["B0"], reps, seed),
        "B1_vs_B0": paired_bootstrap_ci(per_ndcg["B1"], per_ndcg["B0"], reps, seed),
        "E2_vs_E0": paired_bootstrap_ci(per_ndcg["E2"], per_ndcg["E0"], reps, seed),
        "E2_vs_RP90": paired_bootstrap_ci(per_ndcg["E2"], rp, reps, seed),
        "E0_vs_RP90": paired_bootstrap_ci(per_ndcg["E0"], rp, reps, seed),
        "S1_vs_RP90": paired_bootstrap_ci(per_ndcg["S1"], rp, reps, seed),
    }

    def auc_pair(a, b):
        users = [u for u in common if str(u) in per_auc[a] and str(u) in per_auc[b]]
        av = np.array([per_auc[a][str(u)] for u in users])
        bv = np.array([per_auc[b][str(u)] for u in users])
        return paired_bootstrap_ci(av, bv, reps, seed)

    paired_auc = {
        "S1-G025_vs_RP90": auc_pair("S1-G025", "recent_popularity"),
        "S1-G025_vs_S1": auc_pair("S1-G025", "S1"),
        "S1-G025_vs_G000": auc_pair("S1-G025", "S1-G000"),
        "S1_vs_B0": auc_pair("S1", "B0"),
        "B1_vs_B0": auc_pair("B1", "B0"),
        "E2_vs_E0": auc_pair("E2", "E0"),
        "S1_vs_RP90": auc_pair("S1", "recent_popularity"),
    }

    paired_rmse = {
        "E2_vs_E0": user_clustered_rmse_bootstrap(
            wy, np.clip(preds["E2"], 1, 5), np.clip(preds["E0"], 1, 5), wu, reps, seed
        ),
        "E0_vs_GM": user_clustered_rmse_bootstrap(
            wy, np.clip(preds["E0"], 1, 5), np.clip(preds["global_mean"], 1, 5), wu, reps, seed
        ),
        "E2_vs_GM": user_clustered_rmse_bootstrap(
            wy, np.clip(preds["E2"], 1, 5), np.clip(preds["global_mean"], 1, 5), wu, reps, seed
        ),
    }

    rp_ndcg = float(rankings["recent_popularity"]["rule_b"]["metrics"]["ndcg_at_10"])
    g025_ndcg = float(rankings["S1-G025"]["rule_b"]["metrics"]["ndcg_at_10"])
    practical = {
        "rp90_ndcg10": rp_ndcg,
        "g025_ndcg10": g025_ndcg,
        "plus3pct_threshold": 1.03 * rp_ndcg,
        "meets_plus3pct": g025_ndcg >= 1.03 * rp_ndcg,
        "rel_lift_vs_rp90": (g025_ndcg - rp_ndcg) / rp_ndcg if rp_ndcg else None,
    }

    return {
        "horizon": horizon_id,
        "population": pop,
        "preference_cohort": {
            "n_eligible": len(elig),
            "n_common": cohort["n_users"],
            "n_pos": cohort["n_pos_obs"],
            "n_neg": cohort["n_neg_obs"],
            "n_pairs": cohort["n_pos_neg_pairs"],
        },
        "task_a_ranking": rankings,
        "task_b_preference": task_b,
        "task_c_rating": task_c,
        "paired_ndcg": paired_ndcg,
        "paired_auc": paired_auc,
        "paired_rmse": paired_rmse,
        "practical_reference": practical,
    }


def main() -> None:
    _refuse_overwrite(RESULTS_DIR / "final_eval_summary.json", kind="result")
    _refuse_overwrite(RESULTS_DIR / "primary_full_test.json", kind="result")
    _refuse_overwrite(RESULTS_DIR / "secondary_matched_28d.json", kind="result")
    _refuse_overwrite(RESULTS_DIR / "artifact_freeze.json", kind="result")
    _refuse_overwrite(RESULTS_DIR / "model_selection_handoff.json", kind="result")
    freeze_path = RESULTS_DIR / "artifact_freeze.json"
    if not freeze_path.exists():
        raise SystemExit("artifact_freeze.json missing — run 01_train_final.py first")
    decl = load_declaration()
    install_final_eval_guard(phase="C")
    snap_full = load_final_snap()
    bias = _load_bias(decl)
    mu = float(json.loads((REPO / decl["namespaces"]["bias_root"] / decl["dataset"]["snapshot_id"] / decl["experiment_id"] / "global_mean.json").read_text())["mu"])

    # Load / derive models
    b0 = load_validated(decl, snap_full, decl["training_matrix"]["B0"]["artifact_id"])
    b1 = load_validated(decl, snap_full, decl["training_matrix"]["B1"]["artifact_id"])
    s1 = load_validated(decl, snap_full, decl["training_matrix"]["S1"]["artifact_id"])
    e2 = load_validated(decl, snap_full, decl["training_matrix"]["E2"]["artifact_id"])
    s1_g000, _ = shrink_validated_factors(s1, 0.0)
    s1_g025, _ = shrink_validated_factors(s1, 0.25)
    models = {
        "B0": b0,
        "B1": b1,
        "S1": s1,
        "S1-G000": s1_g000,
        "S1-G025": s1_g025,
        "E2": e2,
    }

    run_ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    primary = _evaluate_horizon(decl, snap_full, "full_test", bias, mu, models, run_ts)
    snap_28 = _build_secondary_horizon(decl, snap_full)
    secondary = _evaluate_horizon(decl, snap_28, "matched_28d", bias, mu, models, run_ts)

    summary = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment_id": decl["experiment_id"],
        "declaration_sha256": decl["declaration_sha256"],
        "phase": "C_held_out_evaluation",
        "primary_horizon": primary,
        "secondary_horizon": secondary,
        "new_als_fits_in_this_script": 0,
        "test_driven_selection": False,
    }
    write_json(RESULTS_DIR / "final_eval_summary.json", summary)
    write_json(RESULTS_DIR / "primary_full_test.json", primary)
    write_json(RESULTS_DIR / "secondary_matched_28d.json", secondary)
    print("Phase C complete")
    print("primary Rule B NDCG G025", primary["task_a_ranking"]["S1-G025"]["rule_b"]["metrics"]["ndcg_at_10"])
    print("primary Rule B NDCG RP90", primary["task_a_ranking"]["recent_popularity"]["rule_b"]["metrics"]["ndcg_at_10"])
    print("practical", primary["practical_reference"])


if __name__ == "__main__":
    main()
