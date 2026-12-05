#!/usr/bin/env python3
"""Read-only diagnostics: explicit residuals, prior-benchmark completion, timing."""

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

from typing import Any, Dict, List, Optional

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib_ps import (  # noqa: E402
    REPO,
    RESULTS_DIR,
    install_read_guard,
    load_declaration,
    load_snap,
    write_json,
)

from src.evaluation.baselines import BiasModel, predict_bias  # noqa: E402
from src.evaluation.bias_scoring import bias_factor_pair_scores, bias_pair_scores  # noqa: E402
from src.evaluation.scoring import validate_factors  # noqa: E402
from src.models.als_protocol import FACTORS_FILE, load_factors  # noqa: E402


def _q(arr: np.ndarray) -> Dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {}
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "min": float(a.min()),
        "p10": float(np.quantile(a, 0.10)),
        "p50": float(np.quantile(a, 0.50)),
        "p90": float(np.quantile(a, 0.90)),
        "max": float(a.max()),
    }


def _load_bias(fb_id: str) -> BiasModel:
    path = (
        REPO
        / "artifacts/movielens_1m/feedback_benchmark/bias"
        / "ml1m_dev_train_to_val"
        / fb_id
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


def _load_vf(fb_id: str, artifact_id: str, snap):
    path = (
        REPO
        / "artifacts/movielens_1m/feedback_benchmark/factors"
        / "ml1m_dev_train_to_val"
        / fb_id
        / artifact_id
        / FACTORS_FILE
    )
    return validate_factors(load_factors(path), snap.history, snap.snapshot_id), path


def main() -> None:
    decl = load_declaration()
    install_read_guard()
    snap = load_snap()
    fb_id = decl["source_benchmark"]["benchmark_id"]
    train_sum = json.loads(
        (REPO / "experiments/movielens/movielens_feedback_benchmark/results/train_summary.json").read_text()
    )
    eval_sum = json.loads(
        (REPO / "experiments/movielens/movielens_feedback_benchmark/results/eval_summary.json").read_text()
    )

    # --- 13.1 Explicit residual magnitude ---
    bias = _load_bias(fb_id)
    e1, e1_path = _load_vf(fb_id, "E1_als_explicit_residual_r32_reg0.2", snap)
    e2, e2_path = _load_vf(fb_id, "E2_als_explicit_residual_r64_reg0.2", snap)

    def factor_norm_stats(vf) -> Dict[str, Any]:
        un = np.linalg.norm(vf.user_factors.astype(np.float64), axis=1)
        vn = np.linalg.norm(vf.item_factors.astype(np.float64), axis=1)
        return {"user_norms": _q(un), "item_norms": _q(vn), "dim": vf.dim}

    # Train residuals
    resid_path = (
        REPO
        / "artifacts/movielens_1m/feedback_benchmark/residuals"
        / "ml1m_dev_train_to_val"
        / fb_id
        / "train_residuals.parquet"
    )
    resid = pq.read_table(resid_path, columns=["user_idx", "item_idx", "residual"]).to_pandas()
    tu = resid["user_idx"].to_numpy(dtype=np.int64)
    ti = resid["item_idx"].to_numpy(dtype=np.int64)
    ty = resid["residual"].to_numpy(dtype=np.float64)

    def latent_contrib(vf, u, i):
        ur = vf.user_factor_row[u]
        ic = vf.item_to_col[i]
        out = np.zeros(u.size, dtype=np.float64)
        ok = (ur >= 0) & (ic >= 0)
        if ok.any():
            out[ok] = np.einsum(
                "ij,ij->i",
                vf.user_factors[ur[ok]].astype(np.float64),
                vf.item_factors[ic[ok]].astype(np.float64),
            )
        return out, ok

    lat1, ok1 = latent_contrib(e1, tu, ti)
    lat2, ok2 = latent_contrib(e2, tu, ti)
    bias_train = bias_pair_scores(bias, tu, ti)

    # Validation warm pairs
    wu = snap.warm_rating_user_idx.astype(np.int64)
    wi = snap.warm_rating_item_idx.astype(np.int64)
    wy = snap.warm_rating_true.astype(np.float64)
    pred_e0 = predict_bias(bias, wu, wi)
    pred_e1 = bias_factor_pair_scores(bias, e1, wu, wi)
    pred_e2 = bias_factor_pair_scores(bias, e2, wu, wi)
    lat1_val, ok1v = latent_contrib(e1, wu, wi)
    lat2_val, ok2v = latent_contrib(e2, wu, wi)
    # Validation residual target = y - bias (unclipped)
    resid_val = wy - pred_e0

    def rmse(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    residual_diag = {
        "factor_norms": {"E1": factor_norm_stats(e1), "E2": factor_norm_stats(e2)},
        "train": {
            "n_residuals": int(ty.size),
            "residual_distribution": _q(ty),
            "latent_E1": _q(lat1[ok1]),
            "latent_E2": _q(lat2[ok2]),
            "abs_latent_E1_over_abs_residual_mean": float(
                np.mean(np.abs(lat1[ok1])) / max(np.mean(np.abs(ty[ok1])), 1e-12)
            ),
            "abs_latent_E1_over_abs_bias_pred_mean": float(
                np.mean(np.abs(lat1[ok1])) / max(np.mean(np.abs(bias_train[ok1])), 1e-12)
            ),
            "corr_latent_E1_E2": float(np.corrcoef(lat1[ok1 & ok2], lat2[ok1 & ok2])[0, 1]),
            "rmse_latent_E1_vs_residual": rmse(lat1[ok1], ty[ok1]),
            "rmse_zero_vs_residual": rmse(np.zeros_like(ty), ty),
            "rmse_latent_E2_vs_residual": rmse(lat2[ok2], ty[ok2]),
            "train_residual_reconstruction_improvement_E1": float(
                1.0 - rmse(lat1[ok1], ty[ok1]) / rmse(np.zeros_like(ty[ok1]), ty[ok1])
            ),
            "train_residual_reconstruction_improvement_E2": float(
                1.0 - rmse(lat2[ok2], ty[ok2]) / rmse(np.zeros_like(ty[ok2]), ty[ok2])
            ),
        },
        "validation_warm": {
            "n_pairs": int(wy.size),
            "latent_E1": _q(lat1_val[ok1v]),
            "latent_E2": _q(lat2_val[ok2v]),
            "corr_latent_E1_E2": float(np.corrcoef(lat1_val[ok1v & ok2v], lat2_val[ok1v & ok2v])[0, 1]),
            "corr_pred_E1_E2": float(np.corrcoef(pred_e1, pred_e2)[0, 1]),
            "mae_pred_E1_vs_E2": float(np.mean(np.abs(pred_e1 - pred_e2))),
            "mae_latent_E1_vs_E2": float(np.mean(np.abs(lat1_val[ok1v & ok2v] - lat2_val[ok1v & ok2v]))),
            "rmse_latent_E1_vs_val_residual": rmse(lat1_val[ok1v], resid_val[ok1v]),
            "rmse_zero_vs_val_residual": rmse(np.zeros(ok1v.sum()), resid_val[ok1v]),
            "rmse_latent_E2_vs_val_residual": rmse(lat2_val[ok2v], resid_val[ok2v]),
            "note": "Val residual = rating - unclipped bias; not jointly optimized biased MF.",
        },
        "interpretation_limits": [
            "Factor norms alone do not establish predictive importance of dot products.",
            "Diagnostics characterize tested E1/E2 under declared regParam=0.2; not all explicit MF methods.",
            "Cannot infer that regularization is definitively causal for weak ranking without further experiments (not authorized).",
        ],
    }

    # --- 13.2 Previous benchmark reporting completeness ---
    ta = eval_sum["task_a_ranking"]
    completeness = {
        "available_in_eval_summary": {
            "rule_a_metrics": "rule_a" in ta.get("S1", {}),
            "cold_user_metrics": "cold_users" in ta.get("S1", {}),
            "fallback_diagnostics": ta.get("S1", {}).get("rule_b", {}).get("fallback") is not None,
            "personalization_controls": "personalization_controls" in eval_sum,
            "paired_ranking": "task_a_paired_ndcg10_rule_b" in eval_sum,
            "paired_auc": "task_b_paired_auc" in eval_sum,
            "target_bins": "target_count_bins" in eval_sum,
        },
        "rule_a_ndcg10": {m: ta[m]["rule_a"]["metrics"]["ndcg_at_10"] for m in ta if "rule_a" in ta[m]},
        "cold_ndcg10": {
            m: ta[m]["cold_users"]["metrics"]["ndcg_at_10"] for m in ta if "cold_users" in ta[m]
        },
        "fallback_S1_rule_b_k10": ta.get("S1", {}).get("rule_b", {}).get("fallback", {}).get("per_k", {}).get("10"),
        "personalization_S1": eval_sum.get("personalization_controls", {}).get("S1"),
        "missing_without_rerun": [
            "Paired bootstrap intervals for personalized vs item-mean NDCG/AUC were not persisted as dedicated paired objects (point estimates exist in personalization_controls).",
            "Supplementary lexicographic fallback-aware preference AUC was intentionally omitted.",
            "Some requested historical pilot paired comparisons beyond those in task_a_paired_ndcg10_rule_b / task_b_paired_auc.",
        ],
        "recoverable_by_simple_aggregation": [
            "Rule A / cold NDCG from task_a_ranking nested metrics",
            "Fallback slot counts from evaluate_ranking fallback.per_k",
            "Permutation means from personalization_controls.permutation lists",
        ],
    }

    # Personalized vs item-mean point diffs (no new bootstrap unless cheap from stored per-user — not stored)
    pers = eval_sum.get("personalization_controls", {})
    completeness["personalized_vs_item_mean_point_estimates"] = {
        lab: {
            "ndcg_personalized": blk.get("personalized_ndcg_at_10"),
            "ndcg_item_mean": blk.get("item_mean_ndcg_at_10"),
            "ndcg_diff": (
                None
                if blk.get("personalized_ndcg_at_10") is None
                else float(blk["personalized_ndcg_at_10"] - blk["item_mean_ndcg_at_10"])
            ),
            "auc_personalized": blk.get("common_cohort_auc_personalized"),
            "auc_item_mean": blk.get("common_cohort_auc_item_mean"),
            "auc_diff": (
                None
                if blk.get("common_cohort_auc_personalized") is None
                else float(blk["common_cohort_auc_personalized"] - blk["common_cohort_auc_item_mean"])
            ),
        }
        for lab, blk in pers.items()
    }

    # --- 13.3 Training runtime clarification ---
    timing = {"fits": {}, "aggregate": {}, "boundary_note": None}
    for mid, fit in train_sum.get("fits", {}).items():
        timing["fits"][mid] = {
            "status": fit.get("status"),
            "seconds_reported": fit.get("seconds"),
            "resumed": fit.get("resumed"),
        }
        # read manifest timings when available
        aid = fit.get("artifact_id")
        if aid and fit.get("status") == "ok":
            man = (
                REPO
                / "artifacts/movielens_1m/feedback_benchmark/factors"
                / "ml1m_dev_train_to_val"
                / fb_id
                / aid
                / "train_manifest.json"
            )
            if man.exists():
                mj = json.loads(man.read_text())
                timing["fits"][mid]["manifest_timings_sec"] = mj.get("timings_sec")
                timing["fits"][mid]["timing_keys_meaning"] = {
                    "input_validation": "pre-fit checks on training arrays",
                    "fit": "Spark ALS model.fit wall time (includes Spark job execution / materialization of the fitted model)",
                    "export": "collect factors from Spark to driver",
                    "verification": "coverage / normal-equation style checks",
                    "write_factors": "serialize factors.npz",
                    "total": "summed pipeline inside train_and_export_custom (excludes Spark session creation if session reused)",
                }
    timing["aggregate"]["train_summary_total_elapsed_sec"] = train_sum.get("total_elapsed_sec")
    timing["aggregate"]["sum_new_fit_seconds"] = float(
        sum(f.get("seconds") or 0 for f in train_sum.get("fits", {}).values() if f.get("status") == "ok")
    )
    timing["boundary_note"] = (
        "Reported ~17s refers to summed per-fit `seconds` / manifest totals for the five new ALS exports "
        "inside an already-running Spark session in the train script, not a cold-start Spark JVM + full "
        "end-to-end Validation evaluation. Exact session-init time was not separately persisted."
    )

    # --- 13.4 Bias convergence ---
    bias_conv = {
        "selected_lambda": train_sum.get("selected_bias_lambda"),
        "grid": [
            {
                "lambda": g["lambda"],
                "val_rmse_clipped": g["val_warm_rmse_clipped"],
                "converged": g["diagnostics"].get("converged"),
                "iterations": g["diagnostics"].get("iterations"),
                "final_max_abs_change": g["diagnostics"].get("final_max_abs_change"),
            }
            for g in train_sum.get("bias_grid", [])
        ],
        "note": "λ=1 hit max_iter without meeting tol; λ=5 (selected) and λ=10 converged. No re-run.",
    }

    # --- 13.5 Item-bias vs popularity ---
    hist_dir = snap.history.history_dir
    pop = pq.read_table(hist_dir / "item_popularity.parquet").to_pandas()
    hist_pos = pop["hist_pos_count"].to_numpy(dtype=np.float64)
    recent = pop["recent_90d_pos_count"].to_numpy(dtype=np.float64)
    bi = bias.item_bias.astype(np.float64)
    # align by item_idx order (verified contiguous in prior work)
    item_bias_vs_pop = {
        "corr_item_bias_vs_hist_pos_count": float(np.corrcoef(bi, hist_pos)[0, 1]),
        "corr_item_bias_vs_recent_90d_pos_count": float(np.corrcoef(bi, recent)[0, 1]),
        "spearman_item_bias_vs_hist_pos": float(
            _spearman(bi, hist_pos)
        ),
        "spearman_item_bias_vs_recent_90d": float(_spearman(bi, recent)),
        "e0_preference_auc_common": eval_sum["task_b_preference_auc"]["models"]["E0"]["common_cohort"][
            "macro_auc"
        ],
        "interpretation": (
            "E0 ranks by b_i for a fixed user (global item-quality signal), distinct from positive-frequency "
            "Popularity. Moderate correlation with counts does not make them equivalent. High E0 AUC shows "
            "conditional preference discrimination without user-specific ranking personalization."
        ),
    }

    out = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment_id": decl["experiment_id"],
        "explicit_residual_diagnostics": residual_diag,
        "previous_benchmark_completeness": completeness,
        "training_runtime": timing,
        "bias_convergence": bias_conv,
        "item_bias_vs_popularity": item_bias_vs_pop,
    }
    write_json(RESULTS_DIR / "read_only_diagnostics.json", out)
    print(f"Wrote {RESULTS_DIR / 'read_only_diagnostics.json'}")


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = a.argsort().argsort().astype(np.float64)
    rb = b.argsort().argsort().astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


if __name__ == "__main__":
    main()
