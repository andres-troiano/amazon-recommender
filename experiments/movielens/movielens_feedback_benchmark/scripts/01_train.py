#!/usr/bin/env python3
"""Train feedback-benchmark models (Train-only; bias + five new ALS; reuse B0)."""

from __future__ import annotations

import json
import shutil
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
            "Write new runs to artifacts/experiment_runtime/movielens/<namespace>/<run_id>/ "
            "(guidance only; alternate output roots are not implemented)."
        )

from typing import Any, Dict, List

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib_bench import (  # noqa: E402
    REPO,
    RESULTS_DIR,
    artifact_factor_dir,
    install_read_guard,
    load_declaration,
    load_snap,
    sha256_file,
    write_json,
)

from src.evaluation.baselines import (  # noqa: E402
    fit_global_mean,
    fit_user_item_bias,
    load_history_ratings,
    predict_bias,
)
from src.evaluation.metrics import evaluate_rating_predictions  # noqa: E402
from src.models.feedback_encodings import (  # noqa: E402
    encode_binary_implicit,
    encode_signed_implicit,
    encoding_summary,
)
from src.models.als_protocol import (  # noqa: E402
    FACTORS_FILE,
    FAMILY_EXPLICIT,
    FAMILY_IMPLICIT,
    TRAIN_MANIFEST_FILE,
    AlsConfig,
    create_spark_session,
    train_and_export_custom,
    write_manifest_once,
)


TRAIN_SUMMARY_PATH = RESULTS_DIR / "train_summary.json"


def _refuse_if_trained() -> None:
    if TRAIN_SUMMARY_PATH.exists():
        raise SystemExit(f"Refusing to retrain: {TRAIN_SUMMARY_PATH} already exists (remove to force)")


def _load_bias_model(path: Path):
    from src.evaluation.baselines import BiasModel

    d = np.load(path, allow_pickle=False)
    return BiasModel(
        mu=float(d["mu"]),
        lam=float(d["lam"]),
        user_bias=np.asarray(d["user_bias"], dtype=np.float64),
        item_bias=np.asarray(d["item_bias"], dtype=np.float64),
        diagnostics={"loaded_from": str(path)},
    )


def _fit_bias_grid(decl: Dict[str, Any], snap) -> Dict[str, Any]:
    history = snap.history
    u, i, r = load_history_ratings(history)
    mu = fit_global_mean(r)
    bias_root = REPO / decl["namespaces"]["bias_root"] / decl["dataset"]["snapshot_id"] / decl["benchmark_id"]
    bias_path = bias_root / "E0_bias.npz"
    grid_path = bias_root / "bias_grid_results.json"
    if bias_path.is_file() and grid_path.is_file():
        grid_doc = json.loads(grid_path.read_text())
        model = _load_bias_model(bias_path)
        return {
            "selected_lambda": float(grid_doc["selected_lambda"]),
            "grid": grid_doc["candidates"],
            "bias_path": str(bias_path),
            "model": model,
            "global_mean": mu,
            "train_ratings": (u, i, r),
            "resumed": True,
        }

    num_u, num_i = history.num_users, history.num_items
    grid: List[Dict[str, Any]] = []
    best_lam = None
    best_rmse = None
    best_model = None

    for lam in decl["bias_grid"]["lambda_candidates"]:
        model = fit_user_item_bias(u, i, r, num_u, num_i, mu, float(lam))
        preds = predict_bias(model, snap.warm_rating_user_idx, snap.warm_rating_item_idx)
        metrics = evaluate_rating_predictions(snap, preds, snap.warm_rating_user_idx, snap.warm_rating_item_idx)
        row = {
            "lambda": float(lam),
            "val_warm_rmse_clipped": metrics["rmse"],
            "val_warm_mae_clipped": metrics["mae"],
            "diagnostics": model.diagnostics,
        }
        grid.append(row)
        rmse = metrics["rmse"]
        if best_rmse is None or rmse < best_rmse or (rmse == best_rmse and lam > best_lam):
            best_rmse = rmse
            best_lam = float(lam)
            best_model = model

    assert best_model is not None and best_lam is not None
    bias_root.mkdir(parents=True, exist_ok=True)
    np.savez(
        bias_path,
        mu=np.array(best_model.mu),
        lam=np.array(best_model.lam),
        user_bias=best_model.user_bias,
        item_bias=best_model.item_bias,
        snapshot_id=np.array(decl["dataset"]["snapshot_id"]),
        mapping_version=np.array(history.mapping_version),
    )
    write_json(
        grid_path,
        {"candidates": grid, "selected_lambda": best_lam, "selection": decl["bias_grid"]["selection"]},
    )

    return {
        "selected_lambda": best_lam,
        "grid": grid,
        "bias_path": str(bias_path),
        "model": best_model,
        "global_mean": mu,
        "train_ratings": (u, i, r),
        "resumed": False,
    }


def _build_residuals(
    decl: Dict[str, Any],
    bias_model,
    u: np.ndarray,
    i: np.ndarray,
    r: np.ndarray,
) -> Dict[str, Any]:
    out_dir = REPO / decl["namespaces"]["residuals_root"] / decl["dataset"]["snapshot_id"] / decl["benchmark_id"]
    path = out_dir / "train_residuals.parquet"
    summary_path = out_dir / "residual_summary.json"
    if path.is_file() and summary_path.is_file():
        table = pq.read_table(path)
        resid = table.column("residual").to_numpy().astype(np.float64)
        summary = json.loads(summary_path.read_text())
        return {"path": path, "summary": summary, "residual": resid, "resumed": True}
    resid = r - predict_bias(bias_model, u, i)
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "user_idx": pa.array(u.astype(np.int32), type=pa.int32()),
                "item_idx": pa.array(i.astype(np.int32), type=pa.int32()),
                "residual": pa.array(resid.astype(np.float64), type=pa.float64()),
            }
        ),
        path,
    )
    summary = {
        "path": str(path),
        "n_rows": int(resid.size),
        "residual_mean": float(resid.mean()),
        "residual_std": float(resid.std()),
        "residual_min": float(resid.min()),
        "residual_max": float(resid.max()),
        "n_zero": int((resid == 0).sum()),
        "n_negative": int((resid < 0).sum()),
        "n_positive": int((resid > 0).sum()),
    }
    write_json(summary_path, summary)
    return {"path": path, "summary": summary, "residual": resid, "resumed": False}


def _als_from_decl(entry: Dict[str, Any], family: str) -> AlsConfig:
    alpha = entry.get("alpha")
    return AlsConfig(
        family=family,
        rank=int(entry["rank"]),
        reg_param=float(entry["reg_param"]),
        alpha=None if alpha is None else float(alpha),
        max_iter=int(entry["max_iter"]),
        seed=int(entry["seed"]),
    )


def _reuse_b0(decl: Dict[str, Any], pilot_rel: str, artifact_id: str) -> Dict[str, Any]:
    pilot_dir = REPO / pilot_rel
    pilot_factors = pilot_dir / FACTORS_FILE
    if not pilot_factors.is_file():
        raise FileNotFoundError(f"B0 pilot factors not found: {pilot_factors}")
    pilot_sha = sha256_file(pilot_factors)
    dest_dir = artifact_factor_dir(decl, artifact_id)
    if (dest_dir / FACTORS_FILE).is_file():
        return {
            "artifact_id": artifact_id,
            "path": str(dest_dir),
            "pilot_sha256": pilot_sha,
            "resumed": True,
        }
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pilot_factors, dest_dir / FACTORS_FILE)
    manifest = {
        "status": "reused_pilot",
        "artifact_id": artifact_id,
        "role": "B0",
        "pilot_source_dir": str(pilot_dir.relative_to(REPO)),
        "pilot_factors_sha256": pilot_sha,
        "copied_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if (pilot_dir / TRAIN_MANIFEST_FILE).is_file():
        manifest["pilot_train_manifest"] = json.loads((pilot_dir / TRAIN_MANIFEST_FILE).read_text())
    write_manifest_once(dest_dir / "b0_reuse_manifest.json", manifest)
    return {"artifact_id": artifact_id, "path": str(dest_dir), "pilot_sha256": pilot_sha, "resumed": False}


def main() -> None:
    _refuse_if_trained()
    decl = load_declaration()
    install_read_guard()
    snap = load_snap()
    history = snap.history
    benchmark_id = decl["benchmark_id"]
    snapshot_id = decl["dataset"]["snapshot_id"]
    factors_root = REPO / decl["namespaces"]["factors_root"]
    protocol_dir = REPO / decl["dataset"]["protocol_dir"]

    t0_all = time.perf_counter()
    bias_out = _fit_bias_grid(decl, snap)
    resid_out = _build_residuals(decl, bias_out["model"], *bias_out["train_ratings"])

    matrix = decl["training_matrix"]
    b0_info = _reuse_b0(decl, decl["namespaces"]["pilot_factors_b0"], matrix["B0"]["artifact_id"])

    training_jobs = [
        ("B1", "binary_implicit", _als_from_decl(matrix["B1"], FAMILY_IMPLICIT),
         *encode_binary_implicit(*bias_out["train_ratings"])),
        ("B2", "binary_implicit", _als_from_decl(matrix["B2"], FAMILY_IMPLICIT),
         *encode_binary_implicit(*bias_out["train_ratings"])),
        ("S1", "signed_implicit", _als_from_decl(matrix["S1"], FAMILY_IMPLICIT),
         *encode_signed_implicit(*bias_out["train_ratings"])),
        ("E1", "explicit_residual", _als_from_decl(matrix["E1"], FAMILY_EXPLICIT),
         bias_out["train_ratings"][0], bias_out["train_ratings"][1], resid_out["residual"]),
        ("E2", "explicit_residual", _als_from_decl(matrix["E2"], FAMILY_EXPLICIT),
         bias_out["train_ratings"][0], bias_out["train_ratings"][1], resid_out["residual"]),
    ]

    enc_stats: Dict[str, Any] = {}
    fit_results: Dict[str, Any] = {"B0": {"status": "reused", **b0_info}}

    spark = create_spark_session("ml1m-feedback-benchmark")
    try:
        for key, rep_name, cfg, tu, ti, tv in training_jobs:
            enc_stats[key] = encoding_summary(tu, ti, tv, rep_name)
            aid = matrix[key]["artifact_id"]
            dest = artifact_factor_dir(decl, aid)
            if (dest / FACTORS_FILE).is_file() and (dest / TRAIN_MANIFEST_FILE).is_file():
                fit_results[key] = {
                    "status": "ok_resumed",
                    "artifact_id": aid,
                    "factor_path": str(dest / FACTORS_FILE),
                }
                continue
            t0 = time.perf_counter()
            manifest = train_and_export_custom(
                spark,
                cfg,
                history,
                snapshot_id,
                benchmark_id,
                factors_root,
                tu,
                ti,
                tv,
                representation=rep_name,
                artifact_id=aid,
                repo_root=REPO,
                protocol_dir=protocol_dir,
            )
            fit_results[key] = {
                "status": "ok",
                "artifact_id": aid,
                "seconds": round(time.perf_counter() - t0, 2),
                "factor_path": str(dest / FACTORS_FILE),
                "manifest_status": manifest.get("status"),
            }
    finally:
        spark.stop()

    summary = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "benchmark_id": benchmark_id,
        "declaration_sha256": decl["declaration_sha256"],
        "snapshot_id": snapshot_id,
        "selected_bias_lambda": bias_out["selected_lambda"],
        "bias_grid": bias_out["grid"],
        "residual_summary": resid_out["summary"],
        "encoding_summaries": enc_stats,
        "fits": fit_results,
        "new_als_fits": 5,
        "total_elapsed_sec": round(time.perf_counter() - t0_all, 2),
        "isolation": {"read_guard_blocks": "final_test_protocol_v1", "test_scoring": False},
    }
    write_json(TRAIN_SUMMARY_PATH, summary, overwrite=False)
    print(json.dumps({"train_summary": str(TRAIN_SUMMARY_PATH), "selected_lambda": summary["selected_bias_lambda"]}, indent=2))


if __name__ == "__main__":
    main()