#!/usr/bin/env python3
"""Phase A/B: fit final MovieLens models on Train+Validation history only (no Test labels)."""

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
            "Write new runs to artifacts/experiment_runtime/movielens/<namespace>/<run_id>/ "
            "(guidance only; alternate output roots are not implemented)."
        )

from typing import Any, Dict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lib_fe import (  # noqa: E402
    ML1M_FINAL_SNAPSHOT_DIR,
    REPO,
    RESULTS_DIR,
    artifact_factor_dir,
    install_final_eval_guard,
    load_declaration,
    sha256_file,
    write_json,
)

from src.evaluation.baselines import (  # noqa: E402
    fit_global_mean,
    fit_user_item_bias,
    load_history_ratings,
    predict_bias,
)
from src.evaluation.snapshots import load_history_artifacts  # noqa: E402
from src.models.als_protocol import ML1M_FINAL_SNAPSHOT_ID  # noqa: E402
from src.evaluation.shrinkage import global_mean_user_factor  # noqa: E402
from src.models.als_protocol import (  # noqa: E402
    FACTORS_FILE,
    FAMILY_EXPLICIT,
    FAMILY_IMPLICIT,
    TRAIN_MANIFEST_FILE,
    AlsConfig,
    create_spark_session,
    load_factors,
    train_and_export_custom,
)
from src.models.feedback_encodings import (  # noqa: E402
    encode_binary_implicit,
    encode_signed_implicit,
    encoding_summary,
)


TRAIN_SUMMARY = RESULTS_DIR / "final_train_summary.json"
ARTIFACT_FREEZE = RESULTS_DIR / "artifact_freeze.json"


def _als(entry: Dict[str, Any], family: str) -> AlsConfig:
    alpha = entry.get("alpha")
    return AlsConfig(
        family=family,
        rank=int(entry["rank"]),
        reg_param=float(entry["reg_param"]),
        alpha=None if alpha is None else float(alpha),
        max_iter=int(entry["max_iter"]),
        seed=int(entry["seed"]),
    )


def main() -> None:
    if TRAIN_SUMMARY.exists() and ARTIFACT_FREEZE.exists():
        print(f"Artifacts already frozen: {ARTIFACT_FREEZE} (skipping train)")
        return

    decl = load_declaration()
    # Phase A/B: history-only — block Electronics, raw Test split, and final evaluation/ targets
    install_final_eval_guard(phase="A_B")
    history = load_history_artifacts(ML1M_FINAL_SNAPSHOT_DIR / "history")
    exp_id = decl["experiment_id"]
    snapshot_id = decl["dataset"]["snapshot_id"]
    if snapshot_id != ML1M_FINAL_SNAPSHOT_ID:
        raise SystemExit(f"Declaration snapshot_id mismatch: {snapshot_id}")
    factors_root = REPO / decl["namespaces"]["factors_root"]
    protocol_dir = REPO / decl["dataset"]["protocol_dir"]

    # Chronology / row-count guards (history only — never touches evaluation/)
    u, i, r = load_history_ratings(history)
    if int(r.size) != int(decl["dataset"]["final_history_rows"]):
        raise SystemExit(f"History row count {r.size} != declared {decl['dataset']['final_history_rows']}")
    if history.cutoff_unix != int(decl["dataset"]["cutoff_unix"]):
        raise SystemExit("History cutoff_unix mismatch")

    t0_all = time.perf_counter()

    # Global mean + E0 bias (λ=5 frozen)
    mu = fit_global_mean(r)
    bias = fit_user_item_bias(
        u, i, r, history.num_users, history.num_items, mu, float(decl["bias"]["lambda"])
    )
    bias_root = REPO / decl["namespaces"]["bias_root"] / snapshot_id / exp_id
    bias_root.mkdir(parents=True, exist_ok=True)
    bias_path = bias_root / "E0_bias.npz"
    gm_path = bias_root / "global_mean.json"
    np.savez(
        bias_path,
        mu=np.array(bias.mu),
        lam=np.array(bias.lam),
        user_bias=bias.user_bias,
        item_bias=bias.item_bias,
        snapshot_id=np.array(snapshot_id),
        mapping_version=np.array(history.mapping_version),
    )
    write_json(gm_path, {"mu": mu, "n_ratings": int(r.size), "snapshot_id": snapshot_id})

    # Residuals
    resid = r - predict_bias(bias, u, i)
    if resid.size != 900222:
        raise SystemExit(f"Residual count {resid.size} != 900222")
    if not np.isfinite(resid).all():
        raise SystemExit("Non-finite residuals")
    resid_root = REPO / decl["namespaces"]["residuals_root"] / snapshot_id / exp_id
    resid_root.mkdir(parents=True, exist_ok=True)
    resid_path = resid_root / "trainval_residuals.parquet"
    pq.write_table(
        pa.table(
            {
                "user_idx": pa.array(u.astype(np.int32), type=pa.int32()),
                "item_idx": pa.array(i.astype(np.int32), type=pa.int32()),
                "residual": pa.array(resid.astype(np.float64), type=pa.float64()),
            }
        ),
        resid_path,
    )
    resid_summary = {
        "n_rows": int(resid.size),
        "residual_mean": float(resid.mean()),
        "residual_std": float(resid.std()),
        "residual_min": float(resid.min()),
        "residual_max": float(resid.max()),
        "path": str(resid_path),
    }
    write_json(resid_root / "residual_summary.json", resid_summary)

    matrix = decl["training_matrix"]
    jobs = [
        ("B0", "binary_implicit", _als(matrix["B0"], FAMILY_IMPLICIT), *encode_binary_implicit(u, i, r)),
        ("B1", "binary_implicit", _als(matrix["B1"], FAMILY_IMPLICIT), *encode_binary_implicit(u, i, r)),
        ("S1", "signed_implicit", _als(matrix["S1"], FAMILY_IMPLICIT), *encode_signed_implicit(u, i, r)),
        ("E2", "explicit_residual", _als(matrix["E2"], FAMILY_EXPLICIT), u, i, resid),
    ]

    enc_stats: Dict[str, Any] = {}
    fit_results: Dict[str, Any] = {}
    spark = create_spark_session("ml1m-final-evaluation")
    try:
        for key, rep, cfg, tu, ti, tv in jobs:
            enc_stats[key] = encoding_summary(tu, ti, tv, rep)
            aid = matrix[key]["artifact_id"]
            dest = artifact_factor_dir(decl, aid)
            if (dest / FACTORS_FILE).is_file() and (dest / TRAIN_MANIFEST_FILE).is_file():
                fit_results[key] = {
                    "status": "ok_resumed",
                    "artifact_id": aid,
                    "factor_path": str(dest / FACTORS_FILE),
                    "factors_sha256": sha256_file(dest / FACTORS_FILE),
                }
                continue
            t0 = time.perf_counter()
            manifest = train_and_export_custom(
                spark,
                cfg,
                history,
                snapshot_id,
                exp_id,
                factors_root,
                tu,
                ti,
                tv,
                representation=rep,
                artifact_id=aid,
                repo_root=REPO,
                protocol_dir=protocol_dir,
                allow_final=True,
            )
            fit_results[key] = {
                "status": "ok",
                "artifact_id": aid,
                "seconds": round(time.perf_counter() - t0, 2),
                "factor_path": str(dest / FACTORS_FILE),
                "factors_sha256": sha256_file(dest / FACTORS_FILE),
                "manifest_status": manifest.get("status"),
                "timings_sec": manifest.get("timings_sec"),
                "effective_spark_params": manifest.get("effective_spark_params"),
            }
    finally:
        spark.stop()

    # S1 mean factor (final)
    s1_path = artifact_factor_dir(decl, matrix["S1"]["artifact_id"]) / FACTORS_FILE
    s1_art = load_factors(s1_path)
    xbar = global_mean_user_factor(s1_art.user_factors)
    xbar_path = bias_root / "S1_xbar.npy"
    np.save(xbar_path, xbar)
    zero_u = int(np.sum(np.linalg.norm(s1_art.user_factors, axis=1) == 0))
    xbar_meta = {
        "path": str(xbar_path),
        "n_factor_users": int(s1_art.user_factors.shape[0]),
        "exact_zero_users_included": zero_u,
        "xbar_norm": float(np.linalg.norm(xbar.astype(np.float64))),
        "dim": int(s1_art.user_factors.shape[1]),
    }
    write_json(bias_root / "S1_xbar_meta.json", xbar_meta)

    if len([k for k, v in fit_results.items() if v["status"].startswith("ok")]) != 4:
        raise SystemExit(f"Expected 4 ALS fits, got {fit_results}")

    summary = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment_id": exp_id,
        "declaration_sha256": decl["declaration_sha256"],
        "snapshot_id": snapshot_id,
        "phase": "A_B_history_fit_and_freeze",
        "global_mean": mu,
        "bias": {
            "lambda": float(bias.lam),
            "path": str(bias_path),
            "diagnostics": bias.diagnostics,
            "sha256": sha256_file(bias_path),
        },
        "residual_summary": resid_summary,
        "encoding_summaries": enc_stats,
        "fits": fit_results,
        "new_als_fits": 4,
        "s1_xbar": xbar_meta,
        "mapping_version": history.mapping_version,
        "total_elapsed_sec": round(time.perf_counter() - t0_all, 2),
        "test_scoring": False,
    }
    write_json(TRAIN_SUMMARY, summary, overwrite=False)

    freeze = {
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiment_id": exp_id,
        "artifacts": {
            "global_mean": str(gm_path),
            "E0_bias": str(bias_path),
            "E0_bias_sha256": sha256_file(bias_path),
            "residuals": str(resid_path),
            "S1_xbar": str(xbar_path),
            "factors": {k: v["factors_sha256"] for k, v in fit_results.items()},
        },
        "ready_for_phase_C": True,
        "note": "Freeze precedes Test scoring. No model parameters may change after this point.",
    }
    write_json(ARTIFACT_FREEZE, freeze, overwrite=False)
    print(f"Phase A/B complete: {TRAIN_SUMMARY}")
    print(f"Artifact freeze: {ARTIFACT_FREEZE}")
    print("new_als_fits:", 4)


if __name__ == "__main__":
    main()
