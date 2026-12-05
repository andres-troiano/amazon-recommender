"""Shared helpers for MovieLens frozen final evaluation."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[4]
NS_DIR = Path(__file__).resolve().parents[1]
DECL_PATH = NS_DIR / "declarations" / "final_evaluation_declaration.json"
RESULTS_DIR = NS_DIR / "results"
FB_SCRIPTS = REPO / "experiments/movielens/movielens_feedback_benchmark/scripts"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(FB_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(FB_SCRIPTS))

import os  # noqa: E402

from lib_bench import (  # noqa: E402
    ELECTRONICS_ARTIFACTS_DIR,
    ELECTRONICS_PROTOCOL_DIR,
    ML1M_DATA_DIR,
    ML1M_FINAL_SNAPSHOT_DIR,
    ML1M_PILOT_ART_DIR,
    ML1M_TEST_PARQUET,
    git_status_summary,
    paired_bootstrap_ci,
    sha256_file,
    sha256_tree,
    user_clustered_rmse_bootstrap,
    write_json,
)
from lib_bench import _GUARD, _normalize_path  # noqa: E402
from src.evaluation.snapshots import load_evaluation_snapshot  # noqa: E402
from src.models.als_protocol import FACTORS_FILE, ML1M_FINAL_SNAPSHOT_ID, load_factors  # noqa: E402
from src.evaluation.scoring import validate_factors  # noqa: E402


def install_final_eval_guard(*, phase: str) -> None:
    """Phase-aware read guard.

    Phase A/B: block Electronics and raw Test split; allow final snapshot *history* only
    (block final snapshot evaluation/ targets during fitting).
    Phase C: allow final snapshot evaluation + horizon artifacts; still block Electronics.
    """
    import pyarrow.parquet as pq

    final_eval_dir = os.path.abspath(str(ML1M_FINAL_SNAPSHOT_DIR / "evaluation"))
    forbidden = [
        os.path.abspath(str(ELECTRONICS_PROTOCOL_DIR)),
        os.path.abspath(str(ELECTRONICS_ARTIFACTS_DIR)),
    ]
    if phase in ("A", "B", "AB", "A_B"):
        # History-only fitting: no Test outcomes and no final evaluation targets.
        forbidden.append(os.path.abspath(str(ML1M_TEST_PARQUET)))
        forbidden.append(final_eval_dir)
    # Phase C: Test access is authorized for held-out evaluation only.

    _GUARD.forbidden = tuple(forbidden)
    _GUARD.blocked = []
    _GUARD.active = True

    if not _GUARD.installed:
        def _audit_hook(event: str, args: tuple) -> None:
            if _GUARD.active and event == "open":
                path_str = _normalize_path(args[0])
                if path_str is None:
                    return
                for fb in _GUARD.forbidden:
                    if path_str == fb or path_str.startswith(fb + os.sep):
                        _GUARD.blocked.append(path_str)
                        raise PermissionError(f"FinalEval ReadGuard blocked: {path_str}")

        sys.addaudithook(_audit_hook)
        orig_read_table = pq.read_table

        def guarded_read_table(source, *a, **kw):
            if _GUARD.active and isinstance(source, (str, os.PathLike)):
                path_str = _normalize_path(source)
                if path_str is not None:
                    for fb in _GUARD.forbidden:
                        if path_str == fb or path_str.startswith(fb + os.sep):
                            _GUARD.blocked.append(path_str)
                            raise PermissionError(f"FinalEval ReadGuard blocked: {path_str}")
            return orig_read_table(source, *a, **kw)

        pq.read_table = guarded_read_table  # type: ignore[assignment]
        _GUARD.installed = True


def load_declaration(path: Optional[Path] = None) -> Dict[str, Any]:
    p = path or DECL_PATH
    decl = json.loads(p.read_text(encoding="utf-8"))
    expected = decl.get("declaration_sha256")
    if expected:
        got = hashlib.sha256(
            json.dumps({k: v for k, v in decl.items() if k != "declaration_sha256"}, sort_keys=True).encode()
        ).hexdigest()
        if got != expected:
            raise ValueError(f"Declaration hash mismatch: stored {expected!r} computed {got!r}")
    return decl


def load_final_snap():
    snap = load_evaluation_snapshot(ML1M_FINAL_SNAPSHOT_DIR)
    if snap.snapshot_id != ML1M_FINAL_SNAPSHOT_ID:
        raise ValueError(f"Expected {ML1M_FINAL_SNAPSHOT_ID}, got {snap.snapshot_id}")
    return snap


def artifact_factor_dir(decl: Dict[str, Any], artifact_id: str) -> Path:
    return (
        REPO
        / decl["namespaces"]["factors_root"]
        / decl["dataset"]["snapshot_id"]
        / decl["experiment_id"]
        / artifact_id
    )


def load_validated(decl: Dict[str, Any], snap, artifact_id: str):
    path = artifact_factor_dir(decl, artifact_id) / FACTORS_FILE
    return validate_factors(load_factors(path), snap.history, snap.snapshot_id)


__all__ = [
    "DECL_PATH",
    "ELECTRONICS_ARTIFACTS_DIR",
    "ELECTRONICS_PROTOCOL_DIR",
    "FACTORS_FILE",
    "ML1M_DATA_DIR",
    "ML1M_FINAL_SNAPSHOT_DIR",
    "ML1M_PILOT_ART_DIR",
    "ML1M_TEST_PARQUET",
    "NS_DIR",
    "REPO",
    "RESULTS_DIR",
    "artifact_factor_dir",
    "git_status_summary",
    "install_final_eval_guard",
    "load_declaration",
    "load_final_snap",
    "load_validated",
    "paired_bootstrap_ci",
    "sha256_file",
    "sha256_tree",
    "user_clustered_rmse_bootstrap",
    "write_json",
]
