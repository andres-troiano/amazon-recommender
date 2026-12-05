"""Helpers for the MovieLens personalization-shrinkage milestone."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[4]
NS_DIR = Path(__file__).resolve().parents[1]
DECL_PATH = NS_DIR / "declarations" / "shrinkage_declaration.json"
RESULTS_DIR = NS_DIR / "results"
FB_SCRIPTS = REPO / "experiments/movielens/movielens_feedback_benchmark/scripts"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(FB_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(FB_SCRIPTS))

from lib_bench import (  # noqa: E402
    ML1M_DEV_SNAPSHOT_DIR,
    ML1M_PILOT_ART_DIR,
    ELECTRONICS_ARTIFACTS_DIR,
    ELECTRONICS_PROTOCOL_DIR,
    ML1M_DATA_DIR,
    git_status_summary,
    install_read_guard,
    load_snap,
    paired_bootstrap_ci,
    sha256_file,
    sha256_tree,
    write_json,
)

from src.evaluation.scoring import ValidatedFactors, validate_factors  # noqa: E402
from src.models.als_protocol import FACTORS_FILE, load_factors  # noqa: E402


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


def load_s1_validated(decl: Dict[str, Any], snap) -> ValidatedFactors:
    path = REPO / decl["source_model"]["factors_path"]
    expected = decl["source_model"]["factors_sha256"]
    got = sha256_file(path)
    if got != expected:
        raise ValueError(f"S1 factors digest mismatch: {got} != {expected}")
    artifacts = load_factors(path, expected)
    vf = validate_factors(artifacts, snap.history, snap.snapshot_id)
    if vf.dim != int(decl["source_model"]["rank"]):
        raise ValueError(f"Unexpected S1 rank {vf.dim}")
    return vf


__all__ = [
    "DECL_PATH",
    "ELECTRONICS_ARTIFACTS_DIR",
    "ELECTRONICS_PROTOCOL_DIR",
    "FACTORS_FILE",
    "ML1M_DATA_DIR",
    "ML1M_DEV_SNAPSHOT_DIR",
    "ML1M_PILOT_ART_DIR",
    "NS_DIR",
    "REPO",
    "RESULTS_DIR",
    "git_status_summary",
    "install_read_guard",
    "load_declaration",
    "load_s1_validated",
    "load_snap",
    "paired_bootstrap_ci",
    "sha256_file",
    "sha256_tree",
    "write_json",
]
