"""Shared helpers for the M2a.4 scripts (Validation only; nothing here touches Final/Test)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/."
        )


from typing import Any, Dict, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
for p in (str(REPO), str(HERE), str(REPO / "experiments/electronics/m2a_3"), str(REPO / "experiments/electronics/m2a_2"), str(REPO / "experiments/electronics/m2a_1")):
    if p not in sys.path:
        sys.path.insert(0, p)

from m2a2_lib import load_original  # noqa: E402  (frozen ALS factors, sha-verified)
from m2a3_lib import DEV_SNAPSHOT_DIR, load_refs, reference_ndcg10, sha256_file  # noqa: E402

from src.evaluation.baseline_benchmark import DEV_SNAPSHOT_ID  # noqa: E402
from src.evaluation.scoring import ValidatedFactors, validate_factors  # noqa: E402
from src.evaluation.snapshots import EvaluationSnapshot, load_evaluation_snapshot  # noqa: E402
from src.models.itemknn import NeighborGraph, PositiveHistory, load_graph, load_positive_history  # noqa: E402

DECLARATION = HERE / "design_declaration.json"
RESULTS = HERE / "results"
RUNS_ROOT = REPO / "artifacts/protocol_v1/runs"
HYBRID_ARTIFACTS_ROOT = REPO / "artifacts/protocol_v1/hybrid" / DEV_SNAPSHOT_ID
ALS_CONFIG = "als_implicit_r64_reg0.05_a40"
ALS_BENCHMARK = "M2A_20261203T224805Z_6b8e6b22"
KNN_CONFIG = "itemknn_L200_g10_hl365"
KNN_GRAPH_CONFIG = "itemknn_L200_g10"
KNN_BENCHMARK = "M2A3_20261204T045505Z_42263ea1"
KNN_RUN_ID = "20261204T045842Z_48ec1b4d"
KNN_GRAPH_DIR = REPO / "artifacts/protocol_v1/itemknn" / DEV_SNAPSHOT_ID / KNN_BENCHMARK / KNN_GRAPH_CONFIG
KNN_GRAPH_SHA256 = "e87c5c27cab19107b8c21e4d09b748218302fe4207d73d6aff23a1b5b881f8f7"
KNN_GRAPH_FINGERPRINT = "6192001c2603741e8ed358b6b7d27be5944f704c088a9d9d0f646f29cfe6f2e4"
KNN_L, KNN_GAMMA, KNN_HALF_LIFE = 200, 10.0, 365.0
M2A3_CHECKPOINT_SHA256 = {
    "src/models/itemknn.py": "b7c4382bd3b36f6301e03b453c45f95b5c3a7bde7b9c4357c9cfcd3304682c0e",
    "src/evaluation/itemknn_benchmark.py": "561b46e13b20a3b6c04e2fc420981a33e78edcf3c8b5e5176e7481ebb8f7ec29",
    "tests/test_itemknn.py": "c0d94e4f3218c67bcb30eb5299d10baa7ea1366c15ce06495927c78065dfe7d9",
}
NEW_CODE_FILES = ["src/models/hybrid.py", "src/evaluation/hybrid_benchmark.py", "tests/test_hybrid.py"]
SCRIPT_FILES = ["m2a4_lib.py", "make_declaration.py", "run_m2a4.py", "analyze_m2a4.py", "fingerprint_originals.py"]


def declaration_hash(d: Dict[str, Any]) -> str:
    d = {k: v for k, v in d.items() if k != "declaration_sha256"}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def load_declaration() -> Dict[str, Any]:
    d = json.loads(DECLARATION.read_text())
    if declaration_hash(d) != d["declaration_sha256"]:
        raise SystemExit("design_declaration.json was modified after declaration")
    return d


def load_snapshot() -> EvaluationSnapshot:
    return load_evaluation_snapshot(DEV_SNAPSHOT_DIR)


def load_frozen_als(snapshot: EvaluationSnapshot) -> Tuple[ValidatedFactors, Dict[str, Any]]:
    orig = load_original()
    tm = orig["train_manifest"]
    if tm["config"]["config_id"] != ALS_CONFIG or tm["benchmark_id"] != ALS_BENCHMARK or tm["config"]["max_iter"] != 10 or tm["config"]["seed"] != 42:
        raise SystemExit("frozen ALS manifest differs from the declared configuration")
    if tm["mapping_version"] != snapshot.history.mapping_version or tm["snapshot_id"] != snapshot.snapshot_id:
        raise SystemExit("ALS manifest snapshot / mapping does not match the Development snapshot")
    factors = validate_factors(orig["factors"], snapshot.history, snapshot.snapshot_id)
    info = {"config_id": ALS_CONFIG, "benchmark_id": ALS_BENCHMARK, "factors_sha256": tm["artifact"]["factors_sha256"],
            "factors_bytes": tm["artifact"]["factors_bytes"], "rank": factors.dim, "users_with_factor": int(factors.user_has_factor.sum()),
            "items_with_factor": int(factors.item_has_factor.sum()), "run_id": orig["run_dir"].name}
    return factors, info


def load_frozen_knn(snapshot: EvaluationSnapshot) -> Tuple[PositiveHistory, NeighborGraph, Dict[str, Any]]:
    graph = load_graph(KNN_GRAPH_DIR, snapshot.history.num_items, KNN_L, KNN_GAMMA)  # verifies file sha256 and content fingerprint
    manifest = json.loads((KNN_GRAPH_DIR / "graph_manifest.json").read_text())
    if manifest["file_sha256"] != KNN_GRAPH_SHA256 or graph.fingerprint() != KNN_GRAPH_FINGERPRINT:
        raise SystemExit("frozen ItemKNN graph differs from the M2a.3 anchor")
    ph = load_positive_history(snapshot.history)
    info = {**manifest, "config_id": KNN_CONFIG, "graph_config_id": KNN_GRAPH_CONFIG, "half_life_days": KNN_HALF_LIFE, "run_id": KNN_RUN_ID}
    return ph, graph, info
