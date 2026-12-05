"""Shared utilities for the category-to-item predictive headroom diagnostics.

Namespace: experiments/electronics/electronics_category_to_item_headroom/

All oracle policies deliberately use Validation target information and must never
be treated as deployable models or ordinary benchmark candidates.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import subprocess
import sys
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/ "
            "(guidance only; alternate output roots are not implemented)."
        )

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[4]
NS_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = NS_DIR / "scripts"
DECL_DIR = NS_DIR / "declarations"
RESULTS_DIR = NS_DIR / "results"
PLOTS_DIR = NS_DIR / "plots"

# Prior namespaces (read-only reuse; do not modify)
DEMAND_DIR = REPO / "experiments/electronics/electronics_demand_aware_personalization"
DEMAND_SCRIPTS = DEMAND_DIR / "scripts"
DEMAND_RESULTS = DEMAND_DIR / "results"
REFORM_DIR = REPO / "experiments/electronics/electronics_reformulation"
REFORM_RESULTS = REFORM_DIR / "results"
ITEM_CATEGORIES_PARQUET = REFORM_RESULTS / "item_categories_dev.parquet"
CATEGORY_PARTITIONS_SUMMARY = REFORM_RESULTS / "category_partitions_summary.json"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(DEMAND_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(DEMAND_SCRIPTS))

PROTOCOL_DIR = REPO / "data/processed/protocol_v1"
DEV_SNAPSHOT_DIR = PROTOCOL_DIR / "snapshots/dev_train_to_val"
FINAL_SNAPSHOT_DIR = PROTOCOL_DIR / "snapshots/final_trainval_to_test"
SPLITS_DIR = PROTOCOL_DIR / "splits/g1"
ARTIFACTS_DIR = REPO / "artifacts/protocol_v1"
ML1M_DATA_DIR = REPO / "data/processed/movielens_1m"
ML1M_ART_DIR = REPO / "artifacts/movielens_1m"

# Frozen references from prior milestones (Rule B)
REF_RECENT_30D_NDCG10 = 0.025233924691213397
REF_EXP_HL30_NDCG10 = 0.02492764463042977
REF_P4_NDCG10 = 0.025256597441394607
REF_RULE_B_USERS = 49584
REF_RULE_B_TARGETS = 109884
REF_L2_POOLED_CATS = 67

DEMAND_NAMES = ("recent_30d_pos", "exp_decay_hl30d_pos")
PRIMARY_DEMAND = "recent_30d_pos"
K_RANK = (5, 10, 20, 50, 100)
K_EVAL = (5, 10, 20)
PRIMARY_K = 10
SECONDARY_K = 20


class _GuardState:
    active: bool = False
    forbidden: Tuple[str, ...] = ()
    blocked: List[str] = []
    installed: bool = False


_GUARD = _GuardState()


def _normalize_path(p: Any) -> Optional[str]:
    try:
        if isinstance(p, int):
            return None
        return os.path.abspath(os.fsdecode(p))
    except Exception:  # noqa: BLE001
        return None


def _check_path(path_str: Optional[str]) -> None:
    if path_str is None:
        return
    for fb in _GUARD.forbidden:
        if path_str == fb or path_str.startswith(fb + os.sep):
            _GUARD.blocked.append(path_str)
            raise PermissionError(f"Headroom ReadGuard blocked forbidden path: {path_str}")


def _audit_hook(event: str, args: Tuple[Any, ...]) -> None:
    if _GUARD.active and event == "open":
        _check_path(_normalize_path(args[0]))


def install_read_guard(extra_forbidden: Iterable[Path] = ()) -> None:
    """Block Final/Test and MovieLens paths."""
    import pyarrow.parquet as pq

    forbidden = [
        FINAL_SNAPSHOT_DIR,
        SPLITS_DIR / "test.parquet",
        ML1M_DATA_DIR,
        ML1M_ART_DIR,
        REPO / "data/raw/movielens_1m",
        ARTIFACTS_DIR / "final_eval",
        ARTIFACTS_DIR / "final_models",
        *list(extra_forbidden),
    ]
    _GUARD.forbidden = tuple(os.path.abspath(str(p)) for p in forbidden)
    _GUARD.blocked = []
    _GUARD.active = True
    if not _GUARD.installed:
        sys.addaudithook(_audit_hook)
        orig_read_table = pq.read_table
        orig_dataset = pq.ParquetDataset

        def guarded_read_table(source: Any, *args: Any, **kwargs: Any) -> Any:
            if _GUARD.active and isinstance(source, (str, os.PathLike)):
                _check_path(_normalize_path(source))
            return orig_read_table(source, *args, **kwargs)

        def guarded_dataset(path_or_paths: Any, *args: Any, **kwargs: Any) -> Any:
            if _GUARD.active:
                if isinstance(path_or_paths, (str, os.PathLike)):
                    _check_path(_normalize_path(path_or_paths))
                elif isinstance(path_or_paths, (list, tuple)):
                    for item in path_or_paths:
                        if isinstance(item, (str, os.PathLike)):
                            _check_path(_normalize_path(item))
            return orig_dataset(path_or_paths, *args, **kwargs)

        pq.read_table = guarded_read_table  # type: ignore[assignment]
        pq.ParquetDataset = guarded_dataset  # type: ignore[misc,assignment]
        _GUARD.installed = True


def guard_blocked_count() -> int:
    return len(_GUARD.blocked)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_hash(obj: Dict[str, Any], exclude_key: str = "declaration_sha256") -> str:
    payload = {k: v for k, v in obj.items() if k != exclude_key}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        val = float(o)
        if not np.isfinite(val):
            raise ValueError(f"Non-finite float in JSON serialization: {val}")
        return val
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def write_json(path: Path, obj: Any, overwrite: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, default=_json_default, allow_nan=False) + "\n"
    if not overwrite and path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    _refuse_overwrite(path, kind="file")
    path.write_text(text, encoding="utf-8")
    return path


def peak_rss_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def git_status_summary() -> Dict[str, Any]:
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
        porcelain = subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
        return {"git_revision": rev, "git_dirty": bool(porcelain), "porcelain": porcelain}
    except Exception as exc:  # noqa: BLE001
        return {"git_revision": None, "git_dirty": None, "error": str(exc)}


def quantiles(
    x: np.ndarray,
    qs: Sequence[float] = (0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0),
) -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {("max" if q >= 1.0 else f"q{int(round(q * 100))}"): None for q in qs}  # type: ignore[dict-item]
    out: Dict[str, float] = {}
    for q in qs:
        label = "max" if q >= 1.0 else f"q{int(round(q * 100))}"
        out[label] = float(np.quantile(x, q))
    out["mean"] = float(x.mean())
    out["n"] = int(x.size)
    return out
