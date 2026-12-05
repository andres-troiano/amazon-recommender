"""Shared utilities for the Amazon Electronics contextual recommendation feasibility study.

Namespace: experiments/electronics/electronics_contextual_feasibility/
Prior Electronics and MovieLens artifacts are strictly read-only.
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

REFORM_DIR = REPO / "experiments/electronics/electronics_reformulation"
REFORM_RESULTS = REFORM_DIR / "results"
DEMAND_DIR = REPO / "experiments/electronics/electronics_demand_aware_personalization"
DEMAND_RESULTS = DEMAND_DIR / "results"
HEADROOM_DIR = REPO / "experiments/electronics/electronics_category_to_item_headroom"
HEADROOM_RESULTS = HEADROOM_DIR / "results"

ITEM_CATEGORIES_PARQUET = REFORM_RESULTS / "item_categories_dev.parquet"
CATEGORY_PARTITIONS_SUMMARY = REFORM_RESULTS / "category_partitions_summary.json"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

PROTOCOL_DIR = REPO / "data/processed/protocol_v1"
CANONICAL_INTERACTIONS = PROTOCOL_DIR / "canonical/interactions.parquet"
DATASET_MANIFEST = PROTOCOL_DIR / "dataset_manifest.json"
DEV_SNAPSHOT_DIR = PROTOCOL_DIR / "snapshots/dev_train_to_val"
DEV_HISTORY_DIR = DEV_SNAPSHOT_DIR / "history"
DEV_EVAL_DIR = DEV_SNAPSHOT_DIR / "evaluation"
FINAL_SNAPSHOT_DIR = PROTOCOL_DIR / "snapshots/final_trainval_to_test"
SPLITS_DIR = PROTOCOL_DIR / "splits/g1"
TRAIN_PARQUET = SPLITS_DIR / "train.parquet"
VAL_PARQUET = SPLITS_DIR / "val.parquet"

ARTIFACTS_DIR = REPO / "artifacts/protocol_v1"
RUNS_DEV_DIR = ARTIFACTS_DIR / "runs/dev_train_to_val"
ITEMKNN_GRAPH_DIR = (
    ARTIFACTS_DIR
    / "itemknn/dev_train_to_val/M2A3_20261204T045505Z_42263ea1/itemknn_L200_g10"
)

ML1M_DATA_DIR = REPO / "data/processed/movielens_1m"
ML1M_ART_DIR = REPO / "artifacts/movielens_1m"

# Protocol boundaries (UTC)
TRAIN_CUTOFF_UNIX = 1388534400  # 2014-01-01
VAL_END_UNIX = 1396310400  # 2014-04-01 exclusive
DAY_SECONDS = 86400
PRIMARY_HORIZON_DAYS = 30
HORIZON_COMPARISON_DAYS = (7, 30, 90)
CANDIDATE_BUDGETS = (10, 50, 100)
PRIMARY_RECALL_K = 100
CATEGORY_KAPPA = 50.0
CATEGORY_TOP_K = 3
DECISION_ABS_RECALL100_PP = 0.01  # 1 percentage point absolute macro Recall@100
SHUFFLE_SEEDS = (7, 17, 42)
N_CATS_L2 = 67

# Optional ItemKNN reuse (Train-only graph; no retraining)
OPTIONAL_ITEMKNN_CONFIG = "itemknn_L200_g10"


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
            raise PermissionError(f"Contextual Feasibility ReadGuard blocked: {path_str}")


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
        ARTIFACTS_DIR / "itemknn/final_trainval_to_test",
        ARTIFACTS_DIR / "runs/final_trainval_to_test",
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
) -> Dict[str, Any]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {("max" if q >= 1.0 else f"q{int(round(q * 100))}"): None for q in qs}
    out: Dict[str, Any] = {}
    for q in qs:
        label = "max" if q >= 1.0 else f"q{int(round(q * 100))}"
        out[label] = float(np.quantile(x, q))
    out["mean"] = float(x.mean())
    out["n"] = int(x.size)
    return out


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_replicates: int = 2000,
    seed: int = 20261204,
) -> Dict[str, Any]:
    """Paired user-level bootstrap 95% percentile CI for mean(a - b)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("a and b must be 1-D arrays of equal length")
    n = a.size
    diff = a - b
    mean_a = float(a.mean()) if n else float("nan")
    mean_b = float(b.mean()) if n else float("nan")
    obs_diff = float(diff.mean()) if n else float("nan")
    obs_rel = float(obs_diff / mean_b) if n and mean_b != 0.0 else None

    rng = np.random.default_rng(int(seed))
    boot_diffs = np.empty(n_replicates, dtype=np.float64)
    boot_rels = np.empty(n_replicates, dtype=np.float64) if mean_b not in (0.0, None) and n else None
    chunk = 100
    for start in range(0, n_replicates, chunk):
        end = min(start + chunk, n_replicates)
        m = end - start
        idx = rng.integers(0, n, size=(m, n)) if n else np.zeros((m, 0), dtype=np.int64)
        sa = a[idx].mean(axis=1) if n else np.zeros(m)
        sb = b[idx].mean(axis=1) if n else np.zeros(m)
        sd = sa - sb
        boot_diffs[start:end] = sd
        if boot_rels is not None:
            boot_rels[start:end] = np.where(sb != 0.0, sd / sb, np.nan)

    ci_diff = (
        [float(np.quantile(boot_diffs, 0.025)), float(np.quantile(boot_diffs, 0.975))]
        if n
        else [None, None]
    )
    ci_rel = (
        [float(np.nanquantile(boot_rels, 0.025)), float(np.nanquantile(boot_rels, 0.975))]
        if boot_rels is not None
        else None
    )
    return {
        "n_users": int(n),
        "n_replicates": int(n_replicates),
        "seed": int(seed),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "obs_diff": obs_diff,
        "ci95_diff": ci_diff,
        "obs_rel_diff": obs_rel,
        "ci95_rel_diff": ci_rel,
        "a_better_share": float(np.mean(diff > 0)) if n else None,
        "b_better_share": float(np.mean(diff < 0)) if n else None,
        "tied_share": float(np.mean(diff == 0)) if n else None,
        "interval_label": "exploratory_individual_unadjusted",
    }


def derangement_within_strata(
    strata: np.ndarray, seed: int
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fixed-point-free permutation of indices 0..N-1 within each stratum."""
    n = len(strata)
    unique_strata = sorted(set(strata.tolist()))
    perm_idx = np.empty(n, dtype=np.int64)
    ss = np.random.SeedSequence(int(seed))
    children = ss.spawn(len(unique_strata))
    stratum_info: Dict[str, Any] = {}
    unmatched = 0
    for s_val, child_ss in zip(unique_strata, children):
        rows = np.flatnonzero(strata == s_val)
        m = rows.size
        if m < 2:
            perm_idx[rows] = rows
            unmatched += int(m)
            stratum_info[str(s_val)] = {"size": int(m), "derangement": False, "fixed_points": int(m)}
            continue
        rng = np.random.default_rng(child_ss)
        ident = np.arange(m)
        attempts = 0
        while True:
            attempts += 1
            p = rng.permutation(m)
            if not np.any(p == ident):
                break
            if attempts > 10000:
                raise RuntimeError(f"Failed to derange stratum {s_val}")
        perm_idx[rows] = rows[p]
        stratum_info[str(s_val)] = {
            "size": int(m),
            "derangement": True,
            "fixed_points": 0,
            "attempts": int(attempts),
        }
    return perm_idx, {
        "seed": int(seed),
        "unmatched_singleton_rows": int(unmatched),
        "strata": stratum_info,
    }


def last_complete_anchor_unix(partition_end_exclusive: int, horizon_days: int) -> int:
    """Latest day-start unix such that day + horizon_days still lies strictly before partition_end."""
    return int(partition_end_exclusive - int(horizon_days) * DAY_SECONDS)


def day_floor(unix_ts: np.ndarray | int) -> np.ndarray | int:
    if isinstance(unix_ts, (int, np.integer)):
        return int(unix_ts) - (int(unix_ts) % DAY_SECONDS)
    arr = np.asarray(unix_ts, dtype=np.int64)
    return arr - (arr % DAY_SECONDS)
