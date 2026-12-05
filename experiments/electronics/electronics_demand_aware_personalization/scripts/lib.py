"""Shared utilities for the demand-aware personalization milestone.

Namespace: experiments/electronics/electronics_demand_aware_personalization/
Preserves existing Electronics and MovieLens artifacts via read guards.
Reuses category partitions and helpers from the prior reformulation study.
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
SNAPSHOTS_DIR = NS_DIR / "snapshots"

# Prior reformulation namespace (read-only reuse)
REFORM_DIR = REPO / "experiments/electronics/electronics_reformulation"
REFORM_RESULTS = REFORM_DIR / "results"
ITEM_CATEGORIES_PARQUET = REFORM_RESULTS / "item_categories_dev.parquet"
CATEGORY_PARTITIONS_SUMMARY = REFORM_RESULTS / "category_partitions_summary.json"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

RAW_REVIEWS = REPO / "data/raw/reviews_electronics.json.gz"
RAW_META = REPO / "data/raw/meta_Electronics.json.gz"
PROTOCOL_DIR = REPO / "data/processed/protocol_v1"
CANONICAL_INTERACTIONS = PROTOCOL_DIR / "canonical/interactions.parquet"
DATASET_MANIFEST = PROTOCOL_DIR / "dataset_manifest.json"
DEV_SNAPSHOT_DIR = PROTOCOL_DIR / "snapshots/dev_train_to_val"
DEV_HISTORY_DIR = DEV_SNAPSHOT_DIR / "history"
DEV_EVAL_DIR = DEV_SNAPSHOT_DIR / "evaluation"
FINAL_SNAPSHOT_DIR = PROTOCOL_DIR / "snapshots/final_trainval_to_test"
SPLITS_DIR = PROTOCOL_DIR / "splits/g1"
TRAIN_PARQUET = SPLITS_DIR / "train.parquet"

ARTIFACTS_DIR = REPO / "artifacts/protocol_v1"
RUNS_DEV_DIR = ARTIFACTS_DIR / "runs/dev_train_to_val"

ML1M_DATA_DIR = REPO / "data/processed/movielens_1m"
ML1M_ART_DIR = REPO / "artifacts/movielens_1m"

# Canonical Validation run IDs (from experiments/electronics/m2b/results/analysis.json)
CANONICAL_VAL_RUNS = {
    "random": "20261203T222719Z_ff4c5348",
    "historical_popularity": "20261203T222720Z_8e2d5682",
    "recent_popularity": "20261203T222721Z_9a6a3f32",
    "als_explicit": "20261203T225809Z_a511c196",
    "als_implicit": "20261203T230045Z_5d86705f",
    "itemknn": "20261204T045842Z_48ec1b4d",
    "hybrid": "20261204T053157Z_eecf43e2",
}

# Reference Validation Rule B NDCG@10 from reformulation Stage E / closure context
REF_RECENT_30D_NDCG10 = 0.025233924691213397
REF_EXP_HL30_NDCG10 = 0.02492764463042977
REF_RECENT_90D_NDCG10 = 0.02381491279105739
DECISION_THRESHOLD_REL = 0.02  # +2% relative over strongest global baseline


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
            raise PermissionError(f"DemandAware ReadGuard blocked forbidden path: {path_str}")


def _audit_hook(event: str, args: Tuple[Any, ...]) -> None:
    if _GUARD.active and event == "open":
        _check_path(_normalize_path(args[0]))


def install_read_guard(extra_forbidden: Iterable[Path] = ()) -> None:
    """Block Final/Test, MovieLens, and any extra paths."""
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
    for s_val, child_ss in zip(unique_strata, children):
        rows = np.flatnonzero(strata == s_val)
        m = rows.size
        if m < 2:
            raise ValueError(f"Stratum {s_val!r} has size {m} < 2; cannot form a derangement")
        rng = np.random.default_rng(child_ss)
        ident = np.arange(m)
        attempts = 0
        while True:
            attempts += 1
            p = rng.permutation(m)
            if not np.any(p == ident):
                break
        perm_idx[rows] = rows[p]
        stratum_info[str(s_val)] = {
            "size": int(m),
            "fixed_points": int(np.sum(perm_idx[rows] == rows)),
            "attempts": int(attempts),
        }
    if np.any(perm_idx == np.arange(n)):
        raise AssertionError("Derangement produced a fixed point")
    return perm_idx, {"seed": int(seed), "total_fixed_points": 0, "strata": stratum_info}


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_replicates: int = 2000,
    seed: int = 20261210,
) -> Dict[str, Any]:
    """Paired user-level bootstrap 95% percentile CI for mean(a - b) and relative diff."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("a and b must be 1-D arrays of equal length")
    n = a.size
    diff = a - b
    mean_a = float(a.mean())
    mean_b = float(b.mean())
    obs_diff = float(diff.mean())
    obs_rel = float(obs_diff / mean_b) if mean_b != 0.0 else None

    rng = np.random.default_rng(int(seed))
    boot_diffs = np.empty(n_replicates, dtype=np.float64)
    boot_rels = np.empty(n_replicates, dtype=np.float64) if mean_b != 0.0 else None
    chunk = 100
    for start in range(0, n_replicates, chunk):
        end = min(start + chunk, n_replicates)
        m = end - start
        idx = rng.integers(0, n, size=(m, n))
        sa = a[idx].mean(axis=1)
        sb = b[idx].mean(axis=1)
        sd = sa - sb
        boot_diffs[start:end] = sd
        if boot_rels is not None:
            boot_rels[start:end] = np.where(sb != 0.0, sd / sb, np.nan)

    ci_diff = [float(np.quantile(boot_diffs, 0.025)), float(np.quantile(boot_diffs, 0.975))]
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
        "a_better_share": float(np.mean(diff > 0)),
        "b_better_share": float(np.mean(diff < 0)),
        "tied_share": float(np.mean(diff == 0)),
        "discordant_users": int(np.sum(diff != 0)),
        "interval_label": "exploratory_individual_unadjusted",
    }


def select_strongest_personalized(
    configs: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Select strongest config by Rule B NDCG@10; ties: smaller β, then config ID."""
    best = None
    best_key = None
    for cfg in configs:
        key = (
            -float(cfg["rule_b_ndcg_at_10"]),
            float(cfg["beta"]),
            str(cfg["id"]),
        )
        if best_key is None or key < best_key:
            best_key = key
            best = cfg
    assert best is not None
    return best


def quantiles(x: np.ndarray, qs: Sequence[float] = (0.5, 0.9, 0.95, 0.99, 1.0)) -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {f"q{int(q * 100) if q < 1 else 100}": None for q in qs}  # type: ignore[dict-item]
    out = {}
    for q in qs:
        label = "max" if q >= 1.0 else f"q{int(round(q * 100))}"
        out[label] = float(np.quantile(x, q))
    out["mean"] = float(x.mean())
    out["n"] = int(x.size)
    return out
