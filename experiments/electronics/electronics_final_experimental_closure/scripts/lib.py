"""Shared utilities for Amazon Electronics final experimental closure.

Namespace: experiments/electronics/electronics_final_experimental_closure/

Authorized subsequent-round evaluation may read the Electronics Final snapshot.
MovieLens remains blocked. Prior M2b Test artifacts are read-only references.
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
DEMAND_DIR = REPO / "experiments/electronics/electronics_demand_aware_personalization"
HEADROOM_DIR = REPO / "experiments/electronics/electronics_category_to_item_headroom"
CONTEXTUAL_DIR = REPO / "experiments/electronics/electronics_contextual_feasibility"
M2B_DIR = REPO / "experiments/electronics/m2b"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

PROTOCOL_DIR = REPO / "data/processed/protocol_v1"
DEV_SNAPSHOT_DIR = PROTOCOL_DIR / "snapshots/dev_train_to_val"
FINAL_SNAPSHOT_DIR = PROTOCOL_DIR / "snapshots/final_trainval_to_test"
SPLITS_DIR = PROTOCOL_DIR / "splits/g1"

ARTIFACTS_DIR = REPO / "artifacts/protocol_v1"
M2B_BENCHMARK_ID = "M2B_20261204T061340Z_f00e2aba"
M2B_FINAL_EVAL_DIR = ARTIFACTS_DIR / "final_eval/final_trainval_to_test" / M2B_BENCHMARK_ID
M2B_RECENT90_METRICS = (
    ARTIFACTS_DIR
    / "runs/final_trainval_to_test/recent_popularity/20261204T061937Z_7def3e68/ranking_metrics.json"
)
M2B_PER_USER_RULE_B = M2B_FINAL_EVAL_DIR / "per_user_rule_b.npz"

ML1M_DATA_DIR = REPO / "data/processed/movielens_1m"
ML1M_ART_DIR = REPO / "artifacts/movielens_1m"

# Validation reference numbers (Stage E / demand-aware controls)
REF_VAL_RECENT_30D_NDCG10 = 0.025233924691213397
REF_VAL_EXP_HL30_NDCG10 = 0.02492764463042977
REF_VAL_RECENT_90D_NDCG10 = 0.02381491279105739
REF_TEST_RECENT_90D_NDCG10 = 0.020475092902819538

BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 20261204


class _GuardState:
    active: bool = False
    forbidden: Tuple[str, ...] = ()
    blocked: List[str] = []
    accessed: List[str] = []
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
    _GUARD.accessed.append(path_str)
    for fb in _GUARD.forbidden:
        if path_str == fb or path_str.startswith(fb + os.sep):
            _GUARD.blocked.append(path_str)
            raise PermissionError(f"FinalClosure ReadGuard blocked: {path_str}")


def _audit_hook(event: str, args: Tuple[Any, ...]) -> None:
    if _GUARD.active and event == "open":
        _check_path(_normalize_path(args[0]))


def install_read_guard(extra_forbidden: Iterable[Path] = ()) -> None:
    """Block MovieLens; allow Electronics Final snapshot for authorized evaluation."""
    import pyarrow.parquet as pq

    forbidden = [
        ML1M_DATA_DIR,
        ML1M_ART_DIR,
        REPO / "data/raw/movielens_1m",
        *list(extra_forbidden),
    ]
    _GUARD.forbidden = tuple(os.path.abspath(str(p)) for p in forbidden)
    _GUARD.blocked = []
    _GUARD.accessed = []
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


def deactivate_read_guard() -> None:
    _GUARD.active = False


def guard_blocked_count() -> int:
    return len(_GUARD.blocked)


def guard_accessed_paths() -> List[str]:
    # Deduplicate while preserving order
    seen = set()
    out: List[str] = []
    for p in _GUARD.accessed:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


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


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_replicates: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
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


def demand_item_order(item_demand: np.ndarray, hist_pos_count: np.ndarray) -> np.ndarray:
    """Standalone demand ranking order: (-D_i, -hist_pos, item_idx)."""
    D_i = np.asarray(item_demand, dtype=np.float64)
    hist_pos = np.asarray(hist_pos_count, dtype=np.int64)
    item_idx = np.arange(D_i.size, dtype=np.int32)
    return np.lexsort((item_idx, -hist_pos, -D_i)).astype(np.int32)


def compute_final_demand_scores(hist) -> Dict[str, np.ndarray]:
    """Build recent_90d / recent_30d / exp_decay_hl30d from Final history positives only."""
    import pyarrow.parquet as pq

    item_pop = (
        pq.read_table(
            hist.history_dir / "item_popularity.parquet",
            columns=["item_idx", "hist_pos_count", "recent_90d_pos_count"],
        )
        .to_pandas()
        .sort_values("item_idx", kind="mergesort")
    )
    hist_pos = item_pop["hist_pos_count"].to_numpy(dtype=np.int64)
    recent_90d = item_pop["recent_90d_pos_count"].to_numpy(dtype=np.float64)

    pos_df = pq.read_table(
        hist.history_positives_path, columns=["item_idx", "unix_timestamp"]
    ).to_pandas()
    pos_i = pos_df["item_idx"].to_numpy(dtype=np.int32)
    pos_t = pos_df["unix_timestamp"].to_numpy(dtype=np.int64)
    if int(pos_t.max()) >= hist.cutoff_unix:
        raise RuntimeError("History positive timestamp >= Final cutoff")

    cut30 = hist.cutoff_unix - 30 * 86400
    in_30d = (pos_t >= cut30) & (pos_t < hist.cutoff_unix)
    recent_30d = np.bincount(pos_i[in_30d], minlength=hist.num_items).astype(np.float64)

    age_days = (hist.cutoff_unix - pos_t).astype(np.float64) / 86400.0
    w_hl30 = np.power(2.0, -age_days / 30.0)
    exp_hl30 = np.bincount(pos_i, weights=w_hl30, minlength=hist.num_items).astype(np.float64)

    return {
        "recent_90d_pos": recent_90d,
        "recent_30d_pos": recent_30d,
        "exp_decay_hl30d_pos": exp_hl30,
        "hist_pos_count": hist_pos.astype(np.float64),
        "hist_pos_count_int": hist_pos,
        "n_positives_total": int(pos_i.size),
        "n_positives_30d": int(in_30d.sum()),
        "window_30d_start_unix": int(cut30),
        "window_30d_end_unix_exclusive": int(hist.cutoff_unix),
        "half_life_days": 30.0,
    }
