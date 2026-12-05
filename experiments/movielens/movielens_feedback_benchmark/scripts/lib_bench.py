"""Shared helpers for the MovieLens feedback-representation benchmark scripts."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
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

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[4]
NS_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = NS_DIR / "scripts"
DECL_PATH = NS_DIR / "declarations" / "benchmark_declaration.json"
RESULTS_DIR = NS_DIR / "results"

ML1M_DATA_DIR = REPO / "data/processed/movielens_1m"
ML1M_SPLIT_DIR = ML1M_DATA_DIR / "splits" / "ml1m_g1"
ML1M_TEST_PARQUET = ML1M_SPLIT_DIR / "test.parquet"
ML1M_DEV_SNAPSHOT_DIR = ML1M_DATA_DIR / "snapshots" / "ml1m_dev_train_to_val"
ML1M_FINAL_SNAPSHOT_DIR = ML1M_DATA_DIR / "snapshots" / "ml1m_final_trainval_to_test"

ELECTRONICS_PROTOCOL_DIR = REPO / "data/processed/protocol_v1"
ELECTRONICS_ARTIFACTS_DIR = REPO / "artifacts/protocol_v1"
ML1M_PILOT_ART_DIR = REPO / "artifacts/movielens_1m"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.evaluation.snapshots import load_evaluation_snapshot  # noqa: E402
from src.models.als_protocol import ML1M_DEV_SNAPSHOT_ID, ML1M_FINAL_SNAPSHOT_ID  # noqa: E402

FINE_HIST_POS_STRATA: Tuple[Tuple[int, Optional[int], str], ...] = (
    (1, 19, "1-19"),
    (20, 49, "20-49"),
    (50, 99, "50-99"),
    (100, 199, "100-199"),
    (200, None, "200+"),
)

TARGET_COUNT_BINS: Tuple[Tuple[int, Optional[int], str], ...] = (
    (1, 1, "1"),
    (2, 4, "2-4"),
    (5, 9, "5-9"),
    (10, 19, "10-19"),
    (20, 49, "20-49"),
    (50, None, "50+"),
)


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


def _path_forbidden(path_str: str) -> bool:
    parts = Path(path_str).parts
    if ML1M_FINAL_SNAPSHOT_ID in parts:
        return True
    if "protocol_v1" in parts:
        return True
    if path_str.endswith(os.path.join("ml1m_g1", "test.parquet")):
        return True
    for fb in _GUARD.forbidden:
        if path_str == fb or path_str.startswith(fb + os.sep):
            return True
    return False


def _check_path(path_str: Optional[str]) -> None:
    if path_str is None or not _GUARD.active:
        return
    if _path_forbidden(path_str):
        _GUARD.blocked.append(path_str)
        raise PermissionError(f"Benchmark ReadGuard blocked forbidden path: {path_str}")


def _audit_hook(event: str, args: Tuple[Any, ...]) -> None:
    if _GUARD.active and event == "open":
        _check_path(_normalize_path(args[0]))


def install_read_guard(extra_forbidden: Iterable[Path] = ()) -> None:
    """Block Final/Test outcomes, Electronics protocol_v1, and extra paths."""
    import pyarrow.parquet as pq

    forbidden = [
        ML1M_FINAL_SNAPSHOT_DIR,
        ML1M_TEST_PARQUET,
        ELECTRONICS_PROTOCOL_DIR,
        ELECTRONICS_ARTIFACTS_DIR,
        *list(extra_forbidden),
    ]
    _GUARD.forbidden = tuple(os.path.abspath(str(p)) for p in forbidden)
    _GUARD.blocked = []
    _GUARD.active = True
    if not _GUARD.installed:
        sys.addaudithook(_audit_hook)
        orig_read_table = pq.read_table
        orig_dataset = pq.ParquetDataset

        def guarded_read_table(source: Any, *a: Any, **kw: Any) -> Any:
            if _GUARD.active and isinstance(source, (str, os.PathLike)):
                _check_path(_normalize_path(source))
            return orig_read_table(source, *a, **kw)

        def guarded_dataset(path_or_paths: Any, *a: Any, **kw: Any) -> Any:
            if _GUARD.active:
                if isinstance(path_or_paths, (str, os.PathLike)):
                    _check_path(_normalize_path(path_or_paths))
                elif isinstance(path_or_paths, (list, tuple)):
                    for item in path_or_paths:
                        if isinstance(item, (str, os.PathLike)):
                            _check_path(_normalize_path(item))
            return orig_dataset(path_or_paths, *a, **kw)

        pq.read_table = guarded_read_table  # type: ignore[assignment]
        pq.ParquetDataset = guarded_dataset  # type: ignore[misc,assignment]
        _GUARD.installed = True


def guard_blocked_count() -> int:
    return len(_GUARD.blocked)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_tree(root: Path) -> Dict[str, Dict[str, object]]:
    out: Dict[str, Dict[str, object]] = {}
    if root.is_file():
        rel = str(root.relative_to(REPO))
        out[rel] = {"size": root.stat().st_size, "sha256": sha256_file(root)}
        return out
    if not root.is_dir():
        return out
    for f in sorted(root.rglob("*")):
        if f.is_file() and ".DS_Store" not in f.name and "__pycache__" not in f.parts:
            rel = str(f.relative_to(REPO))
            out[rel] = {"size": f.stat().st_size, "sha256": sha256_file(f)}
    return out


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        val = float(o)
        if not np.isfinite(val):
            raise ValueError(f"Non-finite float in JSON: {val}")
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


def load_declaration(path: Optional[Path] = None) -> Dict[str, Any]:
    p = path or DECL_PATH
    decl = json.loads(p.read_text(encoding="utf-8"))
    if "declaration_sha256" in decl:
        expected = decl["declaration_sha256"]
        got = hashlib.sha256(
            json.dumps({k: v for k, v in decl.items() if k != "declaration_sha256"}, sort_keys=True).encode()
        ).hexdigest()
        if got != expected:
            raise ValueError(f"Declaration hash mismatch: stored {expected!r} computed {got!r}")
    return decl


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


def load_snap(snapshot_dir: Optional[Path] = None):
    """Load the Development evaluation snapshot (Validation evaluation allowed)."""
    d = snapshot_dir or ML1M_DEV_SNAPSHOT_DIR
    snap = load_evaluation_snapshot(d)
    if snap.snapshot_id != ML1M_DEV_SNAPSHOT_ID:
        raise ValueError(f"Expected snapshot {ML1M_DEV_SNAPSHOT_ID!r}, got {snap.snapshot_id!r}")
    return snap


def artifact_factor_dir(decl: Dict[str, Any], artifact_id: str) -> Path:
    ns = decl["namespaces"]
    return (
        REPO
        / ns["factors_root"]
        / decl["dataset"]["snapshot_id"]
        / decl["benchmark_id"]
        / artifact_id
    )


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_replicates: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired user-level bootstrap 95% percentile CI for mean(a - b)."""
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
        "interval_label": "exploratory_individual_unadjusted",
    }


def user_clustered_rmse_bootstrap(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    user_idx: np.ndarray,
    n_replicates: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Bootstrap over users (all pairs per sampled user) for RMSE difference."""
    y_true = np.asarray(y_true, dtype=np.float64)
    pred_a = np.asarray(pred_a, dtype=np.float64)
    pred_b = np.asarray(pred_b, dtype=np.float64)
    u = np.asarray(user_idx, dtype=np.int64)
    users = np.unique(u)
    n_users = users.size
    by_user: Dict[int, np.ndarray] = {int(ui): np.flatnonzero(u == ui) for ui in users}

    def rmse(pa: np.ndarray, pb: np.ndarray) -> float:
        return float(np.sqrt(np.mean((pa - pb) ** 2)))

    obs_a = rmse(pred_a, y_true)
    obs_b = rmse(pred_b, y_true)
    obs_diff = obs_a - obs_b

    rng = np.random.default_rng(int(seed))
    boots = np.empty(n_replicates, dtype=np.float64)
    for r in range(n_replicates):
        sampled = rng.choice(users, size=n_users, replace=True)
        idx = np.concatenate([by_user[int(su)] for su in sampled])
        boots[r] = rmse(pred_a[idx], y_true[idx]) - rmse(pred_b[idx], y_true[idx])

    return {
        "n_users": int(n_users),
        "n_pairs": int(y_true.size),
        "n_replicates": int(n_replicates),
        "seed": int(seed),
        "rmse_a": obs_a,
        "rmse_b": obs_b,
        "obs_rmse_diff": obs_diff,
        "ci95_rmse_diff": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
    }


def hist_pos_stratum_label(count: int) -> str:
    for lo, hi, name in FINE_HIST_POS_STRATA:
        if hi is None and count >= lo:
            return name
        if hi is not None and lo <= count <= hi:
            return name
    return "unknown"


def derangement_within_strata(strata: np.ndarray, seed: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fixed-point-free permutation of indices 0..N-1 within each stratum label."""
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
            perm_idx[rows] = rows
            stratum_info[str(s_val)] = {"size": int(m), "skipped": True}
            continue
        rng = np.random.default_rng(child_ss)
        ident = np.arange(m)
        while True:
            p = rng.permutation(m)
            if not np.any(p == ident):
                break
        perm_idx[rows] = rows[p]
        stratum_info[str(s_val)] = {"size": int(m), "fixed_points": 0}
    fixed = int(np.sum(perm_idx == np.arange(n)))
    return perm_idx, {"seed": int(seed), "total_fixed_points": fixed, "strata": stratum_info}


def target_count_bin(n_targets: int) -> str:
    for lo, hi, name in TARGET_COUNT_BINS:
        if hi is None and n_targets >= lo:
            return name
        if hi is not None and lo <= n_targets <= hi:
            return name
    return "unknown"


__all__ = [
    "DECL_PATH",
    "ELECTRONICS_ARTIFACTS_DIR",
    "ELECTRONICS_PROTOCOL_DIR",
    "FINE_HIST_POS_STRATA",
    "ML1M_DEV_SNAPSHOT_DIR",
    "ML1M_PILOT_ART_DIR",
    "ML1M_TEST_PARQUET",
    "REPO",
    "RESULTS_DIR",
    "TARGET_COUNT_BINS",
    "artifact_factor_dir",
    "derangement_within_strata",
    "git_status_summary",
    "guard_blocked_count",
    "hist_pos_stratum_label",
    "install_read_guard",
    "load_declaration",
    "load_snap",
    "paired_bootstrap_ci",
    "sha256_file",
    "sha256_tree",
    "target_count_bin",
    "user_clustered_rmse_bootstrap",
    "write_json",
]