"""Shared helpers for the M2b scripts (declaration, code-state verification, isolation guard, bootstrap).

Only the standard library and NumPy are imported at module level so that the Docker training script can use it.
Nothing in this module opens the Final/Test `evaluation/` directory; `ReadGuard` makes that mechanically checkable.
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
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/."
        )


from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEV_ID = "dev_train_to_val"
FINAL_ID = "final_trainval_to_test"
PROTOCOL_DIR = REPO / "data/processed/protocol_v1"
DEV_DIR = PROTOCOL_DIR / "snapshots" / DEV_ID
FINAL_DIR = PROTOCOL_DIR / "snapshots" / FINAL_ID
FINAL_HISTORY_DIR = FINAL_DIR / "history"
FINAL_EVAL_DIR = FINAL_DIR / "evaluation"
ARTIFACTS = REPO / "artifacts/protocol_v1"
RUNS_ROOT = ARTIFACTS / "runs"
FACTORS_ROOT = ARTIFACTS / "factors"
KNN_ROOT = ARTIFACTS / "itemknn"
BIAS_ROOT = ARTIFACTS / "bias"
FINAL_MODELS_ROOT = ARTIFACTS / "final_models"
EVAL_ARTIFACTS_ROOT = ARTIFACTS / "final_eval"
RESULTS = HERE / "results"
LOGS = HERE / "logs"
DECLARATION = HERE / "evaluation_declaration.json"
MLFLOW_EXPERIMENT_FINAL = "protocol_v1_final_test"

# ---- frozen identities (the declaration re-derives and verifies every one of them from the stored Validation runs)
M1_BASELINE_BENCHMARK = "20261203T222701Z_42e47b17"
M1_BASELINE_SUMMARY_RUN = "20261203T222723Z_60db58f1"
M2A_BENCHMARK = "M2A_20261203T224805Z_6b8e6b22"
M2A_SUMMARY_RUN = "20261203T230116Z_b154ce65"
M2A3_BENCHMARK = "M2A3_20261204T045505Z_42263ea1"
M2A3_KNN_RUN = "20261204T045842Z_48ec1b4d"
M2A4_BENCHMARK = "M2A4_20261204T052448Z_ae9495b2"
M2A4_DECLARATION_SHA256 = "0779aa4de028c8c035df26719dc504a84b26a8b4fc1ae90e1ca8a2f3a4e423c4"
M2A4_HYBRID_RUN = "20261204T053157Z_eecf43e2"
EXPLICIT_RANKING_CONFIG = "als_explicit_r64_reg0.05"
EXPLICIT_RATING_CONFIG = "als_explicit_r64_reg0.2"
IMPLICIT_CONFIG = "als_implicit_r64_reg0.05_a40"
KNN_GRAPH_CONFIG = "itemknn_L200_g10"
KNN_CONFIG = "itemknn_L200_g10_hl365"
KNN_L, KNN_GAMMA, KNN_HALF_LIFE = 200, 10.0, 365.0
HYBRID_BETA = 0.10
HYBRID_CONFIG = "hybrid_b0.10"
BIAS_LAMBDA = 5.0
BIAS_MAX_ITER, BIAS_TOL = 500, 1e-6
RANDOM_SEED = 42
K_LIST = 20
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261208

EXPECTED_FINAL_HISTORY = {
    "num_interactions": 1_521_110, "num_users": 188_872, "num_items": 62_396, "cutoff_unix": 1396310400, "cutoff_utc": "2014-04-01T00:00:00Z",
    "mapping_version": "84f8ecef49741a864bac49092a680eea8a8052dfa024812a9a8543e62ccbb56d", "num_positive_interactions": 1_218_866,
}
EXPECTED_FINAL_EVAL = {
    "rule_b_users": 48_856, "rule_a_users": 49_928, "cold_users": 3_511, "warm_rating_pairs": 137_161, "catalog_size": 62_396,
    "rule_b_targets": 107_752, "rule_a_targets": 111_324, "cold_targets": 19_665,
    "rule_b_oracle_precision_at_10": 0.215916, "rule_b_expected_random_precision_at_10": 3.535277e-5, "rule_a_oracle_precision_at_10": 0.218284,
}

# =====================================================================================================================
# hashing / declaration
# =====================================================================================================================
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def declaration_hash(d: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in d.items() if k != "declaration_sha256"}, sort_keys=True).encode()).hexdigest()


def src_code_hashes() -> Dict[str, str]:
    return {str(p.relative_to(REPO)): sha256_file(p) for p in sorted((REPO / "src").rglob("*.py"))}


ENFORCED_SCRIPTS = ["m2b_lib.py", "fit_final_als.py", "fit_final_host.py", "run_m2b.py"]


def script_hashes() -> Dict[str, str]:
    return {n: sha256_file(HERE / n) for n in ENFORCED_SCRIPTS}


def load_declaration(check_code: bool = True) -> Dict[str, Any]:
    d = json.loads(DECLARATION.read_text())
    if declaration_hash(d) != d["declaration_sha256"]:
        raise SystemExit("evaluation_declaration.json was modified after it was written")
    if check_code:
        cs = d["provenance_at_declaration"]["code_state"]
        now_src, now_scripts = src_code_hashes(), script_hashes()
        if now_src != cs["src_sha256"]:
            diff = sorted({k for k in set(now_src) | set(cs["src_sha256"]) if now_src.get(k) != cs["src_sha256"].get(k)})
            raise SystemExit(f"src/ changed after the declaration: {diff}; a new declaration would be required")
        if now_scripts != cs["m2b_scripts_sha256"]:
            raise SystemExit("an enforced M2b script changed after the declaration; a new declaration would be required")
    return d


def write_json_exclusive(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=False, default=_json_default)
        fh.write("\n")
    return path


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"unavailable: {exc}"


def peak_rss_bytes() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


# =====================================================================================================================
# isolation guard
# =====================================================================================================================
class _Guard:
    active = False
    forbidden: Tuple[str, ...] = ()
    opened: set = set()
    blocked: List[str] = []


G = _Guard()
_INSTALLED = False


def _norm(p: Any) -> Optional[str]:
    try:
        if isinstance(p, int):
            return None
        return os.path.abspath(os.fsdecode(p))
    except Exception:  # noqa: BLE001
        return None


def _check(path: Optional[str]) -> None:
    if path is None:
        return
    G.opened.add(path)
    for f in G.forbidden:
        if path == f or path.startswith(f + os.sep):
            G.blocked.append(path)
            raise PermissionError(f"M2b isolation guard: {path} is forbidden at this stage")


def _hook(event: str, args: Tuple[Any, ...]) -> None:
    if G.active and event == "open":
        _check(_norm(args[0]))


def install_guard(forbidden: Iterable[Path]) -> None:
    """Block (and record) every Python-level `open` and every `pyarrow.parquet.read_table` under `forbidden`.

    Coverage statement for the report: the audit hook sees `open()` (json, numpy, pandas readers) but not C++ file access
    inside PyArrow, so `pq.read_table` is wrapped explicitly (it is the only parquet reader used by `src/`). Spark runs in
    a separate JVM and is given only history paths by `run_training`. Stat-level evidence (size/mtime/ctime of every
    forbidden file) is recorded separately.
    """
    global _INSTALLED
    G.forbidden = tuple(os.path.abspath(str(p)) for p in forbidden)
    G.active = True
    if _INSTALLED:
        return
    sys.addaudithook(_hook)
    import pyarrow.parquet as pq

    orig = pq.read_table

    def guarded(source: Any, *a: Any, **k: Any) -> Any:
        if G.active:
            _check(_norm(source))
        return orig(source, *a, **k)

    pq.read_table = guarded  # type: ignore[assignment]
    _INSTALLED = True


def disarm_guard() -> None:
    G.active = False


def guard_report(extra_forbidden_substrings: Sequence[str] = ()) -> Dict[str, Any]:
    opened = sorted(p for p in G.opened if p.startswith(str(REPO)))
    return {
        "forbidden": list(G.forbidden), "blocked_attempts": list(G.blocked), "num_repo_paths_opened": len(opened),
        "opened_under_dev_snapshot_or_dev_artifacts": [p for p in opened if f"/{DEV_ID}/" in p],
        "opened_under_final_evaluation": [p for p in opened if p.startswith(str(FINAL_EVAL_DIR))],
        "opened_final_history_files": sorted({p for p in opened if p.startswith(str(FINAL_HISTORY_DIR))}),
        "coverage_note": "Python open() via audit hook plus wrapped pyarrow.parquet.read_table; JVM (Spark) file access is restricted by construction to history paths",
    }


def stat_fingerprint(root: Path) -> Dict[str, Dict[str, int]]:
    out = {}
    for dirpath, _, files in os.walk(root):
        for f in sorted(files):
            p = Path(dirpath) / f
            st = p.stat()
            out[str(p.relative_to(REPO))] = {"bytes": st.st_size, "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns}
    return out


# =====================================================================================================================
# paired-user bootstrap (shared resamples for every array; one fixed seed)
# =====================================================================================================================
def bootstrap_paired(arrays: Dict[str, np.ndarray], comparisons: Sequence[Tuple[str, str, str]], n_boot: int, seed: int, chunk: int = 100) -> Dict[str, Any]:
    """Percentile intervals of means and mean differences over resampled users. `comparisons` = (label, a, b) for a - b."""
    names = list(arrays)
    n = arrays[names[0]].size
    if any(arrays[k].size != n for k in names):
        raise ValueError("bootstrap arrays must be aligned (same users in the same order)")
    rng = np.random.default_rng(int(seed))
    means = {k: np.empty(n_boot, dtype=np.float64) for k in names}
    pos = 0
    while pos < n_boot:
        b = min(chunk, n_boot - pos)
        idx = rng.integers(0, n, size=(b, n))
        for k in names:
            means[k][pos:pos + b] = arrays[k][idx].mean(axis=1)
        pos += b

    def ci(x: np.ndarray) -> Dict[str, float]:
        return {"boot_mean": float(x.mean()), "boot_se": float(x.std(ddof=1)), "ci95_low": float(np.quantile(x, 0.025)), "ci95_high": float(np.quantile(x, 0.975))}

    out: Dict[str, Any] = {"n_users": int(n), "n_boot": int(n_boot), "seed": int(seed), "method": "percentile bootstrap over users; the same resampled user indices are applied to every model (paired)",
                           "models": {k: {"observed_mean": float(arrays[k].mean()), **ci(means[k])} for k in names}, "comparisons": {}}
    for label, a, b in comparisons:
        diff, d_boot = arrays[a] - arrays[b], means[a] - means[b]
        rel_boot = d_boot / means[b]
        out["comparisons"][label] = {
            "a": a, "b": b, "observed_mean_diff": float(diff.mean()), **ci(d_boot),
            "observed_relative_diff": float(diff.mean() / arrays[b].mean()), "relative_ci95_low": float(np.quantile(rel_boot, 0.025)), "relative_ci95_high": float(np.quantile(rel_boot, 0.975)),
            "fraction_replicates_a_greater": float((d_boot > 0).mean()),
            "paired_users": {"frac_a_better": float((diff > 0).mean()), "frac_b_better": float((diff < 0).mean()), "frac_tied": float((diff == 0).mean()),
                             "n_discordant": int((diff != 0).sum()), "std_diff": float(diff.std(ddof=0))},
        }
    return out
