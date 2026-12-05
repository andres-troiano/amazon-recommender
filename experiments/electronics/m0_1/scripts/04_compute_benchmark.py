#!/usr/bin/env python3
"""M0.1 Step 4: Lightweight computational feasibility benchmark for exact full-catalog scoring.

Benchmarks synthetic float32 latent factor matrices at Amazon Electronics scale:
  - N_items = 63,001
  - Latent dimensions d in {32, 64}
  - Batch sizes B in {64, 256, 512, 1024, 2048, 4096}
  - Vectorized matmul (U_batch @ V_T)
  - Realistic CSR-backed seen-item masking (-inf)
  - Partial top-K selection via np.argpartition + top-K sort (K=20), plus comparison vs full np.argsort
  - Thread-parallel argpartition check across CPU cores
  - Memory footprint profiled separately from timing so tracemalloc does not distort latency

Outputs:
  - experiments/electronics/m0_1/intermediate/compute_benchmark.json
  - experiments/electronics/m0_1/plots/05_compute_benchmark.png
"""

from __future__ import annotations

import json
import os
import platform
import resource
import subprocess
import sys
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

def _refuse_overwrite(path: Path, *, kind: str = "output") -> None:
    """Fail closed if a frozen published asset already exists."""
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen {kind}: {path}. "
            "Historical evidence under experiments/ is immutable. "
            "Write new runs to artifacts/experiment_runtime/electronics/<namespace>/<run_id>/."
        )

from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
INTER_DIR = REPO_ROOT / "experiments/electronics/m0_1/intermediate"
PLOT_DIR = REPO_ROOT / "experiments/electronics/m0_1/plots"

os.environ.setdefault("MPLCONFIGDIR", str(INTER_DIR / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

N_ITEMS = 63_001
N_EVAL_USERS_SYNTH = 16_384
DIMS = [32, 64]
BATCH_SIZES = [64, 256, 512, 1024, 2048, 4096]
K_TOPK = 20
N_WARMUP = 2
N_REPS = 9


def _build_synthetic_seen_csr(
    n_users: int, n_items: int, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Build synthetic CSR seen-item arrays mimicking skewed 5-core training degrees (mean ~8)."""
    rng = np.random.default_rng(seed)
    degrees = np.clip(
        np.round(rng.lognormal(mean=1.8, sigma=0.75, size=n_users)).astype(np.int32),
        1,
        250,
    )
    indptr = np.zeros(n_users + 1, dtype=np.int64)
    np.cumsum(degrees, out=indptr[1:])
    total_nnz = int(indptr[-1])
    indices = rng.integers(0, n_items, size=total_nnz, dtype=np.int32)
    return indptr, indices


def _bench_one(
    U: np.ndarray,
    V_T: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    k: int = K_TOPK,
    n_warmup: int = N_WARMUP,
    n_reps: int = N_REPS,
) -> Dict[str, Any]:
    n_users = U.shape[0]
    n_items = V_T.shape[1]

    matmul_times: List[float] = []
    mask_times: List[float] = []
    topk_times: List[float] = []
    total_times: List[float] = []

    # Separate clean timing loop (without tracemalloc overhead)
    with np.errstate(all="ignore"):
        for it in range(n_warmup + n_reps):
            start = (it * batch_size) % max(1, n_users - batch_size)
            end = start + batch_size
            U_b = U[start:end]
            batch_indptr = indptr[start : end + 1]
            base_offset = int(batch_indptr[0])
            counts = np.diff(batch_indptr)
            cols = indices[base_offset : int(batch_indptr[-1])]

            t0 = time.perf_counter()
            scores = U_b @ V_T
            t1 = time.perf_counter()

            rows = np.repeat(np.arange(batch_size, dtype=np.int32), counts)
            scores[rows, cols] = -np.inf
            t2 = time.perf_counter()

            part_idx = np.argpartition(scores, -k, axis=1)[:, -k:]
            part_scores = np.take_along_axis(scores, part_idx, axis=1)
            order = np.argsort(-part_scores, axis=1)
            topk_idx = np.take_along_axis(part_idx, order, axis=1)
            topk_scores = np.take_along_axis(part_scores, order, axis=1)
            t3 = time.perf_counter()

            assert topk_idx.shape == (batch_size, k) and topk_scores.shape == (batch_size, k)

            if it >= n_warmup:
                matmul_times.append((t1 - t0) * 1000.0)
                mask_times.append((t2 - t1) * 1000.0)
                topk_times.append((t3 - t2) * 1000.0)
                total_times.append((t3 - t0) * 1000.0)

    # Separate 1-shot peak allocation probe via tracemalloc
    tracemalloc.start()
    tracemalloc.reset_peak()
    with np.errstate(all="ignore"):
        U_b = U[:batch_size]
        batch_indptr = indptr[: batch_size + 1]
        counts = np.diff(batch_indptr)
        cols = indices[int(batch_indptr[0]) : int(batch_indptr[-1])]
        scores = U_b @ V_T
        rows = np.repeat(np.arange(batch_size, dtype=np.int32), counts)
        scores[rows, cols] = -np.inf
        part_idx = np.argpartition(scores, -k, axis=1)[:, -k:]
        part_scores = np.take_along_axis(scores, part_idx, axis=1)
        order = np.argsort(-part_scores, axis=1)
        _ = np.take_along_axis(part_idx, order, axis=1)
    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    med_total_ms = float(np.median(total_times))
    mean_total_ms = float(np.mean(total_times))
    thr_med = float(batch_size / (med_total_ms / 1000.0))
    thr_mean = float(batch_size / (mean_total_ms / 1000.0))
    score_matrix_mb = (batch_size * n_items * 4) / (1024.0 * 1024.0)

    return {
        "dim": int(U.shape[1]),
        "batch_size": int(batch_size),
        "k": int(k),
        "matmul_ms_median": float(np.median(matmul_times)),
        "matmul_ms_mean": float(np.mean(matmul_times)),
        "mask_ms_median": float(np.median(mask_times)),
        "mask_ms_mean": float(np.mean(mask_times)),
        "topk_ms_median": float(np.median(topk_times)),
        "topk_ms_mean": float(np.mean(topk_times)),
        "total_ms_median": med_total_ms,
        "total_ms_mean": mean_total_ms,
        "total_ms_std": float(np.std(total_times)),
        "throughput_users_per_sec_median": thr_med,
        "throughput_users_per_sec_mean": thr_mean,
        "score_tile_mb_analytic": round(score_matrix_mb, 2),
        "tracemalloc_peak_mb": round(peak_py_bytes / (1024.0 * 1024.0), 2),
        "extrapolated_sec_25k_users": round(25_000 / thr_med, 3),
        "extrapolated_sec_50k_users": round(50_000 / thr_med, 3),
        "extrapolated_sec_192403_users": round(192_403 / thr_med, 3),
    }


def _bench_full_sort_comparison(
    U: np.ndarray,
    V_T: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    batch_size: int = 1024,
    k: int = K_TOPK,
) -> Dict[str, Any]:
    U_b = U[:batch_size]
    batch_indptr = indptr[: batch_size + 1]
    counts = np.diff(batch_indptr)
    cols = indices[int(batch_indptr[0]) : int(batch_indptr[-1])]
    rows = np.repeat(np.arange(batch_size, dtype=np.int32), counts)

    part_times = []
    full_times = []
    with np.errstate(all="ignore"):
        for _ in range(5):
            scores = U_b @ V_T
            scores[rows, cols] = -np.inf
            t0 = time.perf_counter()
            part_idx = np.argpartition(scores, -k, axis=1)[:, -k:]
            part_scores = np.take_along_axis(scores, part_idx, axis=1)
            order = np.argsort(-part_scores, axis=1)
            _ = np.take_along_axis(part_idx, order, axis=1)
            part_times.append((time.perf_counter() - t0) * 1000.0)

            scores2 = U_b @ V_T
            scores2[rows, cols] = -np.inf
            t1 = time.perf_counter()
            _ = np.argsort(-scores2, axis=1)[:, :k]
            full_times.append((time.perf_counter() - t1) * 1000.0)

    return {
        "dim": int(U.shape[1]),
        "batch_size": batch_size,
        "k": k,
        "argpartition_topk_ms_median": float(np.median(part_times)),
        "full_argsort_ms_median": float(np.median(full_times)),
        "speedup_factor": float(np.median(full_times) / np.median(part_times)),
    }


def _bench_threaded_topk(
    U: np.ndarray,
    V_T: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    batch_size: int = 1024,
    k: int = K_TOPK,
    n_workers: int = 4,
) -> Dict[str, Any]:
    """Check whether chunking rows across ThreadPoolExecutor speeds up argpartition."""
    U_b = U[:batch_size]
    batch_indptr = indptr[: batch_size + 1]
    counts = np.diff(batch_indptr)
    cols = indices[int(batch_indptr[0]) : int(batch_indptr[-1])]
    rows = np.repeat(np.arange(batch_size, dtype=np.int32), counts)

    with np.errstate(all="ignore"):
        scores = U_b @ V_T
        scores[rows, cols] = -np.inf

    chunk = batch_size // n_workers
    slices = [(i * chunk, (i + 1) * chunk if i < n_workers - 1 else batch_size) for i in range(n_workers)]

    def _topk_chunk(s: int, e: int):
        sub = scores[s:e]
        part_idx = np.argpartition(sub, -k, axis=1)[:, -k:]
        part_scores = np.take_along_axis(sub, part_idx, axis=1)
        order = np.argsort(-part_scores, axis=1)
        return np.take_along_axis(part_idx, order, axis=1)

    # Warmup
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        list(ex.map(lambda se: _topk_chunk(*se), slices))

        ts = []
        for _ in range(7):
            t0 = time.perf_counter()
            out = list(ex.map(lambda se: _topk_chunk(*se), slices))
            _ = np.vstack(out)
            ts.append((time.perf_counter() - t0) * 1000.0)

    med_ms = float(np.median(ts))
    return {
        "dim": int(U.shape[1]),
        "batch_size": batch_size,
        "n_workers": n_workers,
        "threaded_topk_ms_median": med_ms,
        "threaded_throughput_est_users_per_sec": float(batch_size / ((med_ms + 12.0) / 1000.0)),
    }


def main() -> None:
    INTER_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    indptr, indices = _build_synthetic_seen_csr(N_EVAL_USERS_SYNTH, N_ITEMS, seed=42)
    mean_seen = float(np.mean(np.diff(indptr)))

    try:
        blas_cfg = np.show_config(mode="dicts")
    except Exception:
        blas_cfg = {}

    # Verify numerical finiteness despite Apple Accelerate FPU flag quirk
    U_chk = rng.standard_normal((128, 64), dtype=np.float32)
    V_chk = np.ascontiguousarray(rng.standard_normal((64, N_ITEMS), dtype=np.float32))
    with np.errstate(all="ignore"):
        S_chk = U_chk @ V_chk
    assert bool(np.isfinite(S_chk).all())

    results: List[Dict[str, Any]] = []
    full_sort_comparisons: List[Dict[str, Any]] = []
    threaded_checks: List[Dict[str, Any]] = []

    for d in DIMS:
        U = rng.standard_normal((N_EVAL_USERS_SYNTH, d), dtype=np.float32)
        V = rng.standard_normal((N_ITEMS, d), dtype=np.float32)
        V_T = np.ascontiguousarray(V.T)

        for bs in BATCH_SIZES:
            results.append(_bench_one(U, V_T, indptr, indices, batch_size=bs, k=K_TOPK))

        full_sort_comparisons.append(
            _bench_full_sort_comparison(U, V_T, indptr, indices, batch_size=1024, k=K_TOPK)
        )
        threaded_checks.append(
            _bench_threaded_topk(U, V_T, indptr, indices, batch_size=1024, k=K_TOPK, n_workers=4)
        )

    # Single-thread matmul check
    single_thread_check = None
    sub_code = (
        "import time, numpy as np; "
        "rng=np.random.default_rng(42); "
        "U=rng.standard_normal((1024,64),dtype=np.float32); "
        "V_T=np.ascontiguousarray(rng.standard_normal((64,63001),dtype=np.float32)); "
        "\nwith np.errstate(all='ignore'):\n _=U@V_T\n ts=[]\n for _ in range(7):\n  t0=time.perf_counter(); _=U@V_T; ts.append((time.perf_counter()-t0)*1000)\n"
        "import json; print(json.dumps({'matmul_1024x64_single_thread_ms_median': float(np.median(ts))}))"
    )
    env = dict(os.environ)
    for var in ["VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
        env[var] = "1"
    proc = subprocess.run([sys.executable, "-c", sub_code], env=env, capture_output=True, text=True)
    if proc.returncode == 0:
        single_thread_check = json.loads(proc.stdout.strip())

    # Plot 5: Compute benchmark summary
    plt.rcParams.update({"figure.dpi": 150, "font.size": 9.5})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))

    df_res = [r for r in results]
    for d, marker in [(32, "o"), (64, "s")]:
        sub = [r for r in df_res if r["dim"] == d]
        bs_vals = [r["batch_size"] for r in sub]
        thrs = [r["throughput_users_per_sec_median"] for r in sub]
        axes[0].plot(bs_vals, thrs, marker=marker, lw=2, label=f"d = {d}")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(BATCH_SIZES)
    axes[0].set_xticklabels([str(b) for b in BATCH_SIZES])
    axes[0].set_xlabel("User Batch Size (log2 scale)")
    axes[0].set_ylabel("End-to-End Throughput (users / sec)")
    axes[0].set_title("Full-Catalog Scoring + Masking + Top-20 Throughput")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)

    # Stacked stage breakdown for d=64
    sub64 = [r for r in df_res if r["dim"] == 64]
    x = np.arange(len(sub64))
    mm_per_1k = [r["matmul_ms_median"] / r["batch_size"] * 1000.0 for r in sub64]
    mk_per_1k = [r["mask_ms_median"] / r["batch_size"] * 1000.0 for r in sub64]
    tk_per_1k = [r["topk_ms_median"] / r["batch_size"] * 1000.0 for r in sub64]
    axes[1].bar(x, mm_per_1k, label="Matmul (U @ V^T)", color="#4c72b0")
    axes[1].bar(x, mk_per_1k, bottom=mm_per_1k, label="Seen-Item Masking", color="#dd8452")
    axes[1].bar(x, tk_per_1k, bottom=np.array(mm_per_1k) + np.array(mk_per_1k), label="Partial Top-20 (argpartition)", color="#55a868")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([str(r["batch_size"]) for r in sub64])
    axes[1].set_xlabel("User Batch Size (d = 64)")
    axes[1].set_ylabel("Latency per 1,000 Users (ms)")
    axes[1].set_title("Per-Stage Latency Breakdown (d = 64, N_items = 63,001)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    _refuse_overwrite(PLOT_DIR / "05_compute_benchmark.png", kind="figure")
    fig.savefig(PLOT_DIR / "05_compute_benchmark.png", bbox_inches="tight")
    plt.close(fig)

    maxrss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    maxrss_mb = maxrss_raw / (1024.0 * 1024.0) if sys.platform == "darwin" else maxrss_raw / 1024.0

    analytic_footprint = {
        "V_63001x32_float32_mb": round((N_ITEMS * 32 * 4) / (1024.0 * 1024.0), 2),
        "V_63001x64_float32_mb": round((N_ITEMS * 64 * 4) / (1024.0 * 1024.0), 2),
        "U_192403x32_float32_mb": round((192_403 * 32 * 4) / (1024.0 * 1024.0), 2),
        "U_192403x64_float32_mb": round((192_403 * 64 * 4) / (1024.0 * 1024.0), 2),
        "full_unbatched_192403x63001_float32_gb": round((192_403 * N_ITEMS * 4) / (1024.0 ** 3), 2),
    }

    payload = {
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "cpu_count_os": os.cpu_count(),
            "env_threads": {
                k: os.environ.get(k)
                for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"]
            },
            "blas_info": blas_cfg.get("Build Dependencies", {}).get("blas", {}) if isinstance(blas_cfg, dict) else {},
            "process_peak_rss_mb": round(maxrss_mb, 2),
        },
        "config": {
            "n_items": N_ITEMS,
            "n_eval_users_pool": N_EVAL_USERS_SYNTH,
            "mean_seen_items_per_user": round(mean_seen, 2),
            "k": K_TOPK,
            "dtype": "float32",
            "n_warmup": N_WARMUP,
            "n_reps": N_REPS,
            "numerical_finiteness_verified": True,
        },
        "analytic_footprint": analytic_footprint,
        "batch_benchmarks": results,
        "partial_vs_full_sort": full_sort_comparisons,
        "threaded_topk_4workers": threaded_checks,
        "single_thread_matmul_check": single_thread_check,
    }

    _refuse_overwrite((INTER_DIR / "compute_benchmark.json"), kind="file")
    (INTER_DIR / "compute_benchmark.json").write_text(json.dumps(payload, indent=2))
    print("Completed clean compute benchmark.")


if __name__ == "__main__":
    main()
