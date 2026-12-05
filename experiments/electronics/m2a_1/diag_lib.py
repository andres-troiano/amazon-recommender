"""Diagnostic library for M2a.1 (read-only analysis over dev_train_to_val and existing M2a Implicit ALS factors).

No model training, no dataset modification, no Final/Test access, and no writes into
canonical artifact/MLflow directories.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import warnings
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
import pyarrow.parquet as pq

from src.evaluation.metrics import (
    COVERAGE_K,
    ITEM_TIER_K,
    K_VALUES,
    _per_user_metrics,
    _validate_recommendations,
    evaluate_ranking,
)
from src.evaluation.scoring import (
    SOURCE_MODEL,
    FactorArtifacts,
    recommend_cohort,
    score_pairs,
    select_cohort,
    validate_factors,
)
from src.evaluation.snapshots import (
    ACTIVITY_BINS,
    POP_TIER_ORDER,
    POSITIVE_RATING_THRESHOLD,
    CohortTargets,
    EvaluationSnapshot,
    HistoryArtifacts,
)
from src.models.als_protocol import (
    FACTORS_FILE,
    FAMILY_IMPLICIT,
    TRAIN_MANIFEST_FILE,
    declared_grid,
    factor_row_lookup,
    load_factors,
    read_training_arrays,
    sha256_file,
)

DIAGNOSTIC_ID = "DIAG_M2A1_20261204"
DEV_SNAPSHOT_ID = "dev_train_to_val"
CANONICAL_M2A_BENCHMARK_ID = "M2A_20261203T224805Z_6b8e6b22"
CANONICAL_BASELINE_SUMMARY_ID = "20261203T222723Z_60db58f1"
BEST_IMPLICIT_CONFIG_ID = "als_implicit_r64_reg0.05_a40"


# --------------------------------------------------------------------------------------
# Provenance and integrity verification
# --------------------------------------------------------------------------------------
def implicit_config_ids() -> List[str]:
    return [c.config_id for c in declared_grid() if c.family == FAMILY_IMPLICIT]


def verify_code_and_artifacts(repo_root: Path) -> Dict[str, Any]:
    """Verify git state, code SHA-256 fingerprints vs M2a, and all 8 Implicit ALS artifacts."""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, check=True
    ).stdout.strip()
    short_head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=repo_root, capture_output=True, text=True, check=True
    ).stdout.strip()
    porcelain = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo_root, capture_output=True, text=True, check=True
    ).stdout.strip()

    m2a_sha_path = repo_root / "experiments/electronics/m2a/code_state_sha256.txt"
    expected_code_hashes: Dict[str, str] = {}
    for line in m2a_sha_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            expected_code_hashes[parts[1]] = parts[0]

    code_files = [
        "src/models/als_protocol.py",
        "src/evaluation/als_benchmark.py",
        "tests/test_als_protocol.py",
        "src/pipeline.py",
    ]
    code_check = {}
    for rel in code_files:
        got = sha256_file(repo_root / rel)
        exp = expected_code_hashes[rel]
        code_check[rel] = {"sha256": got, "matches_m2a_fingerprint": got == exp}
        if got != exp:
            raise ValueError(f"Code fingerprint mismatch for {rel}: {got} != {exp}")

    # Load snapshot manifest (history + dev eval) without touching final_trainval_to_test
    snap_dir = repo_root / "data/processed/protocol_v1/snapshots" / DEV_SNAPSHOT_ID
    snap_manifest = json.loads((snap_dir / "snapshot_manifest.json").read_text())
    dataset_manifest = json.loads((repo_root / "data/processed/protocol_v1/dataset_manifest.json").read_text())

    # Load canonical M2a summary and verify each implicit factor artifact + run JSON
    runs_base = repo_root / "artifacts/protocol_v1/runs" / DEV_SNAPSHOT_ID
    factors_base = repo_root / "artifacts/protocol_v1/factors" / DEV_SNAPSHOT_ID / CANONICAL_M2A_BENCHMARK_ID
    summary_matches = [
        p.parent
        for p in (runs_base / "als_benchmark").glob("*/run_manifest.json")
        if json.loads(p.read_text()).get("benchmark_id") == CANONICAL_M2A_BENCHMARK_ID
    ]
    if len(summary_matches) != 1:
        raise RuntimeError(f"Expected 1 canonical M2a summary run, found {len(summary_matches)}")
    summary_extra = json.loads((summary_matches[0] / "extra.json").read_text())
    ledger_by_id = {e["config_id"]: e for e in summary_extra["ledger"]}

    artifacts_check: Dict[str, Any] = {}
    for cid in implicit_config_ids():
        cdir = factors_base / cid
        tman = json.loads((cdir / TRAIN_MANIFEST_FILE).read_text())
        fpath = cdir / FACTORS_FILE
        expected_sha = tman["artifact"]["factors_sha256"]
        factors = load_factors(fpath, expected_sha)
        if factors.snapshot_id != DEV_SNAPSHOT_ID:
            raise ValueError(f"{cid}: snapshot_id {factors.snapshot_id} != {DEV_SNAPSHOT_ID}")
        if factors.mapping_version != snap_manifest["mapping_version"]:
            raise ValueError(f"{cid}: mapping_version mismatch")
        if tman.get("dataset_fingerprint") != dataset_manifest["dataset_fingerprint_sha256"]:
            raise ValueError(f"{cid}: dataset fingerprint mismatch")
        if tman["config"]["config_id"] != cid or not tman["config"]["implicitPrefs"]:
            raise ValueError(f"{cid}: unexpected training config")
        if tman["training_input"]["num_low_rating_rows_included"] != 0:
            raise ValueError(f"{cid}: implicit model must exclude low ratings")

        le = ledger_by_id[cid]
        rk = json.loads((Path(le["run_dir"]) / "ranking_metrics.json").read_text())
        artifacts_check[cid] = {
            "factors_dir": str(cdir),
            "factors_sha256": expected_sha,
            "run_id": le["run_id"],
            "run_dir": le["run_dir"],
            "rank": tman["config"]["rank"],
            "reg_param": tman["config"]["reg_param"],
            "alpha": tman["config"]["alpha"],
            "num_user_factors": int(factors.user_indices.size),
            "num_item_factors": int(factors.item_indices.size),
            "rule_b_ndcg_at_10": rk["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"],
            "train_git_revision": tman.get("git_revision"),
            "train_git_dirty": tman.get("git_dirty"),
            "integrity_ok": True,
        }

    return {
        "git_head_full": head,
        "git_head_short": short_head,
        "git_working_tree_clean": porcelain == "",
        "git_status_porcelain": porcelain,
        "code_fingerprints_verified": code_check,
        "snapshot_id": DEV_SNAPSHOT_ID,
        "mapping_version": snap_manifest["mapping_version"],
        "dataset_fingerprint": dataset_manifest["dataset_fingerprint_sha256"],
        "canonical_m2a_benchmark_id": CANONICAL_M2A_BENCHMARK_ID,
        "canonical_m2a_summary_run_id": summary_matches[0].name,
        "implicit_artifacts": artifacts_check,
    }


# --------------------------------------------------------------------------------------
# Experiment A: Personalization ablation (within-bin deterministic derangements)
# --------------------------------------------------------------------------------------
def deterministic_derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Return a deterministic uniform derangement of 0..n-1 (no index mapped to itself)."""
    if n < 2:
        raise ValueError(f"Derangement requires n >= 2, got {n}")
    if n == 2:
        return np.array([1, 0], dtype=np.int64)
    ident = np.arange(n, dtype=np.int64)
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == ident):
            return perm


def permute_user_factors_within_bins(
    factors: FactorArtifacts,
    cohort: CohortTargets,
    history: HistoryArtifacts,
    seed: int,
) -> Tuple[FactorArtifacts, Dict[str, Any]]:
    """Permute user factors among cohort users within their activity bins using derangements.

    Preserves canonical user identities, row ordering, non-cohort user factors, item factors,
    and the exact multiset of user factor vectors within each activity bin.
    """
    urow = factor_row_lookup(factors.user_indices, history.num_users)
    cu = np.asarray(cohort.user_indices, dtype=np.int64)
    if (cu < 0).any() or (urow[cu] < 0).any():
        raise ValueError("All cohort users must have a learned factor for within-bin permutation")
    if not np.array_equal(cohort.activity_bins, history.user_activity_bins[cu]):
        raise ValueError("Cohort activity_bins disagree with history user_activity_bins")

    new_u_mat = np.array(factors.user_factors, dtype=np.float32, copy=True)
    bin_stats: Dict[str, Any] = {}
    root_ss = np.random.SeedSequence(int(seed))
    child_seeds = root_ss.spawn(len(ACTIVITY_BINS))
    for b_name, child_ss in zip(ACTIVITY_BINS, child_seeds):
        rng = np.random.default_rng(child_ss)
        mask = cohort.activity_bins == b_name
        bin_users = cu[mask]
        m = int(bin_users.size)
        if m == 0:
            continue
        perm = deterministic_derangement(m, rng)
        src_rows = urow[bin_users[perm]]
        dst_rows = urow[bin_users]
        new_u_mat[dst_rows] = factors.user_factors[src_rows]
        # Verify zero self-index assignments
        assert not np.any(src_rows == dst_rows)
        bin_stats[b_name] = {"num_users": m, "derangement_verified": True}

    out = FactorArtifacts(
        snapshot_id=factors.snapshot_id,
        mapping_version=factors.mapping_version,
        user_indices=factors.user_indices.copy(),
        user_factors=new_u_mat,
        item_indices=factors.item_indices.copy(),
        item_factors=factors.item_factors.copy(),
    )
    return out, {"seed": int(seed), "bins": bin_stats}


def evaluate_rule_b_with_per_user(
    snapshot: EvaluationSnapshot,
    factors: FactorArtifacts,
    label: str,
    batch_size: int = 512,
) -> Dict[str, Any]:
    """Run exact full-catalog scoring on Rule B and return both aggregate metrics and per-user NDCG@10."""
    validated = validate_factors(factors, snapshot.history, snapshot.snapshot_id)
    recs = recommend_cohort(
        snapshot.history,
        snapshot.snapshot_id,
        snapshot.cohorts["rule_b"],
        validated,
        label,
        k=max(K_VALUES),
        batch_size=batch_size,
    )
    res = evaluate_ranking(snapshot, recs, k_values=K_VALUES)
    cohort, hits = _validate_recommendations(snapshot, recs, K_VALUES)
    rel = np.diff(cohort.target_indptr).astype(np.int64)
    per_user = _per_user_metrics(hits, rel, K_VALUES)
    if abs(float(per_user["ndcg_at_10"].mean()) - res["metrics"]["ndcg_at_10"]) > 1e-15:
        raise AssertionError("Per-user NDCG@10 mean disagrees with evaluate_ranking")
    return {
        "ranking_result": res,
        "per_user_ndcg_at_10": per_user["ndcg_at_10"],
        "per_user_precision_at_10": per_user["precision_at_10"],
        "per_user_recall_at_10": per_user["recall_at_10"],
        "top10_items": recs.items[:, :10].copy(),
        "stats": recs.stats,
    }


def summarize_paired_diffs(orig: np.ndarray, other: np.ndarray) -> Dict[str, Any]:
    diff = orig - other
    discordant = diff != 0.0
    any_hit = (orig > 0.0) | (other > 0.0)
    return {
        "n": int(diff.size),
        "mean_diff": float(diff.mean()),
        "std_diff": float(diff.std(ddof=0)),
        "median_diff": float(np.median(diff)),
        "p05_diff": float(np.quantile(diff, 0.05)),
        "p95_diff": float(np.quantile(diff, 0.95)),
        "min_diff": float(diff.min()),
        "max_diff": float(diff.max()),
        "frac_orig_better": float((diff > 0.0).mean()),
        "frac_tied": float((diff == 0.0).mean()),
        "frac_shuffled_better": float((diff < 0.0).mean()),
        "n_any_hit": int(any_hit.sum()),
        "n_discordant": int(discordant.sum()),
        "frac_orig_better_among_discordant": float((diff[discordant] > 0.0).mean()) if discordant.any() else None,
        "mean_orig_among_any_hit": float(orig[any_hit].mean()) if any_hit.any() else None,
        "mean_other_among_any_hit": float(other[any_hit].mean()) if any_hit.any() else None,
    }


def paired_bootstrap_ci(
    diff: np.ndarray, n_boot: int = 2000, seed: int = 20261204, chunk: int = 100
) -> Dict[str, Any]:
    """Deterministic paired-user bootstrap confidence interval over `diff`."""
    n = diff.size
    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(n_boot, dtype=np.float64)
    pos = 0
    while pos < n_boot:
        b = min(chunk, n_boot - pos)
        idx = rng.integers(0, n, size=(b, n))
        boot_means[pos : pos + b] = diff[idx].mean(axis=1)
        pos += b
    return {
        "n_users": int(n),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "observed_mean_diff": float(diff.mean()),
        "boot_mean": float(boot_means.mean()),
        "boot_se": float(boot_means.std(ddof=1)),
        "ci95_low": float(np.quantile(boot_means, 0.025)),
        "ci95_high": float(np.quantile(boot_means, 0.975)),
    }


def top10_overlap_stats(orig_top10: np.ndarray, shuf_top10: np.ndarray) -> Dict[str, Any]:
    """Measure per-user overlap between original Top-10 and shuffled Top-10 item lists."""
    n = orig_top10.shape[0]
    exact_pos_matches = (orig_top10 == shuf_top10).mean(axis=1)
    top1_same = (orig_top10[:, 0] == shuf_top10[:, 0]).mean()
    jaccards = np.empty(n, dtype=np.float64)
    inter_counts = np.empty(n, dtype=np.int32)
    # Fast vectorized intersection: compare (N, 10, 1) == (N, 1, 10) -> works in chunks of 10k!
    for s in range(0, n, 10_000):
        e = min(n, s + 10_000)
        eq = orig_top10[s:e, :, None] == shuf_top10[s:e, None, :]
        c = eq.any(axis=2).sum(axis=1)
        inter_counts[s:e] = c
        jaccards[s:e] = c / (20.0 - c)
    return {
        "top1_exact_match_rate": float(top1_same),
        "top10_positional_match_rate": float(exact_pos_matches.mean()),
        "mean_top10_shared_items": float(inter_counts.mean()),
        "median_top10_shared_items": float(np.median(inter_counts)),
        "mean_top10_jaccard": float(jaccards.mean()),
    }


# --------------------------------------------------------------------------------------
# Experiment B: Exact Spark ALS-WR implicit objective decomposition
# --------------------------------------------------------------------------------------
def norm_quantiles(arr: np.ndarray) -> Dict[str, float]:
    qs = [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0]
    lbls = ["min", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "max"]
    vals = np.quantile(arr, qs)
    out = {k: float(v) for k, v in zip(lbls, vals)}
    out["mean"] = float(arr.mean())
    out["std"] = float(arr.std(ddof=0))
    return out


def compute_objective_decomposition(
    factors: FactorArtifacts,
    pos_u: np.ndarray,
    pos_i: np.ndarray,
    pos_w: np.ndarray,
    num_users_history: int,
    num_items_history: int,
    reg_param: float,
    alpha: float,
    chunk: int = 200_000,
) -> Dict[str, Any]:
    """Compute exact float64 Spark ALS-WR implicit objective decomposition via Gram trick."""
    if not np.all(pos_w == 1.0):
        raise ValueError("Expected constant positive weight 1.0")
    u_idx = np.asarray(factors.user_indices, dtype=np.int64)
    i_idx = np.asarray(factors.item_indices, dtype=np.int64)
    nu = int(u_idx.size)
    ni = int(i_idx.size)

    urow = factor_row_lookup(u_idx, num_users_history)[np.asarray(pos_u, dtype=np.int64)]
    irow = factor_row_lookup(i_idx, num_items_history)[np.asarray(pos_i, dtype=np.int64)]
    if (urow < 0).any() or (irow < 0).any():
        raise ValueError("Positive training interaction lacks a factor")

    X = np.asarray(factors.user_factors, dtype=np.float64)
    Y = np.asarray(factors.item_factors, dtype=np.float64)

    n_u = np.bincount(urow, minlength=nu).astype(np.float64)
    n_i = np.bincount(irow, minlength=ni).astype(np.float64)
    if int(n_u.min()) < 1 or int(n_i.min()) < 1:
        raise ValueError("Factor matrix contains zero-degree user or item")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        x_sq = np.einsum("ij,ij->i", X, X)
        y_sq = np.einsum("ij,ij->i", Y, Y)
        w_u_norm_sq = float(np.dot(n_u, x_sq))
        w_i_norm_sq = float(np.dot(n_i, y_sq))
        l_reg_u = float(reg_param * w_u_norm_sq)
        l_reg_i = float(reg_param * w_i_norm_sq)
        l_reg = float(l_reg_u + l_reg_i)

        n_pos = int(urow.size)
        s_pos = np.empty(n_pos, dtype=np.float64)
        for s in range(0, n_pos, chunk):
            e = min(n_pos, s + chunk)
            s_pos[s:e] = np.einsum("ij,ij->i", X[urow[s:e]], Y[irow[s:e]])
        if not np.isfinite(s_pos).all():
            raise FloatingPointError("Non-finite positive-pair predictions in float64")

        pos_sq_err = float(np.sum((1.0 - s_pos) ** 2))
        pos_sq_sum = float(np.sum(s_pos ** 2))
        l_pos = float((1.0 + alpha) * pos_sq_err)

        gx = X.T @ X
        gy = Y.T @ Y
        all_sq_trace = float(np.trace(gx @ gy))
        all_sq_elem = float(np.sum(gx * gy))
        if not (np.isfinite(all_sq_trace) and np.isfinite(all_sq_elem)):
            raise FloatingPointError("Non-finite Gram trace in float64")
        l_unk = float(all_sq_trace - pos_sq_sum)
        l_tot = float(l_pos + l_unk + l_reg)

    warn_msgs = sorted({f"{w.category.__name__}: {w.message}" for w in caught})
    n_total_pairs = nu * ni
    n_unk = n_total_pairs - n_pos
    w_pos_agg = float((1.0 + alpha) * n_pos)
    w_unk_agg = float(n_unk)
    u_norms = np.sqrt(x_sq)
    v_norms = np.sqrt(y_sq)

    return {
        "num_factor_users": nu,
        "num_factor_items": ni,
        "num_positive_pairs": n_pos,
        "num_unknown_pairs": int(n_unk),
        "num_matrix_pairs": int(n_total_pairs),
        "density": float(n_pos / n_total_pairs),
        "L_positive": l_pos,
        "L_unknown": l_unk,
        "L_reg": l_reg,
        "L_reg_user": l_reg_u,
        "L_reg_item": l_reg_i,
        "L_total": l_tot,
        "frac_positive": float(l_pos / l_tot),
        "frac_unknown": float(l_unk / l_tot),
        "frac_reg": float(l_reg / l_tot),
        "frac_reg_user": float(l_reg_u / l_tot),
        "frac_reg_item": float(l_reg_i / l_tot),
        "unweighted_positive_mse": float(pos_sq_err / n_pos),
        "unknown_mean_sq_score": float(l_unk / n_unk),
        "positive_score_mean": float(s_pos.mean()),
        "positive_score_std": float(s_pos.std(ddof=0)),
        "weighted_user_norm_sq": w_u_norm_sq,
        "weighted_item_norm_sq": w_i_norm_sq,
        "weighted_total_norm_sq": float(w_u_norm_sq + w_i_norm_sq),
        "user_norm_quantiles": norm_quantiles(u_norms),
        "item_norm_quantiles": norm_quantiles(v_norms),
        "aggregate_positive_weight": w_pos_agg,
        "aggregate_unknown_weight": w_unk_agg,
        "weight_share_positive": float(w_pos_agg / (w_pos_agg + w_unk_agg)),
        "weight_share_unknown": float(w_unk_agg / (w_pos_agg + w_unk_agg)),
        "all_pairs_sq_sum_trace": all_sq_trace,
        "all_pairs_sq_sum_elem": all_sq_elem,
        "trace_vs_elem_abs_diff": float(abs(all_sq_trace - all_sq_elem)),
        "pos_sq_sum": pos_sq_sum,
        "cancellation_ratio_pos_over_all": float(pos_sq_sum / all_sq_trace) if all_sq_trace > 0 else 0.0,
        "all_values_finite": bool(np.isfinite([l_pos, l_unk, l_reg, l_tot]).all() and l_unk >= 0.0),
        "warning_count": len(caught),
        "warning_messages": warn_msgs,
    }


def dense_objective_reference(
    X: np.ndarray,
    Y: np.ndarray,
    pos_u_rows: np.ndarray,
    pos_i_rows: np.ndarray,
    reg_param: float,
    alpha: float,
) -> Dict[str, float]:
    """Brute-force dense float64 objective for verifying the Gram-matrix decomposition on small inputs."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    nu, ni = X.shape[0], Y.shape[0]
    S = X @ Y.T
    P_mask = np.zeros((nu, ni), dtype=bool)
    P_mask[pos_u_rows, pos_i_rows] = True
    l_pos = float((1.0 + alpha) * np.sum((1.0 - S[P_mask]) ** 2))
    l_unk = float(np.sum(S[~P_mask] ** 2))
    n_u = P_mask.sum(axis=1).astype(np.float64)
    n_i = P_mask.sum(axis=0).astype(np.float64)
    l_reg = float(reg_param * (np.sum(n_u * np.sum(X**2, axis=1)) + np.sum(n_i * np.sum(Y**2, axis=1))))
    return {
        "L_positive": l_pos,
        "L_unknown": l_unk,
        "L_reg": l_reg,
        "L_total": l_pos + l_unk + l_reg,
    }


# --------------------------------------------------------------------------------------
# Experiment C: Pair populations, popularity matching, score statistics, ANOVA
# --------------------------------------------------------------------------------------
def _composite_keys(u: np.ndarray, i: np.ndarray, num_items: int) -> np.ndarray:
    return np.asarray(u, dtype=np.int64) * np.int64(num_items) + np.asarray(i, dtype=np.int64)


def _membership_mask(
    u: np.ndarray, i: np.ndarray, sorted_keys: np.ndarray, num_items: int
) -> np.ndarray:
    if sorted_keys.size == 0 or u.size == 0:
        return np.zeros(u.size, dtype=bool)
    q = _composite_keys(u, i, num_items)
    pos = np.searchsorted(sorted_keys, q)
    ok = pos < sorted_keys.size
    out = np.zeros(u.size, dtype=bool)
    out[ok] = sorted_keys[pos[ok]] == q[ok]
    return out


def build_pair_populations(
    snapshot: EvaluationSnapshot,
    factor_backed_items: np.ndarray,
    m_per_d: int = 5,
    m_per_user: int = 5,
    seed_matched_d: int = 101,
    seed_uniform_rb: int = 102,
) -> Dict[str, Any]:
    """Construct separated pair populations A, B, C_matched_D, C_uniform, D, E on Rule B x factor-backed items."""
    h = snapshot.history
    n_items = h.num_items
    fb_items = np.sort(np.asarray(factor_backed_items, dtype=np.int32))
    fb_mask_global = np.zeros(n_items, dtype=bool)
    fb_mask_global[fb_items] = True
    n_fb = fb_items.size

    rb = snapshot.cohorts["rule_b"]
    rb_u = rb.user_indices.astype(np.int32)
    rb_mask_global = np.zeros(h.num_users, dtype=bool)
    rb_mask_global[rb_u] = True

    # Historical interactions (all ratings)
    hi = pq.read_table(h.history_interactions_path, columns=["user_idx", "item_idx", "rating"])
    hu = hi.column("user_idx").to_numpy().astype(np.int32)
    hi_i = hi.column("item_idx").to_numpy().astype(np.int32)
    hr = hi.column("rating").to_numpy().astype(np.float64)

    in_rb_h = rb_mask_global[hu]
    in_fb_h = fb_mask_global[hi_i]
    is_pos_h = hr >= POSITIVE_RATING_THRESHOLD

    mask_a_all = in_rb_h & is_pos_h
    mask_a_fb = mask_a_all & in_fb_h
    mask_b_all = in_rb_h & (~is_pos_h)
    mask_b_fb = mask_b_all & in_fb_h

    # Population D: Rule B relevant Validation targets
    d_counts = np.diff(rb.target_indptr)
    d_u_all = np.repeat(rb_u, d_counts).astype(np.int32)
    d_i_all = rb.target_item_indices.astype(np.int32)
    d_fb_mask = fb_mask_global[d_i_all]
    d_u = d_u_all[d_fb_mask]
    d_i = d_i_all[d_fb_mask]

    # Population E: warm low-rating Validation interactions (ratings 1..3) for Rule B users
    wu = snapshot.warm_rating_user_idx.astype(np.int32)
    wi = snapshot.warm_rating_item_idx.astype(np.int32)
    wr = snapshot.warm_rating_true.astype(np.float64)
    e_mask_all = rb_mask_global[wu] & (wr < POSITIVE_RATING_THRESHOLD)
    e_mask_fb = e_mask_all & fb_mask_global[wi]
    e_u = wu[e_mask_fb]
    e_i = wi[e_mask_fb]
    e_r = wr[e_mask_fb]

    # Sorted composite keys for fast membership checking
    d_all_keys = np.sort(_composite_keys(d_u_all, d_i_all, n_items))
    e_all_keys = np.sort(_composite_keys(wu[e_mask_all], wi[e_mask_all], n_items))
    val_warm_rb_keys = np.sort(
        _composite_keys(wu[rb_mask_global[wu]], wi[rb_mask_global[wu]], n_items)
    )

    # Helper: sample k unobserved historical factor-backed items per user in `anchor_users`
    def sample_unobserved_for_users(anchor_users: np.ndarray, m: int, seed: int) -> Dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        n_anc = anchor_users.size
        out_u = np.repeat(anchor_users.astype(np.int32), m)
        out_i = np.empty(n_anc * m, dtype=np.int32)
        for idx, u in enumerate(anchor_users.tolist()):
            seen = h.seen_indices[h.seen_indptr[u] : h.seen_indptr[u + 1]]
            chosen: List[int] = []
            while len(chosen) < m:
                draw = int(fb_items[int(rng.integers(0, n_fb))])
                if draw in chosen:
                    continue
                if seen.size:
                    pos = int(np.searchsorted(seen, draw))
                    if pos < seen.size and int(seen[pos]) == draw:
                        continue
                chosen.append(draw)
            out_i[idx * m : (idx + 1) * m] = chosen
        in_d = _membership_mask(out_u, out_i, d_all_keys, n_items)
        in_e = _membership_mask(out_u, out_i, e_all_keys, n_items)
        in_val = _membership_mask(out_u, out_i, val_warm_rb_keys, n_items)
        return {
            "user_idx": out_u,
            "item_idx": out_i,
            "in_val_pos_D": in_d,
            "in_val_low_E": in_e,
            "in_any_val_warm": in_val,
        }

    c_matched_d = sample_unobserved_for_users(d_u, m_per_d, seed_matched_d)
    c_uniform = sample_unobserved_for_users(rb_u, m_per_user, seed_uniform_rb)

    return {
        "counts": {
            "rule_b_users": int(rb_u.size),
            "factor_backed_items": int(n_fb),
            "total_catalog_items": int(n_items),
            "A_hist_pos_all": int(mask_a_all.sum()),
            "A_hist_pos_factor_backed": int(mask_a_fb.sum()),
            "A_excluded": int(mask_a_all.sum() - mask_a_fb.sum()),
            "B_hist_low_all": int(mask_b_all.sum()),
            "B_hist_low_factor_backed": int(mask_b_fb.sum()),
            "B_excluded": int(mask_b_all.sum() - mask_b_fb.sum()),
            "D_val_pos_all": int(d_u_all.size),
            "D_val_pos_factor_backed": int(d_u.size),
            "D_excluded": int(d_u_all.size - d_u.size),
            "E_val_low_all": int(e_mask_all.sum()),
            "E_val_low_factor_backed": int(e_u.size),
            "E_excluded": int(e_mask_all.sum() - e_u.size),
            "C_matched_D_total": int(c_matched_d["user_idx"].size),
            "C_matched_D_later_in_D": int(c_matched_d["in_val_pos_D"].sum()),
            "C_matched_D_later_in_E": int(c_matched_d["in_val_low_E"].sum()),
            "C_uniform_total": int(c_uniform["user_idx"].size),
            "C_uniform_later_in_D": int(c_uniform["in_val_pos_D"].sum()),
            "C_uniform_later_in_E": int(c_uniform["in_val_low_E"].sum()),
        },
        "A": {"user_idx": hu[mask_a_fb], "item_idx": hi_i[mask_a_fb], "rating": hr[mask_a_fb]},
        "B": {"user_idx": hu[mask_b_fb], "item_idx": hi_i[mask_b_fb], "rating": hr[mask_b_fb]},
        "C_matched_D": c_matched_d,
        "C_uniform": c_uniform,
        "D": {"user_idx": d_u, "item_idx": d_i},
        "E": {"user_idx": e_u, "item_idx": e_i, "rating": e_r},
    }


def build_popularity_matched_controls(
    snapshot: EvaluationSnapshot,
    factor_backed_items: np.ndarray,
    d_users: np.ndarray,
    d_items: np.ndarray,
    rel_tol: float = 0.10,
    seed: int = 103,
) -> Dict[str, Any]:
    """Within-user historical-popularity-matched unobserved non-validation controls for Population D.

    For each factor-backed target (u, i_pos) in D:
      - Forbidden items for u: S_u (all historical seen items) U all warm Validation items of u.
      - Primary pool: factor-backed items j != i_pos in the SAME pop_tier with
        |hist_pos_count(j) - hist_pos_count(i_pos)| <= floor(rel_tol * hist_pos_count(i_pos)).
      - Fallback if primary pool has no eligible item for u: nearest eligible factor-backed item
        in the same pop_tier minimizing |hist_pos_count(j) - hist_pos_count(i_pos)|.
    """
    h = snapshot.history
    ipop = pq.read_table(
        h.history_dir / "item_popularity.parquet",
        columns=["item_idx", "hist_pos_count", "recent_90d_pos_count"],
    ).to_pandas().sort_values("item_idx")
    hist_pos = ipop["hist_pos_count"].to_numpy(dtype=np.int64)
    recent_pos = ipop["recent_90d_pos_count"].to_numpy(dtype=np.int64)
    tier_ids = h.item_pop_tier_ids.astype(np.int8)

    fb_items = np.sort(np.asarray(factor_backed_items, dtype=np.int32))
    # Build per-tier sorted arrays by (hist_pos_count, item_idx)
    tier_data: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for t_id in range(len(POP_TIER_ORDER)):
        t_items = fb_items[tier_ids[fb_items] == t_id]
        t_counts = hist_pos[t_items]
        ord_ = np.lexsort((t_items, t_counts))
        tier_data[t_id] = (t_items[ord_], t_counts[ord_])

    # Precompute Validation warm items per user (CSR-like lookup via dict for Rule B users)
    wu = snapshot.warm_rating_user_idx.astype(np.int32)
    wi = snapshot.warm_rating_item_idx.astype(np.int32)
    rb_set = set(np.unique(d_users).tolist())
    val_by_u: Dict[int, np.ndarray] = {}
    in_rb_w = np.isin(wu, np.fromiter(rb_set, dtype=np.int32))
    wu_rb = wu[in_rb_w]
    wi_rb = wi[in_rb_w]
    w_ord = np.argsort(wu_rb, kind="stable")
    wu_s = wu_rb[w_ord]
    wi_s = wi_rb[w_ord]
    uniq_u, split_idx = np.unique(wu_s, return_index=True)
    for k_idx, u_val in enumerate(uniq_u.tolist()):
        end_idx = int(split_idx[k_idx + 1]) if k_idx + 1 < uniq_u.size else wu_s.size
        val_by_u[int(u_val)] = np.sort(wi_s[int(split_idx[k_idx]) : end_idx])

    rng = np.random.default_rng(int(seed))
    n = d_users.size
    ctrl_items = np.empty(n, dtype=np.int32)
    in_caliper = np.zeros(n, dtype=bool)
    pool_sizes = np.empty(n, dtype=np.int32)

    # Group D by user so forbidden set is built once per user
    d_ord = np.argsort(d_users, kind="stable")
    inv_ord = np.empty(n, dtype=np.int64)
    inv_ord[d_ord] = np.arange(n)

    du_s = d_users[d_ord]
    di_s = d_items[d_ord]
    ctrl_s = np.empty(n, dtype=np.int32)
    cal_s = np.zeros(n, dtype=bool)
    pool_s = np.empty(n, dtype=np.int32)

    u_uniq, u_starts = np.unique(du_s, return_index=True)
    for u_pos, u_val in enumerate(u_uniq.tolist()):
        u_end = int(u_starts[u_pos + 1]) if u_pos + 1 < u_uniq.size else n
        seen = h.seen_indices[h.seen_indptr[u_val] : h.seen_indptr[u_val + 1]]
        val_u = val_by_u.get(int(u_val))
        forb = np.union1d(seen, val_u) if val_u is not None else seen

        for idx in range(int(u_starts[u_pos]), u_end):
            tgt = int(di_s[idx])
            t_id = int(tier_ids[tgt])
            c_tgt = int(hist_pos[tgt])
            tol = int(np.floor(rel_tol * c_tgt))
            t_items, t_counts = tier_data[t_id]

            lo = int(np.searchsorted(t_counts, c_tgt - tol, side="left"))
            hi = int(np.searchsorted(t_counts, c_tgt + tol, side="right"))
            cand = t_items[lo:hi]
            # Exclude forbidden items (S_u U val_u U {tgt})
            forb_t = np.union1d(forb, np.array([tgt], dtype=np.int32))
            if cand.size:
                p = np.searchsorted(forb_t, cand)
                ok_p = p < forb_t.size
                bad = np.zeros(cand.size, dtype=bool)
                bad[ok_p] = forb_t[p[ok_p]] == cand[ok_p]
                elig = cand[~bad]
            else:
                elig = cand

            if elig.size > 0:
                cal_s[idx] = True
                pool_s[idx] = int(elig.size)
                ctrl_s[idx] = int(elig[int(rng.integers(0, elig.size))])
            else:
                # Fallback: nearest eligible item in the same tier
                p = np.searchsorted(forb_t, t_items)
                ok_p = p < forb_t.size
                bad = np.zeros(t_items.size, dtype=bool)
                bad[ok_p] = forb_t[p[ok_p]] == t_items[ok_p]
                elig_all = t_items[~bad]
                elig_cnt = t_counts[~bad]
                if elig_all.size == 0:
                    raise RuntimeError(f"No eligible same-tier fallback item for user {u_val}, tier {t_id}")
                dists = np.abs(elig_cnt - c_tgt)
                best_d = dists.min()
                best = elig_all[dists == best_d]
                cal_s[idx] = False
                pool_s[idx] = int(best.size)
                ctrl_s[idx] = int(best[int(rng.integers(0, best.size))])

    ctrl_items = ctrl_s[inv_ord]
    in_caliper = cal_s[inv_ord]
    pool_sizes = pool_s[inv_ord]

    c_tgt_arr = hist_pos[d_items]
    c_ctrl_arr = hist_pos[ctrl_items]
    r_tgt_arr = recent_pos[d_items]
    r_ctrl_arr = recent_pos[ctrl_items]

    return {
        "user_idx": d_users,
        "target_item_idx": d_items,
        "control_item_idx": ctrl_items,
        "in_caliper": in_caliper,
        "pool_sizes": pool_sizes,
        "target_hist_pos": c_tgt_arr,
        "control_hist_pos": c_ctrl_arr,
        "target_recent_pos": r_tgt_arr,
        "control_recent_pos": r_ctrl_arr,
        "matching_quality": {
            "num_pairs": int(n),
            "caliper_rel_tol": float(rel_tol),
            "caliper_matched_count": int(in_caliper.sum()),
            "caliper_matched_share": float(in_caliper.mean()),
            "fallback_nearest_count": int((~in_caliper).sum()),
            "exact_tier_match_rate": float(np.mean(tier_ids[d_items] == tier_ids[ctrl_items])),
            "exact_count_match_rate": float(np.mean(c_tgt_arr == c_ctrl_arr)),
            "target_hist_pos_mean": float(c_tgt_arr.mean()),
            "control_hist_pos_mean": float(c_ctrl_arr.mean()),
            "target_hist_pos_median": float(np.median(c_tgt_arr)),
            "control_hist_pos_median": float(np.median(c_ctrl_arr)),
            "mean_signed_hist_diff": float((c_tgt_arr - c_ctrl_arr).mean()),
            "mean_abs_hist_diff": float(np.abs(c_tgt_arr - c_ctrl_arr).mean()),
            "median_abs_hist_diff": float(np.median(np.abs(c_tgt_arr - c_ctrl_arr))),
            "p95_abs_hist_diff": float(np.quantile(np.abs(c_tgt_arr - c_ctrl_arr), 0.95)),
            "mean_rel_hist_diff": float((np.abs(c_tgt_arr - c_ctrl_arr) / c_tgt_arr).mean()),
            "median_rel_hist_diff": float(np.median(np.abs(c_tgt_arr - c_ctrl_arr) / c_tgt_arr)),
            "target_recent_pos_mean": float(r_tgt_arr.mean()),
            "control_recent_pos_mean": float(r_ctrl_arr.mean()),
            "target_recent_pos_median": float(np.median(r_tgt_arr)),
            "control_recent_pos_median": float(np.median(r_ctrl_arr)),
            "pool_size_min": int(pool_sizes.min()),
            "pool_size_median": float(np.median(pool_sizes)),
        },
    }


def score_summary_stats(scores: np.ndarray) -> Dict[str, Any]:
    if scores.size == 0:
        return {"n": 0}
    qs = [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0]
    lbls = ["min", "p01", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "max"]
    vals = np.quantile(scores, qs)
    out = {
        "n": int(scores.size),
        "mean": float(scores.mean()),
        "std": float(scores.std(ddof=0)),
        "frac_negative": float((scores < 0.0).mean()),
        "frac_gt_0_5": float((scores > 0.5).mean()),
    }
    for k, v in zip(lbls, vals):
        out[k] = float(v)
    return out


def roc_auc_from_scores(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney U / ROC AUC between two 1-D score arrays."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    n_pos, n_neg = pos.size, neg.size
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    comb = np.concatenate([pos, neg])
    ord_ = np.argsort(comb, kind="mergesort")
    sorted_vals = comb[ord_]
    # Compute average 1-based ranks for ties
    n_tot = comb.size
    ranks_sorted = np.empty(n_tot, dtype=np.float64)
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks_sorted[i:j] = avg_rank
        i = j
    ranks = np.empty(n_tot, dtype=np.float64)
    ranks[ord_] = ranks_sorted
    r_pos = ranks[:n_pos].sum()
    u_stat = r_pos - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (float(n_pos) * float(n_neg)))


def histogram_overlap_and_ks(
    a: np.ndarray, b: np.ndarray, n_bins: int = 200
) -> Dict[str, float]:
    """Histogram overlap coefficient OVL in [0, 1], KS distance, and Cohen's d."""
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    lo = float(min(a64.min(), b64.min()))
    hi = float(max(a64.max(), b64.max()))
    if hi <= lo:
        return {"ovl_hist": 1.0, "ks_stat": 0.0, "cohens_d": 0.0, "auc": 0.5}
    edges = np.linspace(lo, hi, n_bins + 1)
    ha, _ = np.histogram(a64, bins=edges)
    hb, _ = np.histogram(b64, bins=edges)
    pa = ha / ha.sum()
    pb = hb / hb.sum()
    ovl = float(np.minimum(pa, pb).sum())

    # Exact KS distance via merged sorted CDFs
    comb = np.sort(np.concatenate([a64, b64]))
    cdf_a = np.searchsorted(np.sort(a64), comb, side="right") / a64.size
    cdf_b = np.searchsorted(np.sort(b64), comb, side="right") / b64.size
    ks = float(np.max(np.abs(cdf_a - cdf_b)))

    pooled_var = 0.5 * (a64.var(ddof=0) + b64.var(ddof=0))
    cohens_d = float((a64.mean() - b64.mean()) / np.sqrt(pooled_var)) if pooled_var > 0 else 0.0
    return {
        "auc": roc_auc_from_scores(a64, b64),
        "ovl_hist": ovl,
        "ks_stat": ks,
        "cohens_d": cohens_d,
    }


def pearson_and_spearman(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)

    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        am = a - a.mean()
        bm = b - b.mean()
        den = np.sqrt(np.dot(am, am) * np.dot(bm, bm))
        return float(np.dot(am, bm) / den) if den > 0 else 0.0

    def _avg_ranks(a: np.ndarray) -> np.ndarray:
        ord_ = np.argsort(a, kind="mergesort")
        s = a[ord_]
        n = a.size
        rs = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and s[j] == s[i]:
                j += 1
            rs[i:j] = 0.5 * ((i + 1) + j)
            i = j
        out = np.empty(n, dtype=np.float64)
        out[ord_] = rs
        return out

    return {
        "pearson_r": _corr(x64, y64),
        "spearman_rho": _corr(_avg_ranks(x64), _avg_ranks(y64)),
    }


def two_way_anova_grid(
    factors_orig: FactorArtifacts,
    factors_shuf: FactorArtifacts,
    history: HistoryArtifacts,
    cohort_rule_b: CohortTargets,
    n_users: int = 2000,
    n_items: int = 2000,
    seed: int = 104,
) -> Dict[str, Any]:
    """Exact two-way ANOVA decomposition of scores on a balanced Rule B user x factor-backed item grid."""
    rng = np.random.default_rng(int(seed))
    rb_u = cohort_rule_b.user_indices
    fb_i = np.sort(factors_orig.item_indices)
    u_samp = np.sort(rng.choice(rb_u, size=min(n_users, rb_u.size), replace=False))
    i_samp = np.sort(rng.choice(fb_i, size=min(n_items, fb_i.size), replace=False))

    urow_o = factor_row_lookup(factors_orig.user_indices, history.num_users)[u_samp]
    urow_s = factor_row_lookup(factors_shuf.user_indices, history.num_users)[u_samp]
    irow = factor_row_lookup(factors_orig.item_indices, history.num_items)[i_samp]

    U_o = np.asarray(factors_orig.user_factors, dtype=np.float64)[urow_o]
    U_s = np.asarray(factors_shuf.user_factors, dtype=np.float64)[urow_s]
    V = np.asarray(factors_orig.item_factors, dtype=np.float64)[irow]

    S_o = U_o @ V.T
    S_s = U_s @ V.T

    def _decompose(S: np.ndarray) -> Dict[str, Any]:
        grand = float(S.mean())
        u_eff = S.mean(axis=1, keepdims=True) - grand
        i_eff = S.mean(axis=0, keepdims=True) - grand
        inter = S - grand - u_eff - i_eff
        ss_tot = float(np.sum((S - grand) ** 2))
        ss_u = float(S.shape[1] * np.sum(u_eff ** 2))
        ss_i = float(S.shape[0] * np.sum(i_eff ** 2))
        ss_int = float(np.sum(inter ** 2))
        add_err = abs(ss_tot - (ss_u + ss_i + ss_int)) / max(ss_tot, 1e-12)
        return {
            "grand_mean": grand,
            "total_var": float(ss_tot / S.size),
            "user_main_var": float(ss_u / S.size),
            "item_main_var": float(ss_i / S.size),
            "interaction_var": float(ss_int / S.size),
            "share_user_main": float(ss_u / ss_tot) if ss_tot > 0 else 0.0,
            "share_item_main": float(ss_i / ss_tot) if ss_tot > 0 else 0.0,
            "share_interaction": float(ss_int / ss_tot) if ss_tot > 0 else 0.0,
            "anova_identity_rel_err": float(add_err),
            "item_means": (grand + i_eff.ravel()),
        }

    dec_o = _decompose(S_o)
    dec_s = _decompose(S_s)

    ipop = pq.read_table(
        history.history_dir / "item_popularity.parquet",
        columns=["item_idx", "hist_pos_count", "recent_90d_pos_count"],
    ).to_pandas().sort_values("item_idx")
    h_cnt = ipop["hist_pos_count"].to_numpy(dtype=np.float64)[i_samp]
    r_cnt = ipop["recent_90d_pos_count"].to_numpy(dtype=np.float64)[i_samp]
    v_norm = np.linalg.norm(V, axis=1)

    item_m_o = dec_o.pop("item_means")
    item_m_s = dec_s.pop("item_means")

    return {
        "grid_shape": [int(u_samp.size), int(i_samp.size)],
        "seed": int(seed),
        "orig_anova": dec_o,
        "shuf_anova": dec_s,
        "orig_vs_shuf_entrywise_corr": pearson_and_spearman(S_o.ravel(), S_s.ravel()),
        "orig_vs_shuf_item_mean_corr": pearson_and_spearman(item_m_o, item_m_s),
        "item_mean_vs_hist_pos": pearson_and_spearman(item_m_o, h_cnt),
        "item_mean_vs_log_hist_pos": pearson_and_spearman(item_m_o, np.log1p(h_cnt)),
        "item_mean_vs_recent_pos": pearson_and_spearman(item_m_o, r_cnt),
        "item_mean_vs_item_norm": pearson_and_spearman(item_m_o, v_norm),
    }
