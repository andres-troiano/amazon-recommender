"""M2a.2 compact diagnostic summary built on the M2a.1 definitions (experiments/electronics/m2a_1/diag_lib.py).

Read-only over dev_train_to_val and exported factors; nothing here trains, writes to canonical
artifact directories, or touches Final/Test.
"""

from __future__ import annotations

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


from typing import Any, Dict, List, Optional

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
M2A1_DIR = REPO / "experiments/electronics/m2a_1"
for p in (str(REPO), str(M2A1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from diag_lib import (  # noqa: E402
    BEST_IMPLICIT_CONFIG_ID,
    CANONICAL_M2A_BENCHMARK_ID,
    DEV_SNAPSHOT_ID,
    build_pair_populations,
    build_popularity_matched_controls,
    compute_objective_decomposition,
    histogram_overlap_and_ks,
    pearson_and_spearman,
    roc_auc_from_scores,
    score_summary_stats,
)
from supplemental_checks import _grad_residuals  # noqa: E402

from src.evaluation.scoring import FactorArtifacts, score_pairs, validate_factors  # noqa: E402
from src.evaluation.snapshots import ACTIVITY_BINS, POP_TIER_ORDER, EvaluationSnapshot  # noqa: E402
from src.models.als_protocol import FACTORS_FILE, TRAIN_MANIFEST_FILE, factor_row_lookup, load_factors, read_training_arrays  # noqa: E402

RUNS_ROOT = REPO / "artifacts/protocol_v1/runs" / DEV_SNAPSHOT_ID
FACTORS_ROOT = REPO / "artifacts/protocol_v1/factors" / DEV_SNAPSHOT_ID
RANDOM_REFERENCE_NDCG10 = 0.000075735237  # canonical Random run (M2a.1 §2.3)
ORIGINAL_BEST_NDCG10 = 0.012813747025


def find_run(benchmark_id: str, config_id: str) -> Optional[Path]:
    """The evaluation run directory of a configuration within a benchmark id (None if not evaluated)."""
    for fam in ("als_implicit",):
        for p in sorted((RUNS_ROOT / fam).glob("*/run_manifest.json")):
            m = json.loads(p.read_text())
            if m.get("benchmark_id") == benchmark_id and m.get("model_config", {}).get("config_id") == config_id:
                return p.parent
    return None


def load_config(benchmark_id: str, config_id: str) -> Dict[str, Any]:
    """Training manifest, factors (sha-verified) and ranking metrics of one configuration."""
    fdir = FACTORS_ROOT / benchmark_id / config_id
    tm = json.loads((fdir / TRAIN_MANIFEST_FILE).read_text())
    out: Dict[str, Any] = {"config_id": config_id, "benchmark_id": benchmark_id, "factors_dir": fdir, "train_manifest": tm}
    if tm.get("status") != "ok":
        return out
    out["factors"] = load_factors(fdir / FACTORS_FILE, tm["artifact"]["factors_sha256"])
    rd = find_run(benchmark_id, config_id)
    out["run_dir"] = rd
    if rd is not None:
        out["ranking"] = json.loads((rd / "ranking_metrics.json").read_text())
        out["run_manifest"] = json.loads((rd / "run_manifest.json").read_text())
        out["run_extra"] = json.loads((rd / "extra.json").read_text())
    return out


def load_original() -> Dict[str, Any]:
    return load_config(CANONICAL_M2A_BENCHMARK_ID, BEST_IMPLICIT_CONFIG_ID)


class DiagContext:
    """Fixed M2a.1 pair populations and popularity-matched controls (built once, deterministic seeds)."""

    def __init__(self, snap: EvaluationSnapshot, original_factors: FactorArtifacts):
        self.snap = snap
        self.h = snap.history
        self.fb_items = np.sort(np.asarray(original_factors.item_indices))
        self.pops = build_pair_populations(snap, self.fb_items, m_per_d=5, m_per_user=5, seed_matched_d=101, seed_uniform_rb=102)
        self.pop_match = build_popularity_matched_controls(
            snap, self.fb_items, self.pops["D"]["user_idx"], self.pops["D"]["item_idx"], rel_tol=0.10, seed=103
        )
        ipop = pq.read_table(
            self.h.history_dir / "item_popularity.parquet", columns=["item_idx", "hist_pos_count", "recent_90d_pos_count"]
        ).to_pandas().sort_values("item_idx")
        self.hist_pos = ipop["hist_pos_count"].to_numpy(dtype=np.float64)
        self.recent_pos = ipop["recent_90d_pos_count"].to_numpy(dtype=np.float64)
        self.train = read_training_arrays(self.h, "als_implicit")


def tie_check(snap: EvaluationSnapshot, factors: FactorArtifacts, n_users: int = 1000, seed: int = 42) -> Dict[str, Any]:
    """Share of seeded Rule B users whose float32 scores at the Top-10 boundary are exactly equal (rank 10 vs 11)."""
    h = snap.history
    val = validate_factors(factors, h, snap.snapshot_id)
    rb = snap.cohorts["rule_b"]
    rng = np.random.default_rng(seed)
    users = np.sort(rng.choice(rb.user_indices, size=min(n_users, rb.user_indices.size), replace=False))
    n_tie = 0
    distinct_ratio = []
    top_gap = []
    for s in range(0, users.size, 250):
        u = users[s : s + 250]
        scores = val.user_factors[val.user_factor_row[u]] @ val.item_factors_t  # float32 (b, n_fb)
        for r, uu in enumerate(u.tolist()):
            seen = h.seen_indices[h.seen_indptr[uu] : h.seen_indptr[uu + 1]]
            cols = val.item_to_col[seen]
            scores[r, cols[cols >= 0]] = -np.inf
            row = scores[r]
            top = np.partition(row, -11)[-11:]
            top.sort()
            if top[-10] == top[-11]:
                n_tie += 1
            top_gap.append(float(top[-10] - top[-11]))
            finite = row[np.isfinite(row)]
            distinct_ratio.append(np.unique(finite).size / finite.size)
    return {
        "num_users": int(users.size),
        "top10_boundary_tie_users": int(n_tie),
        "top10_boundary_tie_share": float(n_tie / users.size),
        "mean_distinct_score_ratio_full_catalog": float(np.mean(distinct_ratio)),
        "median_gap_rank10_vs_rank11": float(np.median(top_gap)),
    }


def degeneracy_flags(decomp: Dict[str, Any], sD: np.ndarray, sCm: np.ndarray, ties: Dict[str, Any]) -> Dict[str, Any]:
    pooled_std = float(np.concatenate([sD, sCm]).std())
    f = {
        "D1_collapsed_norms": bool(decomp["user_norm_quantiles"]["max"] < 0.05 or decomp["item_norm_quantiles"]["max"] < 0.05),
        "D2_positives_not_fitted": bool(decomp["positive_score_mean"] < 0.02),
        "D3_effectively_constant_scores": bool(pooled_std < 1e-5),
        "D4_excessive_ties": bool(ties["top10_boundary_tie_share"] > 0.01),
    }
    return {
        **f,
        "pooled_score_std_D_and_Cm": pooled_std,
        "max_user_norm": decomp["user_norm_quantiles"]["max"],
        "max_item_norm": decomp["item_norm_quantiles"]["max"],
        "positive_score_mean": decomp["positive_score_mean"],
        "top10_boundary_tie_share": ties["top10_boundary_tie_share"],
        "degenerate": bool(any(f.values())),
    }


def diagnose(ctx: DiagContext, factors: FactorArtifacts, reg_param: float, alpha: float) -> Dict[str, Any]:
    """Compact M2a.1 diagnostic summary for one exported implicit-ALS configuration (float64 where specified)."""
    snap, h, pops, pm = ctx.snap, ctx.h, ctx.pops, ctx.pop_match
    if not np.array_equal(np.sort(np.asarray(factors.item_indices)), ctx.fb_items):
        raise AssertionError("Factor-backed items differ from the original models'; diagnostic populations would not be comparable")
    val = validate_factors(factors, h, snap.snapshot_id)

    # --- objective decomposition + stationarity (user side, item side) -------------------------------
    dec = compute_objective_decomposition(
        factors, ctx.train["user_idx"], ctx.train["item_idx"], ctx.train["value"], h.num_users, h.num_items, reg_param, alpha
    )
    urow = factor_row_lookup(factors.user_indices, h.num_users)
    irow = factor_row_lookup(factors.item_indices, h.num_items)
    X = np.asarray(factors.user_factors, dtype=np.float64)
    Y = np.asarray(factors.item_factors, dtype=np.float64)
    resid = _grad_residuals(X, Y, urow[ctx.train["user_idx"]], irow[ctx.train["item_idx"]], reg_param, alpha, h.num_users, h.num_items)
    gx_eigs = np.linalg.eigvalsh(X.T @ X)
    gy_eigs = np.linalg.eigvalsh(Y.T @ Y)

    # --- sampled-pair score populations (fixed M2a.1 pairs) --------------------------------------------
    s = {
        "A": score_pairs(val, pops["A"]["user_idx"], pops["A"]["item_idx"]),
        "B": score_pairs(val, pops["B"]["user_idx"], pops["B"]["item_idx"]),
        "Cm": score_pairs(val, pops["C_matched_D"]["user_idx"], pops["C_matched_D"]["item_idx"]),
        "D": score_pairs(val, pops["D"]["user_idx"], pops["D"]["item_idx"]),
        "E": score_pairs(val, pops["E"]["user_idx"], pops["E"]["item_idx"]),
        "Pm": score_pairs(val, pm["user_idx"], pm["control_item_idx"]),
    }
    for k, v in s.items():
        if not np.isfinite(v).all():
            raise FloatingPointError(f"Non-finite scores in population {k}")
    auc_train = roc_auc_from_scores(s["A"], s["Cm"])
    auc_val = roc_auc_from_scores(s["D"], s["Cm"])
    win_pm = float(((s["D"] > s["Pm"]).astype(np.float64) + 0.5 * (s["D"] == s["Pm"])).mean())

    rb = snap.cohorts["rule_b"]
    rb_rows = urow[rb.user_indices]
    mean_u = factors.user_factors[rb_rows].astype(np.float64).mean(axis=0)
    fb_ord = np.sort(factors.item_indices)
    item_mean = val.item_factors.astype(np.float64) @ mean_u
    v_norm = np.linalg.norm(val.item_factors.astype(np.float64), axis=1)
    assoc = {
        "item_mean_score_vs_hist_pos": pearson_and_spearman(item_mean, ctx.hist_pos[fb_ord]),
        "item_mean_score_vs_recent_90d_pos": pearson_and_spearman(item_mean, ctx.recent_pos[fb_ord]),
        "item_norm_vs_hist_pos": pearson_and_spearman(v_norm, ctx.hist_pos[fb_ord]),
        "item_mean_score_vs_item_norm": pearson_and_spearman(item_mean, v_norm),
    }
    ties = tie_check(snap, factors)
    pooled_auc_pm = roc_auc_from_scores(s["D"], s["Pm"])
    out = {
        "objective": {k: dec[k] for k in (
            "L_positive", "L_unknown", "L_reg", "L_reg_user", "L_reg_item", "L_total", "frac_positive", "frac_unknown", "frac_reg",
            "frac_reg_user", "frac_reg_item", "unweighted_positive_mse", "unknown_mean_sq_score", "positive_score_mean",
            "positive_score_std", "weighted_user_norm_sq", "weighted_item_norm_sq", "weight_share_positive", "all_values_finite",
            "trace_vs_elem_abs_diff", "cancellation_ratio_pos_over_all", "warning_count")},
        "factor_norms": {"user": dec["user_norm_quantiles"], "item": dec["item_norm_quantiles"],
                         "XtX_trace": float(gx_eigs.sum()), "YtY_trace": float(gy_eigs.sum()),
                         "XtX_top1_eig": float(gx_eigs[-1]), "YtY_top1_eig": float(gy_eigs[-1]),
                         "weighted_user_over_item_norm_sq": dec["weighted_user_norm_sq"] / dec["weighted_item_norm_sq"],
                         "mean_user_norm_over_mean_item_norm": dec["user_norm_quantiles"]["mean"] / dec["item_norm_quantiles"]["mean"]},
        "stationarity": resid,
        "scores": {k: score_summary_stats(v) for k, v in s.items()},
        "auc": {
            "train_pos_vs_unobserved_A_vs_Cm": auc_train,
            "val_pos_vs_unobserved_D_vs_Cm": auc_val,
            "auc_drop_train_to_val": auc_train - auc_val,
            "val_pos_vs_val_low_D_vs_E": roc_auc_from_scores(s["D"], s["E"]),
            "train_pos_vs_hist_low_A_vs_B": roc_auc_from_scores(s["A"], s["B"]),
            "val_pos_vs_popmatched_pair_auc_D_vs_Pm_(not_the_win_rate)": pooled_auc_pm,
        },
        "within_user_popmatched_win_rate_D_over_Pm": win_pm,
        "popularity_associations": assoc,
        "ties": ties,
        "degeneracy": degeneracy_flags(dec, s["D"], s["Cm"], ties),
    }
    return out


def ranking_summary(ranking: Dict[str, Any]) -> Dict[str, Any]:
    """Compact ranking block from a run's ranking_metrics.json (full precision)."""
    out: Dict[str, Any] = {}
    for coh in ("rule_b", "rule_a"):
        c = ranking["cohorts"][coh]
        out[coh] = {
            "metrics": c["metrics"],
            "fallback": c["fallback"],
            "factor_coverage": c["factor_coverage"],
            "activity_segments_ndcg10": {b: c["user_activity_segments"][b]["metrics"]["ndcg_at_10"] for b in ACTIVITY_BINS},
            "activity_segments_users": {b: c["user_activity_segments"][b]["num_users"] for b in ACTIVITY_BINS},
            "tiers": c["item_popularity_tiers"]["tiers"],
        }
    out["lift_vs_baselines"] = ranking["lift_vs_baselines"]
    return out
