"""Supplemental read-only diagnostic checks on Validation (dev_train_to_val) artifacts."""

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


import numpy as np
import pyarrow.parquet as pq

M2A1_DIR = Path(__file__).resolve().parent
if str(M2A1_DIR) not in sys.path:
    sys.path.insert(0, str(M2A1_DIR))

from diag_lib import (  # noqa: E402
    BEST_IMPLICIT_CONFIG_ID,
    DEV_SNAPSHOT_ID,
    pearson_and_spearman,
    permute_user_factors_within_bins,
)
from src.evaluation.scoring import recommend_cohort, recommend_static_cohort, validate_factors  # noqa: E402
from src.evaluation.snapshots import POP_TIER_ORDER, load_evaluation_snapshot  # noqa: E402
from src.models.als_protocol import FAMILY_IMPLICIT, config_by_id, load_factors, read_training_arrays  # noqa: E402

REPO_ROOT = M2A1_DIR.parents[2]
RESULTS_DIR = M2A1_DIR / "results"


def _grad_residuals(
    X: np.ndarray,
    Y: np.ndarray,
    u_dense: np.ndarray,
    i_dense: np.ndarray,
    reg_param: float,
    alpha: float,
    num_users_tot: int,
    num_items_tot: int,
) -> dict[str, float]:
    """Evaluate exact 1/2 gradient norms of L_total at frozen (X, Y) without updating factors."""
    # Map pos pairs into factor row indices (exact match because factors cover all pos users/items)
    n_u = np.bincount(u_dense, minlength=X.shape[0]).astype(np.float64)
    n_i = np.bincount(i_dense, minlength=Y.shape[0]).astype(np.float64)

    gx = X.T @ X
    gy = Y.T @ Y
    rhs_u = np.zeros_like(X, dtype=np.float64)
    rhs_i = np.zeros_like(Y, dtype=np.float64)
    grad_u = X @ gy + (reg_param * n_u)[:, None] * X
    grad_i = Y @ gx + (reg_param * n_i)[:, None] * Y

    # Batched scatter-add over positive pairs
    chunk = 200_000
    for s in range(0, u_dense.size, chunk):
        e = min(s + chunk, u_dense.size)
        uu = u_dense[s:e]
        ii = i_dense[s:e]
        xu = X[uu]
        yi = Y[ii]
        dots = np.sum(xu * yi, axis=1)
        coeff_pos = alpha * dots - (1.0 + alpha)
        np.add.at(grad_u, uu, coeff_pos[:, None] * yi)
        np.add.at(grad_i, ii, coeff_pos[:, None] * xu)
        np.add.at(rhs_u, uu, (1.0 + alpha) * yi)
        np.add.at(rhs_i, ii, (1.0 + alpha) * xu)

    gn_u = float(np.linalg.norm(grad_u))
    gn_i = float(np.linalg.norm(grad_i))
    rn_u = float(np.linalg.norm(rhs_u))
    rn_i = float(np.linalg.norm(rhs_i))
    return {
        "rel_grad_user_fro": gn_u / rn_u if rn_u > 0 else 0.0,
        "rel_grad_item_fro": gn_i / rn_i if rn_i > 0 else 0.0,
        "grad_user_fro": gn_u,
        "grad_item_fro": gn_i,
        "rhs_user_fro": rn_u,
        "rhs_item_fro": rn_i,
    }


def main() -> None:
    prov = json.loads((RESULTS_DIR / "provenance.json").read_text())
    exp_b = json.loads((RESULTS_DIR / "experiment_b.json").read_text())
    pc = np.load(RESULTS_DIR / "plot_cache.npz")

    snap = load_evaluation_snapshot(REPO_ROOT / "data/processed/protocol_v1/snapshots" / DEV_SNAPSHOT_ID)
    h = snap.history
    rb = snap.cohorts["rule_b"]
    ipop = pq.read_table(h.history_dir / "item_popularity.parquet").to_pandas().sort_values("item_idx")
    hist_pos = ipop["hist_pos_count"].to_numpy(dtype=np.float64)
    recent_pos = ipop["recent_90d_pos_count"].to_numpy(dtype=np.float64)

    train_arr = read_training_arrays(h, FAMILY_IMPLICIT)
    pos_u = train_arr["user_idx"]
    pos_i = train_arr["item_idx"]

    # Map pos_u, pos_i to row positions (shared across all 8 implicit models)
    best_ai = prov["implicit_artifacts"][BEST_IMPLICIT_CONFIG_ID]
    best_fac = load_factors(Path(best_ai["factors_dir"]) / "factors.npz", best_ai["factors_sha256"])
    u_lookup = np.full(h.num_users, -1, dtype=np.int32)
    u_lookup[best_fac.user_indices] = np.arange(best_fac.user_indices.size, dtype=np.int32)
    i_lookup = np.full(h.num_items, -1, dtype=np.int32)
    i_lookup[best_fac.item_indices] = np.arange(best_fac.item_indices.size, dtype=np.int32)
    u_dense = u_lookup[pos_u]
    i_dense = i_lookup[pos_i]

    # 1. Check all 8 canonical ranking_metrics.json tier shares & recalls + spectrum + KKT gradient residuals
    model_diag = []
    for b_row in exp_b["configs"]:
        cid = b_row["config_id"]
        cfg = config_by_id(cid)
        ai = prov["implicit_artifacts"][cid]
        rk = json.loads((Path(ai["run_dir"]) / "ranking_metrics.json").read_text())
        tiers = rk["cohorts"]["rule_b"]["item_popularity_tiers"]["tiers"]
        fac = load_factors(Path(ai["factors_dir"]) / "factors.npz", ai["factors_sha256"])
        if not np.array_equal(fac.user_indices, best_fac.user_indices) or not np.array_equal(fac.item_indices, best_fac.item_indices):
            raise AssertionError(f"Index ordering mismatch for {cid}")
        X = fac.user_factors.astype(np.float64)
        Y = fac.item_factors.astype(np.float64)
        gy_eigs = np.linalg.eigvalsh(Y.T @ Y)
        gx_eigs = np.linalg.eigvalsh(X.T @ X)
        grads = _grad_residuals(X, Y, u_dense, i_dense, cfg.reg_param, cfg.alpha, h.num_users, h.num_items)
        model_diag.append(
            {
                "config_id": cid,
                "ndcg10": b_row["rule_b_ndcg_at_10"],
                "cov10": b_row["rule_b_cov_at_10"],
                "head_slot_share": tiers["head"]["recommended_slot_share"],
                "head_recall10": tiers["head"]["target_level_recall"],
                "mid_tail_slot_share": tiers["mid_tail"]["recommended_slot_share"],
                "mid_tail_recall10": tiers["mid_tail"]["target_level_recall"],
                "tail_slot_share": tiers["tail"]["recommended_slot_share"],
                "tail_recall10": tiers["tail"]["target_level_recall"],
                "YtY_trace": float(gy_eigs.sum()),
                "YtY_top1_eig": float(gy_eigs[-1]),
                "YtY_top1_share": float(gy_eigs[-1] / gy_eigs.sum()),
                "YtY_min_eig": float(gy_eigs[0]),
                "XtX_trace": float(gx_eigs.sum()),
                "XtX_top1_eig": float(gx_eigs[-1]),
                "XtX_top1_share": float(gx_eigs[-1] / gx_eigs.sum()),
                **grads,
            }
        )

    # 2. Within-tier correlations on best model (fb items)
    fb_items = pc["fb_item_ids"]
    fb_mean = pc["fb_item_mean_score"].astype(np.float64)
    fb_norms = pc["fb_item_norms"].astype(np.float64)
    fb_hp = pc["fb_item_hist_pos"].astype(np.float64)
    fb_rp = pc["fb_item_recent_pos"].astype(np.float64)
    fb_tier = pc["fb_item_tier"]

    within_tier_corr = {}
    for tid, tname in enumerate(POP_TIER_ORDER):
        m = fb_tier == tid
        within_tier_corr[tname] = {
            "n_items": int(m.sum()),
            "mean_score_vs_hist_pos": pearson_and_spearman(fb_mean[m], fb_hp[m]),
            "mean_score_vs_recent_pos": pearson_and_spearman(fb_mean[m], fb_rp[m]),
            "norm_vs_hist_pos": pearson_and_spearman(fb_norms[m], fb_hp[m]),
            "mean_score_vs_norm": pearson_and_spearman(fb_mean[m], fb_norms[m]),
        }

    # 3. Compare Top-10 recommendation lists of best ALS vs HistPop & RecentPop (per-user AND global)
    val = validate_factors(best_fac, h, snap.snapshot_id)
    top10_als = recommend_cohort(h, snap.snapshot_id, rb, val, model_name="tmp", k=10, batch_size=512).items
    als_counts = np.bincount(top10_als.ravel(), minlength=h.num_items)

    shuf_fac, _ = permute_user_factors_within_bins(best_fac, rb, h, seed=42)
    shuf_val = validate_factors(shuf_fac, h, snap.snapshot_id)
    top10_shuf = recommend_cohort(h, snap.snapshot_id, rb, shuf_val, model_name="tmp_shuf", k=10, batch_size=512).items
    shuf_counts = np.bincount(top10_shuf.ravel(), minlength=h.num_items)
    shuf_freq_order = np.argsort(-shuf_counts, kind="mergesort")

    # Per-user Top-10 overlap with Historical Popularity and Recent Popularity
    hp_recs = recommend_static_cohort(h, snap.snapshot_id, rb, h.hist_pop_order, "hp", k=10).items
    rp_recs = recommend_static_cohort(h, snap.snapshot_id, rb, h.recent_pop_order, "rp", k=10).items

    def _per_user_overlap(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
        shared = np.array([len(set(ra.tolist()) & set(rb_.tolist())) for ra, rb_ in zip(a, b)], dtype=np.float64)
        return {
            "mean_shared_in_10": float(shared.mean()),
            "median_shared_in_10": float(np.median(shared)),
            "frac_zero_shared": float((shared == 0).mean()),
            "frac_ge_3_shared": float((shared >= 3).mean()),
            "top1_match_rate": float((a[:, 0] == b[:, 0]).mean()),
        }

    hp_order = h.hist_pop_order
    rp_order = h.recent_pop_order
    als_global_order = fb_items[np.argsort(-fb_mean, kind="mergesort")]
    als_freq_order = np.argsort(-als_counts, kind="mergesort")

    top_overlaps = {
        "per_user_als_vs_hist_pop": _per_user_overlap(top10_als, hp_recs),
        "per_user_als_vs_recent_pop": _per_user_overlap(top10_als, rp_recs),
        "per_user_shuf42_vs_hist_pop": _per_user_overlap(top10_shuf, hp_recs),
        "per_user_shuf42_vs_recent_pop": _per_user_overlap(top10_shuf, rp_recs),
        "per_user_hist_pop_vs_recent_pop": _per_user_overlap(hp_recs, rp_recs),
    }
    for k in (10, 20, 50, 100):
        s_hp = set(hp_order[:k].tolist())
        s_rp = set(rp_order[:k].tolist())
        s_am = set(als_global_order[:k].tolist())
        s_af = set(als_freq_order[:k].tolist())
        top_overlaps[f"global_top{k}"] = {
            "hp_vs_rp": len(s_hp & s_rp),
            "hp_vs_als_mean": len(s_hp & s_am),
            "rp_vs_als_mean": len(s_rp & s_am),
            "hp_vs_als_freq": len(s_hp & s_af),
            "rp_vs_als_freq": len(s_rp & s_af),
            "als_mean_vs_als_freq": len(s_am & s_af),
            "als_top_k_slot_concentration": float(als_counts[als_freq_order[:k]].sum() / top10_als.size),
            "shuf_top_k_slot_concentration": float(shuf_counts[shuf_freq_order[:k]].sum() / top10_shuf.size),
        }

    # 4. Target popularity & recency profile in H vs Validation E
    val_tgt = rb.target_item_indices
    target_pop_profile = {
        "train_pos_hist_pos_median": float(np.median(hist_pos[pos_i])),
        "train_pos_recent_pos_median": float(np.median(recent_pos[pos_i])),
        "train_pos_frac_recent_eq_0": float((recent_pos[pos_i] == 0).mean()),
        "val_target_hist_pos_median": float(np.median(hist_pos[val_tgt])),
        "val_target_recent_pos_median": float(np.median(recent_pos[val_tgt])),
        "val_target_frac_recent_eq_0": float((recent_pos[val_tgt] == 0).mean()),
        "catalog_hist_vs_recent_corr": pearson_and_spearman(hist_pos, recent_pos),
        "head_hist_vs_recent_corr": pearson_and_spearman(
            hist_pos[h.item_pop_tier_ids == 0], recent_pos[h.item_pop_tier_ids == 0]
        ),
    }

    # 5. Subnormal check
    subnormal_check = {
        "user_min_abs_nonzero": float(np.abs(best_fac.user_factors[best_fac.user_factors != 0]).min()),
        "item_min_abs_nonzero": float(np.abs(best_fac.item_factors[best_fac.item_factors != 0]).min()),
        "user_frac_abs_lt_1e-12": float((np.abs(best_fac.user_factors) < 1e-12).mean()),
        "item_frac_abs_lt_1e-12": float((np.abs(best_fac.item_factors) < 1e-12).mean()),
        "zero_norm_users": int((np.linalg.norm(best_fac.user_factors, axis=1) == 0).sum()),
        "zero_norm_items": int((np.linalg.norm(best_fac.item_factors, axis=1) == 0).sum()),
    }

    out = {
        "all_8_models_tier_spectrum_and_grad": model_diag,
        "within_tier_corr_best": within_tier_corr,
        "top_list_overlaps": top_overlaps,
        "target_popularity_profile": target_pop_profile,
        "subnormal_check": subnormal_check,
    }
    _refuse_overwrite((RESULTS_DIR / "supplemental_checks.json"), kind="file")
    (RESULTS_DIR / "supplemental_checks.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
