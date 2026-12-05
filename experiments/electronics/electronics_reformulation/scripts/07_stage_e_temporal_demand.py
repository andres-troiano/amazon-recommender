#!/usr/bin/env python3
"""Stage E: Global temporal item demand diagnostics (aggregate volume + exact item ranking)."""

from __future__ import annotations

import json
import sys
import time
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

from typing import Any, Dict

import numpy as np
import pyarrow.parquet as pq

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from lib import (
    DECL_DIR,
    DEV_SNAPSHOT_DIR,
    RESULTS_DIR,
    SPLITS_DIR,
    guard_blocked_count,
    install_read_guard,
    paired_bootstrap_ci,
    peak_rss_bytes,
    write_json,
)
from src.evaluation.baselines import recommend_popularity_cohort
from src.evaluation.metrics import _per_user_metrics, _validate_recommendations, evaluate_ranking
from src.evaluation.scoring import Recommendations, recommend_static_cohort, select_cohort
from src.evaluation.snapshots import POP_TIER_ORDER, EvaluationSnapshot, load_evaluation_snapshot


def _per_user_ndcg10(snapshot: EvaluationSnapshot, recs: Recommendations) -> np.ndarray:
    cohort, hits = _validate_recommendations(snapshot, recs, (10,))
    rel = np.diff(cohort.target_indptr).astype(np.int64)
    return _per_user_metrics(hits, rel, (10,))["ndcg_at_10"]


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    # Average-rank Spearman via numpy argsort+rank
    def _rankdata(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        sa = a[order]
        n = a.size
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and sa[j] == sa[i]:
                j += 1
            avg_r = 0.5 * (i + j - 1) + 1.0
            ranks[order[i:j]] = avg_r
            i = j
        return ranks

    rx = _rankdata(x)
    ry = _rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / denom) if denom > 0 else 0.0


def _aggregate_volume_eval(
    score: np.ndarray,
    item_order: np.ndarray,
    val_vol_all: np.ndarray,
    val_vol_rule_b: np.ndarray,
    tier_ids: np.ndarray,
    recent90: np.ndarray,
) -> Dict[str, Any]:
    n_items = score.size
    zero_mask = score == 0.0
    pos_mask = score > 0.0

    def _corr_block(y: np.ndarray) -> Dict[str, Any]:
        pearson = float(np.corrcoef(score, y)[0, 1])
        log_pearson = float(np.corrcoef(np.log1p(score), np.log1p(y))[0, 1])
        spearman = _spearman_corr(score, y)
        y_tot = float(y.sum())
        capture = {
            f"top_{k}_volume_share": float(y[item_order[:k]].sum() / y_tot) if y_tot > 0 else None
            for k in (10, 50, 100, 500, 1000)
        }
        zero_score_vol_share = float(y[zero_mask].sum() / y_tot) if y_tot > 0 else None
        return {
            "pearson": pearson,
            "log1p_pearson": log_pearson,
            "spearman": spearman,
            **capture,
            "zero_score_volume_share": zero_score_vol_share,
            "nonzero_score_volume_share": 1.0 - zero_score_vol_share if zero_score_vol_share is not None else None,
        }

    # Breakdown by item popularity tier & by recent_90d activity
    by_tier = {}
    for tid, tname in enumerate(POP_TIER_ORDER):
        m = tier_ids == tid
        by_tier[tname] = {
            "num_items": int(m.sum()),
            "nonzero_score_items": int((m & pos_mask).sum()),
            "nonzero_score_share": float((m & pos_mask).sum() / m.sum()),
            "mean_score": float(score[m].mean()),
            "mean_val_pos_all": float(val_vol_all[m].mean()),
            "pearson_val_all": float(np.corrcoef(score[m], val_vol_all[m])[0, 1]),
            "log1p_pearson_val_all": float(np.corrcoef(np.log1p(score[m]), np.log1p(val_vol_all[m]))[0, 1]),
        }

    activity_groups = {
        "d90_eq_0": recent90 == 0,
        "d90_1_to_4": (recent90 >= 1) & (recent90 <= 4),
        "d90_ge_5": recent90 >= 5,
    }
    by_d90 = {}
    for gname, m in activity_groups.items():
        by_d90[gname] = {
            "num_items": int(m.sum()),
            "nonzero_score_items": int((m & pos_mask).sum()),
            "val_pos_all_sum": int(val_vol_all[m].sum()),
            "mean_val_pos_all": float(val_vol_all[m].mean()),
            "pearson_val_all": float(np.corrcoef(score[m], val_vol_all[m])[0, 1]) if score[m].std() > 0 else None,
            "log1p_pearson_val_all": float(np.corrcoef(np.log1p(score[m]), np.log1p(val_vol_all[m]))[0, 1]) if score[m].std() > 0 else None,
        }

    return {
        "coverage": {
            "catalog_size": int(n_items),
            "nonzero_score_items": int(pos_mask.sum()),
            "nonzero_score_share": float(pos_mask.mean()),
            "zero_score_items": int(zero_mask.sum()),
            "zero_score_share": float(zero_mask.mean()),
            "score_sum": float(score.sum()),
            "score_max": float(score.max()),
        },
        "vs_val_pos_all_users": _corr_block(val_vol_all),
        "vs_val_pos_rule_b_targets": _corr_block(val_vol_rule_b),
        "by_item_pop_tier": by_tier,
        "by_recent90_activity": by_d90,
    }


def main() -> None:
    t0 = time.perf_counter()
    install_read_guard()

    decl = json.loads((DECL_DIR / "stages_bcde_declaration.json").read_text())
    snapshot = load_evaluation_snapshot(DEV_SNAPSHOT_DIR)
    hist = snapshot.history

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
    item_idx_arr = np.arange(hist.num_items, dtype=np.int32)

    # Load Train positives strictly < cutoff to compute recent_30d_pos and exp_decay_hl30d_pos
    pos_df = pq.read_table(
        hist.history_positives_path, columns=["item_idx", "unix_timestamp"]
    ).to_pandas()
    pos_i = pos_df["item_idx"].to_numpy(dtype=np.int32)
    pos_t = pos_df["unix_timestamp"].to_numpy(dtype=np.int64)
    if int(pos_t.max()) >= hist.cutoff_unix:
        raise RuntimeError("Train timestamp >= cutoff")

    # 1. recent_30d_pos: [cutoff - 30*86400, cutoff)
    cut30 = hist.cutoff_unix - 30 * 86400
    in_30d = (pos_t >= cut30) & (pos_t < hist.cutoff_unix)
    recent_30d = np.bincount(pos_i[in_30d], minlength=hist.num_items).astype(np.float64)

    # 2. exp_decay_hl30d_pos: sum 2^(-(cutoff - t) / (30 * 86400))
    age_days = (hist.cutoff_unix - pos_t).astype(np.float64) / 86400.0
    w_hl30 = np.power(2.0, -age_days / 30.0)
    exp_hl30 = np.bincount(pos_i, weights=w_hl30, minlength=hist.num_items).astype(np.float64)

    # Exact Validation positive review counts per historical catalog item
    val_df = pq.read_table(
        SPLITS_DIR / "val.parquet", columns=["item_id", "rating", "unix_timestamp"]
    ).to_pandas()
    if int(val_df["unix_timestamp"].min()) < hist.cutoff_unix:
        raise RuntimeError("Validation timestamp < cutoff")
    val_pos_df = val_df[val_df["rating"] >= 4.0]
    item_to_idx = {iid: idx for idx, iid in enumerate(hist.item_ids.tolist())}
    mapped_idx = val_pos_df["item_id"].astype(str).map(item_to_idx).dropna().to_numpy(dtype=np.int32)
    val_vol_all = np.bincount(mapped_idx, minlength=hist.num_items).astype(np.int64)

    # Also Rule B target item counts
    rule_b = snapshot.cohorts["rule_b"]
    rule_a = snapshot.cohorts["rule_a"]
    cold_u = snapshot.cohorts["cold_users"]
    val_vol_rule_b = np.bincount(rule_b.target_item_indices, minlength=hist.num_items).astype(np.int64)

    # Deterministic item orders: (-score, -hist_pos_count, item_idx)
    def _make_order(scores: np.ndarray) -> np.ndarray:
        return np.lexsort((item_idx_arr, -hist_pos, -scores)).astype(np.int32)

    orders = {
        "historical_popularity": hist.hist_pop_order,
        "recent_90d_pos": _make_order(recent_90d),
        "recent_30d_pos": _make_order(recent_30d),
        "exp_decay_hl30d_pos": _make_order(exp_hl30),
    }
    if not np.array_equal(orders["recent_90d_pos"], hist.recent_pop_order):
        raise RuntimeError("recent_90d_pos tie-breaking order mismatch with HistoryArtifacts.recent_pop_order")

    scores_map = {
        "historical_popularity": hist_pos.astype(np.float64),
        "recent_90d_pos": recent_90d,
        "recent_30d_pos": recent_30d,
        "exp_decay_hl30d_pos": exp_hl30,
    }

    # Exact item-level ranking evaluation across Rule B, Rule A, cold_users
    ref_rec_a = recommend_popularity_cohort(hist, snapshot.snapshot_id, rule_a, "recent_popularity", k=20)
    ref_rec_b = select_cohort(ref_rec_a, rule_b)
    ref_rec_c = recommend_popularity_cohort(hist, snapshot.snapshot_id, cold_u, "recent_popularity", k=20)
    ref_ndcg10_b = _per_user_ndcg10(snapshot, ref_rec_b)
    ref_ndcg10_a = _per_user_ndcg10(snapshot, ref_rec_a)
    ref_ndcg10_c = _per_user_ndcg10(snapshot, ref_rec_c)

    boot_cfg = decl["stage_e"]["bootstrap"]
    n_boot = int(boot_cfg["n_replicates"])
    boot_seed = int(boot_cfg["seed"])

    estimators_out: Dict[str, Any] = {}
    for idx_e, eid in enumerate(("historical_popularity", "recent_90d_pos", "recent_30d_pos", "exp_decay_hl30d_pos")):
        ord_i = orders[eid]
        sc_i = scores_map[eid]
        agg = _aggregate_volume_eval(
            sc_i, ord_i, val_vol_all.astype(np.float64), val_vol_rule_b.astype(np.float64), hist.item_pop_tier_ids, recent_90d
        )
        recs_a = recommend_static_cohort(hist, snapshot.snapshot_id, rule_a, ord_i, eid, k=20)
        recs_b = select_cohort(recs_a, rule_b)
        recs_c = recommend_static_cohort(hist, snapshot.snapshot_id, cold_u, ord_i, eid, k=20)

        ev_a = evaluate_ranking(snapshot, recs_a)
        ev_b = evaluate_ranking(snapshot, recs_b)
        ev_c = evaluate_ranking(snapshot, recs_c)

        ndcg10_b = _per_user_ndcg10(snapshot, recs_b)
        ndcg10_a = _per_user_ndcg10(snapshot, recs_a)
        ndcg10_c = _per_user_ndcg10(snapshot, recs_c)

        # Activity-bin paired diffs vs recent_90d_pos
        act_diff_b = {}
        for b in sorted(set(rule_b.activity_bins.tolist())):
            m = rule_b.activity_bins == b
            d = ndcg10_b[m] - ref_ndcg10_b[m]
            act_diff_b[b] = {
                "num_users": int(m.sum()),
                "estimator_ndcg10": float(ndcg10_b[m].mean()),
                "recent90_ndcg10": float(ref_ndcg10_b[m].mean()),
                "mean_diff": float(d.mean()),
                "se_diff": float(d.std(ddof=1) / np.sqrt(m.sum())),
            }

        estimators_out[eid] = {
            "aggregate_volume": agg,
            "ranking": {"rule_b": ev_b, "rule_a": ev_a, "cold_users": ev_c},
            "top10_jaccard_overlap_vs_recent90_catalog": float(len(set(ord_i[:10].tolist()) & set(hist.recent_pop_order[:10].tolist())) / len(set(ord_i[:10].tolist()) | set(hist.recent_pop_order[:10].tolist()))),
            "top20_jaccard_overlap_vs_recent90_catalog": float(len(set(ord_i[:20].tolist()) & set(hist.recent_pop_order[:20].tolist())) / len(set(ord_i[:20].tolist()) | set(hist.recent_pop_order[:20].tolist()))),
            "paired_vs_recent90_ndcg10": {
                "rule_b": paired_bootstrap_ci(ndcg10_b, ref_ndcg10_b, n_boot, boot_seed + idx_e),
                "rule_a": paired_bootstrap_ci(ndcg10_a, ref_ndcg10_a, n_boot, boot_seed + 10 + idx_e),
                "cold_users": paired_bootstrap_ci(ndcg10_c, ref_ndcg10_c, n_boot, boot_seed + 20 + idx_e),
            },
            "paired_vs_recent90_rule_b_by_activity": act_diff_b,
        }

    out_obj = {
        "declaration_sha256": decl["declaration_sha256"],
        "snapshot_id": snapshot.snapshot_id,
        "validation_volume_summary": {
            "total_val_interactions": int(len(val_df)),
            "total_val_positives_all": int(len(val_pos_df)),
            "val_positives_in_catalog_all_users": int(val_vol_all.sum()),
            "val_positives_cold_items": int(len(val_pos_df) - len(mapped_idx)),
            "val_positives_rule_b_targets": int(val_vol_rule_b.sum()),
            "catalog_items_with_ge1_val_pos_all": int((val_vol_all > 0).sum()),
            "catalog_items_with_ge1_val_pos_rule_b": int((val_vol_rule_b > 0).sum()),
        },
        "estimators": estimators_out,
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "peak_rss_mib": round(peak_rss_bytes() / (1024 * 1024), 2),
        "guard_blocked_count": guard_blocked_count(),
    }

    out = RESULTS_DIR / "stage_e_temporal_demand.json"
    write_json(out, out_obj, overwrite=False)
    print(f"Stage E complete in {out_obj['runtime_sec']}s | peak_rss={out_obj['peak_rss_mib']} MiB | guard_blocked={out_obj['guard_blocked_count']}")


if __name__ == "__main__":
    main()
