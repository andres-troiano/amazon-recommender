#!/usr/bin/env python3
"""Stage C: Minimal demand-aware category-conditioned popularity diagnostic."""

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

from typing import Any, Dict, List

import numpy as np
import pyarrow.parquet as pq

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from lib import (
    CANONICAL_VAL_RUNS,
    DECL_DIR,
    DEV_SNAPSHOT_DIR,
    RESULTS_DIR,
    RUNS_DEV_DIR,
    derangement_within_strata,
    guard_blocked_count,
    install_read_guard,
    paired_bootstrap_ci,
    peak_rss_bytes,
    sha256_file,
    write_json,
)
from ranker import rank_category_conditioned_popularity
from src.evaluation.baselines import recommend_popularity_cohort
from src.evaluation.metrics import _per_user_metrics, _validate_recommendations, evaluate_ranking
from src.evaluation.scoring import Recommendations, select_cohort
from src.evaluation.snapshots import ACTIVITY_BINS, EvaluationSnapshot, load_evaluation_snapshot


def _per_user_ndcg10(snapshot: EvaluationSnapshot, recs: Recommendations) -> np.ndarray:
    cohort, hits = _validate_recommendations(snapshot, recs, (10,))
    rel = np.diff(cohort.target_indptr).astype(np.int64)
    return _per_user_metrics(hits, rel, (10,))["ndcg_at_10"]


def _load_canonical_baselines() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, run_id in CANONICAL_VAL_RUNS.items():
        rpath = RUNS_DEV_DIR / name / run_id / "ranking_metrics.json"
        if rpath.exists():
            data = json.loads(rpath.read_text())
            # Also load run manifest if present for context
            out[name] = {"run_id": run_id, "cohorts": data.get("cohorts", data)}
    return out


def _activity_paired_diffs(
    ndcg_a: np.ndarray,
    ndcg_b: np.ndarray,
    activity_bins: np.ndarray,
) -> Dict[str, Any]:
    res = {}
    for b in ACTIVITY_BINS:
        m = activity_bins == b
        diff = ndcg_a[m] - ndcg_b[m]
        res[b] = {
            "num_users": int(m.sum()),
            "model_ndcg10": float(ndcg_a[m].mean()),
            "recent_pop_ndcg10": float(ndcg_b[m].mean()),
            "mean_diff": float(diff.mean()),
            "se_diff": float(diff.std(ddof=1) / np.sqrt(m.sum())),
            "better_share": float((diff > 0).mean()),
            "worse_share": float((diff < 0).mean()),
            "tied_share": float((diff == 0).mean()),
        }
    return res


def main() -> None:
    t0 = time.perf_counter()
    install_read_guard()

    decl = json.loads((DECL_DIR / "stages_bcde_declaration.json").read_text())
    cat_parquet = RESULTS_DIR / "item_categories_dev.parquet"
    if sha256_file(cat_parquet) != decl["item_categories_parquet_sha256"]:
        raise RuntimeError("item_categories_dev.parquet SHA-256 mismatch with declaration")

    snapshot = load_evaluation_snapshot(DEV_SNAPSHOT_DIR)
    hist = snapshot.history

    item_pop = (
        pq.read_table(
            hist.history_dir / "item_popularity.parquet",
            columns=["item_idx", "recent_90d_pos_count", "hist_pos_count"],
        )
        .to_pandas()
        .sort_values("item_idx", kind="mergesort")
    )
    D_i = item_pop["recent_90d_pos_count"].to_numpy(dtype=np.float64)

    cat_df = pq.read_table(cat_parquet).to_pandas().sort_values("item_idx", kind="mergesort")
    gran_data: Dict[str, Dict[str, Any]] = {}

    tr_df = pq.read_table(
        hist.history_interactions_path, columns=["user_idx", "item_idx", "rating"]
    ).to_pandas()
    u_tr = tr_df["user_idx"].to_numpy(dtype=np.int32)
    i_tr = tr_df["item_idx"].to_numpy(dtype=np.int32)
    is_pos = tr_df["rating"].to_numpy(dtype=np.float64) >= 4.0

    for gname, id_col in (("L1", "l1_id"), ("L2_pooled", "l2_pooled_id")):
        item_cat = cat_df[id_col].to_numpy(dtype=np.int32)
        n_cats = int(item_cat.max()) + 1
        tr_cat = item_cat[i_tr]
        u_all = np.zeros((hist.num_users, n_cats), dtype=np.float64)
        np.add.at(u_all, (u_tr, tr_cat), 1.0)
        u_pos = np.zeros((hist.num_users, n_cats), dtype=np.float64)
        np.add.at(u_pos, (u_tr[is_pos], tr_cat[is_pos]), 1.0)
        gran_data[gname] = {
            "item_cat": item_cat,
            "n_cats": n_cats,
            "pos_only": u_pos,
            "all_interactions": u_all,
        }

    # Reference Recent Popularity recommendations (recomputed deterministically & verified vs canonical run)
    rule_a = snapshot.cohorts["rule_a"]
    rule_b = snapshot.cohorts["rule_b"]
    cold_u = snapshot.cohorts["cold_users"]

    ref_rec_a = recommend_popularity_cohort(hist, snapshot.snapshot_id, rule_a, "recent_popularity", k=20)
    ref_rec_b = select_cohort(ref_rec_a, rule_b)
    ref_rec_c = recommend_popularity_cohort(hist, snapshot.snapshot_id, cold_u, "recent_popularity", k=20)

    ref_eval_a = evaluate_ranking(snapshot, ref_rec_a)
    ref_eval_b = evaluate_ranking(snapshot, ref_rec_b)
    ref_eval_c = evaluate_ranking(snapshot, ref_rec_c)

    canonical = _load_canonical_baselines()
    can_rec = canonical["recent_popularity"]["cohorts"]
    max_can_diff = max(
        abs(ref_eval_b["metrics"][m] - can_rec["rule_b"]["metrics"][m])
        for m in ("ndcg_at_5", "ndcg_at_10", "ndcg_at_20", "precision_at_10", "recall_at_10", "catalog_coverage_at_10")
    )
    if max_can_diff > 1e-12:
        raise RuntimeError(f"Reproduced recent_popularity differs from canonical artifact: {max_can_diff}")

    # 1. Disabled-personalization verification across Rule A, Rule B, cold_users
    l2 = gran_data["L2_pooled"]
    zero_nuc = np.zeros((hist.num_users, l2["n_cats"]), dtype=np.float64)
    dis_a = rank_category_conditioned_popularity(
        hist, snapshot.snapshot_id, rule_a, "disabled_personalization", D_i, l2["item_cat"], l2["n_cats"], zero_nuc, kappa=10.0, k=20
    )
    dis_b = select_cohort(dis_a, rule_b)
    dis_c = rank_category_conditioned_popularity(
        hist, snapshot.snapshot_id, cold_u, "disabled_personalization", D_i, l2["item_cat"], l2["n_cats"], zero_nuc, kappa=10.0, k=20
    )
    dis_eval_b = evaluate_ranking(snapshot, dis_b)
    disabled_check = {
        "rule_a_items_bit_exact": bool(np.array_equal(dis_a.items, ref_rec_a.items)),
        "rule_b_items_bit_exact": bool(np.array_equal(dis_b.items, ref_rec_b.items)),
        "cold_items_bit_exact": bool(np.array_equal(dis_c.items, ref_rec_c.items)),
        "max_metric_diff_vs_canonical_recent_pop_rule_b": float(
            max(
                abs(dis_eval_b["metrics"][m] - can_rec["rule_b"]["metrics"][m])
                for m in ("ndcg_at_5", "ndcg_at_10", "ndcg_at_20", "precision_at_10", "recall_at_10", "catalog_coverage_at_10")
            )
        ),
    }
    if not (
        disabled_check["rule_a_items_bit_exact"]
        and disabled_check["rule_b_items_bit_exact"]
        and disabled_check["cold_items_bit_exact"]
    ):
        raise RuntimeError(f"Disabled-personalization control failed bit-exact check: {disabled_check}")

    ref_ndcg10_b = _per_user_ndcg10(snapshot, ref_rec_b)
    ref_ndcg10_a = _per_user_ndcg10(snapshot, ref_rec_a)

    boot_cfg = decl["stage_c"]["bootstrap"]
    n_boot = int(boot_cfg["n_replicates"])
    boot_seed = int(boot_cfg["seed"])

    # 2. Evaluate all 6 predeclared personalized configurations
    cfg_results: List[Dict[str, Any]] = []
    best_cfg: Dict[str, Any] = {}
    best_recs_a: Recommendations | None = None
    best_recs_b: Recommendations | None = None
    best_ndcg10_b = -1.0

    for idx_cfg, cfg in enumerate(decl["stage_c"]["configurations"]):
        cid = cfg["id"]
        gran = cfg["granularity"]
        prof = cfg["profile"]
        kappa = float(cfg["kappa"])
        gd = gran_data[gran]
        n_uc = gd[prof]

        t_cfg = time.perf_counter()
        recs_a = rank_category_conditioned_popularity(
            hist,
            snapshot.snapshot_id,
            rule_a,
            cid,
            D_i,
            gd["item_cat"],
            gd["n_cats"],
            n_uc,
            kappa=kappa,
            k=20,
            batch_size=512,
        )
        recs_b = select_cohort(recs_a, rule_b)
        eval_a = evaluate_ranking(snapshot, recs_a)
        eval_b = evaluate_ranking(snapshot, recs_b)

        ndcg10_b = _per_user_ndcg10(snapshot, recs_b)
        ndcg10_a = _per_user_ndcg10(snapshot, recs_a)

        boot_b = paired_bootstrap_ci(ndcg10_b, ref_ndcg10_b, n_boot, boot_seed + idx_cfg)
        boot_a = paired_bootstrap_ci(ndcg10_a, ref_ndcg10_a, n_boot, boot_seed + 100 + idx_cfg)
        act_diff_b = _activity_paired_diffs(ndcg10_b, ref_ndcg10_b, rule_b.activity_bins)

        # Also zero-positive-history users paired diff on Rule A
        zp_mask = rule_a.hist_pos_counts == 0
        zp_diff_a = paired_bootstrap_ci(
            ndcg10_a[zp_mask], ref_ndcg10_a[zp_mask], n_boot, boot_seed + 200 + idx_cfg
        )

        # Fraction of Top-10 slots differing from Recent Popularity
        top10_exact_match_b = float(np.mean(np.all(recs_b.items[:, :10] == ref_rec_b.items[:, :10], axis=1)))
        top10_slot_overlap_b = float(
            np.mean([len(set(a.tolist()) & set(b.tolist())) / 10.0 for a, b in zip(recs_b.items[:, :10], ref_rec_b.items[:, :10])])
        )

        entry = {
            "config": cfg,
            "elapsed_sec": round(time.perf_counter() - t_cfg, 3),
            "rule_b": eval_b,
            "rule_a": eval_a,
            "paired_vs_recent_pop_rule_b_ndcg10": boot_b,
            "paired_vs_recent_pop_rule_a_ndcg10": boot_a,
            "paired_vs_recent_pop_rule_b_by_activity": act_diff_b,
            "paired_vs_recent_pop_zero_pos_rule_a_ndcg10": zp_diff_a,
            "top10_identical_list_share_vs_recent_pop_rule_b": top10_exact_match_b,
            "top10_mean_set_jaccard_overlap_vs_recent_pop_rule_b": top10_slot_overlap_b,
        }
        cfg_results.append(entry)

        val_b = eval_b["metrics"]["ndcg_at_10"]
        if val_b > best_ndcg10_b:
            best_ndcg10_b = val_b
            best_cfg = entry
            best_recs_a = recs_a
            best_recs_b = recs_b

    # 3. Shuffled-profile control for the strongest Stage C configuration
    assert best_recs_b is not None and best_recs_a is not None
    b_cfg = best_cfg["config"]
    gd = gran_data[b_cfg["granularity"]]
    n_uc_orig = gd[b_cfg["profile"]]
    shuf_seed = int(decl["stage_c"]["controls"]["shuffled_best_seed"])

    # Within-activity-bin derangement on Rule B (preserving Rule B recipient identity, seen mask, and true targets)
    perm_b, perm_b_info = derangement_within_strata(rule_b.activity_bins, shuf_seed)
    n_uc_shuf_b = np.zeros_like(n_uc_orig)
    n_uc_shuf_b[rule_b.user_indices] = n_uc_orig[rule_b.user_indices[perm_b]]
    shuf_recs_b = rank_category_conditioned_popularity(
        hist,
        snapshot.snapshot_id,
        rule_b,
        f"{b_cfg['id']}_shuffled",
        D_i,
        gd["item_cat"],
        gd["n_cats"],
        n_uc_shuf_b,
        kappa=float(b_cfg["kappa"]),
        k=20,
        batch_size=512,
    )
    shuf_eval_b = evaluate_ranking(snapshot, shuf_recs_b)
    shuf_ndcg10_b = _per_user_ndcg10(snapshot, shuf_recs_b)
    best_ndcg10_b_arr = _per_user_ndcg10(snapshot, best_recs_b)

    best_vs_shuf_b = paired_bootstrap_ci(best_ndcg10_b_arr, shuf_ndcg10_b, n_boot, boot_seed + 500)
    shuf_vs_rec_b = paired_bootstrap_ci(shuf_ndcg10_b, ref_ndcg10_b, n_boot, boot_seed + 501)

    # Same shuffled control on Rule A
    perm_a, perm_a_info = derangement_within_strata(rule_a.activity_bins, shuf_seed)
    n_uc_shuf_a = np.zeros_like(n_uc_orig)
    n_uc_shuf_a[rule_a.user_indices] = n_uc_orig[rule_a.user_indices[perm_a]]
    shuf_recs_a = rank_category_conditioned_popularity(
        hist,
        snapshot.snapshot_id,
        rule_a,
        f"{b_cfg['id']}_shuffled_rule_a",
        D_i,
        gd["item_cat"],
        gd["n_cats"],
        n_uc_shuf_a,
        kappa=float(b_cfg["kappa"]),
        k=20,
        batch_size=512,
    )
    shuf_eval_a = evaluate_ranking(snapshot, shuf_recs_a)
    shuf_ndcg10_a = _per_user_ndcg10(snapshot, shuf_recs_a)
    best_ndcg10_a_arr = _per_user_ndcg10(snapshot, best_recs_a)
    best_vs_shuf_a = paired_bootstrap_ci(best_ndcg10_a_arr, shuf_ndcg10_a, n_boot, boot_seed + 502)

    out_obj = {
        "declaration_sha256": decl["declaration_sha256"],
        "snapshot_id": snapshot.snapshot_id,
        "canonical_val_baselines": canonical,
        "reproduced_recent_popularity": {
            "rule_b": ref_eval_b,
            "rule_a": ref_eval_a,
            "cold_users": ref_eval_c,
            "max_diff_vs_canonical_rule_b": float(max_can_diff),
        },
        "disabled_personalization_control": disabled_check,
        "configurations": cfg_results,
        "strongest_config_id": b_cfg["id"],
        "shuffled_control_for_strongest": {
            "base_config": b_cfg,
            "seed": shuf_seed,
            "rule_b_permutation_info": perm_b_info,
            "rule_b": shuf_eval_b,
            "rule_a_permutation_info": perm_a_info,
            "rule_a": shuf_eval_a,
            "paired_strongest_vs_shuffled_rule_b_ndcg10": best_vs_shuf_b,
            "paired_shuffled_vs_recent_pop_rule_b_ndcg10": shuf_vs_rec_b,
            "paired_strongest_vs_shuffled_rule_a_ndcg10": best_vs_shuf_a,
        },
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "peak_rss_mib": round(peak_rss_bytes() / (1024 * 1024), 2),
        "guard_blocked_count": guard_blocked_count(),
    }

    out = RESULTS_DIR / "stage_c_demand_personalization.json"
    write_json(out, out_obj, overwrite=False)
    print(f"Stage C complete in {out_obj['runtime_sec']}s | peak_rss={out_obj['peak_rss_mib']} MiB | best={b_cfg['id']} NDCG@10={best_ndcg10_b:.6f} | guard_blocked={out_obj['guard_blocked_count']}")


if __name__ == "__main__":
    main()
