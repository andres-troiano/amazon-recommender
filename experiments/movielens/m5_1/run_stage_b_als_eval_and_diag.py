"""Stage B Step 3 (post-eval): Collect the 3 MovieLens Implicit ALS evaluations, run the
within-activity-bin personalization diagnostic (seed=42), exploratory paired-user bootstrap
intervals, supplementary 20+ activity breakdown, and objective/ANOVA diagnostics.

Strictly Validation-only (`ml1m_dev_train_to_val`). Enforces an audit hook blocking reads/writes
to `ml1m_final_trainval_to_test`, `splits/ml1m_g1/test`, and Electronics `protocol_v1` artifacts.
"""

from __future__ import annotations

import json
import resource
import sys
import time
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

from typing import Any, Dict

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
_DIAG_DIR = _ROOT / "experiments" / "electronics" / "m2a_1"
if str(_DIAG_DIR) not in sys.path:
    sys.path.insert(0, str(_DIAG_DIR))

import diag_lib  # noqa: E402
from src.evaluation.baselines import recommend_popularity_cohort  # noqa: E402
from src.evaluation.metrics import K_VALUES, _per_user_metrics, _validate_recommendations, evaluate_ranking  # noqa: E402
from src.evaluation.scoring import recommend_cohort, validate_factors  # noqa: E402
from src.evaluation.snapshots import load_evaluation_snapshot  # noqa: E402
from src.models.als_protocol import FACTORS_FILE, FAMILY_IMPLICIT, load_factors, read_training_arrays  # noqa: E402

M5_1_DIR = Path("experiments/movielens/m5_1")
ALS_SUMMARY_DIR = Path(
    "artifacts/movielens_1m/runs/ml1m_dev_train_to_val/als_benchmark/20261204T210932Z_c42cdd2a"
)


def _install_isolation_hook() -> Dict[str, Any]:
    state: Dict[str, Any] = {"blocked_attempts": []}

    def hook(event: str, args: Any) -> None:
        if event not in ("open", "os.mkdir", "os.makedirs", "os.rename", "os.replace", "os.remove"):
            return
        for a in args:
            if not isinstance(a, (str, bytes, Path)):
                continue
            s = a.decode("utf-8", errors="ignore") if isinstance(a, bytes) else str(a)
            norm = s.replace("\\", "/")
            if (
                "ml1m_final_trainval_to_test" in norm
                or "splits/ml1m_g1/test" in norm
                or "data/processed/protocol_v1" in norm
                or "artifacts/protocol_v1" in norm
            ):
                state["blocked_attempts"].append({"event": event, "path": norm})
                raise PermissionError(f"M5.1 isolation hook blocked access to forbidden path: {norm}")

    sys.addaudithook(hook)
    return state


def peak_rss_bytes() -> int:
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return rss if sys.platform == "darwin" else rss * 1024


def _fine_20plus_breakdown(
    hist_total: np.ndarray,
    cohort_users: np.ndarray,
    per_user_ndcg10: np.ndarray,
    per_user_p10: np.ndarray,
    per_user_r10: np.ndarray,
) -> Dict[str, Any]:
    buckets = [
        ("lt20", lambda x: x < 20),
        ("20-49", lambda x: (x >= 20) & (x <= 49)),
        ("50-99", lambda x: (x >= 50) & (x <= 99)),
        ("100-199", lambda x: (x >= 100) & (x <= 199)),
        ("200+", lambda x: x >= 200),
    ]
    u_tot = hist_total[cohort_users]
    out: Dict[str, Any] = {}
    for label, fn in buckets:
        m = fn(u_tot)
        n = int(m.sum())
        out[label] = {
            "num_users": n,
            "ndcg_at_10": float(per_user_ndcg10[m].mean()) if n else None,
            "precision_at_10": float(per_user_p10[m].mean()) if n else None,
            "recall_at_10": float(per_user_r10[m].mean()) if n else None,
        }
    return out


def _per_user_for_recs(snap: Any, recs: Any) -> Dict[str, np.ndarray]:
    cohort, hits = _validate_recommendations(snap, recs, K_VALUES)
    rel = np.diff(cohort.target_indptr).astype(np.int64)
    return _per_user_metrics(hits, rel, K_VALUES)


def main() -> None:
    guard = _install_isolation_hook()
    decl = json.loads((M5_1_DIR / "pilot_declaration.json").read_text(encoding="utf-8"))
    base_res = json.loads((M5_1_DIR / "baseline_results.json").read_text(encoding="utf-8"))
    summ_extra = json.loads((ALS_SUMMARY_DIR / "extra.json").read_text(encoding="utf-8"))
    summ_man = json.loads((ALS_SUMMARY_DIR / "run_manifest.json").read_text(encoding="utf-8"))
    summ_ml = json.loads((ALS_SUMMARY_DIR / "mlflow_run.json").read_text(encoding="utf-8"))

    ns = decl["namespaces"]
    snap_dir = Path(ns["protocol_dir"]) / "snapshots" / decl["snapshot_id"]
    snap = load_evaluation_snapshot(snap_dir)
    factors_root = Path(ns["factors_root"])
    pilot_id = decl["pilot_id"]

    best_als_info = summ_extra["selection"]["ranking_by_family"][FAMILY_IMPLICIT]
    best_cid = best_als_info["config_id"]
    strongest_pop = base_res["selection"]["ranking_reference_baseline"]["model"]
    rp_ndcg10 = float(base_res["models"]["recent_popularity"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"])
    hp_ndcg10 = float(base_res["models"]["historical_popularity"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"])
    rand_ndcg10 = float(base_res["models"]["random"]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"])

    als_details: Dict[str, Any] = {}
    for entry in summ_extra["ledger"]:
        cid = entry["config_id"]
        rdir = Path(entry["run_dir"])
        rk = json.loads((rdir / "ranking_metrics.json").read_text(encoding="utf-8"))
        rman = json.loads((rdir / "run_manifest.json").read_text(encoding="utf-8"))
        rextra = json.loads((rdir / "extra.json").read_text(encoding="utf-8"))
        nd = float(rk["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"])
        als_details[cid] = {
            "run_id": entry["run_id"],
            "run_dir": entry["run_dir"],
            "mlflow_run_id": entry["mlflow_run_id"],
            "config": entry["config"],
            "timings_sec": rman["timings_sec"],
            "evaluation_timings_sec": rextra.get("evaluation_timings_sec"),
            "cohorts": rk["cohorts"],
            "cold_users_ref": rk["cold_users"],
            "checks": rk["checks"],
            "runtime_warnings": rk["runtime_warnings"],
            "diff_vs_recent_pop": {"abs": nd - rp_ndcg10, "rel": (nd / rp_ndcg10) - 1.0},
            "diff_vs_hist_pop": {"abs": nd - hp_ndcg10, "rel": (nd / hp_ndcg10) - 1.0},
        }

    # Personalization diagnostic: within-activity-bin user-factor derangement (seed=42) on best ALS config
    t_diag_start = time.perf_counter()
    best_cdir = factors_root / decl["snapshot_id"] / pilot_id / best_cid
    best_tman = json.loads((best_cdir / "train_manifest.json").read_text(encoding="utf-8"))
    best_factors = load_factors(best_cdir / FACTORS_FILE, best_tman["artifact"]["factors_sha256"])
    rb_cohort = snap.cohorts["rule_b"]

    shuf_factors, shuf_meta = diag_lib.permute_user_factors_within_bins(
        best_factors, rb_cohort, snap.history, seed=42
    )
    validated_orig = validate_factors(best_factors, snap.history, snap.snapshot_id)
    validated_shuf = validate_factors(shuf_factors, snap.history, snap.snapshot_id)

    rec_orig = recommend_cohort(
        snap.history, snap.snapshot_id, rb_cohort, validated_orig, best_cid, k=20, batch_size=512
    )
    rec_shuf = recommend_cohort(
        snap.history, snap.snapshot_id, rb_cohort, validated_shuf, f"{best_cid}_shuffled_bin_s42", k=20, batch_size=512
    )
    res_orig_rb = evaluate_ranking(snap, rec_orig, k_values=K_VALUES)
    res_shuf_rb = evaluate_ranking(snap, rec_shuf, k_values=K_VALUES)

    pu_orig = _per_user_for_recs(snap, rec_orig)
    pu_shuf = _per_user_for_recs(snap, rec_shuf)
    overlap_top10 = diag_lib.top10_overlap_stats(rec_orig.items[:, :10], rec_shuf.items[:, :10])

    # Per-user vectors for all baselines and other ALS configs on Rule B
    rec_rp = recommend_popularity_cohort(snap.history, snap.snapshot_id, rb_cohort, kind="recent_popularity", k=20)
    rec_hp = recommend_popularity_cohort(snap.history, snap.snapshot_id, rb_cohort, kind="historical_popularity", k=20)
    pu_rp = _per_user_for_recs(snap, rec_rp)
    pu_hp = _per_user_for_recs(snap, rec_hp)

    # Also compute fine breakdown for the other two ALS configs
    pu_by_cid: Dict[str, Dict[str, np.ndarray]] = {best_cid: pu_orig}
    for cid in als_details:
        if cid == best_cid:
            continue
        cdir = factors_root / decl["snapshot_id"] / pilot_id / cid
        tman = json.loads((cdir / "train_manifest.json").read_text(encoding="utf-8"))
        fac = load_factors(cdir / FACTORS_FILE, tman["artifact"]["factors_sha256"])
        val_fac = validate_factors(fac, snap.history, snap.snapshot_id)
        rec_c = recommend_cohort(snap.history, snap.snapshot_id, rb_cohort, val_fac, cid, k=20, batch_size=512)
        pu_by_cid[cid] = _per_user_for_recs(snap, rec_c)

    # Exact verification against stored metrics
    assert abs(float(pu_orig["ndcg_at_10"].mean()) - als_details[best_cid]["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"]) < 1e-12
    assert abs(float(pu_rp["ndcg_at_10"].mean()) - rp_ndcg10) < 1e-12
    assert abs(float(pu_hp["ndcg_at_10"].mean()) - hp_ndcg10) < 1e-12

    # Exploratory paired-user bootstrap intervals (n_boot=2000, seed=42)
    boot_seed = 42
    n_boot = 2000
    pairs_boot = {
        "best_als_vs_recent_popularity": (pu_orig["ndcg_at_10"], pu_rp["ndcg_at_10"]),
        "best_als_vs_historical_popularity": (pu_orig["ndcg_at_10"], pu_hp["ndcg_at_10"]),
        "best_als_vs_shuffled_control": (pu_orig["ndcg_at_10"], pu_shuf["ndcg_at_10"]),
        "shuffled_control_vs_recent_popularity": (pu_shuf["ndcg_at_10"], pu_rp["ndcg_at_10"]),
        "recent_vs_historical_popularity": (pu_rp["ndcg_at_10"], pu_hp["ndcg_at_10"]),
        "best_als_recall10_vs_recent_popularity": (pu_orig["recall_at_10"], pu_rp["recall_at_10"]),
    }
    bootstraps = {
        name: {
            **diag_lib.paired_bootstrap_ci(a - b, n_boot=n_boot, seed=boot_seed),
            "paired_summary": diag_lib.summarize_paired_diffs(a, b),
        }
        for name, (a, b) in pairs_boot.items()
    }

    hist_tot = snap.history.user_hist_total
    rb_u = rb_cohort.user_indices
    fine_segments = {
        **{
            cid: _fine_20plus_breakdown(hist_tot, rb_u, pu["ndcg_at_10"], pu["precision_at_10"], pu["recall_at_10"])
            for cid, pu in pu_by_cid.items()
        },
        f"{best_cid}_shuffled": _fine_20plus_breakdown(hist_tot, rb_u, pu_shuf["ndcg_at_10"], pu_shuf["precision_at_10"], pu_shuf["recall_at_10"]),
        "recent_popularity": _fine_20plus_breakdown(hist_tot, rb_u, pu_rp["ndcg_at_10"], pu_rp["precision_at_10"], pu_rp["recall_at_10"]),
        "historical_popularity": _fine_20plus_breakdown(hist_tot, rb_u, pu_hp["ndcg_at_10"], pu_hp["precision_at_10"], pu_hp["recall_at_10"]),
    }

    # Supplementary objective decomposition + ANOVA across all 3 ALS configs & best shuffled control
    train_arr = read_training_arrays(snap.history, FAMILY_IMPLICIT)
    obj_decomps = {}
    for cid in als_details:
        cdir = factors_root / decl["snapshot_id"] / pilot_id / cid
        tman = json.loads((cdir / "train_manifest.json").read_text(encoding="utf-8"))
        fac = load_factors(cdir / FACTORS_FILE, tman["artifact"]["factors_sha256"])
        obj_decomps[cid] = diag_lib.compute_objective_decomposition(
            fac,
            train_arr["user_idx"],
            train_arr["item_idx"],
            train_arr["value"],
            snap.history.num_users,
            snap.history.num_items,
            reg_param=float(tman["config"]["reg_param"]),
            alpha=float(tman["config"]["alpha"]),
        )
    anova = diag_lib.two_way_anova_grid(
        best_factors, shuf_factors, snap.history, rb_cohort, n_users=509, n_items=2000, seed=42
    )
    diag_wall = time.perf_counter() - t_diag_start

    orig_nd = float(res_orig_rb["metrics"]["ndcg_at_10"])
    shuf_nd = float(res_shuf_rb["metrics"]["ndcg_at_10"])
    pers_diag = {
        "target_config_id": best_cid,
        "shuffle_meta": shuf_meta,
        "orig_rule_b": res_orig_rb,
        "shuffled_rule_b": res_shuf_rb,
        "ndcg10_retention_ratio": float(shuf_nd / orig_nd) if orig_nd > 0 else None,
        "ndcg10_personalization_drop_abs": float(orig_nd - shuf_nd),
        "ndcg10_personalization_drop_rel": float((orig_nd - shuf_nd) / orig_nd) if orig_nd > 0 else None,
        "excess_over_random_retained": float((shuf_nd - rand_ndcg10) / (orig_nd - rand_ndcg10)),
        "top10_overlap": overlap_top10,
        "bootstraps_exploratory_rule_b": bootstraps,
        "fine_activity_segments_rule_b": fine_segments,
        "objective_decompositions": obj_decomps,
        "score_two_way_anova": anova,
    }

    out = {
        "pilot_id": pilot_id,
        "declaration_sha256": decl["declaration_sha256"],
        "snapshot_id": decl["snapshot_id"],
        "summary_run_dir": str(ALS_SUMMARY_DIR),
        "summary_run_id": summ_man["run_id"],
        "summary_mlflow_run_id": summ_ml["mlflow_run_id"],
        "selection": summ_extra["selection"],
        "strongest_popularity_baseline": strongest_pop,
        "cold_fallback_checks": summ_extra["cold_fallback_checks"],
        "als_configs": als_details,
        "personalization_diagnostic": pers_diag,
        "timings_sec": {
            "als_summary_total": summ_man["timings_sec"].get("total"),
            "personalization_and_diagnostics": round(diag_wall, 4),
        },
        "peak_rss_bytes": peak_rss_bytes(),
        "isolation_guard": guard,
    }
    _refuse_overwrite((M5_1_DIR / "als_eval_and_diag_results.json"), kind="file")
    (M5_1_DIR / "als_eval_and_diag_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "strongest_pop": {strongest_pop: rp_ndcg10, "historical_popularity": hp_ndcg10},
        "als_rule_b_ndcg10": {cid: d["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"] for cid, d in als_details.items()},
        "best_als": best_cid,
        "best_vs_recent_pop": als_details[best_cid]["diff_vs_recent_pop"],
        "shuffled_rule_b_ndcg10": shuf_nd,
        "ndcg10_retention_ratio": pers_diag["ndcg10_retention_ratio"],
        "top10_overlap": overlap_top10,
        "boot_best_vs_rp": {k: bootstraps["best_als_vs_recent_popularity"][k] for k in ("observed_mean_diff", "ci95_low", "ci95_high")},
        "boot_best_vs_shuf": {k: bootstraps["best_als_vs_shuffled_control"][k] for k in ("observed_mean_diff", "ci95_low", "ci95_high")},
        "boot_recall10_best_vs_rp": {k: bootstraps["best_als_recall10_vs_recent_popularity"][k] for k in ("observed_mean_diff", "ci95_low", "ci95_high")},
        "anova_shares_orig": {k: anova["orig_anova"][k] for k in ("share_user_main", "share_item_main", "share_interaction")},
        "peak_rss_mib": round(out["peak_rss_bytes"] / (1024 * 1024), 2),
        "blocked_attempts": len(guard["blocked_attempts"]),
    }, indent=2))


if __name__ == "__main__":
    main()
