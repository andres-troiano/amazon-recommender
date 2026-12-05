"""MovieLens feedback-representation design diagnostics (Validation only).

Produces machine-readable JSON under experiments/movielens/movielens_feedback_design/results/.
No model training. No Test scoring.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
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

from typing import Any, Dict, List, Tuple

import numpy as np

_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS))

from lib import (  # noqa: E402
    BENCH_ID,
    FACTORS_PATH,
    RESULTS_DIR,
    SELECTED_ALS,
    SNAPSHOT_ID,
    SNAPSHOT_PATH,
    T1,
    T2,
    fine_activity_strata,
    install_isolation_hook,
    item_mean_als_scores,
    load_selected_factors,
    load_snap,
    load_split,
    paired_bootstrap_mean_diff,
    permute_user_factors_custom_strata,
    preference_auc_user,
    quantiles,
    recommend_from_global_item_scores,
    write_json,
)

_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "experiments" / "electronics" / "m2a_1"))

import diag_lib  # noqa: E402
from src.evaluation.baselines import recommend_popularity_cohort  # noqa: E402
from src.evaluation.metrics import K_VALUES, _per_user_metrics, _validate_recommendations, evaluate_ranking  # noqa: E402
from src.evaluation.scoring import recommend_cohort, score_pairs, validate_factors  # noqa: E402
from src.models.als_protocol import factor_row_lookup  # noqa: E402


def verify_pilot_metrics() -> Dict[str, Any]:
    base = _ROOT / "experiments" / "movielens" / "m5_1"
    baseline = json.loads((base / "baseline_results.json").read_text())
    als = json.loads((base / "als_eval_and_diag_results.json").read_text())
    expected = {
        "recent_popularity": 0.134063,
        "historical_popularity": 0.133384,
        "als_implicit_r32_reg0.05_a10": 0.124981,
        "als_implicit_r64_reg1_a40": 0.121465,
        "als_implicit_r64_reg0.05_a40": 0.091273,
        "random": 0.008788,
    }
    observed: Dict[str, float] = {}
    for name, block in baseline["models"].items():
        observed[name] = float(block["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"])
    for name, block in als["als_configs"].items():
        observed[name] = float(block["cohorts"]["rule_b"]["metrics"]["ndcg_at_10"])
    checks = {}
    for k, exp in expected.items():
        obs = observed.get(k)
        ok = obs is not None and abs(obs - exp) < 5e-4  # report rounded to 6 dp in pilot text
        checks[k] = {"expected": exp, "observed": obs, "match": ok}
    return {
        "expected": expected,
        "observed": observed,
        "checks": checks,
        "all_match": all(c["match"] for c in checks.values()),
    }


def verify_split_counts() -> Dict[str, Any]:
    train = load_split("train")
    val = load_split("val")
    # Test count from split_manifest only — do not read test parquet contents for outcomes
    manifest = json.loads((_ROOT / "data/processed/movielens_1m/splits/ml1m_g1/split_manifest.json").read_text())
    out = {
        "train_rows": int(train["rating"].size),
        "val_rows": int(val["rating"].size),
        "test_rows_manifest": manifest.get("partitions", {}).get("test", {}).get("num_rows")
        or manifest.get("test_rows")
        or manifest.get("counts", {}).get("test"),
        "T1": T1,
        "T2": T2,
        "val_duration_days": (T2 - T1) / 86400.0,
        "expected": {
            "train": 797116,
            "val": 103106,
            "test": 99987,
            "T1": 975715200,
            "T2": 978134400,
            "val_days": 28.0,
        },
    }
    parts = manifest.get("partitions", {})
    out["test_rows_manifest"] = int(parts["test"]["rows"])
    out["test_duration_days_manifest"] = None
    # Descriptive Test window length from addendum/manifest timestamps only (no outcome use)
    tmin = parts["test"].get("min_unix_timestamp")
    tmax = parts["test"].get("max_unix_timestamp")
    if tmin is not None and tmax is not None:
        out["test_duration_days_manifest"] = (int(tmax) - int(T2)) / 86400.0
    out["test_count_source"] = "split_manifest.partitions.test.rows"
    out["matches_expected"] = (
        out["train_rows"] == 797116
        and out["val_rows"] == 103106
        and out["test_rows_manifest"] == 99987
        and abs(out["val_duration_days"] - 28.0) < 1e-9
    )
    return out


def temporal_characterization(snap) -> Dict[str, Any]:
    train = load_split("train")
    val = load_split("val")
    rule_b = snap.cohorts["rule_b"]
    rb_uids = set(rule_b.eval_user_ids.tolist())

    def user_spans(uids: np.ndarray, ts: np.ndarray) -> Dict[str, Any]:
        by: Dict[str, List[int]] = defaultdict(list)
        for u, t in zip(uids, ts):
            by[u].append(int(t))
        spans_h = []
        ratings_per_active_day = []
        for u, times in by.items():
            times = sorted(times)
            span_sec = times[-1] - times[0]
            spans_h.append(span_sec / 3600.0)
            # unique active dates (UTC days)
            days = {t // 86400 for t in times}
            for d in days:
                ratings_per_active_day.append(sum(1 for t in times if t // 86400 == d))
        return {
            "n_users": len(by),
            "span_hours": quantiles(np.asarray(spans_h, dtype=np.float64)),
            "ratings_per_active_utc_day": quantiles(np.asarray(ratings_per_active_day, dtype=np.float64)),
            "frac_span_lt_1h": float(np.mean(np.asarray(spans_h) < 1.0)),
            "frac_span_lt_24h": float(np.mean(np.asarray(spans_h) < 24.0)),
            "frac_span_lt_7d": float(np.mean(np.asarray(spans_h) < 24.0 * 7)),
        }

    all_train = user_spans(train["user_id"], train["unix_timestamp"])
    # warm validation users = users in val who also appear in train
    train_users = set(train["user_id"].tolist())
    warm_val_mask = np.array([u in train_users for u in val["user_id"]], dtype=bool)
    warm_val_users = set(val["user_id"][warm_val_mask].tolist())

    # last train -> first val
    last_train: Dict[str, int] = {}
    for u, t in zip(train["user_id"], train["unix_timestamp"]):
        last_train[u] = max(last_train.get(u, -1), int(t))
    first_val: Dict[str, int] = {}
    first_pos_val: Dict[str, int] = {}
    for u, t, r in zip(val["user_id"], val["unix_timestamp"], val["rating"]):
        if u not in train_users:
            continue
        ti = int(t)
        if u not in first_val or ti < first_val[u]:
            first_val[u] = ti
        if r >= 4.0 and (u not in first_pos_val or ti < first_pos_val[u]):
            first_pos_val[u] = ti

    gaps_all = []
    gaps_pos = []
    gaps_rb = []
    gaps_pos_rb = []
    continue_1d = 0
    continue_7d = 0
    n_warm = 0
    for u in warm_val_users:
        n_warm += 1
        gap = (first_val[u] - last_train[u]) / 86400.0
        gaps_all.append(gap)
        if gap <= 1.0:
            continue_1d += 1
        if gap <= 7.0:
            continue_7d += 1
        if u in first_pos_val:
            gp = (first_pos_val[u] - last_train[u]) / 86400.0
            gaps_pos.append(gp)
        if u in rb_uids:
            gaps_rb.append(gap)
            if u in first_pos_val:
                gaps_pos_rb.append((first_pos_val[u] - last_train[u]) / 86400.0)

    # Rule B hist spans from train only
    rb_train_mask = np.array([u in rb_uids for u in train["user_id"]], dtype=bool)
    rb_train_spans = user_spans(train["user_id"][rb_train_mask], train["unix_timestamp"][rb_train_mask])

    return {
        "note": "Timestamps are rating publication times, not consumption.",
        "all_train_users": all_train,
        "rule_b_train_activity": rb_train_spans,
        "warm_val_users": {
            "n": n_warm,
            "gap_last_train_to_first_val_days": quantiles(np.asarray(gaps_all, dtype=np.float64)),
            "gap_last_train_to_first_pos_val_days": quantiles(np.asarray(gaps_pos, dtype=np.float64)),
            "frac_first_val_within_1d": continue_1d / max(n_warm, 1),
            "frac_first_val_within_7d": continue_7d / max(n_warm, 1),
        },
        "rule_b_warm_gaps": {
            "n": len(gaps_rb),
            "gap_last_train_to_first_val_days": quantiles(np.asarray(gaps_rb, dtype=np.float64)),
            "gap_last_train_to_first_pos_val_days": quantiles(np.asarray(gaps_pos_rb, dtype=np.float64)),
        },
        "interval_bins_gap_days": {
            "all_warm_val": _bin_counts(gaps_all, [0, 1, 7, 14, 28, 1e9]),
            "rule_b": _bin_counts(gaps_rb, [0, 1, 7, 14, 28, 1e9]),
        },
    }


def _bin_counts(vals: List[float], edges: List[float]) -> Dict[str, int]:
    arr = np.asarray(vals, dtype=np.float64)
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        label = f"[{lo},{hi})" if hi < 1e8 else f"[{lo},inf)"
        out[label] = int(((arr >= lo) & (arr < hi)).sum())
    return out


def preference_auc_feasibility_and_scores(snap, factors) -> Dict[str, Any]:
    """Task B: observed-item preference discrimination on Validation."""
    warm_u = snap.warm_rating_user_idx
    warm_i = snap.warm_rating_item_idx
    warm_r = snap.warm_rating_true
    # Build per-user pos/neg among warm pairs
    by_user: Dict[int, Dict[str, List[int]]] = defaultdict(lambda: {"pos": [], "neg": [], "neu": []})
    for u, i, r in zip(warm_u.tolist(), warm_i.tolist(), warm_r.tolist()):
        if r >= 4.0:
            by_user[u]["pos"].append(i)
        elif r <= 2.0:
            by_user[u]["neg"].append(i)
        else:
            by_user[u]["neu"].append(i)

    eligible_users = [u for u, d in by_user.items() if d["pos"] and d["neg"]]
    n_pos = sum(len(by_user[u]["pos"]) for u in eligible_users)
    n_neg = sum(len(by_user[u]["neg"]) for u in eligible_users)
    n_neu_all = sum(len(d["neu"]) for d in by_user.values())
    n_pos_all = sum(len(d["pos"]) for d in by_user.values())
    n_neg_all = sum(len(d["neg"]) for d in by_user.values())

    pos_per = np.array([len(by_user[u]["pos"]) for u in eligible_users], dtype=np.int64)
    neg_per = np.array([len(by_user[u]["neg"]) for u in eligible_users], dtype=np.int64)
    pairs_per = pos_per * neg_per

    # historical activity of eligible users
    hist_pos = snap.history.user_hist_pos
    hist_of_elig = hist_pos[np.asarray(eligible_users, dtype=np.int64)]

    rule_b_set = set(snap.cohorts["rule_b"].user_indices.tolist())
    overlap_rb = sum(1 for u in eligible_users if u in rule_b_set)

    # Factor coverage
    vf = validate_factors(factors, snap.history, SNAPSHOT_ID)
    u_ok = sum(1 for u in eligible_users if vf.user_factor_row[u] >= 0)
    # item coverage among elig pairs
    items_needed = set()
    for u in eligible_users:
        items_needed.update(by_user[u]["pos"])
        items_needed.update(by_user[u]["neg"])
    i_ok = sum(1 for i in items_needed if vf.item_to_col[i] >= 0)

    feasibility = {
        "n_warm_pairs": int(warm_r.size),
        "n_users_with_any_warm_pair": len(by_user),
        "n_eligible_users_pos_and_neg": len(eligible_users),
        "n_positive_obs_eligible_users": int(n_pos),
        "n_negative_obs_eligible_users": int(n_neg),
        "n_neutral_all_warm": int(n_neu_all),
        "n_positive_all_warm": int(n_pos_all),
        "n_negative_all_warm": int(n_neg_all),
        "pos_per_eligible_user": quantiles(pos_per.astype(np.float64)),
        "neg_per_eligible_user": quantiles(neg_per.astype(np.float64)),
        "pair_counts_per_eligible_user": quantiles(pairs_per.astype(np.float64)),
        "hist_pos_eligible_users": quantiles(hist_of_elig.astype(np.float64)),
        "overlap_with_rule_b": {"n": overlap_rb, "frac": overlap_rb / max(len(eligible_users), 1)},
        "factor_coverage_selected_als": {
            "eligible_users_with_user_factor": u_ok,
            "frac_users": u_ok / max(len(eligible_users), 1),
            "distinct_posneg_items": len(items_needed),
            "items_with_factor": i_ok,
            "frac_items": i_ok / max(len(items_needed), 1),
        },
        "adequate_support_assessment": (
            "adequate"
            if len(eligible_users) >= 100 and float(np.median(pairs_per)) >= 1
            else "borderline"
            if len(eligible_users) >= 40
            else "insufficient"
        ),
    }

    # Scores: popularity (hist / recent counts) and ALS
    # Item popularity scores from history artifacts
    # hist_pos_count per item: invert hist_pop_order ranks roughly via counts from popularity parquet
    import pyarrow.parquet as pq

    from lib import SNAPSHOT_PATH

    pop = pq.read_table(SNAPSHOT_PATH / "history" / "item_popularity.parquet").to_pandas()
    hist_score = np.zeros(snap.history.num_items, dtype=np.float64)
    recent_score = np.zeros(snap.history.num_items, dtype=np.float64)
    for _, row in pop.iterrows():
        ii = int(row["item_idx"])
        hist_score[ii] = float(row["hist_pos_count"])
        recent_score[ii] = float(row["recent_90d_pos_count"])

    def score_pop(item_scores: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
        aucs = []
        n_missing = 0
        for u in eligible_users:
            pos_i = by_user[u]["pos"]
            neg_i = by_user[u]["neg"]
            ps = item_scores[pos_i]
            ns = item_scores[neg_i]
            aucs.append(preference_auc_user(ps, ns))
        return np.asarray(aucs, dtype=np.float64), {"n_users": len(aucs), "n_missing_scores": n_missing}

    # ALS pair scores
    # Build all pairs for scoring
    all_u, all_i = [], []
    for u in eligible_users:
        for i in by_user[u]["pos"] + by_user[u]["neg"]:
            all_u.append(u)
            all_i.append(i)
    pair_scores = score_pairs(vf, np.asarray(all_u, dtype=np.int64), np.asarray(all_i, dtype=np.int64))
    # map back
    ptr = 0
    als_aucs = []
    als_complete = 0
    als_partial = 0
    for u in eligible_users:
        n = len(by_user[u]["pos"]) + len(by_user[u]["neg"])
        sc = pair_scores[ptr : ptr + n]
        ptr += n
        npos = len(by_user[u]["pos"])
        ps, ns = sc[:npos], sc[npos:]
        if np.isnan(ps).any() or np.isnan(ns).any():
            als_partial += 1
            # drop NaN pairs: only keep finite
            # For fairness, require all finite
            continue
        als_complete += 1
        als_aucs.append(preference_auc_user(ps, ns))
    als_aucs_arr = np.asarray(als_aucs, dtype=np.float64)

    hist_aucs, _ = score_pop(hist_score)
    recent_aucs, _ = score_pop(recent_score)

    # Common population: all eligible (pop always complete); ALS on complete subset
    # Also evaluate pop on ALS-complete subset for paired comparison
    common_idx = []
    ptr = 0
    for j, u in enumerate(eligible_users):
        n = len(by_user[u]["pos"]) + len(by_user[u]["neg"])
        sc = pair_scores[ptr : ptr + n]
        ptr += n
        npos = len(by_user[u]["pos"])
        if not (np.isnan(sc[:npos]).any() or np.isnan(sc[npos:]).any()):
            common_idx.append(j)
    common_idx = np.asarray(common_idx, dtype=np.int64)

    def summarize_auc(arr: np.ndarray, name: str) -> Dict[str, Any]:
        return {
            "model": name,
            "n_users": int(arr.size),
            "macro_auc": float(arr.mean()) if arr.size else None,
            "auc_quantiles": quantiles(arr) if arr.size else None,
        }

    results = {
        "feasibility": feasibility,
        "scores": {
            "historical_popularity_all_eligible": summarize_auc(hist_aucs, "historical_popularity"),
            "recent_popularity_90d_all_eligible": summarize_auc(recent_aucs, "recent_popularity"),
            "selected_als_complete_factor_pairs": {
                **summarize_auc(als_aucs_arr, SELECTED_ALS),
                "n_eligible": len(eligible_users),
                "n_complete": als_complete,
                "n_skipped_missing_factor": als_partial,
            },
            "common_complete_population": {
                "n": int(common_idx.size),
                "historical_popularity": summarize_auc(hist_aucs[common_idx], "historical_popularity"),
                "recent_popularity_90d": summarize_auc(recent_aucs[common_idx], "recent_popularity"),
                "selected_als": summarize_auc(als_aucs_arr, SELECTED_ALS),
                "paired_als_minus_recent": paired_bootstrap_mean_diff(
                    als_aucs_arr, recent_aucs[common_idx]
                )
                if als_aucs_arr.size == common_idx.size
                else None,
                "paired_als_minus_hist": paired_bootstrap_mean_diff(
                    als_aucs_arr, hist_aucs[common_idx]
                )
                if als_aucs_arr.size == common_idx.size
                else None,
            },
        },
    }
    return results, by_user, eligible_users, hist_score, recent_score, vf


def rating_prediction_feasibility(snap) -> Dict[str, Any]:
    warm_r = snap.warm_rating_true
    return {
        "n_warm_user_item_pairs": int(warm_r.size),
        "rating_distribution": {
            str(k): int((warm_r == k).sum()) for k in [1.0, 2.0, 3.0, 4.0, 5.0]
        },
        "mean_rating": float(warm_r.mean()),
        "infrastructure": {
            "fit_global_mean": "src/evaluation/baselines.py:fit_global_mean",
            "fit_user_item_bias": "src/evaluation/baselines.py:fit_user_item_bias (alternating closed form, lambda)",
            "predict_bias": "src/evaluation/baselines.py:predict_bias",
            "rmse_mae": "src/evaluation/metrics.py:evaluate_rating_predictions (clip [1,5])",
            "explicit_als": "src/models/als_protocol.py FAMILY_EXPLICIT on history_interactions",
            "implicit_als_rating": "not applicable — implicit scores are not calibrated ratings",
        },
        "proposed_controls": ["Global Mean", "Regularized User+Item Bias", "Bias-aware Explicit MF (two-stage residual)"],
        "note": "No rating models fitted in this milestone.",
    }


def target_count_diagnostics(snap, factors) -> Dict[str, Any]:
    cohort = snap.cohorts["rule_b"]
    vf = validate_factors(factors, snap.history, SNAPSHOT_ID)
    als_recs = recommend_cohort(
        snap.history, SNAPSHOT_ID, cohort, vf, SELECTED_ALS, k=max(K_VALUES), batch_size=256
    )
    rp_recs = recommend_popularity_cohort(
        snap.history, SNAPSHOT_ID, cohort, "recent_popularity"
    )
    _, als_hits = _validate_recommendations(snap, als_recs, K_VALUES)
    _, rp_hits = _validate_recommendations(snap, rp_recs, K_VALUES)
    rel = np.diff(cohort.target_indptr).astype(np.int64)
    als_m = _per_user_metrics(als_hits, rel, K_VALUES)
    rp_m = _per_user_metrics(rp_hits, rel, K_VALUES)

    # bins by target count
    edges = [1, 2, 5, 10, 20, 50, 10**9]
    labels = ["1", "2-4", "5-9", "10-19", "20-49", "50+"]
    bins_out = {}
    for lab, lo, hi in zip(labels, edges[:-1], edges[1:]):
        if lab == "1":
            m = rel == 1
        else:
            m = (rel >= lo) & (rel < hi)
        n = int(m.sum())
        if n == 0:
            bins_out[lab] = {"n_users": 0}
            continue
        bins_out[lab] = {
            "n_users": n,
            "target_count": quantiles(rel[m].astype(np.float64)),
            "recent_popularity": {
                "ndcg_at_10": float(rp_m["ndcg_at_10"][m].mean()),
                "precision_at_10": float(rp_m["precision_at_10"][m].mean()),
                "recall_at_10": float(rp_m["recall_at_10"][m].mean()),
            },
            "selected_als": {
                "ndcg_at_10": float(als_m["ndcg_at_10"][m].mean()),
                "precision_at_10": float(als_m["precision_at_10"][m].mean()),
                "recall_at_10": float(als_m["recall_at_10"][m].mean()),
            },
            "paired_als_minus_recent": {
                "ndcg_at_10": paired_bootstrap_mean_diff(als_m["ndcg_at_10"][m], rp_m["ndcg_at_10"][m]),
                "precision_at_10": float((als_m["precision_at_10"][m] - rp_m["precision_at_10"][m]).mean()),
                "recall_at_10": float((als_m["recall_at_10"][m] - rp_m["recall_at_10"][m]).mean()),
            },
        }
    overall = {
        "n_rule_b": int(rel.size),
        "recent_popularity_ndcg10": float(rp_m["ndcg_at_10"].mean()),
        "selected_als_ndcg10": float(als_m["ndcg_at_10"].mean()),
        "metric_weighting_note": (
            "Macro Precision@10 averages hit fraction of the Top-10 slots; "
            "macro Recall@10 averages fraction of each user's targets recovered (users with few targets "
            "can still achieve high recall from one hit); macro NDCG@10 discounts lower ranks and is "
            "bounded by each user's ideal DCG, so multi-target users contribute differently than "
            "single-target users. None of these redefines the primary cohort."
        ),
    }
    return {
        "overall": overall,
        "bins": bins_out,
        "per_user": {
            "als_ndcg10": als_m["ndcg_at_10"],
            "rp_ndcg10": rp_m["ndcg_at_10"],
            "als_p10": als_m["precision_at_10"],
            "rp_p10": rp_m["precision_at_10"],
            "als_r10": als_m["recall_at_10"],
            "rp_r10": rp_m["recall_at_10"],
            "n_targets": rel,
        },
        "als_recs": als_recs,
        "rp_recs": rp_recs,
        "vf": vf,
    }


def item_mean_control(snap, factors, vf, by_user, eligible_users, hist_score, recent_score) -> Dict[str, Any]:
    scores, meta = item_mean_als_scores(factors, snap.history)
    cohort = snap.cohorts["rule_b"]
    recs = recommend_from_global_item_scores(snap.history, cohort, scores, "item_mean_als", k=max(K_VALUES))
    mean_rank = evaluate_ranking(snap, recs, k_values=K_VALUES)
    rp = recommend_popularity_cohort(snap.history, SNAPSHOT_ID, cohort, "recent_popularity")
    hp = recommend_popularity_cohort(snap.history, SNAPSHOT_ID, cohort, "historical_popularity")
    als = recommend_cohort(snap.history, SNAPSHOT_ID, cohort, vf, SELECTED_ALS, k=max(K_VALUES), batch_size=256)
    rp_m = evaluate_ranking(snap, rp, k_values=K_VALUES)
    hp_m = evaluate_ranking(snap, hp, k_values=K_VALUES)
    als_m = evaluate_ranking(snap, als, k_values=K_VALUES)

    def pick(res):
        m = res["metrics"]
        cov = m.get("catalog_coverage_at_10")
        if cov is None:
            for k, v in m.items():
                if "coverage" in k:
                    cov = v
                    break
        return {
            "ndcg_at_10": m["ndcg_at_10"],
            "recall_at_10": m["recall_at_10"],
            "precision_at_10": m["precision_at_10"],
            "catalog_coverage_at_10": cov,
        }

    # preference AUC for item-mean
    aucs = []
    for u in eligible_users:
        if vf.user_factor_row[u] < 0:
            continue
        ps = scores[by_user[u]["pos"]]
        ns = scores[by_user[u]["neg"]]
        if np.isnan(ps).any() or np.isnan(ns).any():
            continue
        aucs.append(preference_auc_user(ps, ns))
    aucs_arr = np.asarray(aucs, dtype=np.float64)

    # paired vs personalized ALS on ranking
    _, hits_mean = _validate_recommendations(snap, recs, K_VALUES)
    _, hits_als = _validate_recommendations(snap, als, K_VALUES)
    rel = np.diff(cohort.target_indptr).astype(np.int64)
    pu_mean = _per_user_metrics(hits_mean, rel, K_VALUES)
    pu_als = _per_user_metrics(hits_als, rel, K_VALUES)

    return {
        "meta": meta,
        "ranking_rule_b": {
            "recent_popularity": pick(rp_m),
            "historical_popularity": pick(hp_m),
            "item_mean_als": pick(mean_rank),
            "personalized_als": pick(als_m),
            "paired_personal_minus_item_mean_ndcg10": paired_bootstrap_mean_diff(
                pu_als["ndcg_at_10"], pu_mean["ndcg_at_10"]
            ),
            "paired_item_mean_minus_recent_ndcg10": paired_bootstrap_mean_diff(
                pu_mean["ndcg_at_10"],
                _per_user_metrics(_validate_recommendations(snap, rp, K_VALUES)[1], rel, K_VALUES)[
                    "ndcg_at_10"
                ],
            ),
        },
        "preference_auc_item_mean": {
            "n_users": int(aucs_arr.size),
            "macro_auc": float(aucs_arr.mean()) if aucs_arr.size else None,
            "auc_quantiles": quantiles(aucs_arr) if aucs_arr.size else None,
        },
    }


def permutation_controls(snap, factors, by_user, eligible_users) -> Dict[str, Any]:
    cohort = snap.cohorts["rule_b"]
    hist_pos = snap.history.user_hist_pos
    strata, strata_def = fine_activity_strata(hist_pos, cohort.user_indices)
    # Merge tiny strata into neighbors if needed
    sizes = strata_def["sizes"]
    # If 1-19 too small (<2), merge into 20-49
    if sizes.get("1-19", 0) < 2:
        strata = np.array(["20-49" if s == "1-19" else s for s in strata], dtype=object)
        strata_def["merged_1-19_into_20-49"] = True
        strata_def["sizes"]["20-49"] = int((strata == "20-49").sum())
        strata_def["sizes"]["1-19"] = int((strata == "1-19").sum())

    orig = diag_lib.evaluate_rule_b_with_per_user(snap, factors, SELECTED_ALS)
    seeds = [42, 43, 44]
    seed_results = []
    for seed in seeds:
        shuf_fac, stats = permute_user_factors_custom_strata(
            factors, cohort.user_indices, strata, seed, snap.history.num_users
        )
        shuf = diag_lib.evaluate_rule_b_with_per_user(snap, shuf_fac, f"{SELECTED_ALS}_shuf_{seed}")
        paired = paired_bootstrap_mean_diff(orig["per_user_ndcg_at_10"], shuf["per_user_ndcg_at_10"])
        # preference AUC under shuffle
        vf_s = validate_factors(shuf_fac, snap.history, SNAPSHOT_ID)
        aucs = []
        for u in eligible_users:
            pos_i = by_user[u]["pos"]
            neg_i = by_user[u]["neg"]
            # score via factors
            ur = vf_s.user_factor_row[u]
            if ur < 0:
                continue
            ps, ns = [], []
            ok = True
            for i in pos_i:
                c = vf_s.item_to_col[i]
                if c < 0:
                    ok = False
                    break
                ps.append(float(vf_s.user_factors[ur] @ vf_s.item_factors[c]))
            if not ok:
                continue
            for i in neg_i:
                c = vf_s.item_to_col[i]
                if c < 0:
                    ok = False
                    break
                ns.append(float(vf_s.user_factors[ur] @ vf_s.item_factors[c]))
            if not ok:
                continue
            aucs.append(preference_auc_user(np.asarray(ps), np.asarray(ns)))
        seed_results.append(
            {
                "seed": seed,
                "permutation_stats": stats,
                "original_ndcg10": float(orig["per_user_ndcg_at_10"].mean()),
                "shuffled_ndcg10": float(shuf["per_user_ndcg_at_10"].mean()),
                "paired_original_minus_shuffled": paired,
                "preference_auc_shuffled": {
                    "n": len(aucs),
                    "macro_auc": float(np.mean(aucs)) if aucs else None,
                },
            }
        )

    ndcgs = [r["shuffled_ndcg10"] for r in seed_results]
    return {
        "strata_definition": strata_def,
        "original_ndcg10": float(orig["per_user_ndcg_at_10"].mean()),
        "shuffled_ndcg10_mean": float(np.mean(ndcgs)),
        "shuffled_ndcg10_range": [float(min(ndcgs)), float(max(ndcgs))],
        "relative_drop_mean": float(
            (orig["per_user_ndcg_at_10"].mean() - np.mean(ndcgs)) / orig["per_user_ndcg_at_10"].mean()
        ),
        "seeds": seed_results,
        "interpretation": (
            "A large original-vs-shuffled gap indicates user-specific predictive information in factors. "
            "It does not by itself imply ALS beats Popularity on primary NDCG@10."
        ),
    }


def feedback_coverage(snap) -> Dict[str, Any]:
    """Characterize support under different feedback encodings without fitting models."""
    import pyarrow.parquet as pq

    hist = pq.read_table(SNAPSHOT_PATH / "history" / "history_interactions.parquet").to_pandas()
    u = hist["user_idx"].to_numpy()
    i = hist["item_idx"].to_numpy()
    r = hist["rating"].to_numpy()

    def support(mask):
        uu = u[mask]
        ii = i[mask]
        return {
            "n_obs": int(mask.sum()),
            "n_users": int(np.unique(uu).size) if mask.any() else 0,
            "n_items": int(np.unique(ii).size) if mask.any() else 0,
        }

    binary = r >= 4.0
    signed = (r >= 4.0) | (r <= 2.0)
    explicit = np.ones_like(r, dtype=bool)
    neutral = r == 3.0
    negative = r <= 2.0

    catalog_users = snap.history.num_users
    catalog_items = snap.history.num_items

    # Validation targets affected by missing binary factors (items never positively rated)
    cohort = snap.cohorts["rule_b"]
    pos_items = set(i[binary].tolist())
    # count targets whose item lacks positive history
    n_tgt = 0
    n_tgt_missing_pos_item = 0
    for u_i in range(len(cohort.user_indices)):
        lo, hi = int(cohort.target_indptr[u_i]), int(cohort.target_indptr[u_i + 1])
        for ti in cohort.target_item_indices[lo:hi]:
            n_tgt += 1
            if int(ti) not in pos_items:
                n_tgt_missing_pos_item += 1

    # users added by negative/neutral
    users_bin = set(u[binary].tolist())
    users_signed = set(u[signed].tolist())
    users_expl = set(u[explicit].tolist())
    items_bin = set(i[binary].tolist())
    items_signed = set(i[signed].tolist())
    items_expl = set(i[explicit].tolist())

    return {
        "historical_catalog": {"n_users": catalog_users, "n_items": catalog_items},
        "representations": {
            "binary_implicit_pos_only": support(binary),
            "signed_implicit_pos_neg": support(signed),
            "explicit_all_ratings": support(explicit),
            "neutral_only_rating3": support(neutral),
            "negative_only_rating12": support(negative),
        },
        "users_added_vs_binary": {
            "by_signed_negatives": len(users_signed - users_bin),
            "by_explicit_neutrals_and_negatives": len(users_expl - users_bin),
        },
        "items_added_vs_binary": {
            "by_signed_negatives": len(items_signed - items_bin),
            "by_explicit_neutrals_and_negatives": len(items_expl - items_bin),
        },
        "rule_b_targets_item_not_in_binary_support": {
            "n_targets": n_tgt,
            "n_missing_pos_item_factor_support": n_tgt_missing_pos_item,
            "frac": n_tgt_missing_pos_item / max(n_tgt, 1),
        },
        "scoring_pipeline_behavior": {
            "missing_user_factor": "Historical Popularity fallback for full list (SOURCE_USER_FALLBACK)",
            "missing_item_factor": "Scored items ranked first; factorless unseen items appended via popularity (SOURCE_ITEM_FALLBACK)",
            "nan_predictions": "Rejected before masking in rank_users; score_pairs returns NaN for missing factors",
            "explicit_bias_only_fallback": "Not implemented for ranking; rating predict_bias uses mu+bu+bi with 0 for unseen ids",
        },
        "proposed_comparison_policy": {
            "primary_ranking": "Preserve historical catalog I_H and Rule A/B eligibility; apply existing popularity fallback; report fallback rates",
            "preference_auc": "Common eligible users with ≥1 pos and ≥1 neg; report scoreable subset and missing-factor skips explicitly",
            "rating_rmse": "Warm pairs only; models must produce finite predictions (bias-only fills gaps); no silent drop",
            "diagnostics_common_scoreable": "Secondary tables on intersection of factor-backed populations",
        },
    }


def spark_als_audit() -> Dict[str, Any]:
    import pyspark

    return {
        "installed_pyspark_version": pyspark.__version__,
        "expected": "4.0.1",
        "match": pyspark.__version__ == "4.0.1",
        "objective_implicit": {
            "preference_target": "P_ui = 1 if rating > 0 else 0 (Spark docs); observed positives have P=1",
            "confidence": "c_ui = 1 + alpha * |r_ui| on observed inputs; unobserved pairs get P=0, c=1 via Gram trick",
            "missing_interactions": "Treated as P=0 with baseline confidence 1 (not ignored)",
            "positive_input_values": "Increase confidence that preference target is 1",
            "negative_input_values": (
                "r <= 0 ⇒ preference target P=0 with confidence 1 + alpha*|r|. "
                "A Signed ALS input of -1 is NOT a regression target of -1; it is a zero-preference "
                "observation with elevated confidence."
            ),
            "als_wr_regularization": "ridge = regParam * n_interactions for that user/item (weighted-lambda)",
            "effect_of_observation_count": "More observations increase both data term and effective regularization weight",
            "cold_start": "Users/items with no training rows receive no factors; scoring uses popularity fallback",
            "sources": [
                "pyspark.ml.recommendation.ALS docstring (Spark 4.0.1)",
                "src/models/als_protocol.py module docstring + normal_equation_check (uses abs(r))",
                "Hu et al. 2008 Collaborative Filtering for Implicit Feedback Datasets",
            ],
        },
        "signed_vs_binary_control_differences": [
            "Observation set changes (adds rating 1–2 rows; still omits 3)",
            "Those rows contribute P=0 targets with c=1+alpha, pulling scores toward zero for disliked items",
            "ALS-WR n_u / n_i increase for users/items with negatives → stronger effective regularization at same regParam",
            "Factor support expands to users/items that only have negatives",
            "Same nominal (rank, alpha, regParam, maxIter, seed) is therefore not a perfectly controlled comparison",
        ],
        "repo_binary_encoding": "Train on history_positives only (rating>=4), weight=1.0 → c=1+alpha",
    }


def main() -> None:
    t0 = time.time()
    hook = install_isolation_hook()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1. verify pilot + split...")
    pilot = verify_pilot_metrics()
    split = verify_split_counts()
    write_json(RESULTS_DIR / "pilot_and_split_verification.json", {"pilot": pilot, "split": split})

    print("2. load snapshot + factors...")
    snap = load_snap()
    factors = load_selected_factors()

    print("3. temporal characterization...")
    temporal = temporal_characterization(snap)
    write_json(RESULTS_DIR / "temporal_characterization.json", temporal)

    print("4. preference AUC...")
    pref, by_user, eligible_users, hist_score, recent_score, vf = preference_auc_feasibility_and_scores(
        snap, factors
    )
    # strip non-json later
    write_json(RESULTS_DIR / "preference_auc.json", pref)

    print("5. rating feasibility...")
    rating = rating_prediction_feasibility(snap)
    write_json(RESULTS_DIR / "rating_prediction_feasibility.json", rating)

    print("6. target-count diagnostics (rescoring Validation)...")
    tc = target_count_diagnostics(snap, factors)
    tc_save = {k: v for k, v in tc.items() if k not in ("per_user", "als_recs", "rp_recs", "vf")}
    write_json(RESULTS_DIR / "target_count_diagnostics.json", tc_save)
    np.savez_compressed(
        RESULTS_DIR / "target_count_per_user.npz",
        als_ndcg10=tc["per_user"]["als_ndcg10"],
        rp_ndcg10=tc["per_user"]["rp_ndcg10"],
        als_p10=tc["per_user"]["als_p10"],
        rp_p10=tc["per_user"]["rp_p10"],
        als_r10=tc["per_user"]["als_r10"],
        rp_r10=tc["per_user"]["rp_r10"],
        n_targets=tc["per_user"]["n_targets"],
    )

    print("7. item-mean ALS control...")
    im = item_mean_control(snap, factors, vf, by_user, eligible_users, hist_score, recent_score)
    write_json(RESULTS_DIR / "item_mean_als_control.json", im)

    print("8. finer permutation controls...")
    perm = permutation_controls(snap, factors, by_user, eligible_users)
    write_json(RESULTS_DIR / "factor_permutation_fine_strata.json", perm)

    print("9. feedback coverage + spark audit...")
    cov = feedback_coverage(snap)
    write_json(RESULTS_DIR / "feedback_representation_coverage.json", cov)
    spark = spark_als_audit()
    write_json(RESULTS_DIR / "spark_als_audit.json", spark)

    summary = {
        "elapsed_sec": time.time() - t0,
        "isolation_blocked_attempts": hook["blocked_attempts"],
        "snapshot": SNAPSHOT_ID,
        "selected_als": SELECTED_ALS,
        "factors_path": str(FACTORS_PATH),
        "benchmark_id": BENCH_ID,
        "no_training": True,
        "no_test_scoring": True,
        "artifacts": sorted(p.name for p in RESULTS_DIR.glob("*")),
    }
    write_json(RESULTS_DIR / "run_summary.json", summary)
    print("done", summary)


if __name__ == "__main__":
    main()
