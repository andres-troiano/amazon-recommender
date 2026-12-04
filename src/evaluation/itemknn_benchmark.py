"""M2a.3 Validation benchmark of ItemKNN on the Development snapshot ONLY.

Host-side (NumPy/SciPy, no Spark): evaluates one ItemKNN configuration with the existing exact ranking
engine (Rule A generated once, Rule B derived by `select_cohort`), adds neighbourhood-specific diagnostics
(candidate generation before ranking/fallback, collaborative vs fallback slots, graph statistics) and writes
one non-overwriting run per configuration through the shared reporting/MLflow integration.

Cold users have no positive history: their lists equal Historical Popularity. They are not re-evaluated
for every configuration; `verify_cold_equivalence` checks once that the ItemKNN path reproduces the stored
Historical Popularity cold-user result exactly.
"""

from __future__ import annotations

import json
import math
import resource
import sys
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from loguru import logger

from src.evaluation.baseline_benchmark import DEV_SNAPSHOT_ID, _Warnings
from src.evaluation.metrics import (
    K_VALUES,
    EvaluationInputError,
    _per_user_metrics,
    _validate_recommendations,
    evaluate_ranking,
)
from src.evaluation.reporting import (
    MLFLOW_EXPERIMENT,
    PRIMARY_COHORT,
    PRIMARY_METRIC,
    RUN_BENCHMARK,
    flatten_scalar_metrics,
    log_run_to_mlflow,
    ndcg10_lift,
    write_json_once,
    write_run,
)
from src.evaluation.scoring import ModelValidationError, select_cohort
from src.evaluation.snapshots import ACTIVITY_BINS, POP_TIER_ORDER, CohortTargets, EvaluationSnapshot, HistoryArtifacts
from src.models.itemknn import (
    SOURCE_COLLABORATIVE,
    SOURCE_NO_HISTORY_FALLBACK,
    SOURCE_SHORTFALL_FALLBACK,
    KnnUserDiagnostics,
    NeighborGraph,
    PositiveHistory,
    history_weight_matrix,
    recommend_itemknn_cohort,
    score_candidates,
)

FAMILY = "itemknn"
GLOBAL_SEED = 42
SHUFFLE_SEED = 42
BOOTSTRAP_REPLICATES = 2000
FALLBACK_LABELS = {
    "model_slots": "collaborative slots (positive neighbourhood score)",
    "user_fallback_slots": "fallback: user has no positive history (Historical Popularity)",
    "item_fallback_slots": "fallback: fewer than K positive-score neighbourhood candidates (Historical Popularity)",
    "note": "ItemKNN has no latent factors: the generic 'factor' fields of the shared engine do not apply",
}


def new_benchmark_id() -> str:
    return "M2A3_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]


def knn_config_id(max_neighbors: int, shrinkage: float, half_life_days: Optional[float] = None) -> str:
    base = f"itemknn_L{max_neighbors}_g{shrinkage:g}"
    return base if half_life_days is None else f"{base}_hl{half_life_days:g}"


def peak_rss_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def scipy_version() -> Optional[str]:
    try:
        return metadata.version("scipy")
    except metadata.PackageNotFoundError:
        return None


# --------------------------------------------------------------------------------------
# Selection (predeclared tie rule)
# --------------------------------------------------------------------------------------
def select_best_knn(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Max full-precision Rule B NDCG@10 among successful rows; ties -> fewer neighbours -> declared order.

    Each row needs: `run` (declared order, 1-based), `status`, `max_neighbors`, `ndcg_at_10_rule_b`.
    """
    ok = [r for r in rows if r.get("status") == "ok"]
    if not ok:
        return {"status": "no_successful_configuration", "winner": None}
    best = min(ok, key=lambda r: (-r["ndcg_at_10_rule_b"], r["max_neighbors"], r["run"]))
    ties = [r["run"] for r in ok if r["ndcg_at_10_rule_b"] == best["ndcg_at_10_rule_b"] and r["run"] != best["run"]]
    return {"status": "selected", "winner": best, "exact_ties_with_runs": ties}


# --------------------------------------------------------------------------------------
# Shuffled-history control
# --------------------------------------------------------------------------------------
def _derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    if n < 2:
        raise ValueError(f"A derangement needs at least 2 users, got {n}")
    ident = np.arange(n)
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == ident):
            return perm


def shuffled_history_donors(
    cohort: CohortTargets, history: HistoryArtifacts, seed: int = SHUFFLE_SEED
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Donor user index for every cohort user: complete positive histories permuted within activity bins.

    Row r keeps its own identity and seen mask; its scoring history (items and timestamps) is that of
    `donors[r]`, a different user of the same total-activity bin (zero fixed points).
    """
    cu = np.asarray(cohort.user_indices, dtype=np.int64)
    if cu.size == 0 or (cu < 0).any():
        raise ValueError("Shuffled-history control needs a non-empty cohort of warm users")
    if not np.array_equal(cohort.activity_bins, history.user_activity_bins[cu]):
        raise ValueError("Cohort activity bins disagree with the history activity bins")
    donors = cu.copy()
    info: Dict[str, Any] = {"seed": int(seed), "bins": {}}
    for name, child in zip(ACTIVITY_BINS, np.random.SeedSequence(int(seed)).spawn(len(ACTIVITY_BINS))):
        rows = np.flatnonzero(cohort.activity_bins == name)
        if rows.size == 0:
            continue
        perm = _derangement(rows.size, np.random.default_rng(child))
        donors[rows] = cu[rows[perm]]
        info["bins"][name] = {"num_users": int(rows.size), "fixed_points": int((donors[rows] == cu[rows]).sum())}
    if (donors == cu).any():
        raise AssertionError("Shuffled-history donors contain a fixed point")
    info["total_fixed_points"] = 0
    info["is_permutation_of_cohort"] = bool(np.array_equal(np.sort(donors), np.sort(cu)))
    return donors, info


# --------------------------------------------------------------------------------------
# Candidate generation (before ranking and fallback) against the complete relevance sets
# --------------------------------------------------------------------------------------
def candidate_target_membership(
    history: HistoryArtifacts,
    ph: PositiveHistory,
    graph: NeighborGraph,
    cohort: CohortTargets,
    half_life_days: Optional[float] = None,
    donor_users: Optional[np.ndarray] = None,
    batch_size: int = 1024,
) -> np.ndarray:
    """bool per cohort target (CSR order): is the target a positive-score unseen neighbourhood candidate?

    Targets outside the candidate set stay in the denominator (they count as not generated).
    """
    n_items = history.num_items
    users = cohort.user_indices.astype(np.int64)
    donors = users if donor_users is None else np.asarray(donor_users, dtype=np.int64)
    graph_csr = graph.to_csr()
    flags = np.zeros(cohort.target_item_indices.size, dtype=bool)
    for start in range(0, users.size, batch_size):
        stop = min(start + batch_size, users.size)
        w = history_weight_matrix(ph, donors[start:stop], half_life_days)
        cand = score_candidates(w, graph_csr, history.seen_indptr, history.seen_indices, users[start:stop])
        cand_keys = np.sort(cand.rows * n_items + cand.items.astype(np.int64))
        lo, hi = int(cohort.target_indptr[start]), int(cohort.target_indptr[stop])
        counts = np.diff(cohort.target_indptr[start : stop + 1])
        t_keys = np.repeat(np.arange(stop - start, dtype=np.int64), counts) * n_items + cohort.target_item_indices[lo:hi].astype(np.int64)
        if cand_keys.size and t_keys.size:
            pos = np.minimum(np.searchsorted(cand_keys, t_keys), cand_keys.size - 1)
            flags[lo:hi] = cand_keys[pos] == t_keys
    return flags


def _quantiles(x: np.ndarray) -> Dict[str, float]:
    if x.size == 0:
        return {}
    q = np.quantile(x, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    return {"mean": float(x.mean()), **{k: float(v) for k, v in zip(("min", "p05", "p25", "p50", "p75", "p95", "p99", "max"), q)}}


def _ratio(a: float, b: float) -> Optional[float]:
    return float(a / b) if b else None


def knn_diagnostics(
    snapshot: EvaluationSnapshot,
    cohort: CohortTargets,
    recs: Any,
    diag: KnnUserDiagnostics,
    target_in_candidates: np.ndarray,
) -> Dict[str, Any]:
    """Neighbourhood-specific diagnostics for one cohort (JSON-ready)."""
    h = snapshot.history
    _, hits = _validate_recommendations(snapshot, recs, K_VALUES)
    n_users = cohort.eval_user_ids.size
    items, sources = recs.items, recs.sources
    ncand = diag.num_candidates.astype(np.int64)
    rel = np.diff(cohort.target_indptr).astype(np.int64)
    tier_ids = h.item_pop_tier_ids.astype(np.int64)
    user_of_target = np.repeat(np.arange(n_users), rel)
    tgt_hit_users = np.bincount(user_of_target[target_in_candidates], minlength=n_users)

    out: Dict[str, Any] = {
        "num_users": int(n_users),
        "users_without_positive_history": int((~diag.has_positive_history).sum()),
        "positive_score_candidates_per_user": _quantiles(ncand.astype(np.float64)),
        "fraction_users_without_collaborative_candidates": float((ncand == 0).mean()),
        "fraction_users_with_fewer_than_k_candidates": {str(k): float((ncand < k).mean()) for k in K_VALUES},
        "slots": {},
        "retrieved_targets": {},
        "candidate_generation": {
            "targets": int(target_in_candidates.size),
            "targets_in_candidate_set": int(target_in_candidates.sum()),
            "target_recall": _ratio(float(target_in_candidates.sum()), float(target_in_candidates.size)),
            "users_with_at_least_one_relevant_candidate": int((tgt_hit_users > 0).sum()),
            "fraction_users_with_at_least_one_relevant_candidate": float((tgt_hit_users > 0).mean()),
            "mean_user_level_recall": float((tgt_hit_users / rel).mean()),
        },
    }
    for k in K_VALUES:
        s = sources[:, :k]
        h = hits[:, :k]
        total = int(s.size)
        out["slots"][str(k)] = {
            "total_slots": total,
            "collaborative_slots": int((s == SOURCE_COLLABORATIVE).sum()),
            "fallback_shortfall_slots": int((s == SOURCE_SHORTFALL_FALLBACK).sum()),
            "fallback_no_positive_history_slots": int((s == SOURCE_NO_HISTORY_FALLBACK).sum()),
            "padding_slots": int((s < 0).sum()),
            "users_with_shortfall_fallback": int((s == SOURCE_SHORTFALL_FALLBACK).any(axis=1).sum()),
            "users_with_no_history_fallback": int((s == SOURCE_NO_HISTORY_FALLBACK).any(axis=1).sum()),
            "collaborative_slot_share": float((s == SOURCE_COLLABORATIVE).sum() / total) if total else None,
        }
        n_hit = int(h.sum())
        out["retrieved_targets"][str(k)] = {
            "total": n_hit,
            "from_collaborative_slots": int((h & (s == SOURCE_COLLABORATIVE)).sum()),
            "from_shortfall_fallback_slots": int((h & (s == SOURCE_SHORTFALL_FALLBACK)).sum()),
            "from_no_history_fallback_slots": int((h & (s == SOURCE_NO_HISTORY_FALLBACK)).sum()),
            "collaborative_share": _ratio(float((h & (s == SOURCE_COLLABORATIVE)).sum()), float(n_hit)),
        }

    tgt_tier = tier_ids[cohort.target_item_indices]
    by_tier: Dict[str, Any] = {}
    top10, src10 = items[:, :10], sources[:, :10]
    slot_tier = np.where(top10 >= 0, tier_ids[np.maximum(top10, 0)], -1)
    for t, name in enumerate(POP_TIER_ORDER):
        m = tgt_tier == t
        by_tier[name] = {
            "targets": int(m.sum()),
            "targets_in_candidate_set": int(target_in_candidates[m].sum()),
            "candidate_generation_target_recall": _ratio(float(target_in_candidates[m].sum()), float(m.sum())),
            "top10_slots_collaborative": int(((slot_tier == t) & (src10 == SOURCE_COLLABORATIVE)).sum()),
            "top10_slots_fallback": int(((slot_tier == t) & (src10 > SOURCE_COLLABORATIVE)).sum()),
        }
    out["by_item_tier"] = by_tier

    by_bin: Dict[str, Any] = {}
    for b in ACTIVITY_BINS:
        m = cohort.activity_bins == b
        if not m.any():
            continue
        tm = m[user_of_target]
        s10 = sources[m, :10]
        by_bin[b] = {
            "num_users": int(m.sum()),
            "candidate_generation_target_recall": _ratio(float(target_in_candidates[tm].sum()), float(tm.sum())),
            "fraction_users_without_collaborative_candidates": float((ncand[m] == 0).mean()),
            "fraction_users_with_fewer_than_10_candidates": float((ncand[m] < 10).mean()),
            "mean_positive_score_candidates": float(ncand[m].mean()),
            "top10_fallback_slot_share": float((s10 > SOURCE_COLLABORATIVE).sum() / s10.size),
        }
    out["by_activity_segment"] = by_bin
    return out


def _rows_in(ids_all: np.ndarray, ids_sub: np.ndarray) -> np.ndarray:
    pos = {u: i for i, u in enumerate(ids_all.tolist())}
    return np.array([pos[u] for u in ids_sub.tolist()], dtype=np.int64)


def subset_user_arrays(
    cohort_all: CohortTargets, cohort_sub: CohortTargets, diag: KnnUserDiagnostics, flags: np.ndarray
) -> Tuple[KnnUserDiagnostics, np.ndarray]:
    """Rows/targets of `cohort_sub` (e.g. Rule B) taken from arrays computed once for `cohort_all` (Rule A)."""
    rows = _rows_in(cohort_all.eval_user_ids, cohort_sub.eval_user_ids)
    sub_diag = KnnUserDiagnostics(diag.num_candidates[rows], diag.has_positive_history[rows])
    counts = np.diff(cohort_all.target_indptr)[rows]
    starts = cohort_all.target_indptr[rows]
    offs = np.arange(int(counts.sum()), dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
    pos = np.repeat(starts, counts) + offs
    if not np.array_equal(cohort_all.target_item_indices[pos], cohort_sub.target_item_indices):
        raise ValueError("Sub-cohort targets differ from the parent cohort's targets")
    return sub_diag, flags[pos]


# --------------------------------------------------------------------------------------
# Independent verification on real data
# --------------------------------------------------------------------------------------
def verify_graph_sample(
    history: HistoryArtifacts, ph: PositiveHistory, graph: NeighborGraph, n_sources: int = 25, seed: int = 42
) -> Dict[str, Any]:
    """Recompute the neighbour lists of sampled source items with plain Python (no SciPy products)."""
    rng = np.random.default_rng(seed)
    item_users: Dict[int, List[int]] = {}
    counts = ph.counts
    users_idx = np.repeat(np.arange(ph.num_users), counts)
    for u, i in zip(users_idx.tolist(), ph.indices.tolist()):
        item_users.setdefault(i, []).append(u)
    candidates = np.array(sorted(item_users), dtype=np.int64)
    sources = rng.choice(candidates, size=min(n_sources, candidates.size), replace=False)
    bad: List[int] = []
    max_sim_err = 0.0
    for j in sources.tolist():
        cnt: Counter = Counter()
        for u in item_users[j]:
            for i in ph.indices[ph.indptr[u] : ph.indptr[u + 1]].tolist():
                if i != j:
                    cnt[i] += 1
        sims = {
            i: c / math.sqrt(len(item_users[j]) * len(item_users[i])) * (c / (c + graph.shrinkage)) for i, c in cnt.items()
        }
        expect = sorted(sims.items(), key=lambda kv: (-kv[1], kv[0]))[: graph.max_neighbors]
        got_i = graph.indices[graph.indptr[j] : graph.indptr[j + 1]].tolist()
        got_s = graph.data[graph.indptr[j] : graph.indptr[j + 1]]
        if got_i != [i for i, _ in expect]:
            bad.append(j)
            continue
        if expect:
            max_sim_err = max(max_sim_err, float(np.abs(got_s - np.array([s for _, s in expect])).max()))
    # sources with no positive history must have no neighbours at all
    no_support = np.setdiff1d(np.arange(ph.num_items), candidates)
    isolated_ok = bool((graph.neighbor_counts[no_support] == 0).all())
    return {
        "sampled_sources": int(sources.size),
        "neighbor_list_mismatches": len(bad),
        "mismatching_sources": bad,
        "max_abs_similarity_error": max_sim_err,
        "zero_support_items": int(no_support.size),
        "zero_support_items_have_no_neighbors": isolated_ok,
    }


def verify_recommendation_sample(
    history: HistoryArtifacts,
    ph: PositiveHistory,
    graph: NeighborGraph,
    cohort: CohortTargets,
    recs: Any,
    n_users: int = 100,
    half_life_days: Optional[float] = None,
    donor_users: Optional[np.ndarray] = None,
    seed: int = 42,
    rel_tol: float = 1e-9,
) -> Dict[str, Any]:
    """Re-derive sampled users' Top-K with dictionaries and loops; near-ties (<= rel_tol) may be ordered either way."""
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(cohort.user_indices.size, size=min(n_users, cohort.user_indices.size), replace=False))
    k = recs.items.shape[1]
    exact = near_tie = unexplained = 0
    for r in rows.tolist():
        u = int(cohort.user_indices[r])
        d = u if donor_users is None else int(donor_users[r])
        seen = set(history.seen_indices[history.seen_indptr[u] : history.seen_indptr[u + 1]].tolist()) if u >= 0 else set()
        score: Dict[int, float] = {}
        if d >= 0:
            lo, hi = int(ph.indptr[d]), int(ph.indptr[d + 1])
            for j, t in zip(ph.indices[lo:hi].tolist(), ph.timestamps[lo:hi].tolist()):
                w = 1.0 if half_life_days is None else 2.0 ** (-((ph.cutoff_unix - t) / 86400.0) / half_life_days)
                for i, s in zip(
                    graph.indices[graph.indptr[j] : graph.indptr[j + 1]].tolist(), graph.data[graph.indptr[j] : graph.indptr[j + 1]].tolist()
                ):
                    score[i] = score.get(i, 0.0) + w * s
        cand = sorted(((i, s) for i, s in score.items() if i not in seen and s > 0), key=lambda kv: (-kv[1], kv[0]))
        top = [i for i, _ in cand[:k]]
        if len(top) < k:
            taken = seen | set(top)
            for i in history.hist_pop_order.tolist():
                if len(top) == k:
                    break
                if i not in taken:
                    top.append(i)
        got = [int(i) for i in recs.items[r].tolist() if i >= 0]
        if got == top:
            exact += 1
            continue
        # A differing position is explained only if both items are collaborative candidates whose scores
        # agree within rel_tol (a floating-point near-tie ordered differently by the two summation orders).
        sc = dict(cand)
        ok = len(got) == len(top) and all(
            a == b or (a in sc and b in sc and abs(sc[a] - sc[b]) <= rel_tol * max(sc[a], sc[b])) for a, b in zip(got, top)
        )
        if ok:
            near_tie += 1
        else:
            unexplained += 1
    donor_rows = cohort.user_indices[rows] if donor_users is None else np.asarray(donor_users)[rows]
    no_history = int(sum(1 for x in donor_rows.tolist() if x < 0 or ph.indptr[x + 1] == ph.indptr[x]))
    return {
        "sampled_users": int(rows.size),
        "exact_list_matches": exact,
        "explained_near_tie_differences": near_tie,
        "unexplained_differences": unexplained,
        "rel_tol": rel_tol,
        "sampled_users_without_positive_history": no_history,
    }


def verify_cold_equivalence(
    snapshot: EvaluationSnapshot, ph: PositiveHistory, graph: NeighborGraph, reference_cold: Dict[str, Any]
) -> Dict[str, Any]:
    """The ItemKNN path for cold users must reproduce the stored Historical Popularity cold-user result."""
    recs, diag = recommend_itemknn_cohort(
        snapshot.history, snapshot.snapshot_id, snapshot.cohorts["cold_users"], ph, graph, "itemknn_cold_check"
    )
    res = evaluate_ranking(snapshot, recs)
    all_fb = bool(np.all(recs.sources[recs.items >= 0] == SOURCE_NO_HISTORY_FALLBACK))
    max_diff = max(abs(res["metrics"][m] - reference_cold["metrics"][m]) for m in reference_cold["metrics"])
    out = {
        "users": int(res["support"]["num_users"]),
        "all_slots_are_no_history_fallback": all_fb,
        "users_with_positive_history": int(diag.has_positive_history.sum()),
        "max_abs_metric_difference_vs_stored_historical_popularity": float(max_diff),
        "reused_reference_run": reference_cold.get("run_id"),
    }
    if not all_fb or max_diff > 1e-12:
        raise ModelValidationError(f"Cold-user path differs from the Historical Popularity reference: {out}")
    return out


# --------------------------------------------------------------------------------------
# One configuration
# --------------------------------------------------------------------------------------
def evaluate_knn_config(
    snapshot: EvaluationSnapshot,
    ph: PositiveHistory,
    graph: NeighborGraph,
    runs_root: Path,
    benchmark_id: str,
    refs: Dict[str, Any],
    *,
    config_id: str,
    stage: str,
    half_life_days: Optional[float] = None,
    graph_info: Optional[Dict[str, Any]] = None,
    anchor_config_id: Optional[str] = None,
    run_type: str = RUN_BENCHMARK,
    log_to_mlflow: bool = True,
    experiment: str = MLFLOW_EXPERIMENT,
    tracking_uri: Optional[str] = None,
    verify_users: int = 100,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluate one configuration on Validation (Rule A once, Rule B derived) and write one run."""
    if snapshot.snapshot_id != DEV_SNAPSHOT_ID:
        raise ValueError("M2a.3 evaluates the Development snapshot only")
    h = snapshot.history
    for existing in sorted((Path(runs_root) / snapshot.snapshot_id / FAMILY).glob("*/run_manifest.json")):
        m = json.loads(existing.read_text())
        if m.get("benchmark_id") == benchmark_id and m.get("model_config", {}).get("config_id") == config_id:
            raise FileExistsError(f"{config_id} was already evaluated in benchmark {benchmark_id}: {existing.parent}")

    timings: Dict[str, float] = {}
    rule_a, rule_b = snapshot.cohorts["rule_a"], snapshot.cohorts["rule_b"]
    with _Warnings() as w:
        t0 = time.perf_counter()
        rec_a, diag_a = recommend_itemknn_cohort(
            h, snapshot.snapshot_id, rule_a, ph, graph, config_id, k=20, half_life_days=half_life_days
        )
        timings["recommend_rule_a"] = time.perf_counter() - t0
        rec_b = select_cohort(rec_a, rule_b)
        t0 = time.perf_counter()
        res_a = evaluate_ranking(snapshot, rec_a)
        res_b = evaluate_ranking(snapshot, rec_b)
        timings["evaluate_ranking"] = time.perf_counter() - t0
    for res in (res_a, res_b):
        res["fallback_labels"] = FALLBACK_LABELS

    t0 = time.perf_counter()
    flags_a = candidate_target_membership(h, ph, graph, rule_a, half_life_days)
    timings["candidate_generation_diagnostics"] = time.perf_counter() - t0
    diag_b, flags_b = subset_user_arrays(rule_a, rule_b, diag_a, flags_a)
    knn_diag = {
        "rule_b": knn_diagnostics(snapshot, rule_b, rec_b, diag_b, flags_b),
        "rule_a": knn_diagnostics(snapshot, rule_a, rec_a, diag_a, flags_a),
    }

    t0 = time.perf_counter()
    check = {
        "recommendations": verify_recommendation_sample(h, ph, graph, rule_a, rec_a, verify_users, half_life_days),
        "rule_b_derived_from_rule_a": True,
    }
    timings["verify_sample"] = time.perf_counter() - t0
    if check["recommendations"]["unexplained_differences"]:
        raise ModelValidationError(f"Independent recommendation check failed: {check['recommendations']}")

    ranking_lift = {
        "recent_popularity_rule_b": ndcg10_lift(res_b, refs["recent_popularity"]["cohorts"]["rule_b"]),
        "historical_popularity_rule_b": ndcg10_lift(res_b, refs["historical_popularity"]["cohorts"]["rule_b"]),
    }
    ranking = {
        "model": config_id,
        "k_values": list(K_VALUES),
        "primary_cohort": PRIMARY_COHORT,
        "primary_metric": PRIMARY_METRIC,
        "cohorts": {"rule_b": res_b, "rule_a": res_a},
        "cold_users": {
            "evaluated_here": False,
            "reason": "cold users have no positive history; lists equal the Historical Popularity fallback (verified once per benchmark)",
            "reference_run_id": refs["run_ids"]["historical_popularity"],
            "reference_metrics": refs["historical_popularity"]["cohorts"]["cold_users"]["metrics"],
        },
        "lift_vs_baselines": ranking_lift,
        "checks": check,
        "knn_diagnostics": knn_diag,
    }
    model_config = {
        "config_id": config_id,
        "family": FAMILY,
        "stage": stage,
        "max_neighbors": graph.max_neighbors,
        "shrinkage": graph.shrinkage,
        "half_life_days": half_life_days,
        "similarity": "C_ij / sqrt(C_ii C_jj) * C_ij / (C_ij + gamma), off-diagonal, positive support only",
        "feedback": "binary positives rating >= 4, history only",
        "anchor_config_id": anchor_config_id,
        "graph_fingerprint": graph.fingerprint(),
        "graph": graph_info,
    }
    extra = {
        "status": "ok",
        "config_id": config_id,
        "stage": stage,
        "graph": graph_info,
        "evaluation_timings_sec": {k: round(v, 4) for k, v in timings.items()},
        "recommendation_stats": rec_a.stats,
        "evaluation_runtime_warning_count": w.count,
        "evaluation_runtime_warnings": w.messages,
        "peak_rss_bytes_at_end": peak_rss_bytes(),
        "scipy_version": scipy_version(),
        "benchmark_timings_note": "graph construction timings are recorded once per graph in graph_info",
    }
    run_dir, manifest = write_run(
        runs_root, snapshot, run_type=run_type, benchmark_id=benchmark_id, model_family=FAMILY,
        model_config=model_config, seeds={"global_seed": GLOBAL_SEED, "shuffle_seed": SHUFFLE_SEED},
        timings_sec=timings, ranking=ranking, extra=extra, fp_warnings_observed=w.count, repo_root=repo_root,
    )
    mlflow_id = None
    if log_to_mlflow:
        scalars = flatten_scalar_metrics(ranking, None)
        scalars["lift.recent_pop.ndcg_at_10_abs_diff"] = ranking_lift["recent_popularity_rule_b"]["ndcg_at_10_abs_diff"]
        scalars["recommend_rule_a_sec"] = float(timings["recommend_rule_a"])
        scalars["candidate_generation_target_recall"] = knn_diag["rule_b"]["candidate_generation"]["target_recall"]
        mlflow_id = log_run_to_mlflow(run_dir, manifest, scalars, experiment, tracking_uri)
        write_json_once(run_dir / "mlflow_run.json", {"experiment": experiment, "tracking_uri": tracking_uri or "file:./mlruns", "mlflow_run_id": mlflow_id})
    logger.info(f"{config_id}: Rule B NDCG@10={res_b['metrics'][PRIMARY_METRIC]:.6f} -> {run_dir}")
    return {
        "status": "ok", "config_id": config_id, "stage": stage, "run_id": manifest["run_id"], "run_dir": str(run_dir),
        "mlflow_run_id": mlflow_id, "max_neighbors": graph.max_neighbors, "shrinkage": graph.shrinkage,
        "half_life_days": half_life_days, "ndcg_at_10_rule_b": res_b["metrics"][PRIMARY_METRIC],
        "recs_rule_a": rec_a, "diag_rule_a": diag_a, "timings": timings,
    }


__all__ = [
    "BOOTSTRAP_REPLICATES",
    "FAMILY",
    "FALLBACK_LABELS",
    "SHUFFLE_SEED",
    "candidate_target_membership",
    "evaluate_knn_config",
    "knn_config_id",
    "knn_diagnostics",
    "new_benchmark_id",
    "peak_rss_bytes",
    "select_best_knn",
    "shuffled_history_donors",
    "subset_user_arrays",
    "verify_cold_equivalence",
    "verify_graph_sample",
    "verify_recommendation_sample",
]
