"""M2a.4 Validation diagnostics for the multi-source candidate pools and the hybrid lists (Development snapshot).

Pure functions over `CandidatePools` and the shared evaluation contract; nothing here trains a model, reads
Final/Test data or hides relevant targets that lie outside a pool (they stay in every denominator).

  candidate_report        per-source / union / size-matched target recall, overlaps, oracle NDCG, tiers, segments
  final_list_report       source membership of the final top-K slots and relevance by exact membership pattern
  gain_loss_vs_reference  top-K hits gained / lost versus another list, by item tier
  verify_hybrid_sample    independent, deliberately naive recomputation (Fractions) of pools, signals and lists
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.evaluation.scoring import ValidatedFactors, rank_static_order
from src.evaluation.snapshots import ACTIVITY_BINS, POP_TIER_ORDER, CohortTargets, EvaluationSnapshot, HistoryArtifacts
from src.models.hybrid import SOURCE_BITS, SOURCE_NAMES, CandidatePools, beta_to_milli, rerank_pools
from src.models.itemknn import NeighborGraph, PositiveHistory

FAMILY = "hybrid"
BETAS = (0.10, 0.25, 0.50)
CONTROL_BETA = 0.0
PATTERNS = tuple(range(1, 8))  # membership bit masks of a pool item
PATTERN_LABELS = {1: "recent", 2: "als", 3: "recent+als", 4: "itemknn", 5: "recent+itemknn", 6: "als+itemknn", 7: "all three"}
DISCOUNT = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))
IDEAL_CUM = np.cumsum(DISCOUNT)


def new_benchmark_id() -> str:
    return "M2A4_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]


def hybrid_config_id(beta: float) -> str:
    return f"hybrid_b{beta:.2f}"


def select_best_hybrid(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Max full-precision Rule B NDCG@10; exact ties -> lower beta -> declared order. Rows: beta, order, ndcg_at_10_rule_b."""
    best = min(rows, key=lambda r: (-r["ndcg_at_10_rule_b"], r["beta"], r["order"]))
    ties = [r["order"] for r in rows if r["ndcg_at_10_rule_b"] == best["ndcg_at_10_rule_b"] and r["order"] != best["order"]]
    return {"winner": best, "exact_ties_with_orders": ties}


def per_user_ndcg(snapshot: EvaluationSnapshot, recs: Any) -> Dict[str, np.ndarray]:
    from src.evaluation.metrics import K_VALUES, _per_user_metrics, _validate_recommendations

    cohort, hits = _validate_recommendations(snapshot, recs, K_VALUES)
    return _per_user_metrics(hits, np.diff(cohort.target_indptr).astype(np.int64), K_VALUES)


# --------------------------------------------------------------------------------------
# Target-level membership
# --------------------------------------------------------------------------------------
def _target_keys(cohort: CohortTargets, n_items: int) -> np.ndarray:
    rel = np.diff(cohort.target_indptr)
    return np.repeat(np.arange(cohort.eval_user_ids.size, dtype=np.int64), rel) * n_items + cohort.target_item_indices.astype(np.int64)


def target_source_bits(pools: CandidatePools, cohort: CohortTargets) -> np.ndarray:
    """uint8 per cohort target (CSR order): membership bits of the target in its user's pool (0 = outside every source)."""
    if not np.array_equal(pools.user_indices, cohort.user_indices.astype(np.int64)):
        raise ValueError("Pools are not aligned with the cohort (user identity/order)")
    keys = pools.entry_rows * pools.num_items + pools.items.astype(np.int64)  # sorted: rows ascending, items ascending
    t_keys = _target_keys(cohort, pools.num_items)
    out = np.zeros(t_keys.size, dtype=np.uint8)
    if keys.size and t_keys.size:
        at = np.minimum(np.searchsorted(keys, t_keys), keys.size - 1)
        hit = keys[at] == t_keys
        out[hit] = pools.member[at[hit]]
    return out


def prefix_target_flags(cohort: CohortTargets, items: np.ndarray, n_items: int, first: Optional[np.ndarray | int] = None) -> np.ndarray:
    """bool per target: is it among the first `first` (scalar or per-user) listed items? None = whole row."""
    n = cohort.eval_user_ids.size
    width = items.shape[1]
    lim = np.full(n, width) if first is None else np.broadcast_to(np.asarray(first), (n,))
    valid = (items >= 0) & (np.arange(width)[None, :] < lim[:, None])
    rows = np.broadcast_to(np.arange(n, dtype=np.int64)[:, None], items.shape)[valid]
    keys = np.sort(rows * n_items + items[valid].astype(np.int64))
    t_keys = _target_keys(cohort, n_items)
    if keys.size == 0:
        return np.zeros(t_keys.size, dtype=bool)
    at = np.minimum(np.searchsorted(keys, t_keys), keys.size - 1)
    return keys[at] == t_keys


def oracle_ndcg(n_in_pool: np.ndarray, rel: np.ndarray, k: int = 10) -> np.ndarray:
    """Per-user NDCG@k of a perfect ranking of the relevant items inside a pool (IDCG uses ALL relevant items)."""
    dcg = np.where(n_in_pool > 0, IDEAL_CUM[np.minimum(k, np.maximum(n_in_pool, 1)) - 1], 0.0)
    return dcg / IDEAL_CUM[np.minimum(k, rel) - 1]


def _per_user_count(user_of_target: np.ndarray, flags: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(user_of_target, weights=flags.astype(np.float64), minlength=n).astype(np.int64)


def _q(x: np.ndarray) -> Dict[str, float]:
    qs = np.quantile(x, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    return {"mean": float(x.mean()), **{k: float(v) for k, v in zip(("min", "p05", "p25", "p50", "p75", "p95", "max"), qs)}}


# --------------------------------------------------------------------------------------
# Candidate generation report (complete relevance sets in every denominator)
# --------------------------------------------------------------------------------------
def candidate_report(
    snapshot: EvaluationSnapshot, cohort: CohortTargets, pools: CandidatePools, matched_flags: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """Pool composition, overlap and target recall of each source, the union and (optionally) a size-matched pool.

    Target-level micro recall = retrieved targets / all targets (every target of every user, in or out of the
    pool). Macro user recall is the mean over users of retrieved/|R_u|. The two are different numbers.
    """
    h = snapshot.history
    n_users = cohort.eval_user_ids.size
    rel = np.diff(cohort.target_indptr).astype(np.int64)
    uot = np.repeat(np.arange(n_users), rel)
    tier = h.item_pop_tier_ids[cohort.target_item_indices].astype(np.int64)
    bits = target_source_bits(pools, cohort)
    flags = {name: (bits & b) > 0 for name, b in zip(SOURCE_NAMES, SOURCE_BITS)}
    flags["union"] = bits > 0
    if matched_flags is not None:
        flags["size_matched_recent"] = np.asarray(matched_flags, dtype=bool)

    def block(f: np.ndarray) -> Dict[str, Any]:
        per_user = _per_user_count(uot, f, n_users)
        out: Dict[str, Any] = {
            "targets_total": int(f.size), "targets_in_pool": int(f.sum()),
            "target_recall_micro": float(f.mean()), "user_recall_macro": float((per_user / rel).mean()),
            "fraction_users_with_at_least_one_relevant_candidate": float((per_user > 0).mean()),
            "oracle_ndcg_at_10": float(oracle_ndcg(per_user, rel).mean()), "by_item_tier": {}, "by_activity_segment": {},
        }
        for t, name in enumerate(POP_TIER_ORDER):
            m = tier == t
            out["by_item_tier"][name] = {"targets": int(m.sum()), "targets_in_pool": int(f[m].sum()), "target_recall_micro": float(f[m].mean())}
        for b in ACTIVITY_BINS:
            um = cohort.activity_bins == b
            if um.any():
                tm = um[uot]
                out["by_activity_segment"][b] = {
                    "num_users": int(um.sum()), "target_recall_micro": float(f[tm].mean()),
                    "user_recall_macro": float((per_user[um] / rel[um]).mean()),
                    "fraction_users_with_at_least_one_relevant_candidate": float((per_user[um] > 0).mean()),
                    "oracle_ndcg_at_10": float(oracle_ndcg(per_user[um], rel[um]).mean()),
                }
        return out

    sizes, counts = pools.sizes, pools.source_counts
    pat = np.bincount(pools.entry_rows * 8 + pools.member.astype(np.int64), minlength=n_users * 8).reshape(n_users, 8)
    inter = {"recent&als": pat[:, 3] + pat[:, 7], "recent&itemknn": pat[:, 5] + pat[:, 7], "als&itemknn": pat[:, 6] + pat[:, 7], "all_three": pat[:, 7]}
    pair_src = {"recent&als": (0, 1), "recent&itemknn": (0, 2), "als&itemknn": (1, 2)}
    with np.errstate(divide="ignore", invalid="ignore"):
        jac = {k: float(np.nanmean(np.where(counts[:, a] + counts[:, b] - inter[k] > 0, inter[k] / (counts[:, a] + counts[:, b] - inter[k]), np.nan))) for k, (a, b) in pair_src.items()}
    q_als_zero = pools.q2_als == 0
    q_knn_zero = pools.q2_knn == 0
    in_a, in_k = (pools.member & 2) > 0, (pools.member & 4) > 0
    n_entries = max(int(pools.items.size), 1)
    out: Dict[str, Any] = {
        "num_users": int(n_users), "depth": pools.depth,
        "candidates_per_source": {nm: _q(counts[:, i].astype(np.float64)) for i, nm in enumerate(SOURCE_NAMES)},
        "users_with_fewer_than_depth_candidates": {nm: float((counts[:, i] < pools.depth).mean()) for i, nm in enumerate(SOURCE_NAMES)},
        "union_size": _q(sizes.astype(np.float64)),
        "union_size_histogram_share": {"<=200": float((sizes <= 200).mean()), "201-300": float(((sizes > 200) & (sizes <= 300)).mean()),
                                       "301-400": float(((sizes > 300) & (sizes <= 400)).mean()), "401-500": float(((sizes > 400) & (sizes <= 500)).mean()),
                                       "501-600": float((sizes > 500).mean())},
        "mean_pairwise_overlap_per_user": {k: float(v.mean()) for k, v in inter.items()},
        "mean_jaccard_per_user": jac,
        "union_items_by_membership_pattern_share": {PATTERN_LABELS[p]: float(pat[:, p].sum() / n_entries) for p in PATTERNS},
        "mean_union_items_by_membership_pattern": {PATTERN_LABELS[p]: float(pat[:, p].mean()) for p in PATTERNS},
        "signal_support_of_union_items": {
            "als_retrieved": float(in_a.sum() / n_entries),
            "als_scored_but_not_retrieved": float((~in_a & ~q_als_zero).sum() / n_entries),
            "als_factorless_no_score": float(q_als_zero.sum() / n_entries),
            "itemknn_retrieved": float(in_k.sum() / n_entries),
            "itemknn_positive_support_but_not_retrieved": float((~in_k & ~q_knn_zero).sum() / n_entries),
            "itemknn_no_positive_support": float(q_knn_zero.sum() / n_entries),
        },
        "targets_by_membership_pattern": {PATTERN_LABELS[p]: int((bits == p).sum()) for p in PATTERNS},
        "targets_outside_every_source": int((bits == 0).sum()),
        "unique_relevant_targets_by_source": {nm: int((bits == b).sum()) for nm, b in zip(SOURCE_NAMES, SOURCE_BITS)},
        "unique_relevant_targets_by_source_by_tier": {nm: {t_name: int(((bits == b) & (tier == t)).sum()) for t, t_name in enumerate(POP_TIER_ORDER)} for nm, b in zip(SOURCE_NAMES, SOURCE_BITS)},
        "targets_found_by_two_or_more_sources": int((np.isin(bits, (3, 5, 6, 7))).sum()),
        "sources": {nm: block(f) for nm, f in flags.items()},
    }
    if matched_flags is not None:
        u, m = flags["union"], flags["size_matched_recent"]
        out["union_vs_size_matched_recent"] = {
            "union_only_targets": int((u & ~m).sum()), "size_matched_only_targets": int((m & ~u).sum()), "both": int((u & m).sum()),
            "note": "diagnostic only: both pools hold the same number of items per user; a larger budget alone is not better candidate generation",
        }
    return out


# --------------------------------------------------------------------------------------
# Final lists
# --------------------------------------------------------------------------------------
def final_list_report(snapshot: EvaluationSnapshot, cohort: CohortTargets, items: np.ndarray, member: np.ndarray, sources: np.ndarray, k: int = 10) -> Dict[str, Any]:
    """Source membership of the top-k slots and relevance by exact membership pattern (no unique attribution)."""
    n = cohort.eval_user_ids.size
    n_items = snapshot.history.num_items
    tier_ids = snapshot.history.item_pop_tier_ids.astype(np.int64)
    it, mb, sc = items[:, :k], member[:, :k], sources[:, :k]
    valid = it >= 0
    hyb = valid & (mb > 0)
    t_keys = _target_keys(cohort, n_items)  # sorted
    slot_keys = np.arange(n, dtype=np.int64)[:, None] * n_items + it.astype(np.int64)
    at = np.minimum(np.searchsorted(t_keys, slot_keys), max(t_keys.size - 1, 0))
    hit = valid & (t_keys[at] == slot_keys)
    slot_tier = np.where(valid, tier_ids[np.maximum(it, 0)], -1)
    out: Dict[str, Any] = {
        "k": k, "slots": int(valid.sum()), "hybrid_slots": int(hyb.sum()), "fallback_slots": int((valid & (mb == 0)).sum()),
        "hits": int(hit.sum()), "hits_from_hybrid_slots": int((hit & hyb).sum()),
        "by_exact_membership_pattern": {
            PATTERN_LABELS[p]: {"slots": int((hyb & (mb == p)).sum()), "hits": int((hit & hyb & (mb == p)).sum()),
                                "hit_rate_per_slot": float((hit & hyb & (mb == p)).sum() / max((hyb & (mb == p)).sum(), 1))}
            for p in PATTERNS
        },
        "by_source_non_exclusive": {
            nm: {"slots_with_membership": int((hyb & ((mb & b) > 0)).sum()), "hits_with_membership": int((hit & hyb & ((mb & b) > 0)).sum()),
                 "slot_share": float((hyb & ((mb & b) > 0)).sum() / max(hyb.sum(), 1)),
                 "mean_items_per_list": float((hyb & ((mb & b) > 0)).sum(axis=1).mean())}
            for nm, b in zip(SOURCE_NAMES, SOURCE_BITS)
        },
        "mean_items_per_list_with_two_or_more_sources": float((hyb & np.isin(mb, (3, 5, 6, 7))).sum(axis=1).mean()),
        "mean_items_per_list_collaborative_membership": float((hyb & ((mb & 6) > 0)).sum(axis=1).mean()),
        "mean_items_per_list_recent_only": float((hyb & (mb == 1)).sum(axis=1).mean()),
        "by_item_tier_and_membership": {
            name: {"slots": int((slot_tier == t).sum()), "hits": int((hit & (slot_tier == t)).sum()),
                   **{f"slots_{nm}": int((hyb & (slot_tier == t) & ((mb & b) > 0)).sum()) for nm, b in zip(SOURCE_NAMES, SOURCE_BITS)}}
            for t, name in enumerate(POP_TIER_ORDER)
        },
        "slot_source_codes": {str(c): int((sc == c).sum()) for c in (0, 1, 2, -1)},
    }
    return out


def gain_loss_vs_reference(cohort: CohortTargets, items: np.ndarray, ref_items: np.ndarray, tier_ids: np.ndarray, n_items: int, k: int = 10) -> Dict[str, Any]:
    """Target hits within the first k slots gained / lost relative to a reference list, by item tier."""
    a = prefix_target_flags(cohort, items, n_items, k)
    b = prefix_target_flags(cohort, ref_items, n_items, k)
    tier = tier_ids[cohort.target_item_indices].astype(np.int64)
    shared = np.array([len(set(x.tolist()) & set(y.tolist())) for x, y in zip(items[:, :k], ref_items[:, :k])])
    return {
        "k": k, "hits": int(a.sum()), "reference_hits": int(b.sum()), "gained": int((a & ~b).sum()), "lost": int((~a & b).sum()),
        "by_tier": {name: {"targets": int((tier == t).sum()), "hits": int(a[tier == t].sum()), "reference_hits": int(b[tier == t].sum()),
                           "gained": int((a & ~b)[tier == t].sum()), "lost": int((~a & b)[tier == t].sum())} for t, name in enumerate(POP_TIER_ORDER)},
        "mean_shared_items": float(shared.mean()), "users_with_identical_lists": float((shared == k).mean()),
    }


def size_matched_recent_flags(history: HistoryArtifacts, cohort: CohortTargets, pools: CandidatePools) -> np.ndarray:
    """Target flags of a pool made of the first M_u eligible Recent Popularity items (M_u = the user's union size)."""
    sizes = pools.sizes
    items = rank_static_order(history, history.recent_pop_order, pools.user_indices, int(sizes.max()) if sizes.size else 1)
    if (np.sum(items >= 0, axis=1) < sizes).any():
        raise ValueError("Fewer eligible items than the union size for some user")
    return prefix_target_flags(cohort, items, history.num_items, sizes)


# --------------------------------------------------------------------------------------
# Independent verification (naive, exact rational arithmetic)
# --------------------------------------------------------------------------------------
def _avg_rank_desc(scores: Dict[int, float]) -> Dict[int, Fraction]:
    vals = list(scores.values())
    return {i: Fraction(sum(v > s for v in vals)) + Fraction(sum(v == s for v in vals) + 1, 2) for i, s in scores.items()}


def _rel_gap_small(sorted_desc: List[float], tol: float) -> bool:
    return any(abs(a - b) <= tol * max(abs(a), abs(b), 1e-300) for a, b in zip(sorted_desc[:-1], sorted_desc[1:]))


def independent_user(
    history: HistoryArtifacts, factors: ValidatedFactors, ph: PositiveHistory, graph: NeighborGraph, recipient: int, donor: int,
    depth: int, half_life_days: Optional[float], betas: Sequence[float], k: int, tol_als: float = 1e-6, tol_knn: float = 1e-9,
) -> Dict[str, Any]:
    """Pools, member bits, q2 integers and top-k lists for one user, written the obvious way."""
    seen = set(history.seen_indices[history.seen_indptr[recipient] : history.seen_indptr[recipient + 1]].tolist())
    recent_order = history.recent_pop_order[: depth + len(seen)].tolist()
    rec = [i for i in recent_order if i not in seen][:depth]
    uf = factors.user_factors[factors.user_factor_row[donor]].astype(np.float64)
    sc = (factors.item_factors.astype(np.float64) * uf).sum(axis=1)  # plain float64 dot products (no BLAS)
    als_all = {int(i): float(s) for i, s in zip(factors.item_cols.tolist(), sc.tolist()) if i not in seen}
    als_sorted = sorted(als_all.items(), key=lambda kv: (-kv[1], kv[0]))
    als = [i for i, _ in als_sorted[:depth]]
    knn_all: Dict[int, float] = {}
    lo, hi = int(ph.indptr[donor]), int(ph.indptr[donor + 1])
    for j, t in zip(ph.indices[lo:hi].tolist(), ph.timestamps[lo:hi].tolist()):
        w = 1.0 if half_life_days is None else 2.0 ** (-((ph.cutoff_unix - t) / 86400.0) / half_life_days)
        for i, s in zip(graph.indices[graph.indptr[j] : graph.indptr[j + 1]].tolist(), graph.data[graph.indptr[j] : graph.indptr[j + 1]].tolist()):
            knn_all[i] = knn_all.get(i, 0.0) + w * s
    knn_all = {i: s for i, s in knn_all.items() if i not in seen and s > 0}
    knn_sorted = sorted(knn_all.items(), key=lambda kv: (-kv[1], kv[0]))
    knn = [i for i, _ in knn_sorted[:depth]]
    pool = sorted(set(rec) | set(als) | set(knn))
    m = len(pool)
    member = {i: (1 if i in rec else 0) | (2 if i in als else 0) | (4 if i in knn else 0) for i in pool}
    pos_in_recent = {i: p for p, i in enumerate(history.recent_pop_order.tolist())} if m else {}
    by_recent = sorted(pool, key=lambda i: pos_in_recent[i])
    r_rec = {i: Fraction(p + 1) for p, i in enumerate(by_recent)}
    r_als = _avg_rank_desc({i: als_all[i] for i in pool if i in als_all})
    r_knn = _avg_rank_desc({i: knn_all[i] for i in pool if i in knn_all})
    qf = lambda r: Fraction(m) - r + 1  # noqa: E731  (q * M)
    q_rec = {i: qf(r_rec[i]) / m for i in pool}
    q_als = {i: (qf(r_als[i]) / m if i in r_als else Fraction(0)) for i in pool}
    q_knn = {i: (qf(r_knn[i]) / m if i in r_knn else Fraction(0)) for i in pool}
    lists = {}
    for beta in betas:
        b = Fraction(beta_to_milli(beta), 1000)
        score = {i: (1 - b) * q_rec[i] + b * (Fraction(1, 2) * q_als[i] + Fraction(1, 2) * q_knn[i]) for i in pool}
        lists[beta] = [i for i, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]
    near_tie = (
        _rel_gap_small([als_all[i] for i in sorted(r_als, key=lambda i: -als_all[i])], tol_als)
        or _rel_gap_small([s for _, s in als_sorted[: depth + 1]], tol_als)
        or _rel_gap_small([knn_all[i] for i in sorted(r_knn, key=lambda i: -knn_all[i])], tol_knn)
        or _rel_gap_small([s for _, s in knn_sorted[: depth + 1]], tol_knn)
    )
    return {"pool": pool, "member": member, "q2_recent": {i: int(2 * m * q_rec[i]) for i in pool}, "q2_als": {i: int(2 * m * q_als[i]) for i in pool},
            "q2_knn": {i: int(2 * m * q_knn[i]) for i in pool}, "lists": lists, "near_tie": near_tie,
            "counts": (len(rec), len(als), len(knn))}


def verify_hybrid_sample(
    history: HistoryArtifacts, factors: ValidatedFactors, ph: PositiveHistory, graph: NeighborGraph, pools: CandidatePools,
    reranked: Dict[float, np.ndarray], half_life_days: Optional[float], n_users: int = 200, seed: int = 42, k: int = 20,
) -> Dict[str, Any]:
    """Compare sampled users against `independent_user`. Differences are accepted only for users whose model scores
    contain a floating-point near-tie (float32 BLAS / summation order vs float64); everything else must match exactly."""
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(pools.num_users, size=min(n_users, pools.num_users), replace=False))
    betas = list(reranked)
    res = {"sampled_users": int(rows.size), "pool_equal": 0, "member_equal": 0, "q2_equal": 0, "source_counts_equal": 0,
           "lists_exact": {str(b): 0 for b in betas}, "explained_near_tie_users": 0, "unexplained_users": []}
    for r in rows.tolist():
        ind = independent_user(history, factors, ph, graph, int(pools.user_indices[r]), int(pools.donor_indices[r]), pools.depth, half_life_days, betas, k)
        lo, hi = int(pools.indptr[r]), int(pools.indptr[r + 1])
        items = pools.items[lo:hi].tolist()
        ok_pool = items == ind["pool"]
        ok_mem = ok_pool and [int(x) for x in pools.member[lo:hi].tolist()] == [ind["member"][i] for i in items]
        ok_q = ok_pool and all(
            [int(x) for x in getattr(pools, a)[lo:hi].tolist()] == [ind[a][i] for i in items] for a in ("q2_recent", "q2_als", "q2_knn")
        )
        ok_cnt = tuple(int(x) for x in pools.source_counts[r]) == ind["counts"]
        ok_lists = {b: [int(i) for i in reranked[b][r].tolist() if i >= 0] == ind["lists"][b] for b in betas}
        res["pool_equal"] += ok_pool
        res["member_equal"] += ok_mem
        res["q2_equal"] += ok_q
        res["source_counts_equal"] += ok_cnt
        for b in betas:
            res["lists_exact"][str(b)] += ok_lists[b]
        if not (ok_pool and ok_mem and ok_q and ok_cnt and all(ok_lists.values())):
            if ind["near_tie"]:
                res["explained_near_tie_users"] += 1
            else:
                res["unexplained_users"].append(int(pools.user_indices[r]))
    res["unexplained_count"] = len(res["unexplained_users"])
    return res


__all__ = [
    "BETAS",
    "CONTROL_BETA",
    "FAMILY",
    "PATTERN_LABELS",
    "candidate_report",
    "final_list_report",
    "gain_loss_vs_reference",
    "hybrid_config_id",
    "independent_user",
    "new_benchmark_id",
    "oracle_ndcg",
    "per_user_ndcg",
    "prefix_target_flags",
    "select_best_hybrid",
    "size_matched_recent_flags",
    "target_source_bits",
    "verify_hybrid_sample",
]
