"""Multi-source candidate generation and rank-normalised hybrid reranking (M2a.4).

Three frozen sources feed one per-user candidate pool (no retraining, no dense user-item matrix):

  A. Recent Popularity  first `depth` eligible unseen items of the frozen recent-popularity order
  B. Implicit ALS       first `depth` eligible *factor-backed* unseen items by exact dot product
  C. Temporal ItemKNN   first `depth` eligible unseen items with a strictly positive score

B and C are native lists only: a source with fewer than `depth` candidates stays short (no popularity
fill). The pool is the deduplicated union (<= 3 * depth items), stored per user in canonical item order.
Every pool item receives all three signals computed from the real models, whether or not that model
retrieved it. "Not retrieved" (a membership bit) and "no collaborative support" (signal 0) are different.

Rank normalisation (one-based descending rank r, M = the user's complete union size):

    q = (M - r + 1) / M

  Recent  : position in the frozen order (-recent_90d_pos_count, -hist_pos_count, item idx), restricted
            to the pool (a strict total order, no ties)
  ALS     : factor-backed pool items ranked by descending dot product; exact ties share the average rank;
            finite negative scores are legitimate; factorless items get q = 0
  ItemKNN : pool items with a strictly positive score ranked descending, average ranks for exact ties;
            items without positive support get q = 0

Exactness: every q is a multiple of 1 / (2M) (average ranks are half-integers), so the pool stores the
integers q2 = 2 * M * q. With beta = t / 1000 the hybrid score

    (1 - beta) * q_recent + beta * (0.5 * q_als + 0.5 * q_knn)

is ordered like the exact integer 2 * (1000 - t) * q2_recent + t * (q2_als + q2_knn); equal scores are
therefore detected exactly (no floating-point near-ties) and resolved by canonical item index.

Users without positive history receive Historical Popularity. Positive-history users must have an ALS
factor and an ItemKNN history; any inconsistency is a corrupted artifact and raises (never a silent fallback).
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.evaluation.scoring import (
    SOURCE_ITEM_FALLBACK,
    SOURCE_MODEL,
    SOURCE_PAD,
    SOURCE_USER_FALLBACK,
    ModelValidationError,
    Recommendations,
    ValidatedFactors,
    _check_cohort_alignment,
    _first_unseen,
    _user_seen,
    extract_topk,
    rank_static_order,
)
from src.evaluation.snapshots import CohortTargets, HistoryArtifacts
from src.models.itemknn import NeighborGraph, PositiveHistory, history_weight_matrix, score_candidates

SRC_RECENT, SRC_ALS, SRC_KNN = 1, 2, 4  # membership bits
SOURCE_NAMES = ("recent", "als", "itemknn")
SOURCE_BITS = (SRC_RECENT, SRC_ALS, SRC_KNN)
DEFAULT_DEPTH = 200
DEFAULT_BATCH_USERS = 512

# slot sources of hybrid lists (codes shared with the engine)
SOURCE_HYBRID = SOURCE_MODEL  # ranked by the hybrid score
SOURCE_NO_HISTORY_FALLBACK = SOURCE_USER_FALLBACK  # user without positive history -> Historical Popularity
SOURCE_POOL_SHORTFALL_FALLBACK = SOURCE_ITEM_FALLBACK  # fewer than K pool items -> Historical Popularity fill


# --------------------------------------------------------------------------------------
# Rank helpers
# --------------------------------------------------------------------------------------
def twice_average_rank_desc(rows: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """2 x the one-based descending rank within each row (exact ties share the average rank).

    `rows` groups the entries (need not be sorted); the result is aligned with the inputs. Integers keep
    average ranks exact: a tie group occupying positions a..b gets a + b.
    """
    rows = np.asarray(rows, dtype=np.int64)
    scores = np.asarray(scores)
    n = rows.size
    if scores.shape != rows.shape:
        raise ValueError("rows and scores must align")
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if not np.isfinite(scores).all():
        raise ModelValidationError("non-finite score entering a rank normalisation")
    order = np.lexsort((-scores, rows))
    r_s, s_s = rows[order], scores[order]
    new_row = np.empty(n, dtype=bool)
    new_row[0] = True
    new_row[1:] = r_s[1:] != r_s[:-1]
    idx = np.arange(n, dtype=np.int64)
    pos = idx - np.maximum.accumulate(np.where(new_row, idx, 0)) + 1
    new_grp = new_row.copy()
    new_grp[1:] |= s_s[1:] != s_s[:-1]
    start = np.flatnonzero(new_grp)
    end = np.append(start[1:], n) - 1
    grp = np.cumsum(new_grp) - 1
    out = np.empty(n, dtype=np.int64)
    out[order] = (pos[start] + pos[end])[grp]
    return out


def q2_from_twice_rank(rank2: np.ndarray, pool_size: np.ndarray) -> np.ndarray:
    """q2 = 2 * M * q = 2 * (M - r + 1) = 2 * M + 2 - 2r."""
    return 2 * pool_size.astype(np.int64) + 2 - rank2


# --------------------------------------------------------------------------------------
# Candidate pools
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CandidatePools:
    """CSR pools: row r is `user_indices[r]`; entries are unique and sorted by canonical item index."""

    depth: int
    num_items: int
    user_indices: np.ndarray  # int64 (n,) recipients
    donor_indices: np.ndarray  # int64 (n,) users whose factor / positive history drive the collaborative sources
    indptr: np.ndarray  # int64 (n + 1,)
    items: np.ndarray  # int32 (nnz,)
    member: np.ndarray  # uint8 (nnz,) bit mask of the sources that generated the item
    q2_recent: np.ndarray  # integer (nnz,), 2 * M * q
    q2_als: np.ndarray
    q2_knn: np.ndarray
    source_counts: np.ndarray  # int32 (n, 3) candidates per source (recent, als, itemknn)

    @property
    def num_users(self) -> int:
        return int(self.user_indices.size)

    @property
    def sizes(self) -> np.ndarray:
        return np.diff(self.indptr)

    @property
    def entry_rows(self) -> np.ndarray:
        return np.repeat(np.arange(self.num_users, dtype=np.int64), self.sizes)

    def q(self, which: str) -> np.ndarray:
        """Float q of one signal (reporting only; ranking uses the exact integers)."""
        arr = {"recent": self.q2_recent, "als": self.q2_als, "itemknn": self.q2_knn}[which]
        return arr / (2.0 * np.repeat(self.sizes, self.sizes))


def check_artifact_alignment(history: HistoryArtifacts, factors: ValidatedFactors, ph: PositiveHistory) -> Dict[str, Any]:
    """Factor / positive-history availability must equal "has a positive review"; anything else is corruption."""
    has_pos = history.user_hist_pos > 0
    if not np.array_equal(ph.counts > 0, has_pos):
        raise ModelValidationError("ItemKNN positive history disagrees with the snapshot's positive counts")
    n_missing = int((has_pos & ~factors.user_has_factor).sum())
    n_extra = int((~has_pos & factors.user_has_factor).sum())
    if n_missing or n_extra:
        raise ModelValidationError(
            f"Corrupted/mismatched ALS artifact: {n_missing} positive-history users lack a factor and "
            f"{n_extra} users without positive history have one (factors are trained on exactly the positives)"
        )
    return {"users_with_positive_history": int(has_pos.sum()), "users_without_positive_history": int((~has_pos).sum()),
            "users_with_factor": int(factors.user_has_factor.sum())}


def _seen_pairs(history: HistoryArtifacts, users: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    starts = history.seen_indptr[users]
    lens = history.seen_indptr[users + 1] - starts
    total = int(lens.sum())
    rows = np.repeat(np.arange(users.size, dtype=np.int64), lens)
    offs = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(lens) - lens, lens)
    return rows, history.seen_indices[np.repeat(starts, lens) + offs].astype(np.int64)


def generate_pools(
    history: HistoryArtifacts,
    factors: ValidatedFactors,
    ph: PositiveHistory,
    graph: NeighborGraph,
    users: np.ndarray,
    donors: Optional[np.ndarray] = None,
    depth: int = DEFAULT_DEPTH,
    half_life_days: Optional[float] = None,
    batch_size: int = DEFAULT_BATCH_USERS,
) -> Tuple[CandidatePools, Dict[str, Any]]:
    """Candidate pools and the three normalised signals for positive-history `users`.

    `donors[r]` (default: the user) supplies the ALS factor and the positive history (items and timestamps)
    of row r; the recipient `users[r]` always supplies the all-rating seen mask. Never reads targets.
    """
    users = np.asarray(users, dtype=np.int64)
    donors = users if donors is None else np.asarray(donors, dtype=np.int64)
    if users.ndim != 1 or donors.shape != users.shape:
        raise ValueError("users and donors must be aligned 1-D arrays")
    if depth < 1 or batch_size < 1:
        raise ValueError("depth and batch_size must be >= 1")
    if users.size and (min(users.min(), donors.min()) < 0 or max(users.max(), donors.max()) >= history.num_users):
        raise ValueError("user indices must be warm users within [0, |U_H|)")
    if factors.mapping_version != history.mapping_version or graph.num_items != history.num_items or ph.num_items != history.num_items:
        raise ModelValidationError("Factors / graph / positive history do not match the snapshot")
    if users.size and ((~factors.user_has_factor[donors]).any() or (ph.counts[donors] == 0).any()):
        raise ModelValidationError("A pool user (or donor) without an ALS factor or positive history; handle it as a no-history fallback")

    n_items = history.num_items
    n = users.size
    qdtype = np.int16 if 6 * depth < 32000 else np.int32
    recent_pos = np.empty(n_items, dtype=np.int32)
    recent_pos[history.recent_pop_order] = np.arange(n_items, dtype=np.int32)
    graph_csr = graph.to_csr()
    tm = dict.fromkeys(("recent", "als_matmul", "als_mask", "als_topk", "knn_weights", "knn_score", "knn_topk", "union", "features"), 0.0)
    fp_warnings = 0
    parts = {k: [] for k in ("items", "member", "q2r", "q2a", "q2k", "sizes", "counts")}

    for start in range(0, n, batch_size):
        sl = slice(start, min(start + batch_size, n))
        bu, bd = users[sl], donors[sl]
        nb = bu.size

        t0 = time.perf_counter()  # --- A. Recent Popularity
        rec = rank_static_order(history, history.recent_pop_order, bu, depth)
        r_row, r_col = np.nonzero(rec >= 0)
        r_item = rec[r_row, r_col].astype(np.int64)
        tm["recent"] += time.perf_counter() - t0

        t0 = time.perf_counter()  # --- B. ALS (exact dot products, batched float32)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            scores = factors.user_factors[factors.user_factor_row[bd]] @ factors.item_factors_t
        fp_warnings += len(caught)
        if not np.isfinite(scores).all():
            raise ModelValidationError(f"{int((~np.isfinite(scores)).sum())} non-finite ALS scores in batch starting at {start}")
        tm["als_matmul"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        s_rows, s_items = _seen_pairs(history, bu)
        cols = factors.item_to_col[s_items]
        keep = cols >= 0
        scores[s_rows[keep], cols[keep]] = -np.inf
        tm["als_mask"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        top = extract_topk(scores, depth)
        a_row, a_col = np.nonzero(top >= 0)
        a_item = factors.item_cols[top[a_row, a_col]].astype(np.int64)
        tm["als_topk"] += time.perf_counter() - t0

        t0 = time.perf_counter()  # --- C. Temporal ItemKNN (sparse, all positive-score unseen items)
        w = history_weight_matrix(ph, bd, half_life_days)
        tm["knn_weights"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        cand = score_candidates(w, graph_csr, history.seen_indptr, history.seen_indices, bu)
        tm["knn_score"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        k_rank = np.arange(cand.rows.size, dtype=np.int64) - cand.indptr[cand.rows]
        k_sel = k_rank < depth
        k_row, k_item = cand.rows[k_sel], cand.items[k_sel].astype(np.int64)
        tm["knn_topk"] += time.perf_counter() - t0

        t0 = time.perf_counter()  # --- union (deduplicated, canonical item order, membership bits)
        keys = np.concatenate([r_row, a_row, k_row]) * n_items + np.concatenate([r_item, a_item, k_item])
        bits = np.concatenate([np.full(r_row.size, SRC_RECENT), np.full(a_row.size, SRC_ALS), np.full(k_row.size, SRC_KNN)]).astype(np.uint8)
        order = np.argsort(keys, kind="stable")
        ks, bs = keys[order], bits[order]
        first = np.ones(ks.size, dtype=bool)
        first[1:] = ks[1:] != ks[:-1]
        starts = np.flatnonzero(first)
        ukeys = ks[starts]
        member = np.bitwise_or.reduceat(bs, starts) if ks.size else np.empty(0, dtype=np.uint8)
        p_row, p_item = ukeys // n_items, ukeys % n_items
        sizes = np.bincount(p_row, minlength=nb).astype(np.int64)
        indptr = np.zeros(nb + 1, dtype=np.int64)
        np.cumsum(sizes, out=indptr[1:])
        m_of = sizes[p_row]
        tm["union"] += time.perf_counter() - t0

        t0 = time.perf_counter()  # --- all three signals for every pool item (actual model scores)
        nnz = ukeys.size
        o = np.lexsort((recent_pos[p_item], p_row))
        pos = np.arange(nnz, dtype=np.int64) - indptr[p_row[o]] + 1
        q2r = np.empty(nnz, dtype=np.int64)
        q2r[o] = 2 * (m_of[o] - pos + 1)

        q2a = np.zeros(nnz, dtype=np.int64)
        col = factors.item_to_col[p_item]
        has = col >= 0
        if has.any():
            q2a[has] = q2_from_twice_rank(twice_average_rank_desc(p_row[has], scores[p_row[has], col[has]]), m_of[has])

        q2k = np.zeros(nnz, dtype=np.int64)
        c_keys = cand.rows * n_items + cand.items.astype(np.int64)
        c_order = np.argsort(c_keys)
        c_sorted = c_keys[c_order]
        if c_sorted.size and nnz:
            at = np.minimum(np.searchsorted(c_sorted, ukeys), c_sorted.size - 1)
            found = c_sorted[at] == ukeys
            if found.any():
                q2k[found] = q2_from_twice_rank(twice_average_rank_desc(p_row[found], cand.scores[c_order[at[found]]]), m_of[found])
        tm["features"] += time.perf_counter() - t0

        parts["items"].append(p_item.astype(np.int32))
        parts["member"].append(member)
        parts["q2r"].append(q2r.astype(qdtype))
        parts["q2a"].append(q2a.astype(qdtype))
        parts["q2k"].append(q2k.astype(qdtype))
        parts["sizes"].append(sizes)
        parts["counts"].append(np.stack([np.bincount(r_row, minlength=nb), np.bincount(a_row, minlength=nb), np.bincount(k_row, minlength=nb)], axis=1))

    cat = lambda k, dt: np.concatenate(parts[k]) if parts[k] else np.empty(0, dtype=dt)  # noqa: E731
    sizes_all = cat("sizes", np.int64)
    indptr_all = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(sizes_all, out=indptr_all[1:])
    pools = CandidatePools(
        depth=int(depth), num_items=int(n_items), user_indices=users.copy(), donor_indices=donors.copy(), indptr=indptr_all,
        items=cat("items", np.int32), member=cat("member", np.uint8), q2_recent=cat("q2r", qdtype), q2_als=cat("q2a", qdtype),
        q2_knn=cat("q2k", qdtype),
        source_counts=np.concatenate(parts["counts"]).astype(np.int32) if parts["counts"] else np.zeros((0, 3), np.int32),
    )
    stats = {"seconds": {k: round(v, 4) for k, v in tm.items()}, "num_users": int(n), "depth": int(depth), "batch_size": int(batch_size),
             "half_life_days": half_life_days, "fp_warning_count": int(fp_warnings), "pool_entries": int(pools.items.size)}
    return pools, stats


# --------------------------------------------------------------------------------------
# Hybrid scoring and lists
# --------------------------------------------------------------------------------------
def beta_to_milli(beta: float) -> int:
    t = int(round(float(beta) * 1000))
    if not 0 <= t <= 1000 or abs(t / 1000.0 - float(beta)) > 1e-12:
        raise ValueError("beta must be a multiple of 0.001 in [0, 1]")
    return t


def hybrid_integer_scores(pools: CandidatePools, beta: float, lo: int = 0, hi: Optional[int] = None) -> np.ndarray:
    """2000 * 2M * hybrid_score as exact int64 (equal iff the hybrid scores are mathematically equal)."""
    t = beta_to_milli(beta)
    sl = slice(lo, pools.items.size if hi is None else hi)
    return 2 * (1000 - t) * pools.q2_recent[sl].astype(np.int64) + t * (pools.q2_als[sl].astype(np.int64) + pools.q2_knn[sl].astype(np.int64))


def rerank_pools(pools: CandidatePools, beta: float, k: int = 20, chunk_users: int = 8192) -> Tuple[np.ndarray, np.ndarray]:
    """Top-k pool items per user by hybrid score (ties -> canonical item index). Returns (items, member), -1 / 0 padded."""
    if k < 1:
        raise ValueError("k must be >= 1")
    n = pools.num_users
    items = np.full((n, k), -1, dtype=np.int32)
    member = np.zeros((n, k), dtype=np.uint8)
    for a in range(0, n, chunk_users):
        b = min(a + chunk_users, n)
        lo, hi = int(pools.indptr[a]), int(pools.indptr[b])
        sizes = np.diff(pools.indptr[a : b + 1])
        rows = np.repeat(np.arange(b - a, dtype=np.int64), sizes)
        score = hybrid_integer_scores(pools, beta, lo, hi)
        o = np.lexsort((-score, rows))  # stable: pool entries are in ascending item order -> canonical ties
        pos = np.arange(hi - lo, dtype=np.int64) - (pools.indptr[a:b][rows] - lo)
        sel = pos < k
        items[a + rows[sel], pos[sel]] = pools.items[lo:hi][o][sel]
        member[a + rows[sel], pos[sel]] = pools.member[lo:hi][o][sel]
    return items, member


def recommend_hybrid(
    history: HistoryArtifacts,
    snapshot_id: str,
    cohort: CohortTargets,
    pools: CandidatePools,
    beta: float,
    k: int = 20,
    model_name: str = "hybrid",
) -> Tuple[Recommendations, np.ndarray, Dict[str, Any]]:
    """Top-k lists for a cohort whose positive-history users own `pools` (in cohort order).

    Users without positive history (and cold users) -> Historical Popularity (SOURCE_NO_HISTORY_FALLBACK).
    A pool with fewer than k items is completed with Historical Popularity over eligible, not yet listed items
    (SOURCE_POOL_SHORTFALL_FALLBACK); padding only if fewer than k eligible items exist. Returns
    (Recommendations, membership bits per slot (uint8, 0 for fallback slots), info).
    """
    _check_cohort_alignment(history, cohort)
    users = cohort.user_indices.astype(np.int64)
    has_pos = (users >= 0) & (history.user_hist_pos[np.maximum(users, 0)] > 0)
    if not np.array_equal(pools.user_indices, users[has_pos]):
        raise ValueError("Pools do not belong to the positive-history users of this cohort (order/identity mismatch)")
    n = users.size
    items = np.full((n, k), -1, dtype=np.int32)
    sources = np.full((n, k), SOURCE_PAD, dtype=np.int8)
    member = np.zeros((n, k), dtype=np.uint8)
    rows_pos = np.flatnonzero(has_pos)

    h_items, h_member = rerank_pools(pools, beta, k)
    items[rows_pos], member[rows_pos] = h_items, h_member
    sources[rows_pos] = np.where(h_items >= 0, SOURCE_HYBRID, SOURCE_PAD)

    scratch = np.zeros(history.num_items, dtype=bool)
    nh = np.flatnonzero(~has_pos)
    if nh.size:
        fb = rank_static_order(history, history.hist_pop_order, users[nh], k)
        items[nh] = fb
        sources[nh] = np.where(fb >= 0, SOURCE_NO_HISTORY_FALLBACK, SOURCE_PAD)
    short = rows_pos[(h_items < 0).any(axis=1)]
    for r in short:
        have = items[r][items[r] >= 0]
        fill = _first_unseen(history.hist_pop_order, np.concatenate([_user_seen(history, int(users[r])), have]), k - have.size, scratch)
        items[r, have.size : have.size + fill.size] = fill
        sources[r, have.size : have.size + fill.size] = SOURCE_POOL_SHORTFALL_FALLBACK
    recs = Recommendations(
        snapshot_id=snapshot_id, mapping_version=history.mapping_version, cohort_name=cohort.cohort_name, model_name=model_name,
        k=k, eval_user_ids=cohort.eval_user_ids.copy(), user_indices=cohort.user_indices.copy(), items=items, sources=sources,
    )
    info = {"beta": float(beta), "users": int(n), "users_with_pool": int(has_pos.sum()), "no_history_fallback_users": int(nh.size),
            "pool_shortfall_users": int(short.size), "pool_shortfall_slots": int((sources == SOURCE_POOL_SHORTFALL_FALLBACK).sum())}
    return recs, member, info


__all__ = [
    "DEFAULT_DEPTH",
    "SOURCE_BITS",
    "SOURCE_HYBRID",
    "SOURCE_NAMES",
    "SOURCE_NO_HISTORY_FALLBACK",
    "SOURCE_POOL_SHORTFALL_FALLBACK",
    "SRC_ALS",
    "SRC_KNN",
    "SRC_RECENT",
    "CandidatePools",
    "beta_to_milli",
    "check_artifact_alignment",
    "generate_pools",
    "hybrid_integer_scores",
    "q2_from_twice_rank",
    "recommend_hybrid",
    "rerank_pools",
    "twice_average_rank_desc",
]
