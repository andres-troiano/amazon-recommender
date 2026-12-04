"""Sparse ItemKNN collaborative filtering on historical positives (M2a.3).

Pipeline (no Spark, no dense item-item or user-item matrix):

  1. `load_positive_history`      -> `PositiveHistory` (CSR user -> positive items + timestamps, history only)
  2. `cooccurrence_counts`        -> C = Xᵀ X with exact integer counts (X binary, int64)
  3. `similarity_edges`           -> s(i,j) = C_ij / sqrt(C_ii C_jj) * C_ij / (C_ij + gamma)
                                     for off-diagonal pairs with C_ij > 0 only
  4. `build_neighbor_graph`       -> top-L neighbours per *source* item (similarity desc, item idx asc);
                                     rows are stored in rank order, so `truncate(L')` is a prefix
  5. `recommend_itemknn`          -> score(u, i) = sum_{j in positive_history(u)} w(u, j) * s(j -> i)
                                     with w == 1 (conventional) or an exponential half-life decay (temporal)

Orientation: `NeighborGraph` row j is the *source* item and its columns are its retained neighbours i,
so the user score vector is `W[u] @ S` (W = user x item weights, S = source x neighbour). The truncated
graph is NOT symmetric (j may keep i while i does not keep j).

Recommendation semantics (Protocol Section 5 / M2a.3): unseen items (all-rating seen mask) with a
strictly positive collaborative score are ranked by (score desc, item idx asc); remaining slots are filled
by Historical Popularity over eligible, not yet recommended items. Users without positive history use
Historical Popularity for every slot. The source codes of `src.evaluation.scoring` are reused with the
ItemKNN meaning below (never "missing latent factor"):

  SOURCE_COLLABORATIVE (== SOURCE_MODEL)             collaborative slot
  SOURCE_NO_HISTORY_FALLBACK (== SOURCE_USER_FALLBACK)  user has no positive history
  SOURCE_SHORTFALL_FALLBACK (== SOURCE_ITEM_FALLBACK)   fewer than K positive-score candidates
  SOURCE_PAD                                         fewer than K eligible catalog items
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import scipy.sparse as sp

from src.evaluation.scoring import (
    SOURCE_ITEM_FALLBACK,
    SOURCE_MODEL,
    SOURCE_PAD,
    SOURCE_USER_FALLBACK,
    Recommendations,
)
from src.evaluation.snapshots import CohortTargets, HistoryArtifacts

SOURCE_COLLABORATIVE = SOURCE_MODEL
SOURCE_NO_HISTORY_FALLBACK = SOURCE_USER_FALLBACK
SOURCE_SHORTFALL_FALLBACK = SOURCE_ITEM_FALLBACK

SECONDS_PER_DAY = 86_400
DEFAULT_BATCH_USERS = 1024
DEFAULT_MEMORY_BUDGET_BYTES = 4 * 1024**3
BYTES_PER_UPPER_BOUND_ENTRY = 72  # C (12) + COO (16) + similarities (8) + sort buffers and sorted copies (~36)
GRAPH_FILE = "neighbor_graph.npz"
GRAPH_MANIFEST_FILE = "graph_manifest.json"


# --------------------------------------------------------------------------------------
# Positive history
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PositiveHistory:
    """CSR user -> positive items (ascending item idx per user) with aligned interaction timestamps."""

    num_users: int
    num_items: int
    cutoff_unix: int
    indptr: np.ndarray  # int64 (num_users + 1,)
    indices: np.ndarray  # int32 (nnz,)
    timestamps: np.ndarray  # int64 (nnz,) unix seconds, all < cutoff_unix

    @property
    def counts(self) -> np.ndarray:
        return np.diff(self.indptr)


def positive_history_from_arrays(
    user_idx: np.ndarray, item_idx: np.ndarray, timestamps: np.ndarray, num_users: int, num_items: int, cutoff_unix: int
) -> PositiveHistory:
    u = np.asarray(user_idx, dtype=np.int64)
    i = np.asarray(item_idx, dtype=np.int64)
    t = np.asarray(timestamps, dtype=np.int64)
    if not (u.shape == i.shape == t.shape and u.ndim == 1):
        raise ValueError("user_idx, item_idx and timestamps must be 1-D arrays of equal length")
    if u.size:
        if u.min() < 0 or u.max() >= num_users or i.min() < 0 or i.max() >= num_items:
            raise ValueError("positive-history indices out of range")
        if int(t.max()) >= int(cutoff_unix):
            raise ValueError(f"History leakage guard: max timestamp {int(t.max())} >= cutoff {int(cutoff_unix)}")
    order = np.lexsort((i, u))
    u, i, t = u[order], i[order], t[order]
    if u.size > 1 and ((u[1:] == u[:-1]) & (i[1:] == i[:-1])).any():
        raise ValueError("Duplicate (user, item) pairs in the positive history")
    indptr = np.zeros(num_users + 1, dtype=np.int64)
    np.cumsum(np.bincount(u, minlength=num_users), out=indptr[1:])
    return PositiveHistory(int(num_users), int(num_items), int(cutoff_unix), indptr, i.astype(np.int32), t)


def load_positive_history(history: HistoryArtifacts) -> PositiveHistory:
    """History-only positives (rating >= 4) of a snapshot, aligned to its canonical user/item indices."""
    import pyarrow.parquet as pq

    tbl = pq.read_table(history.history_positives_path, columns=["user_idx", "item_idx", "unix_timestamp"])
    return positive_history_from_arrays(
        tbl.column("user_idx").to_numpy(),
        tbl.column("item_idx").to_numpy(),
        tbl.column("unix_timestamp").to_numpy(),
        history.num_users,
        history.num_items,
        history.cutoff_unix,
    )


def user_item_matrix(ph: PositiveHistory) -> sp.csr_matrix:
    """Binary user x item matrix X (int64 so that Xᵀ X accumulates counts without overflow)."""
    data = np.ones(ph.indices.size, dtype=np.int64)
    return sp.csr_matrix((data, ph.indices.astype(np.int32), ph.indptr), shape=(ph.num_users, ph.num_items))


# --------------------------------------------------------------------------------------
# Co-occurrence and similarity
# --------------------------------------------------------------------------------------
def estimate_cooccurrence_size(ph: PositiveHistory) -> Dict[str, Any]:
    """Upper bound on nnz(C) and a memory estimate, computed BEFORE the product (no sparse algebra)."""
    n = ph.counts.astype(np.int64)
    off_diag = int((n * (n - 1)).sum())  # ordered pairs, with multiplicity: >= distinct off-diagonal entries
    items_with_positives = int(np.count_nonzero(np.bincount(ph.indices, minlength=ph.num_items)))
    nnz_upper = off_diag + items_with_positives
    return {
        "nnz_upper_bound": nnz_upper,
        "off_diagonal_upper_bound": off_diag,
        "items_with_positives": items_with_positives,
        "max_user_positive_count": int(n.max()) if n.size else 0,
        "dense_item_item_cells": int(ph.num_items) ** 2,
        "dense_item_item_bytes_float64": int(ph.num_items) ** 2 * 8,
        "estimated_peak_bytes": nnz_upper * BYTES_PER_UPPER_BOUND_ENTRY,
        "bytes_per_upper_bound_entry": BYTES_PER_UPPER_BOUND_ENTRY,
    }


def cooccurrence_counts(
    ph: PositiveHistory, memory_budget_bytes: int = DEFAULT_MEMORY_BUDGET_BYTES
) -> Tuple[sp.csr_matrix, Dict[str, Any]]:
    """C = Xᵀ X (exact int64 counts, canonical CSR). Refuses to run when the size estimate exceeds the budget."""
    est = estimate_cooccurrence_size(ph)
    if est["estimated_peak_bytes"] > memory_budget_bytes:
        raise MemoryError(
            f"Estimated co-occurrence working set {est['estimated_peak_bytes']} B exceeds the budget "
            f"{memory_budget_bytes} B; a blockwise product with pruning would be required"
        )
    item_counts = np.bincount(ph.indices, minlength=ph.num_items).astype(np.int64)
    if item_counts.size and int(item_counts.max()) >= np.iinfo(np.int64).max // 4:
        raise OverflowError("item counts too large for int64 accumulation")
    X = user_item_matrix(ph)
    C = (X.T.tocsr() @ X).tocsr()
    C.sum_duplicates()
    C.eliminate_zeros()
    C.sort_indices()
    if not np.array_equal(C.diagonal(), item_counts):
        raise ValueError("Co-occurrence diagonal differs from the item positive counts")
    est["nnz_actual"] = int(C.nnz)
    est["nnz_off_diagonal_actual"] = int(C.nnz - np.count_nonzero(item_counts))
    return C, est


def similarity_edges(C: sp.csr_matrix, shrinkage: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Off-diagonal positive-support pairs and their similarity (float64).

    s(i,j) = C_ij / sqrt(C_ii * C_jj) * C_ij / (C_ij + gamma). For every retained pair C_ii >= C_ij > 0 and
    C_jj >= C_ij > 0, so neither the square root nor C_ij + gamma can be zero. Items without positive
    history have an empty row/column and therefore no edges.
    """
    if not np.isfinite(shrinkage) or shrinkage < 0:
        raise ValueError("shrinkage must be a finite non-negative number")
    diag = C.diagonal().astype(np.float64)
    coo = C.tocoo()
    keep = (coo.row != coo.col) & (coo.data > 0)
    r, c, cnt = coo.row[keep].astype(np.int32), coo.col[keep].astype(np.int32), coo.data[keep]
    cnt_f = cnt.astype(np.float64)
    denom = np.sqrt(diag[r] * diag[c])
    if r.size and (denom <= 0).any():
        raise ValueError("Zero denominator in cosine normalisation (inconsistent co-occurrence matrix)")
    sims = cnt_f / denom * (cnt_f / (cnt_f + float(shrinkage)))
    if not np.isfinite(sims).all():
        raise ValueError("Non-finite similarity")
    return r, c, sims, cnt


# --------------------------------------------------------------------------------------
# Neighbour graph (source item -> retained neighbours)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class NeighborGraph:
    """Top-L neighbours per source item; each row is stored in rank order (similarity desc, item asc)."""

    num_items: int
    max_neighbors: int
    shrinkage: float
    indptr: np.ndarray  # int64 (num_items + 1,)
    indices: np.ndarray  # int32 neighbour item idx
    data: np.ndarray  # float64 similarity s(source -> neighbour)

    @property
    def nnz(self) -> int:
        return int(self.indices.size)

    @property
    def neighbor_counts(self) -> np.ndarray:
        return np.diff(self.indptr)

    def to_csr(self) -> sp.csr_matrix:
        """Source x neighbour matrix (not symmetric after truncation)."""
        return sp.csr_matrix((self.data, self.indices, self.indptr), shape=(self.num_items, self.num_items))

    def truncate(self, max_neighbors: int) -> "NeighborGraph":
        """Keep the first `max_neighbors` ranked neighbours per source (prefix of the stored order)."""
        if not 1 <= max_neighbors <= self.max_neighbors:
            raise ValueError("truncate() needs 1 <= max_neighbors <= the current max_neighbors")
        counts = self.neighbor_counts
        rows = np.repeat(np.arange(self.num_items, dtype=np.int64), counts)
        rank = np.arange(self.nnz, dtype=np.int64) - self.indptr[rows]
        keep = rank < max_neighbors
        indptr = np.zeros(self.num_items + 1, dtype=np.int64)
        np.cumsum(np.minimum(counts, max_neighbors), out=indptr[1:])
        return NeighborGraph(self.num_items, int(max_neighbors), self.shrinkage, indptr, self.indices[keep], self.data[keep])

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(json.dumps({"n": self.num_items, "L": self.max_neighbors, "g": self.shrinkage}).encode())
        for arr in (self.indptr.astype("<i8"), self.indices.astype("<i4"), self.data.astype("<f8")):
            h.update(np.ascontiguousarray(arr).tobytes())
        return h.hexdigest()


def build_neighbor_graph(
    rows: np.ndarray, cols: np.ndarray, sims: np.ndarray, num_items: int, max_neighbors: int, shrinkage: float
) -> NeighborGraph:
    """Top-`max_neighbors` per source row; ties on similarity resolved by ascending neighbour item idx."""
    if max_neighbors < 1:
        raise ValueError("max_neighbors must be >= 1")
    order = np.lexsort((cols, -sims, rows))  # row asc, similarity desc, neighbour idx asc
    r, c, s = rows[order].astype(np.int64), cols[order], sims[order]
    full_counts = np.bincount(r, minlength=num_items)
    full_indptr = np.zeros(num_items + 1, dtype=np.int64)
    np.cumsum(full_counts, out=full_indptr[1:])
    rank = np.arange(r.size, dtype=np.int64) - full_indptr[r]
    keep = rank < max_neighbors
    indptr = np.zeros(num_items + 1, dtype=np.int64)
    np.cumsum(np.minimum(full_counts, max_neighbors), out=indptr[1:])
    return NeighborGraph(int(num_items), int(max_neighbors), float(shrinkage), indptr, c[keep].astype(np.int32), s[keep])


def save_graph_once(graph: NeighborGraph, directory: Path, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Write the graph (exclusive creation) with a sha256 manifest; returns the manifest."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / GRAPH_FILE
    with open(path, "xb") as fh:
        np.savez(fh, indptr=graph.indptr, indices=graph.indices, data=graph.data)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "graph_file": GRAPH_FILE,
        "file_sha256": sha,
        "graph_fingerprint": graph.fingerprint(),
        "num_items": graph.num_items,
        "max_neighbors": graph.max_neighbors,
        "shrinkage": graph.shrinkage,
        "nnz": graph.nnz,
        "file_bytes": path.stat().st_size,
        **(extra or {}),
    }
    with open(directory / GRAPH_MANIFEST_FILE, "x", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")
    return manifest


def load_graph(directory: Path, num_items: int, max_neighbors: int, shrinkage: float) -> NeighborGraph:
    """Load a stored graph, verifying the file sha256 and the in-memory fingerprint."""
    directory = Path(directory)
    manifest = json.loads((directory / GRAPH_MANIFEST_FILE).read_text())
    path = directory / manifest["graph_file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["file_sha256"]:
        raise ValueError(f"Graph file {path} does not match its recorded sha256")
    z = np.load(path, allow_pickle=False)
    graph = NeighborGraph(int(num_items), int(max_neighbors), float(shrinkage), z["indptr"], z["indices"], z["data"])
    if graph.fingerprint() != manifest["graph_fingerprint"]:
        raise ValueError("Graph fingerprint mismatch (parameters or content differ from the stored graph)")
    return graph


# --------------------------------------------------------------------------------------
# User weights and candidate scoring
# --------------------------------------------------------------------------------------
def temporal_weights(timestamps: np.ndarray, cutoff_unix: int, half_life_days: Optional[float]) -> np.ndarray:
    """weight = 2 ** (-(cutoff - t) / half_life) with age and half-life both in days; 1.0 when `half_life_days` is None."""
    t = np.asarray(timestamps, dtype=np.int64)
    if half_life_days is None:
        return np.ones(t.size, dtype=np.float64)
    if not np.isfinite(half_life_days) or half_life_days <= 0:
        raise ValueError("half_life_days must be a positive finite number")
    age_seconds = int(cutoff_unix) - t
    if age_seconds.size and age_seconds.min() <= 0:
        raise ValueError("Positive interaction at or after the cutoff cannot be weighted (history leakage)")
    return np.power(2.0, -(age_seconds.astype(np.float64) / SECONDS_PER_DAY) / float(half_life_days))


def history_weight_matrix(ph: PositiveHistory, donors: np.ndarray, half_life_days: Optional[float]) -> sp.csr_matrix:
    """Row r = weights over the positive history of user `donors[r]` (-1 -> empty row)."""
    d = np.asarray(donors, dtype=np.int64)
    if d.size and (d.min() < -1 or d.max() >= ph.num_users):
        raise ValueError("donor user index out of range [-1, num_users)")
    safe = np.maximum(d, 0)
    lens = np.where(d >= 0, ph.indptr[safe + 1] - ph.indptr[safe], 0)
    indptr = np.zeros(d.size + 1, dtype=np.int64)
    np.cumsum(lens, out=indptr[1:])
    total = int(indptr[-1])
    offs = np.arange(total, dtype=np.int64) - np.repeat(indptr[:-1], lens)
    pos = np.repeat(ph.indptr[safe], lens) + offs
    data = temporal_weights(ph.timestamps[pos], ph.cutoff_unix, half_life_days)
    return sp.csr_matrix((data, ph.indices[pos], indptr), shape=(d.size, ph.num_items))


@dataclass(frozen=True)
class CandidateBatch:
    """Strictly-positive-score unseen candidates of a user batch, sorted per user by (score desc, item asc)."""

    rows: np.ndarray  # int64 (nnz,) local row index
    items: np.ndarray  # int32 (nnz,)
    scores: np.ndarray  # float64 (nnz,)
    indptr: np.ndarray  # int64 (n_rows + 1,)

    @property
    def counts(self) -> np.ndarray:
        return np.diff(self.indptr)


def score_candidates(
    weights: sp.csr_matrix, graph_csr: sp.csr_matrix, seen_indptr: np.ndarray, seen_indices: np.ndarray, users: np.ndarray
) -> CandidateBatch:
    """score = W @ S (sparse); drops every seen item of the *recipient* user and non-positive scores."""
    n_rows, n_items = weights.shape
    prod = (weights @ graph_csr).tocsr()
    prod.sum_duplicates()
    coo = prod.tocoo()
    rows, cols, vals = coo.row.astype(np.int64), coo.col.astype(np.int64), coo.data

    u = np.asarray(users, dtype=np.int64)
    warm = u >= 0
    safe = np.maximum(u, 0)
    lens = np.where(warm, seen_indptr[safe + 1] - seen_indptr[safe], 0)
    total = int(lens.sum())
    keep = vals > 0
    if total and rows.size:
        offs = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(lens) - lens, lens)
        seen_items = seen_indices[np.repeat(seen_indptr[safe], lens) + offs].astype(np.int64)
        seen_keys = np.repeat(np.arange(n_rows, dtype=np.int64), lens) * n_items + seen_items
        seen_keys.sort()
        cand_keys = rows * n_items + cols
        pos = np.minimum(np.searchsorted(seen_keys, cand_keys), seen_keys.size - 1)
        keep &= seen_keys[pos] != cand_keys
    rows, cols, vals = rows[keep], cols[keep], vals[keep]

    order = np.lexsort((cols, -vals, rows))
    rows, cols, vals = rows[order], cols[order], vals[order]
    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=n_rows), out=indptr[1:])
    return CandidateBatch(rows, cols.astype(np.int32), vals, indptr)


def _topk_from_candidates(batch: CandidateBatch, n_rows: int, k: int) -> np.ndarray:
    items = np.full((n_rows, k), -1, dtype=np.int32)
    rank = np.arange(batch.rows.size, dtype=np.int64) - batch.indptr[batch.rows]
    sel = rank < k
    items[batch.rows[sel], rank[sel]] = batch.items[sel]
    return items


def _fill_with_popularity(order: np.ndarray, blocked: np.ndarray, need: int, scratch: np.ndarray) -> np.ndarray:
    """First `need` items of the popularity order that are not in `blocked` (seen or already recommended)."""
    if need <= 0:
        return np.empty(0, dtype=np.int32)
    head = order[: need + blocked.size]
    if blocked.size:
        scratch[blocked] = True
        head = head[~scratch[head]]
        scratch[blocked] = False
    return head[:need]


# --------------------------------------------------------------------------------------
# Recommendation
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class KnnUserDiagnostics:
    """Per-user ItemKNN facts needed for diagnostics (aligned with the recommendation rows)."""

    num_candidates: np.ndarray  # int32: strictly-positive-score unseen candidates before fallback
    has_positive_history: np.ndarray  # bool: the (donor) history used for scoring has >= 1 positive


def recommend_itemknn(
    history: HistoryArtifacts,
    ph: PositiveHistory,
    graph: NeighborGraph,
    user_indices: np.ndarray,
    k: int = 20,
    half_life_days: Optional[float] = None,
    donor_users: Optional[np.ndarray] = None,
    batch_size: int = DEFAULT_BATCH_USERS,
) -> Tuple[np.ndarray, np.ndarray, KnnUserDiagnostics, Dict[str, Any]]:
    """Top-k lists for users (-1 = cold user): collaborative slots, then Historical Popularity fill.

    `donor_users[r]` (default: the user itself) selects whose positive history (items and timestamps)
    is used for scoring user r; the *recipient* `user_indices[r]` always supplies the seen-item mask.
    Never reads evaluation targets.
    """
    if k < 1 or batch_size < 1:
        raise ValueError("k and batch_size must be >= 1")
    if graph.num_items != history.num_items or ph.num_items != history.num_items:
        raise ValueError("Graph / positive history / snapshot item counts differ")
    users = np.asarray(user_indices, dtype=np.int64)
    if users.ndim != 1 or (users.size and (users.min() < -1 or users.max() >= history.num_users)):
        raise ValueError("user_indices must be a 1-D array within [-1, |U_H|)")
    donors = users if donor_users is None else np.asarray(donor_users, dtype=np.int64)
    if donors.shape != users.shape:
        raise ValueError("donor_users must align with user_indices")

    n = users.size
    items = np.full((n, k), -1, dtype=np.int32)
    sources = np.full((n, k), SOURCE_PAD, dtype=np.int8)
    n_cand = np.zeros(n, dtype=np.int32)
    has_hist = np.zeros(n, dtype=bool)
    graph_csr = graph.to_csr()
    scratch = np.zeros(history.num_items, dtype=bool)
    t_weights = t_score = t_fill = 0.0

    for start in range(0, n, batch_size):
        sl = slice(start, min(start + batch_size, n))
        bu = users[sl]
        t0 = time.perf_counter()
        w = history_weight_matrix(ph, donors[sl], half_life_days)
        t_weights += time.perf_counter() - t0
        t0 = time.perf_counter()
        cand = score_candidates(w, graph_csr, history.seen_indptr, history.seen_indices, bu)
        top = _topk_from_candidates(cand, bu.size, k)
        t_score += time.perf_counter() - t0
        counts = cand.counts
        n_cand[sl] = counts
        has_hist[sl] = np.diff(w.indptr) > 0
        items[sl] = top
        n_collab = np.minimum(counts, k)
        src_block = np.full((bu.size, k), SOURCE_PAD, dtype=np.int8)
        src_block[np.arange(k)[None, :] < n_collab[:, None]] = SOURCE_COLLABORATIVE
        t0 = time.perf_counter()
        for r in np.flatnonzero(n_collab < k):
            seen = (
                history.seen_indices[history.seen_indptr[bu[r]] : history.seen_indptr[bu[r] + 1]]
                if bu[r] >= 0
                else np.empty(0, dtype=np.int32)
            )
            chosen = top[r, : n_collab[r]]
            fill = _fill_with_popularity(history.hist_pop_order, np.concatenate([seen, chosen]), k - int(n_collab[r]), scratch)
            lo = int(n_collab[r])
            items[start + r, lo : lo + fill.size] = fill
            code = SOURCE_SHORTFALL_FALLBACK if has_hist[start + r] else SOURCE_NO_HISTORY_FALLBACK
            src_block[r, lo : lo + fill.size] = code
        t_fill += time.perf_counter() - t0
        sources[sl] = src_block

    stats = {
        "k": int(k),
        "batch_size": int(batch_size),
        "num_users": int(n),
        "graph_nnz": graph.nnz,
        "half_life_days": half_life_days,
        "weights_seconds": round(t_weights, 4),
        "scoring_seconds": round(t_score, 4),
        "fallback_fill_seconds": round(t_fill, 4),
    }
    return items, sources, KnnUserDiagnostics(n_cand, has_hist), stats


def recommend_itemknn_cohort(
    history: HistoryArtifacts,
    snapshot_id: str,
    cohort: CohortTargets,
    ph: PositiveHistory,
    graph: NeighborGraph,
    model_name: str,
    k: int = 20,
    half_life_days: Optional[float] = None,
    donor_users: Optional[np.ndarray] = None,
    batch_size: int = DEFAULT_BATCH_USERS,
) -> Tuple[Recommendations, KnnUserDiagnostics]:
    """ItemKNN lists for a cohort, in the shared `Recommendations` contract (no factor-coverage fields)."""
    warm = cohort.user_indices >= 0
    if not np.array_equal(history.user_ids[cohort.user_indices[warm]], cohort.eval_user_ids[warm]):
        raise ValueError(f"Cohort {cohort.cohort_name!r} user_indices do not match the history mapping")
    items, sources, diag, stats = recommend_itemknn(
        history, ph, graph, cohort.user_indices, k, half_life_days, donor_users, batch_size
    )
    recs = Recommendations(
        snapshot_id=snapshot_id,
        mapping_version=history.mapping_version,
        cohort_name=cohort.cohort_name,
        model_name=model_name,
        k=k,
        eval_user_ids=cohort.eval_user_ids.copy(),
        user_indices=cohort.user_indices.copy(),
        items=items,
        sources=sources,
        stats=stats,
    )
    return recs, diag


__all__ = [
    "SOURCE_COLLABORATIVE",
    "SOURCE_NO_HISTORY_FALLBACK",
    "SOURCE_SHORTFALL_FALLBACK",
    "CandidateBatch",
    "KnnUserDiagnostics",
    "NeighborGraph",
    "PositiveHistory",
    "build_neighbor_graph",
    "cooccurrence_counts",
    "estimate_cooccurrence_size",
    "history_weight_matrix",
    "load_graph",
    "load_positive_history",
    "positive_history_from_arrays",
    "recommend_itemknn",
    "recommend_itemknn_cohort",
    "save_graph_once",
    "score_candidates",
    "similarity_edges",
    "temporal_weights",
    "user_item_matrix",
]
