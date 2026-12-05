"""Stage B — deliberately future-informed category oracle diagnostics.

These policies use Validation target category membership / frequency and MUST NOT
be presented as deployable models or ordinary benchmark results.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Set, Tuple

import numpy as np

from src.evaluation.scoring import (
    SOURCE_MODEL,
    SOURCE_PAD,
    Recommendations,
    _first_unseen,
    _user_seen,
    extract_topk,
)
from src.evaluation.snapshots import CohortTargets, EvaluationSnapshot, HistoryArtifacts


def _user_target_categories(
    cohort: CohortTargets,
    item_cat: np.ndarray,
    ui: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (unique category ids, per-category target counts) for user row ui."""
    a = int(cohort.target_indptr[ui])
    b = int(cohort.target_indptr[ui + 1])
    cats = item_cat[cohort.target_item_indices[a:b]]
    if cats.size == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)
    uniq, counts = np.unique(cats, return_counts=True)
    return uniq.astype(np.int32), counts.astype(np.float64)


def recommend_category_membership_oracle(
    history: HistoryArtifacts,
    snapshot_id: str,
    cohort: CohortTargets,
    global_order: np.ndarray,
    item_cat: np.ndarray,
    model_name: str,
    k: int = 20,
    restrict_to_hist_profile: Optional[np.ndarray] = None,
    require_oracle_and_hist: bool = False,
) -> Tuple[Recommendations, Dict[str, Any]]:
    """B1: Restrict eligible catalog to oracle-relevant categories; rank by global demand.

    If require_oracle_and_hist=True, restrict to C_u* ∩ historically observed categories
    (uses restrict_to_hist_profile of shape (|U_H|, C)).
    """
    users = cohort.user_indices.astype(np.int64)
    n_eval = users.size
    out_items = np.full((n_eval, k), -1, dtype=np.int32)
    scratch = np.zeros(history.num_items, dtype=bool)
    shortfall = 0
    empty_oracle = 0
    cat = np.asarray(item_cat, dtype=np.int32)
    order = np.asarray(global_order, dtype=np.int32)

    for ui in range(n_eval):
        u = int(users[ui])
        oracle_cats, _ = _user_target_categories(cohort, cat, ui)
        if oracle_cats.size == 0:
            empty_oracle += 1
            continue
        allowed: Set[int] = set(int(c) for c in oracle_cats.tolist())
        if require_oracle_and_hist:
            assert restrict_to_hist_profile is not None
            if u < 0:
                allowed = set()
            else:
                hist_pos = np.flatnonzero(restrict_to_hist_profile[u] > 0)
                allowed &= set(int(c) for c in hist_pos.tolist())
        if not allowed:
            empty_oracle += 1
            # No oracle categories: fall back to full demand order (no relevant
            # targets exist in this edge case for Rule B, but keep lists valid).
            seen = _user_seen(history, u)
            row = _first_unseen(order, seen, k, scratch)
            out_items[ui, : row.size] = row
            continue

        # Prefer oracle-relevant categories; if the restricted pool has fewer than
        # K unseen items, fill remaining slots from the leftover demand order.
        # Fill items lie outside C_u* and cannot add Rule-B relevant hits.
        allowed_arr = np.fromiter(allowed, dtype=np.int32)
        is_allowed_cat = np.zeros(int(cat.max()) + 1, dtype=bool)
        is_allowed_cat[allowed_arr] = True
        filtered = order[is_allowed_cat[cat[order]]]
        seen = _user_seen(history, u)
        row = _first_unseen(filtered, seen, k, scratch)
        out_items[ui, : row.size] = row
        if row.size < k:
            shortfall += 1
            fill = _first_unseen(order, seen, k, scratch)
            # Drop items already placed
            placed = set(int(x) for x in row.tolist())
            extra = [x for x in fill.tolist() if x not in placed]
            need = k - int(row.size)
            out_items[ui, row.size : row.size + need] = np.asarray(extra[:need], dtype=np.int32)

    sources = np.where(out_items >= 0, SOURCE_MODEL, SOURCE_PAD).astype(np.int8)
    recs = Recommendations(
        snapshot_id=snapshot_id,
        mapping_version=history.mapping_version,
        cohort_name=cohort.cohort_name,
        model_name=model_name,
        k=k,
        eval_user_ids=cohort.eval_user_ids.copy(),
        user_indices=cohort.user_indices.copy(),
        items=out_items,
        sources=sources,
    )
    meta = {
        "oracle_type": "perfect_category_membership",
        "future_informed": True,
        "require_oracle_and_hist": bool(require_oracle_and_hist),
        "users_with_shortfall": int(shortfall),
        "users_with_empty_pool": int(empty_oracle),
        "n_users": int(n_eval),
        "shortfall_share": float(shortfall / n_eval) if n_eval else 0.0,
        "warning": "Deliberately future-informed diagnostic; not a deployable model.",
    }
    return recs, meta


def recommend_category_frequency_oracle(
    history: HistoryArtifacts,
    snapshot_id: str,
    cohort: CohortTargets,
    item_demand: np.ndarray,
    hist_pos_count: np.ndarray,
    item_cat: np.ndarray,
    n_cats: int,
    model_name: str,
    k: int = 20,
    batch_size: int = 256,
) -> Tuple[Recommendations, Dict[str, Any]]:
    """B2: s_ui = q_u*(c_i) * D_i / D_c for items in oracle-relevant categories.

    Preserves within-category demand ordering. No epsilon demand.
    Tie-break: (-s_ui, -hist_pos, item_idx).
    """
    D_i = np.asarray(item_demand, dtype=np.float64)
    hist_pos = np.asarray(hist_pos_count, dtype=np.int64)
    cat = np.asarray(item_cat, dtype=np.int32)
    n_items = history.num_items
    D_c = np.bincount(cat, weights=D_i, minlength=n_cats).astype(np.float64)

    from ranker import demand_item_order

    global_order = demand_item_order(D_i, hist_pos)

    # Scorable items: D_i > 0 and D_c > 0; column order follows hist_pop for tie-break
    hist_order = history.hist_pop_order
    is_scorable = (D_i[hist_order] > 0.0) & (D_c[cat[hist_order]] > 0.0)
    nz_order = hist_order[is_scorable]
    zero_order = hist_order[~is_scorable]
    n_nz = int(nz_order.size)
    nz_D = D_i[nz_order]
    nz_cat = cat[nz_order]
    nz_col = np.full(n_items, -1, dtype=np.int32)
    nz_col[nz_order] = np.arange(n_nz, dtype=np.int32)
    # Base within-cat normalized demand
    with np.errstate(divide="ignore", invalid="ignore"):
        nz_base = np.where(D_c[nz_cat] > 0, nz_D / D_c[nz_cat], 0.0)

    users = cohort.user_indices.astype(np.int64)
    n_eval = users.size
    out_items = np.full((n_eval, k), -1, dtype=np.int32)
    scratch = np.zeros(n_items, dtype=bool)
    shortfall = 0
    empty_oracle = 0
    zero_demand_only = 0

    for start in range(0, n_eval, batch_size):
        end = min(start + batch_size, n_eval)
        for ui in range(start, end):
            oracle_cats, counts = _user_target_categories(cohort, cat, ui)
            if oracle_cats.size == 0:
                empty_oracle += 1
                continue
            q = np.zeros(n_cats, dtype=np.float64)
            total = float(counts.sum())
            q[oracle_cats] = counts / total

            if n_nz == 0:
                zero_demand_only += 1
                row = _first_unseen(zero_order, _user_seen(history, int(users[ui])), k, scratch)
                out_items[ui, : row.size] = row
                if row.size < k:
                    shortfall += 1
                continue

            # Scores only for oracle categories; others -inf
            m_cat = q[nz_cat]
            scores = nz_base * m_cat
            # Mask non-oracle categories and seen items
            scores = np.where(m_cat > 0.0, scores, -np.inf)
            seen = _user_seen(history, int(users[ui]))
            if seen.size:
                cols = nz_col[seen]
                keep = cols >= 0
                scores[cols[keep]] = -np.inf

            # extract_topk expects 2D
            top_cols = extract_topk(scores[None, :], k)[0]
            valid = top_cols >= 0
            got = int(valid.sum())
            if got:
                out_items[ui, :got] = nz_order[top_cols[:got]]
            if got < k:
                shortfall += 1
                # Prefer zero-demand items inside oracle categories, then any leftover
                # catalog items. Non-oracle fill cannot add relevant hits (all R_u
                # categories are in the oracle set).
                is_oracle_cat = np.zeros(n_cats, dtype=bool)
                is_oracle_cat[oracle_cats] = True
                fill_order = zero_order[is_oracle_cat[cat[zero_order]]]
                fill = _first_unseen(fill_order, seen, k - got, scratch)
                picked = set(int(x) for x in out_items[ui, :got].tolist()) if got else set()
                extras = [x for x in fill.tolist() if x not in picked]
                placed = 0
                for x in extras:
                    if got + placed >= k:
                        break
                    out_items[ui, got + placed] = int(x)
                    picked.add(int(x))
                    placed += 1
                still = k - (got + placed)
                if still > 0:
                    fill2 = _first_unseen(global_order, seen, k, scratch)
                    for x in fill2.tolist():
                        if still <= 0:
                            break
                        if int(x) in picked:
                            continue
                        out_items[ui, got + placed] = int(x)
                        picked.add(int(x))
                        placed += 1
                        still -= 1

    sources = np.where(out_items >= 0, SOURCE_MODEL, SOURCE_PAD).astype(np.int8)
    recs = Recommendations(
        snapshot_id=snapshot_id,
        mapping_version=history.mapping_version,
        cohort_name=cohort.cohort_name,
        model_name=model_name,
        k=k,
        eval_user_ids=cohort.eval_user_ids.copy(),
        user_indices=cohort.user_indices.copy(),
        items=out_items,
        sources=sources,
    )
    meta = {
        "oracle_type": "perfect_category_frequency",
        "future_informed": True,
        "score": "q_u*(c_i) * D_i / D_c",
        "users_with_shortfall": int(shortfall),
        "users_with_empty_oracle": int(empty_oracle),
        "users_zero_demand_only": int(zero_demand_only),
        "n_users": int(n_eval),
        "zero_demand_items": int((D_i == 0).sum()),
        "zero_demand_categories": int((D_c == 0).sum()),
        "warning": "Deliberately future-informed diagnostic; not a deployable model.",
    }
    return recs, meta


def exclusive_shared_hits(
    snapshot: EvaluationSnapshot,
    recs_a: Recommendations,
    recs_b: Recommendations,
    k: int = 10,
) -> Dict[str, Any]:
    """Count exclusive and shared relevant hits vs a baseline at K."""
    from src.evaluation.metrics import _validate_recommendations

    _, hits_a = _validate_recommendations(snapshot, recs_a, (k,))
    _, hits_b = _validate_recommendations(snapshot, recs_b, (k,))
    # Per-target: need item-level exclusive. Use recommended sets vs targets.
    cohort = snapshot.cohorts[recs_a.cohort_name]
    excl_a = 0  # in a not b
    excl_b = 0
    shared = 0
    for ui in range(cohort.user_indices.size):
        a0 = int(cohort.target_indptr[ui])
        a1 = int(cohort.target_indptr[ui + 1])
        tgts = cohort.target_item_indices[a0:a1]
        set_a = set(int(x) for x in recs_a.items[ui, :k].tolist() if x >= 0)
        set_b = set(int(x) for x in recs_b.items[ui, :k].tolist() if x >= 0)
        for t in tgts.tolist():
            t = int(t)
            ina = t in set_a
            inb = t in set_b
            if ina and inb:
                shared += 1
            elif ina and not inb:
                excl_a += 1
            elif inb and not ina:
                excl_b += 1
    return {
        "k": int(k),
        "shared_relevant_hits": int(shared),
        "exclusive_to_a": int(excl_a),
        "exclusive_to_b": int(excl_b),
        "hit_users_a": int(np.any(hits_a[:, :k], axis=1).sum()),
        "hit_users_b": int(np.any(hits_b[:, :k], axis=1).sum()),
        "label_a": recs_a.model_name,
        "label_b": recs_b.model_name,
    }
