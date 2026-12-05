"""Bias-aware ranking and pair scoring for Explicit Residual MF (E0/E1/E2).

Ranking and preference AUC use **unclipped** reconstructed scores.
Missing residual factors fall back to bias-only (finite).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.evaluation.baselines import BiasModel
from src.evaluation.scoring import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_TOP_K,
    SOURCE_MODEL,
    SOURCE_PAD,
    SOURCE_USER_FALLBACK,
    FactorArtifacts,
    Recommendations,
    ValidatedFactors,
    extract_topk,
    validate_factors,
)
from src.evaluation.snapshots import CohortTargets, HistoryArtifacts
from src.models.als_protocol import factor_row_lookup


def bias_pair_scores(model: BiasModel, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
    u = np.asarray(user_idx, dtype=np.int64)
    i = np.asarray(item_idx, dtype=np.int64)
    return model.mu + model.user_bias[u] + model.item_bias[i]


def bias_factor_pair_scores(
    model: BiasModel,
    factors: Optional[ValidatedFactors],
    user_idx: np.ndarray,
    item_idx: np.ndarray,
) -> np.ndarray:
    """μ + b_u + b_i + x·y when both factors exist; else bias-only."""
    base = bias_pair_scores(model, user_idx, item_idx)
    if factors is None:
        return base
    u = np.asarray(user_idx, dtype=np.int64)
    i = np.asarray(item_idx, dtype=np.int64)
    ur = factors.user_factor_row[u]
    ic = factors.item_to_col[i]
    ok = (ur >= 0) & (ic >= 0)
    out = base.copy()
    if ok.any():
        uf = factors.user_factors[ur[ok]].astype(np.float64)
        vf = factors.item_factors[ic[ok]].astype(np.float64)
        out[ok] = base[ok] + np.einsum("ij,ij->i", uf, vf)
    return out


def recommend_bias_cohort(
    history: HistoryArtifacts,
    snapshot_id: str,
    cohort: CohortTargets,
    model: BiasModel,
    model_name: str,
    k: int = DEFAULT_TOP_K,
    factors: Optional[ValidatedFactors] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Recommendations:
    """Full-catalog Top-K with unclipped bias (+ optional residual factors) and all-rating masking."""
    n = len(cohort.user_indices)
    users = np.asarray(cohort.user_indices, dtype=np.int64)
    items_out = np.full((n, k), -1, dtype=np.int32)
    sources = np.full((n, k), SOURCE_PAD, dtype=np.int8)
    n_fallback_slots = 0
    n_users_bias_only = 0

    item_bias = model.item_bias.astype(np.float64)
    mu = float(model.mu)
    # Global item order by item bias alone (user terms constant) used as fill / cold path
    bias_order = np.argsort(-item_bias, kind="mergesort").astype(np.int32)

    for r, u in enumerate(users.tolist()):
        if u < 0:
            # cold: score by mu + b_i (b_u unavailable → 0)
            scores = mu + item_bias
            seen = np.empty(0, dtype=np.int64)
            n_users_bias_only += 1
        else:
            seen = history.seen_indices[history.seen_indptr[u] : history.seen_indptr[u + 1]].astype(np.int64)
            scores = np.full(history.num_items, mu + model.user_bias[u], dtype=np.float64) + item_bias
            if factors is not None:
                ur = int(factors.user_factor_row[u])
                if ur >= 0:
                    # add residual for factor-backed items
                    # Use einsum (not @) to avoid spurious macOS Accelerate matmul FP warnings.
                    xf = factors.user_factors[ur].astype(np.float64)
                    backed = factors.item_cols
                    scores[backed] = scores[backed] + np.einsum(
                        "ij,j->i", factors.item_factors.astype(np.float64), xf
                    )
                else:
                    n_users_bias_only += 1
                    n_fallback_slots += k  # entire list is bias-only; counted below after topk
            else:
                n_users_bias_only += 1

        if seen.size:
            scores[seen] = -np.inf
        top = extract_topk(scores[None, :], k)[0]
        items_out[r] = top
        sources[r] = np.where(top >= 0, SOURCE_MODEL, SOURCE_PAD)

    return Recommendations(
        snapshot_id=snapshot_id,
        mapping_version=history.mapping_version,
        cohort_name=cohort.cohort_name,
        model_name=model_name,
        k=k,
        eval_user_ids=cohort.eval_user_ids.copy(),
        user_indices=cohort.user_indices.copy(),
        items=items_out,
        sources=sources,
        stats={
            "n_users_bias_only_or_no_user_factor": int(n_users_bias_only),
            "fallback_policy": "bias_only_when_residual_unavailable",
        },
    )


def item_mean_bias_factor_scores(
    model: BiasModel,
    factors: FactorArtifacts,
    history: HistoryArtifacts,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Per-item global component: b_i + xbar·y_i (user terms added at score time)."""
    xbar = factors.user_factors.mean(axis=0).astype(np.float64)
    icol = factor_row_lookup(factors.item_indices, history.num_items)
    interaction = np.zeros(history.num_items, dtype=np.float64)
    for i in range(history.num_items):
        c = int(icol[i])
        if c >= 0:
            interaction[i] = float(xbar @ factors.item_factors[c].astype(np.float64))
    return model.item_bias.astype(np.float64) + interaction, {
        "xbar_norm": float(np.linalg.norm(xbar)),
        "n_factor_users": int(factors.user_indices.size),
        "n_factor_items": int(factors.item_indices.size),
    }


__all__ = [
    "bias_pair_scores",
    "bias_factor_pair_scores",
    "recommend_bias_cohort",
    "item_mean_bias_factor_scores",
]
