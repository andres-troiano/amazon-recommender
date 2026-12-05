"""Inference-time personalization shrinkage for implicit ALS factors.

s_ui(γ) = x̄ᵀ y_i + γ (x_u − x̄)ᵀ y_i
        = [(1−γ) x̄ + γ x_u]ᵀ y_i

Does not retrain factors. Exact-zero user factors remain present:
x̃_u(γ) = (1−γ) x̄ when x_u = 0.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from src.evaluation.scoring import ValidatedFactors


def global_mean_user_factor(user_factors: np.ndarray) -> np.ndarray:
    """Mean over factor-backed Train user rows (includes exact-zero rows if present)."""
    uf = np.asarray(user_factors)
    if uf.ndim != 2 or uf.shape[0] < 1:
        raise ValueError("user_factors must be a non-empty 2-D array")
    return uf.mean(axis=0, dtype=np.float64).astype(np.float32)


def interpolate_user_factors(
    user_factors: np.ndarray,
    xbar: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Return x̃_u(γ) = (1−γ) x̄ + γ x_u for every factor-backed user row."""
    if not (0.0 <= float(gamma) <= 1.0):
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")
    uf = np.asarray(user_factors, dtype=np.float32)
    xb = np.asarray(xbar, dtype=np.float32).reshape(-1)
    if xb.shape[0] != uf.shape[1]:
        raise ValueError(f"xbar dim {xb.shape[0]} != factor dim {uf.shape[1]}")
    g = float(gamma)
    if g == 0.0:
        out = np.empty_like(uf)
        out[:] = xb
        return out
    if g == 1.0:
        return uf.copy()
    return ((1.0 - g) * xb + g * uf.astype(np.float64)).astype(np.float32)


def shrink_validated_factors(base: ValidatedFactors, gamma: float) -> Tuple[ValidatedFactors, Dict[str, Any]]:
    """Copy ValidatedFactors with user rows replaced by interpolated factors; items unchanged."""
    xbar = global_mean_user_factor(base.user_factors)
    uf = interpolate_user_factors(base.user_factors, xbar, gamma)
    info = {
        "gamma": float(gamma),
        "n_factor_users": int(base.user_factors.shape[0]),
        "n_factor_items": int(base.item_factors.shape[0]),
        "xbar_norm": float(np.linalg.norm(xbar.astype(np.float64))),
        "exact_zero_users_in_mean": int(np.sum(np.linalg.norm(base.user_factors, axis=1) == 0)),
    }
    return (
        ValidatedFactors(
            snapshot_id=base.snapshot_id,
            mapping_version=base.mapping_version,
            dim=base.dim,
            user_factors=uf,
            user_factor_row=base.user_factor_row,
            item_cols=base.item_cols,
            item_to_col=base.item_to_col,
            item_factors=base.item_factors,
            item_factors_t=base.item_factors_t,
        ),
        info,
    )


def score_decomposition(
    user_factor: np.ndarray,
    item_factors: np.ndarray,
    xbar: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (g_i = x̄ᵀ y_i, d_i = (x_u − x̄)ᵀ y_i) for one user over factor-backed items."""
    xb = np.asarray(xbar, dtype=np.float64)
    xu = np.asarray(user_factor, dtype=np.float64)
    y = np.asarray(item_factors, dtype=np.float64)
    # einsum avoids spurious macOS Accelerate matmul FP warnings
    g = np.einsum("ij,j->i", y, xb)
    d = np.einsum("ij,j->i", y, xu - xb)
    return g, d


def score_from_decomposition(g: np.ndarray, d: np.ndarray, gamma: float) -> np.ndarray:
    return np.asarray(g, dtype=np.float64) + float(gamma) * np.asarray(d, dtype=np.float64)


__all__ = [
    "global_mean_user_factor",
    "interpolate_user_factors",
    "shrink_validated_factors",
    "score_decomposition",
    "score_from_decomposition",
]
