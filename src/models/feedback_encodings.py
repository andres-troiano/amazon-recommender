"""Feedback encodings for the MovieLens feedback-representation benchmark.

All encodings operate on Train history only. Neutral rating 3 is omitted from
Binary and Signed ALS training; Explicit residual retains all ratings.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

POSITIVE_LO = 4.0
NEGATIVE_HI = 2.0


def encode_binary_implicit(
    user_idx: np.ndarray, item_idx: np.ndarray, rating: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ratings 4–5 → +1; ratings 1–3 omitted."""
    u = np.asarray(user_idx, dtype=np.int64)
    i = np.asarray(item_idx, dtype=np.int64)
    r = np.asarray(rating, dtype=np.float64)
    m = r >= POSITIVE_LO
    return u[m], i[m], np.ones(int(m.sum()), dtype=np.float64)


def encode_signed_implicit(
    user_idx: np.ndarray, item_idx: np.ndarray, rating: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ratings 4–5 → +1; 1–2 → −1; rating 3 omitted."""
    u = np.asarray(user_idx, dtype=np.int64)
    i = np.asarray(item_idx, dtype=np.int64)
    r = np.asarray(rating, dtype=np.float64)
    pos = r >= POSITIVE_LO
    neg = r <= NEGATIVE_HI
    m = pos | neg
    vals = np.where(pos[m], 1.0, -1.0)
    return u[m], i[m], vals.astype(np.float64)


def encoding_summary(
    user_idx: np.ndarray, item_idx: np.ndarray, value: np.ndarray, name: str
) -> Dict[str, Any]:
    u = np.asarray(user_idx, dtype=np.int64)
    i = np.asarray(item_idx, dtype=np.int64)
    v = np.asarray(value, dtype=np.float64)
    return {
        "representation": name,
        "n_obs": int(v.size),
        "n_users": int(np.unique(u).size) if v.size else 0,
        "n_items": int(np.unique(i).size) if v.size else 0,
        "n_positive_values": int((v > 0).sum()),
        "n_negative_values": int((v < 0).sum()),
        "n_zero_values": int((v == 0).sum()),
        "value_min": float(v.min()) if v.size else None,
        "value_max": float(v.max()) if v.size else None,
    }


__all__ = [
    "POSITIVE_LO",
    "NEGATIVE_HI",
    "encode_binary_implicit",
    "encode_signed_implicit",
    "encoding_summary",
]
