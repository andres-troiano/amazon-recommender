"""Guards for MovieLens final-evaluation protocol (no Spark required)."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.shrinkage import global_mean_user_factor, interpolate_user_factors
from src.models.als_protocol import (
    FINAL_SNAPSHOT_ID,
    ML1M_DEV_SNAPSHOT_ID,
    ML1M_FINAL_SNAPSHOT_ID,
    assert_training_snapshot,
)


def test_allow_final_accepts_movielens_final_snapshot():
    assert_training_snapshot(ML1M_FINAL_SNAPSHOT_ID, allow_final=True)
    assert_training_snapshot(FINAL_SNAPSHOT_ID, allow_final=True)


def test_dev_still_allowed_without_final_flag():
    assert_training_snapshot(ML1M_DEV_SNAPSHOT_ID, allow_final=False)


def test_final_rejected_without_opt_in():
    with pytest.raises(ValueError):
        assert_training_snapshot(ML1M_FINAL_SNAPSHOT_ID, allow_final=False)


def test_secondary_horizon_exclusive_end():
    start = 978134400  # 2000-12-30
    end = 980553600  # 2001-01-27 exclusive
    assert end - start == 28 * 86400
    # exclusive end: end itself not included
    ts = np.array([start, start + 1, end - 1, end, end + 10], dtype=np.int64)
    mask = (ts >= start) & (ts < end)
    assert mask.tolist() == [True, True, True, False, False]


def test_frozen_gamma_interpolation():
    uf = np.array([[2.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    xbar = global_mean_user_factor(uf)
    xt = interpolate_user_factors(uf, xbar, 0.25)
    np.testing.assert_allclose(xt[0], 0.75 * xbar + 0.25 * uf[0], atol=1e-6)
    np.testing.assert_allclose(xt[1], 0.75 * xbar, atol=1e-6)
