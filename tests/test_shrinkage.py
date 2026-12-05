"""Deterministic tests for inference-time personalization shrinkage."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.scoring import ValidatedFactors
from src.evaluation.shrinkage import (
    global_mean_user_factor,
    interpolate_user_factors,
    score_decomposition,
    score_from_decomposition,
    shrink_validated_factors,
)


def _toy_validated() -> ValidatedFactors:
    uf = np.array([[1.0, 0.0], [0.0, 0.0], [3.0, 3.0]], dtype=np.float32)  # includes exact-zero
    vf = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    ufr = np.full(5, -1, dtype=np.int32)
    ufr[0] = 0
    ufr[1] = 1
    ufr[2] = 2
    itc = np.full(4, -1, dtype=np.int32)
    itc[0] = 0
    itc[1] = 1
    itc[2] = 2
    return ValidatedFactors(
        snapshot_id="ml1m_dev_train_to_val",
        mapping_version="test",
        dim=2,
        user_factors=uf,
        user_factor_row=ufr,
        item_cols=np.array([0, 1, 2], dtype=np.int32),
        item_to_col=itc,
        item_factors=vf,
        item_factors_t=np.ascontiguousarray(vf.T),
    )


def test_global_mean_includes_zero_rows():
    uf = np.array([[2.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    xbar = global_mean_user_factor(uf)
    assert xbar.shape == (2,)
    np.testing.assert_allclose(xbar, [1.0, 0.0], atol=1e-7)


def test_gamma0_and_gamma1_endpoints():
    base = _toy_validated()
    xbar = global_mean_user_factor(base.user_factors)
    g0 = interpolate_user_factors(base.user_factors, xbar, 0.0)
    g1 = interpolate_user_factors(base.user_factors, xbar, 1.0)
    assert np.all(g0 == g0[0])
    np.testing.assert_allclose(g0[0], xbar, atol=1e-7)
    np.testing.assert_array_equal(g1, base.user_factors)


def test_zero_user_interpolates_toward_mean():
    base = _toy_validated()
    xbar = global_mean_user_factor(base.user_factors)
    g = interpolate_user_factors(base.user_factors, xbar, 0.5)
    # row 1 is exact zero -> 0.5 * xbar
    np.testing.assert_allclose(g[1], 0.5 * xbar, atol=1e-6)


def test_decomposition_matches_interpolation():
    base = _toy_validated()
    xbar = global_mean_user_factor(base.user_factors)
    xu = base.user_factors[2]
    g, d = score_decomposition(xu, base.item_factors, xbar)
    for gamma in (0.0, 0.25, 0.5, 0.75, 1.0):
        s_dec = score_from_decomposition(g, d, gamma)
        xt = interpolate_user_factors(xu[None, :], xbar, gamma)[0]
        s_int = base.item_factors.astype(np.float64) @ xt.astype(np.float64)
        np.testing.assert_allclose(s_dec, s_int, atol=1e-6)


def test_shrink_validated_preserves_items_and_support():
    base = _toy_validated()
    sh, info = shrink_validated_factors(base, 0.25)
    assert info["gamma"] == 0.25
    assert info["exact_zero_users_in_mean"] == 1
    np.testing.assert_array_equal(sh.item_factors, base.item_factors)
    np.testing.assert_array_equal(sh.user_factor_row, base.user_factor_row)
    assert sh.user_factors.shape == base.user_factors.shape


def test_gamma_out_of_range_rejected():
    uf = np.ones((2, 2), dtype=np.float32)
    xbar = global_mean_user_factor(uf)
    with pytest.raises(ValueError):
        interpolate_user_factors(uf, xbar, 1.5)
