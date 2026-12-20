#
# DeepLabCut Toolbox (deeplabcut.org)
# © A. & M.W. Mathis Labs
# https://github.com/DeepLabCut/DeepLabCut
#
# Please see AUTHORS for contributors.
# https://github.com/DeepLabCut/DeepLabCut/blob/master/AUTHORS
#
# Licensed under GNU Lesser General Public License v3.0
#
"""Tests for the spline gap filling in deeplabcut.post_processing.filtering.

All data in this module is synthetic.
"""

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from deeplabcut.post_processing.filtering import columnwise_spline_interp


def _synthetic_column(n=30):
    """Return a smooth synthetic track with 3 leading, 3 trailing and 2 interior NaN."""
    x = np.arange(n, dtype=float)
    y = 100 + 5 * np.sin(x / 4)
    y[:3] = np.nan
    y[-3:] = np.nan
    y[10:12] = np.nan
    return y


@pytest.mark.parametrize("max_gap", [0, 5])
def test_leading_and_trailing_gaps_stay_nan(max_gap):
    data = _synthetic_column()
    out = columnwise_spline_interp(data, max_gap=max_gap)
    assert np.isnan(out[:3, 0]).all()
    assert np.isnan(out[-3:, 0]).all()


@pytest.mark.parametrize("max_gap", [0, 2])
def test_interior_gap_is_filled_with_spline_values(max_gap):
    data = _synthetic_column()
    out = columnwise_spline_interp(data, max_gap=max_gap)
    x = np.arange(len(data))
    mask = ~np.isnan(data)
    expected = CubicSpline(x[mask], data[mask])(x)
    np.testing.assert_allclose(out[10:12, 0], expected[10:12])
    np.testing.assert_array_equal(out[mask, 0], data[mask])


def test_interior_gap_longer_than_max_gap_stays_nan():
    data = _synthetic_column()
    out = columnwise_spline_interp(data, max_gap=1)
    assert np.isnan(out[10:12, 0]).all()


def test_observed_zero_is_kept():
    data = _synthetic_column()
    data[15] = 0.0
    out = columnwise_spline_interp(data, max_gap=5)
    assert out[15, 0] == 0.0
