import numpy as np
import pytest

from neuralforecast.losses.numpy import (
    _divide_no_nan,
    mae,
    mse,
    quantile_loss,
    rmae,
    rmse,
)


@pytest.mark.parametrize("metric", [mae, mse, rmse, quantile_loss])
def test_weighted_2d_metrics_along_axis(metric):
    y = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    y_hat = np.array([[2.0, 4.0, 5.0], [12.0, 18.0, 33.0]])
    weights = np.array([[1.0, 2.0, 1.0], [1.0, 1.0, 2.0]])

    res_ax1 = metric(y, y_hat, weights=weights, axis=1)
    expected_ax1 = np.array(
        [metric(y[i], y_hat[i], weights=weights[i]) for i in range(y.shape[0])]
    )
    np.testing.assert_allclose(res_ax1, expected_ax1)

    res_ax0 = metric(y, y_hat, weights=weights, axis=0)
    expected_ax0 = np.array(
        [metric(y[:, j], y_hat[:, j], weights=weights[:, j]) for j in range(y.shape[1])]
    )
    np.testing.assert_allclose(res_ax0, expected_ax0)

    res_all = metric(y, y_hat, weights=weights, axis=None)
    assert np.isscalar(res_all)
    np.testing.assert_allclose(res_all, metric(y, y_hat, weights=weights))


@pytest.mark.parametrize("metric", [mae, mse, quantile_loss])
def test_weighted_2d_metrics_with_nans_along_axis(metric):
    y = np.array([[1.0, np.nan, 3.0], [np.nan, np.nan, np.nan], [2.0, 4.0, 6.0]])
    y_hat = np.array([[2.0, 100.0, 5.0], [1.0, 2.0, 3.0], [3.0, 2.0, 8.0]])
    weights = np.array([[1.0, 5.0, 1.0], [1.0, 1.0, 1.0], [1.0, 2.0, 1.0]])

    res_ax1 = metric(y, y_hat, weights=weights, axis=1)
    expected_ax1 = np.array(
        [metric(y[i], y_hat[i], weights=weights[i]) for i in range(3)]
    )
    np.testing.assert_allclose(res_ax1, expected_ax1, equal_nan=True)
    assert np.isnan(res_ax1[1])

    res_ax0 = metric(y, y_hat, weights=weights, axis=0)
    expected_ax0 = np.array(
        [metric(y[:, j], y_hat[:, j], weights=weights[:, j]) for j in range(3)]
    )
    np.testing.assert_allclose(res_ax0, expected_ax0, equal_nan=True)


def test_rmae_2d_weighted_along_axis():
    y = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    y_hat1 = np.array([[1.5, 2.5, 3.5], [11.0, 19.0, 31.0]])
    y_hat2 = np.array([[2.0, 4.0, 6.0], [15.0, 25.0, 35.0]])
    weights = np.array([[1.0, 2.0, 1.0], [2.0, 1.0, 1.0]])

    res = rmae(y, y_hat1, y_hat2, weights=weights, axis=1)
    expected = np.array(
        [rmae(y[i], y_hat1[i], y_hat2[i], weights=weights[i]) for i in range(2)]
    )
    np.testing.assert_allclose(res, expected)


def test_divide_no_nan_handles_pos_and_neg_inf():
    num = np.array([1.0, 1.0, np.nan, 4.0])
    den = np.array([0.0, -0.0, 1.0, 2.0])
    res = _divide_no_nan(num, den)
    np.testing.assert_allclose(res, np.array([0.0, 0.0, 0.0, 2.0]))
