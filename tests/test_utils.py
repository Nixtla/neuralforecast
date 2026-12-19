import warnings

import numpy as np
import pandas as pd
import pytest

from neuralforecast.utils import (
    DayOfWeek,
    DayOfYear,
    PredictionIntervals,
    WeekOfYear,
    _format_level,
    add_conformal_error_intervals,
    augment_calendar_df,
    level_to_quantiles,
    quantiles_to_level,
    uncross_quantiles,
)


# Test level_to_quantiles
def test_level_to_quantiles():
    level_base = [80, 90]
    quantiles_base = [0.05, 0.1, 0.9, 0.95]
    quantiles = level_to_quantiles(level_base)
    level = quantiles_to_level(quantiles_base)

    assert quantiles == quantiles_base
    assert level == level_base


@pytest.mark.parametrize(
    "level, expected",
    [
        (80, 80),
        (95.0, 95),
        (97.5, 97.5),
        (np.float32(99.9), 99.9),
        (100 - 200 * 0.1, 80),
        (100 - 200 * 0.0005, 99.9),
    ],
)
def test_format_level(level, expected):
    formatted = _format_level(level)
    assert formatted == expected
    assert type(formatted) is type(expected)


@pytest.mark.parametrize("step_size", [0, -1])
def test_prediction_intervals_step_size_validation(step_size):
    with pytest.raises(ValueError, match="step_size must be at least 1"):
        PredictionIntervals(step_size=step_size)


def test_week_of_year_uses_iso_week():
    # 2024-12-30 starts ISO week 1 of 2025; 2026-12-31 and 2027-01-01 are in ISO week 53
    index = pd.DatetimeIndex(["2024-12-29", "2024-12-30", "2026-12-31", "2027-01-01"])
    expected = (np.array([52, 1, 53, 53]) - 1) / 52.0 - 0.5
    np.testing.assert_allclose(WeekOfYear()(index), expected)


@pytest.mark.parametrize("feature", [WeekOfYear, DayOfWeek, DayOfYear])
def test_time_features_return_nan_on_nat(feature):
    index = pd.DatetimeIndex(["2024-01-01", pd.NaT, "2024-01-08"])
    values = np.asarray(feature()(index), dtype=float)
    assert np.isnan(values[1])
    assert not np.isnan(values[[0, 2]]).any()


def test_day_of_week_and_day_of_year():
    # 2024-01-01 is a Monday
    index = pd.date_range("2024-01-01", periods=7, freq="D")
    np.testing.assert_allclose(DayOfWeek()(index), np.arange(7) / 6.0 - 0.5)
    np.testing.assert_allclose(DayOfYear()(index), np.arange(7) / 365.0 - 0.5)


def test_augment_calendar_df_weekly():
    df = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2024-01-07", periods=4, freq="W"),
            "y": range(4),
        }
    )
    out, cols = augment_calendar_df(df, freq="W")
    assert cols == ["monthday", "yearweek"]
    np.testing.assert_allclose(out["yearweek"], np.arange(4) / 52.0 - 0.5)


def _calendar_df():
    return pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2024-01-01", periods=3, freq="D"),
            "y": range(3),
        }
    )


@pytest.mark.parametrize(
    "make_index",
    [
        lambda df: pd.Index([10, 11, 12]),
        lambda df: df.sample(frac=1, random_state=0).index,
        lambda df: pd.Index([0, 0, 1]),
        lambda df: pd.Index(["x", "y", "z"]),
    ],
    ids=["offset", "shuffled", "duplicated", "string"],
)
def test_augment_calendar_df_non_range_index(make_index):
    df = _calendar_df()
    df.index = make_index(df)
    out, cols = augment_calendar_df(df, freq="D")
    expected, _ = augment_calendar_df(df.reset_index(drop=True), freq="D")
    assert out.index.equals(df.index)
    np.testing.assert_allclose(out[cols].to_numpy(), expected[cols].to_numpy())


def test_augment_calendar_df_rejects_existing_calendar_columns():
    df = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2024-01-01", periods=10, freq="D"),
            "y": range(10),
            "weekday": 1.0,
        }
    )
    with pytest.raises(ValueError, match=r"\['weekday'\]"):
        augment_calendar_df(df, freq="D")


@pytest.mark.skipif(
    not hasattr(pd.errors, "Pandas4Warning"),
    reason="Pandas4Warning only exists in pandas>=3.1",
)
@pytest.mark.parametrize(
    "freq, pd_freq",
    [
        ("Q", "QS"),
        ("M", "MS"),
        ("MS", "MS"),
        ("W", "W"),
        ("D", "D"),
        ("B", "B"),
        ("H", "h"),
        ("T", "min"),
        ("S", "s"),
    ],
)
def test_augment_calendar_df_no_pandas4_warnings(freq, pd_freq):
    df = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2024-01-01", periods=10, freq=pd_freq),
            "y": range(10),
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.Pandas4Warning)
        augment_calendar_df(df, freq=freq)


def test_uncross_quantiles_keeps_the_column_order():
    fcsts = np.array([[5.0, 1.0, 9.0]])

    assert uncross_quantiles(fcsts, [0.5, 0.1, 0.9]).tolist() == [[5.0, 1.0, 9.0]]
    assert uncross_quantiles(fcsts, [0.1, 0.5, 0.9]).tolist() == [[1.0, 5.0, 9.0]]


def test_add_conformal_error_intervals_asymmetric_and_unsorted_quantiles():
    n_series, cs_n_windows, horizon = 2, 5, 3
    rng = np.random.default_rng(0)
    # Distinct positive error magnitudes across windows so every quantile differs.
    scores = np.arange(1, n_series * cs_n_windows * horizon + 1, dtype=float)
    cs_df = pd.DataFrame({"M": scores})
    fcsts = rng.normal(loc=100.0, scale=5.0, size=(n_series * horizon, 1))

    # Reference values from symmetric levels:
    # level=80 -> lo-80 (q=0.1), hi-80 (q=0.9)
    # level=60 -> lo-60 (q=0.2), hi-60 (q=0.8)
    # level=40 -> lo-40 (q=0.3), hi-40 (q=0.7)
    ref_vals, ref_cols = add_conformal_error_intervals(
        fcsts, cs_df, "M", cs_n_windows, n_series, horizon, level=[40, 60, 80]
    )
    ref = dict(zip(ref_cols, ref_vals[:, 1:].T))

    # Single lower quantile must match lo-80 (1 - 0.1 = 0.9 quantile of |error|).
    single_vals, single_cols = add_conformal_error_intervals(
        fcsts, cs_df, "M", cs_n_windows, n_series, horizon, quantiles=[0.1]
    )
    assert single_cols == ["M-ql0.1"]
    np.testing.assert_allclose(single_vals[:, 1], ref["M-lo-80"])

    # Lower-only quantiles must match lo-60 / lo-40 and stay monotonic (ql0.2 <= ql0.3).
    lower_vals, lower_cols = add_conformal_error_intervals(
        fcsts, cs_df, "M", cs_n_windows, n_series, horizon, quantiles=[0.2, 0.3]
    )
    assert lower_cols == ["M-ql0.2", "M-ql0.3"]
    np.testing.assert_allclose(lower_vals[:, 1], ref["M-lo-60"])
    np.testing.assert_allclose(lower_vals[:, 2], ref["M-lo-40"])
    assert np.all(lower_vals[:, 1] <= lower_vals[:, 2])

    # Asymmetric mixed quantiles must compute each quantile independently.
    asym_vals, asym_cols = add_conformal_error_intervals(
        fcsts, cs_df, "M", cs_n_windows, n_series, horizon, quantiles=[0.1, 0.5, 0.8]
    )
    assert asym_cols == ["M-ql0.1", "M-ql0.5", "M-ql0.8"]
    np.testing.assert_allclose(asym_vals[:, 1], ref["M-lo-80"])
    np.testing.assert_allclose(asym_vals[:, 2], fcsts.ravel())
    np.testing.assert_allclose(asym_vals[:, 3], ref["M-hi-60"])

    # Unsorted quantiles must preserve column order and match their true levels.
    unsorted_vals, unsorted_cols = add_conformal_error_intervals(
        fcsts, cs_df, "M", cs_n_windows, n_series, horizon, quantiles=[0.1, 0.9, 0.5]
    )
    assert unsorted_cols == ["M-ql0.1", "M-ql0.9", "M-ql0.5"]
    np.testing.assert_allclose(unsorted_vals[:, 1], ref["M-lo-80"])
    np.testing.assert_allclose(unsorted_vals[:, 2], ref["M-hi-80"])
    np.testing.assert_allclose(unsorted_vals[:, 3], fcsts.ravel())
