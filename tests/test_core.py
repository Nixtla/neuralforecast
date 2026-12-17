import functools
import gc
import os
import platform
import shutil
import sys
import tempfile
import warnings
import weakref
from copy import deepcopy
from datetime import date
from pathlib import Path
from unittest.mock import patch

import git
import numpy as np
import optuna
import pandas as pd
import polars
import polars.testing
import pytest
import s3fs
import torch
from coreforecast.grouped_array import GroupedArray
from ray import tune

from neuralforecast.auto import (
    MLP,
    NHITS,
    RNN,
    TCN,
    TFT,
    AutoDilatedRNN,
    Autoformer,
    AutoMLP,
    AutoNBEATSx,
    AutoRNN,
    DeepAR,
    DilatedRNN,
    Informer,
    MLPMultivariate,
    NBEATSx,
    RayOptions,
    StemGNN,
    TSMixer,
    TSMixerx,
    VanillaTransformer,
)
import neuralforecast.common._base_model as _base_model
from neuralforecast.common.enums import ExplainerEnum
from neuralforecast.core import (
    LSTM,
    DLinear,
    FEDformer,
    NeuralForecast,
    PatchTST,
    PredictionIntervals,
    TimesNet,
    _insample_times,
    _type2scaler,
)
from neuralforecast.losses.pytorch import (
    GMM,
    MAE,
    MASE,
    NBMM,
    PMM,
    DistributionLoss,
    IQLoss,
    MQLoss,
    sCRPS,
)
from neuralforecast.models import NLinear
from neuralforecast.tsdataset import TimeSeriesDataset
from neuralforecast.utils import (
    AirPassengersPanel,
    AirPassengersStatic,
    generate_series,
)

from .test_helpers import assert_equal_dfs, get_expected_size


@pytest.fixture
def setup():
    uids = pd.Series(["id_0", "id_1"])
    indptr = np.array([0, 4, 10], dtype=np.int32)
    return uids, indptr


@pytest.mark.parametrize("step_size, freq, days", [(1, "D", 1), (2, "W-THU", 14)])
def test_cutoff_deltas(setup, step_size, freq, days):
    uids, indptr = setup
    h = 2
    times = np.hstack(
            [
                pd.date_range("2000-01-01", freq=freq, periods=4),
                pd.date_range("2000-10-10", freq=freq, periods=10),
            ]
        )
    times_df = _insample_times(times, uids, indptr, h, freq, step_size=step_size)
    pd.testing.assert_frame_equal(
        times_df.groupby("unique_id")["ds"].min().reset_index(),
        pd.DataFrame(
            {
                "unique_id": uids,
                "ds": times[indptr[:-1]],
            }
        ),
    )
    pd.testing.assert_frame_equal(
        times_df.groupby("unique_id")["ds"].max().reset_index(),
        pd.DataFrame(
            {
                "unique_id": uids,
                "ds": times[indptr[1:] - 1],
            }
        ),
    )
    cutoff_deltas = (
        times_df.drop_duplicates(["unique_id", "cutoff"])
        .groupby("unique_id")["cutoff"]
        .diff()
        .dropna()
    )
    assert cutoff_deltas.nunique() == 1
    assert cutoff_deltas.unique()[0] == pd.Timedelta(f"{days}D")

@pytest.fixture
def setup_airplane_data_polars(setup_airplane_data):
    """Create polars version of airplane data with renamed columns."""
    AirPassengersPanel_train, AirPassengersPanel_test = setup_airplane_data

    # Set up column renaming for Polars
    renamer = {"unique_id": "uid", "ds": "time", "y": "target"}

    # Create Polars dataframes
    AirPassengers_pl = polars.from_pandas(AirPassengersPanel_train)
    AirPassengers_pl = AirPassengers_pl.rename(renamer)

    AirPassengersStatic_pl = polars.from_pandas(AirPassengersStatic)
    AirPassengersStatic_pl = AirPassengersStatic_pl.rename({'unique_id': 'uid'})

    return AirPassengers_pl, AirPassengersStatic_pl


# Unittest for early stopping without val_size protection
def test_neural_forecast_early_stopping(setup_airplane_data):
    AirPassengersPanel_train, _ = setup_airplane_data
    models = [NHITS(h=12, input_size=12, max_steps=1, early_stop_patience_steps=5)]
    nf = NeuralForecast(models=models, freq="M")
    with pytest.raises(Exception, match="Set val_size>0 or provide a val_df if early stopping is enabled."):
        nf.fit(AirPassengersPanel_train)


# Unittest for configurable val_monitor with early stopping
def test_neural_forecast_val_monitor():
    from pytorch_lightning.callbacks.early_stopping import EarlyStopping

    model = NHITS(
        h=12,
        input_size=12,
        max_steps=5,
        early_stop_patience_steps=3,
        val_monitor="valid_loss",
    )
    callbacks = model.trainer_kwargs["callbacks"]
    early_stopping_cb = next(cb for cb in callbacks if isinstance(cb, EarlyStopping))
    assert early_stopping_cb.monitor == "valid_loss"


def test_neural_forecast_val_monitor_invalid():
    with pytest.raises(ValueError, match="val_monitor="):
        NHITS(
            h=12,
            input_size=12,
            max_steps=5,
            early_stop_patience_steps=3,
            val_monitor="nonexistent_metric",
        )


# Conformal calibration retrains the models via cross-validation; it must forward
# the same val_size as the main fit so early stopping doesn't crash.
def test_prediction_intervals_with_early_stopping(setup_airplane_data):
    AirPassengersPanel_train, _ = setup_airplane_data
    model = NHITS(
        h=12,
        input_size=12,
        max_steps=2,
        val_check_steps=1,
        early_stop_patience_steps=2,
        val_monitor="ptl/val_loss",
    )
    nf = NeuralForecast(models=[model], freq="ME")
    nf.fit(
        AirPassengersPanel_train,
        val_size=12,
        prediction_intervals=PredictionIntervals(n_windows=2),
    )
    preds = nf.predict(level=[80])
    assert "NHITS-lo-80" in preds.columns
    assert "NHITS-hi-80" in preds.columns


# test that fit raises ValueError when series are too short for input_size + h
def test_fit_raises_on_short_series():
    # 10 timestamps, h=12, input_size=24 → train_size=10 < 24
    series = generate_series(n_series=2, min_length=10, max_length=10, equal_ends=True)
    model = NHITS(h=12, input_size=24, max_steps=2)
    nf = NeuralForecast(models=[model], freq="D")
    with pytest.raises(ValueError, match="requires at least"):
        nf.fit(series)


# test that fit passes when start_padding_enabled=True relaxes the constraint
def test_fit_short_series_with_start_padding():
    # 10 timestamps, h=12, input_size=24 but padding enabled → only needs 1 timestamp
    series = generate_series(n_series=2, min_length=10, max_length=10, equal_ends=True)
    model = NHITS(h=12, input_size=24, max_steps=2, start_padding_enabled=True)
    nf = NeuralForecast(models=[model], freq="D")
    nf.fit(series)  # should not raise


# test that cross_validation raises ValueError when series are too short (refit=True
# calls fit() per window, which validates the training slice length)
def test_cross_validation_raises_on_short_series():
    # 30 timestamps, h=12, n_windows=1 → train slice=18 timestamps < input_size=24
    series = generate_series(n_series=2, min_length=30, max_length=30, equal_ends=True)
    model = NHITS(h=12, input_size=24, max_steps=2)
    nf = NeuralForecast(models=[model], freq="D")
    with pytest.raises(ValueError, match="requires at least"):
        nf.cross_validation(series, n_windows=1, refit=True)


# test fit+cross_validation behaviour
def test_neural_forecast_fit_cross_validation(setup_airplane_data):
    AirPassengersPanel_train, _ = setup_airplane_data
    models = [NHITS(h=12, input_size=24, max_steps=10)]
    nf = NeuralForecast(models=models, freq="M")
    nf.fit(AirPassengersPanel_train)
    init_fcst = nf.predict()
    init_cv = nf.cross_validation(AirPassengersPanel_train, use_init_models=True)
    after_cv = nf.cross_validation(AirPassengersPanel_train, use_init_models=True)
    nf.fit(AirPassengersPanel_train, use_init_models=True)
    after_fcst = nf.predict()
    pd.testing.assert_frame_equal(init_cv, after_cv)
    pd.testing.assert_frame_equal(after_fcst, init_fcst)


# cross_validation() with no `df` should reuse the stored dataset.
@pytest.mark.parametrize("local_scaler_type", [None, "standard"])
@pytest.mark.parametrize("use_polars", [False, True])
def test_cross_validation_without_df_uses_stored_dataset(
    use_polars, local_scaler_type, setup_airplane_data, setup_airplane_data_polars
):
    if use_polars:
        df, _ = setup_airplane_data_polars
        freq = "1mo"
        col_kwargs = dict(id_col="uid", time_col="time", target_col="target")
        assert_frame_equal = polars.testing.assert_frame_equal
    else:
        df, _ = setup_airplane_data
        freq = "M"
        col_kwargs = {}
        assert_frame_equal = pd.testing.assert_frame_equal

    models = [NHITS(h=12, input_size=24, max_steps=2, random_seed=0)]
    nf = NeuralForecast(models=models, freq=freq, local_scaler_type=local_scaler_type)
    nf.fit(df, **col_kwargs)
    # use_init_models resets to the same seeded weights before each run
    # Start from the dataset prepared by fit, including its full-history scalers.
    # No column kwargs here: the stored dataset's column names must be preserved.
    cv_no_df = nf.cross_validation(use_init_models=True)
    cv_with_df = nf.cross_validation(df, use_init_models=True, **col_kwargs)
    assert_frame_equal(cv_no_df, cv_with_df)


def test_cross_validation_local_scaler_ignores_test_targets():
    df = generate_series(2, min_length=30, max_length=40, equal_ends=True)
    shifted = df.copy()
    test_rows = df.groupby("unique_id", observed=True).tail(5).index
    shifted.loc[test_rows, "y"] += 1000

    def run(data):
        model = MLP(
            h=3, input_size=6, max_steps=2, val_check_steps=1,
            scaler_type="identity", accelerator="cpu", logger=False,
            enable_progress_bar=False,
        )
        nf = NeuralForecast(models=[model], freq="D", local_scaler_type="standard")
        cv = nf.cross_validation(data, n_windows=2, step_size=2, val_size=3)
        first = cv.groupby("unique_id", observed=True).head(3)
        fitted = nf.models[0]
        return fitted.train_trajectories, fitted.valid_trajectories, first.MLP

    before, after = run(df), run(shifted)
    for original, perturbed in zip(before, after):
        np.testing.assert_array_equal(original, perturbed)


def test_cross_validation_local_scaler_round_trip():
    df = generate_series(2, min_length=30, max_length=40, equal_ends=True)
    long_series, short_series = (g for _, g in df.groupby("unique_id", observed=True))
    df = pd.concat([long_series, short_series.tail(8)])
    model = MLP(
        h=3, input_size=6, max_steps=1, accelerator="cpu",
        enable_progress_bar=False, logger=False,
    )
    nf = NeuralForecast(models=[model], freq="D", local_scaler_type="standard")
    cv = nf.cross_validation(df, n_windows=None, test_size=9, step_size=3)
    scaled = nf.dataset.temporal[:, nf.dataset.y_idx].numpy().copy()
    expected = df.sort_values(["unique_id", "ds"]).y.to_numpy()
    cutoffs = cv.groupby("unique_id", observed=True).cutoff.min()
    for uid, start, end in zip(nf.uids, nf.dataset.indptr[:-1], nf.dataset.indptr[1:]):
        history = df.loc[(df.unique_id == uid) & (df.ds <= cutoffs[uid]), "y"]
        standardized = (expected[start:end] - history.mean()) / history.std(ddof=0)
        np.testing.assert_allclose(scaled[start:end], standardized, atol=1e-5)
    restored = nf._scalers_target_inverse_transform(scaled[:, None], nf.dataset.indptr)
    np.testing.assert_allclose(restored[:, 0], expected, atol=1e-5)


def test_fit_with_prediction_intervals_keeps_full_history_scaling():
    # The conformal backtest scales on pre-cutoff history; the final fit must not.
    df = generate_series(2, min_length=40, max_length=40, equal_ends=True)
    model = MLP(
        h=3, input_size=6, max_steps=1, accelerator="cpu",
        enable_progress_bar=False, logger=False,
    )
    nf = NeuralForecast(models=[model], freq="D", local_scaler_type="standard")
    nf.fit(df, prediction_intervals=PredictionIntervals(n_windows=2))
    scaled = nf.dataset.temporal[:, nf.dataset.y_idx].numpy()
    y = df.groupby("unique_id", observed=True).y
    expected = np.concatenate([(g - g.mean()) / g.std(ddof=0) for _, g in y])
    np.testing.assert_allclose(scaled, expected, atol=1e-5)


# test cross_validation with refit
def test_neural_forecast_refit(setup_airplane_data):
    AirPassengersPanel_train, _ = setup_airplane_data
    models = [
        NHITS(
            h=12,
            input_size=24,
            max_steps=2,
            futr_exog_list=["trend"],
            stat_exog_list=["airline1", "airline2"],
        )
    ]
    nf = NeuralForecast(models=models, freq="M")
    cv_kwargs = dict(
        df=AirPassengersPanel_train,
        static_df=AirPassengersStatic,
        n_windows=4,
        use_init_models=True,
    )
    cv_res_norefit = nf.cross_validation(refit=False, **cv_kwargs)
    cutoffs = cv_res_norefit["cutoff"].unique()
    for refit in [True, 2]:
        cv_res = nf.cross_validation(refit=refit, **cv_kwargs)
        refit = int(refit)
        fltr = lambda df: df["cutoff"].isin(cutoffs[:refit])
        expected = cv_res_norefit[fltr]
        actual = cv_res[fltr]
        # predictions for the no-refit windows should be the same
        pd.testing.assert_frame_equal(
            actual.reset_index(drop=True), expected.reset_index(drop=True)
        )
        # predictions after refit should be different
        with pytest.raises(AssertionError, match=r'\(column name="NHITS"\) are different'):
            pd.testing.assert_frame_equal(
                cv_res_norefit.drop(expected.index).reset_index(drop=True),
                cv_res.drop(actual.index).reset_index(drop=True),
            )


# Cross_validation(refit=True, val_size=...) must give each refit window a fresh
# EarlyStopping state. Otherwise the prior window's wait_count and best_score
# carry over and subsequent refits stop on the first validation check.
def test_cross_validation_refit_resets_early_stopping(setup_airplane_data):
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks.early_stopping import EarlyStopping

    AirPassengersPanel_train, _ = setup_airplane_data

    class _CaptureEarlyStoppingState(pl.Callback):
        def __init__(self):
            self.snapshots = []

        def on_train_start(self, trainer, pl_module):
            es = next(
                (cb for cb in trainer.callbacks if isinstance(cb, EarlyStopping)),
                None,
            )
            assert es is not None, "EarlyStopping callback missing from trainer"
            self.snapshots.append(
                {
                    "wait_count": es.wait_count,
                    "stopped_epoch": es.stopped_epoch,
                    "best_score": float(es.best_score),
                }
            )

    model = NHITS(
        h=12,
        input_size=24,
        max_steps=4,
        val_check_steps=1,
        early_stop_patience_steps=1,
        callbacks=[_CaptureEarlyStoppingState()],
        enable_progress_bar=False,
    )
    nf = NeuralForecast(models=[model], freq="M")
    capture = next(
        cb
        for cb in nf.models[0].trainer_kwargs["callbacks"]
        if isinstance(cb, _CaptureEarlyStoppingState)
    )

    nf.cross_validation(
        df=AirPassengersPanel_train,
        val_size=12,
        n_windows=3,
        refit=True,
    )

    # One fit per refit window.
    assert len(capture.snapshots) == 3, capture.snapshots
    for i, snap in enumerate(capture.snapshots):
        assert snap["wait_count"] == 0, (i, snap)
        assert snap["stopped_epoch"] == 0, (i, snap)
        assert snap["best_score"] == float("inf"), (i, snap)


# Per-series a and b with a > 0. The affine scalers cancel y -> a * y + b, so
# training on the moved data must move every forecast the same way.
_Y_SCALE = {"Airline1": 3.0, "Airline2": 0.5}
_Y_SHIFT = {"Airline1": 200.0, "Airline2": -40.0}
_EXOG_SCALE = {"Airline1": 0.2, "Airline2": 5.0}
_EXOG_SHIFT = {"Airline1": -3.0, "Airline2": 30.0}


def _affine(df, col, scale, shift):
    df = df.copy()
    df[col] = df["unique_id"].map(scale) * df[col] + df["unique_id"].map(shift)
    return df


def _move(df):
    return _affine(
        _affine(df, "y", _Y_SCALE, _Y_SHIFT), "trend", _EXOG_SCALE, _EXOG_SHIFT
    )


def _scaling_model(**kwargs):
    # One step is enough: these tests check the scaler plumbing, not the fit.
    # More steps only amplify float32 rounding between the two runs.
    return NHITS(
        h=12,
        max_steps=1,
        accelerator="cpu",
        enable_progress_bar=False,
        logger=False,
        **kwargs,
    )


def _scaled_forecasts(scaler, entry, exog, train_df, futr_df, full_df):
    if exog:
        model = _scaling_model(
            input_size=12, hist_exog_list=["trend"], futr_exog_list=["trend"]
        )
    else:
        model = _scaling_model(input_size=24)
    nf = NeuralForecast(models=[model], freq="M", local_scaler_type=scaler)
    if entry == "cross_validation":
        return nf.cross_validation(full_df, n_windows=2)
    nf.fit(train_df)
    if entry == "predict":
        return nf.predict(futr_df=futr_df if exog else None)
    return nf.predict_insample()


@pytest.mark.parametrize("scaler", ["standard", "robust", "robust-iqr", "minmax"])
@pytest.mark.parametrize("entry", ["predict", "cross_validation", "predict_insample"])
@pytest.mark.parametrize("exog", [False, True], ids=["no-exog", "exog"])
def test_local_scaler_is_applied_and_inverted(
    setup_airplane_data, scaler, entry, exog
):
    """Moving each series by a * y + b moves its forecasts by a * f + b.

    The scaler maps both versions of the data to the same model inputs, so the
    identity holds however well the model fits. Skipping the transform, the
    inverse transform, or the transform of the future exogenous values breaks it.
    """
    train_df, test_df = setup_airplane_data
    futr_df = test_df.drop(columns=["y"])
    base = _scaled_forecasts(
        scaler, entry, exog, train_df, futr_df, AirPassengersPanel
    )
    moved = _scaled_forecasts(
        scaler,
        entry,
        exog,
        _move(train_df),
        _affine(futr_df, "trend", _EXOG_SCALE, _EXOG_SHIFT),
        _move(AirPassengersPanel),
    )
    expected = _affine(base, "NHITS", _Y_SCALE, _Y_SHIFT)
    np.testing.assert_allclose(moved["NHITS"], expected["NHITS"], rtol=1e-3)
    if entry == "predict_insample":
        merged = base.merge(train_df, on=["unique_id", "ds"], suffixes=("", "_input"))
        np.testing.assert_allclose(merged["y"], merged["y_input"], rtol=1e-5)


def test_local_scaler_refits_on_transfer_learning():
    """Local scalers must be refit on new data when predict(df=...) is called.

    Regression test: previously, predict(df=new_df) reused scalers fitted on
    training data, producing wrong statistics for shifted series.
    """
    series = generate_series(10, min_length=100, max_length=200, equal_ends=True)
    h = 7
    valid = series.groupby("unique_id", observed=True).tail(h)
    train = series.drop(valid.index)

    # Shift all values by a large constant to simulate a different distribution
    train2 = train.copy()
    train2["y"] += 1000
    valid2 = valid.copy()
    valid2["y"] += 1000

    nf = NeuralForecast(
        models=[LSTM(input_size=2 * h, h=h, scaler_type=None, max_steps=10, val_check_steps=10, enable_progress_bar=False)],
        freq="D",
        local_scaler_type="standard",
    )
    nf.fit(train)

    preds = nf.predict()
    preds2 = nf.predict(df=train2)

    def rmse(fcsts, actual):
        merged = fcsts.merge(actual[["unique_id", "ds", "y"]], on=["unique_id", "ds"])
        return np.sqrt(((merged["LSTM"] - merged["y"]) ** 2).mean())

    error1 = rmse(preds, valid)
    error2 = rmse(preds2, valid2)

    # Both errors should be in the same ballpark — if scalers weren't refit,
    # error2 would be ~1000x larger than error1.
    assert error2 < error1 * 10, (
        f"predict(df=shifted_data) error ({error2:.2f}) is much larger than "
        f"predict() error ({error1:.2f}), suggesting scalers were not refit."
    )

    # Calling predict() afterwards should still use the original training scalers
    preds_again = nf.predict()
    np.testing.assert_array_equal(
        preds["LSTM"].values,
        preds_again["LSTM"].values,
        err_msg="predict() after predict(df=...) should return the same results as before.",
    )


def test_use_init_models_emits_warning():
    """Calling fit with use_init_models=True on an already-fitted model warns."""
    h = 5
    series = generate_series(3, min_length=100, max_length=100, equal_ends=True)
    nf = NeuralForecast(
        models=[
            MLP(
                input_size=2 * h,
                h=h,
                scaler_type=None,
                max_steps=2,
                val_check_steps=2,
                enable_progress_bar=False,
            )
        ],
        freq="D",
    )
    nf.fit(series)
    with pytest.warns(UserWarning, match="Deleting previously fitted models"):
        nf.fit(series, use_init_models=True)


def test_cross_validation_use_fitted_transfer_learning():
    """`cross_validation(use_fitted=True)` reuses fitted weights and refits scalers.

    `cross_validation(refit=False)` always retrained the model on the holdout dataset, 
    and `local_scaler_type` raised a series-count mismatch when the holdout had a different
    number of series than the training set.
    """
    h = 5
    master = generate_series(5, min_length=200, max_length=200, equal_ends=True)
    holdout = generate_series(
        3, min_length=200, max_length=200, equal_ends=True, seed=42
    ).copy()
    holdout["unique_id"] = ("h_" + holdout["unique_id"].astype(str)).astype("category")
    holdout["y"] = holdout["y"] + 1000.0

    nf = NeuralForecast(
        models=[
            MLP(
                input_size=2 * h,
                h=h,
                scaler_type=None,
                max_steps=5,
                val_check_steps=5,
                enable_progress_bar=False,
            )
        ],
        freq="D",
        local_scaler_type="standard",
    )
    nf.fit(master)

    fitted_weights = {
        k: v.detach().clone() for k, v in nf.models[0].state_dict().items()
    }
    fitted_uids = list(nf.uids)
    fitted_scalers = nf.scalers_

    cv_df = nf.cross_validation(
        df=holdout,
        n_windows=3,
        step_size=1,
        refit=False,
        use_fitted=True,
    )

    assert set(cv_df["unique_id"].unique()) == set(holdout["unique_id"].unique())
    assert cv_df["cutoff"].nunique() == 3
    assert "MLP" in cv_df.columns
    assert not cv_df["MLP"].isna().any()

    for k, v in nf.models[0].state_dict().items():
        torch.testing.assert_close(
            fitted_weights[k],
            v,
            msg=lambda m, k=k: f"Weight {k} changed during use_fitted CV: {m}",
        )

    assert list(nf.uids) == fitted_uids
    assert nf.scalers_ is fitted_scalers

    master_preds = nf.predict()
    assert set(master_preds["unique_id"].unique()) == set(master["unique_id"].unique())


def test_cross_validation_use_fitted_restores_state_on_exception():
    """If CV raises mid-way, fitted state must still be restored (try/finally)."""
    h = 5
    master = generate_series(4, min_length=120, max_length=120, equal_ends=True)
    holdout = generate_series(
        2, min_length=120, max_length=120, equal_ends=True, seed=7
    ).copy()
    holdout["unique_id"] = ("h_" + holdout["unique_id"].astype(str)).astype("category")

    nf = NeuralForecast(
        models=[
            MLP(
                input_size=2 * h,
                h=h,
                scaler_type=None,
                max_steps=2,
                val_check_steps=2,
                enable_progress_bar=False,
            )
        ],
        freq="D",
        local_scaler_type="standard",
    )
    nf.fit(master)

    fitted_uids = list(nf.uids)
    fitted_scalers = nf.scalers_
    fitted_dataset = nf.dataset

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated failure")

    nf.models[0].predict = _boom

    with pytest.raises(RuntimeError, match="simulated failure"):
        nf.cross_validation(df=holdout, n_windows=2, refit=False, use_fitted=True)

    assert list(nf.uids) == fitted_uids
    assert nf.scalers_ is fitted_scalers
    assert nf.dataset is fitted_dataset


def _fit_nf_with_local_scaler(h):
    series = generate_series(2, min_length=60, max_length=60, equal_ends=True)
    nf = NeuralForecast(
        models=[
            MLP(
                input_size=2 * h,
                h=h,
                loss=MQLoss(level=[80]),
                max_steps=2,
                enable_progress_bar=False,
            )
        ],
        freq="D",
        local_scaler_type="standard",
    )
    nf.fit(series)
    return nf, series


@pytest.mark.parametrize("method", ["predict", "simulate"])
def test_invalid_futr_df_with_new_df_keeps_training_scalers(method):
    nf, series = _fit_nf_with_local_scaler(h=5)
    expected = nf.predict()

    new_df = series.assign(y=series["y"] * 100 + 1_000)
    bad_futr_df = nf.make_future_dataframe(new_df).iloc[:-1]
    with pytest.raises(ValueError, match="missing combinations"):
        getattr(nf, method)(df=new_df, futr_df=bad_futr_df)

    pd.testing.assert_frame_equal(nf.predict(), expected)


@pytest.mark.parametrize("method", ["predict", "simulate"])
def test_failure_after_refitting_scalers_restores_training_scalers(method):
    nf, series = _fit_nf_with_local_scaler(h=5)
    expected = nf.predict()

    new_df = series.assign(y=series["y"] * 100 + 1_000)
    # fails after the scalers were refitted on new_df
    with patch.object(nf, "_scalers_transform", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            getattr(nf, method)(df=new_df)

    pd.testing.assert_frame_equal(nf.predict(), expected)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_make_future_dataframe_with_unsorted_df(engine):
    series = generate_series(3, min_length=20, max_length=30)
    if engine == "polars":
        series = polars.from_pandas(series)
    nf = NeuralForecast(
        models=[MLP(input_size=4, h=2, max_steps=1, enable_progress_bar=False)],
        freq="1d" if engine == "polars" else "D",
    )
    nf.fit(series)
    expected = nf.make_future_dataframe()

    # the last series first, and each series in reverse time order
    if engine == "polars":
        result = nf.make_future_dataframe(series.reverse())
        polars.testing.assert_frame_equal(result, expected)
    else:
        result = nf.make_future_dataframe(series.iloc[::-1])
        pd.testing.assert_frame_equal(result, expected)


def test_cross_validation_use_fitted_validation_errors():
    """`use_fitted=True` rejects incompatible argument combinations."""
    h = 5
    series = generate_series(3, min_length=100, max_length=100, equal_ends=True)
    nf = NeuralForecast(
        models=[
            MLP(
                input_size=2 * h,
                h=h,
                scaler_type=None,
                max_steps=2,
                val_check_steps=2,
                enable_progress_bar=False,
            )
        ],
        freq="D",
    )

    with pytest.raises(ValueError, match="requires a model previously fitted"):
        nf.cross_validation(df=series, n_windows=1, use_fitted=True)

    nf.fit(series)

    with pytest.raises(ValueError, match="only supported with `refit=False`"):
        nf.cross_validation(df=series, n_windows=1, use_fitted=True, refit=True)

    with pytest.raises(ValueError, match="cannot be combined with `use_init_models"):
        nf.cross_validation(
            df=series, n_windows=1, use_fitted=True, use_init_models=True
        )

    with pytest.raises(ValueError, match="prediction_intervals"):
        nf.cross_validation(
            df=series,
            n_windows=1,
            use_fitted=True,
            prediction_intervals=PredictionIntervals(),
        )

    # Even when the user doesn't pass prediction_intervals to cross_validation,
    # a prior fit(prediction_intervals=...) leaves them on `self`; conformal
    # downstream logic would still activate, so use_fitted must reject this too.
    nf.prediction_intervals = PredictionIntervals()
    with pytest.raises(ValueError, match="prediction_intervals"):
        nf.cross_validation(df=series, n_windows=1, use_fitted=True)
    nf.prediction_intervals = None


@pytest.mark.parametrize("entry", ["predict", "predict_insample"])
def test_boxcox_scaler_matches_manual_pipeline(setup_airplane_data, entry):
    """Box-Cox scaling equals transforming y, fitting, and inverting by hand."""
    train_df, _ = setup_airplane_data
    indptr = np.append(0, np.cumsum(train_df.groupby("unique_id").size()))
    y = GroupedArray(train_df["y"].to_numpy(np.float32), indptr)
    scaler = _type2scaler["boxcox"]().fit(y)
    manual_df = train_df.assign(y=scaler.transform(y))

    nf = NeuralForecast(
        models=[_scaling_model(input_size=24)], freq="M", local_scaler_type="boxcox"
    )
    nf.fit(train_df)
    nf_manual = NeuralForecast(models=[_scaling_model(input_size=24)], freq="M")
    nf_manual.fit(manual_df)
    if entry == "predict":
        fcst, manual = nf.predict(), nf_manual.predict()
    else:
        fcst, manual = nf.predict_insample(), nf_manual.predict_insample()
        merged = fcst.merge(train_df, on=["unique_id", "ds"], suffixes=("", "_input"))
        np.testing.assert_allclose(merged["y"], merged["y_input"], rtol=1e-5)

    out_indptr = np.append(0, np.cumsum(manual.groupby("unique_id").size()))
    inverted = scaler.inverse_transform(
        GroupedArray(manual["NHITS"].to_numpy(np.float32), out_indptr)
    )
    np.testing.assert_allclose(fcst["NHITS"], inverted, rtol=1e-5)


# Test static exogenous feature scaling

@pytest.fixture
def config() -> dict:
    return {
        'h': 12,
        'input_size': 24,
        'max_steps': 10,
    }


@pytest.mark.parametrize("scaler", _type2scaler.keys())
def test_neural_forecast_static_scaling(config, scaler):
    """Test static scaling functionality for NeuralForecast models."""
    stat_exog = ['airline1', 'airline2']
    nf = NeuralForecast(models=[NHITS(**config, stat_exog_list=stat_exog)], freq="D")
    nf.fit(AirPassengersPanel, AirPassengersStatic)
    without_scaler = nf.predict()

    nf = NeuralForecast(models=[NHITS(**config, stat_exog_list=stat_exog)], freq="D", local_static_scaler_type=scaler)
    nf.fit(AirPassengersPanel, AirPassengersStatic)
    with_scaler = nf.predict()

    np.testing.assert_allclose(
        without_scaler["NHITS"].values,
        with_scaler["NHITS"].values,
        rtol=0.2,
    )


@pytest.fixture
def data(size=300, n_series=3) -> pd.DataFrame:
    return pd.DataFrame({
        "unique_id": (['store_1'] * (size // n_series) + ['store_2'] * (size // n_series) + ['store_3'] * (size // n_series)),
        "ds": np.tile(pd.date_range(start="2020-01-01", periods=size // n_series, freq="D").to_numpy(), n_series),
        "y": np.random.rand(size),
    })


@pytest.fixture
def static_data(n_series=3) -> pd.DataFrame:
    return pd.DataFrame({
        "unique_id": [f'store_{i+1}' for i in range(n_series)],
        "size": np.random.randint(50, 500, size=n_series),
        "num_days_open": np.random.randint(100, 1000, size=n_series),
    })


@pytest.mark.parametrize("scaler", _type2scaler.keys())
def test_normalization_of_static_exog(data, static_data, config, scaler):
    models = [TFT(**config, stat_exog_list=["size", "num_days_open"])]
    nf = NeuralForecast(models=models, freq="D", local_static_scaler_type=scaler)
    
    dataset = TimeSeriesDataset.from_df(data, static_data)[0]
    nf._scalers_fit_transform(dataset)
    fit_dataset = dataset.static
    
    dataset = TimeSeriesDataset.from_df(data, static_data)[0]
    nf._scalers_transform(dataset)
    predict_dataset = dataset.static

    assert (fit_dataset == predict_dataset).all()


def test_standard_normalization_of_static_exog(data, static_data, config):
    models = [TFT(**config, stat_exog_list=["size", "num_days_open"])]
    nf = NeuralForecast(models=models, freq="D", local_static_scaler_type="standard")
    
    dataset = TimeSeriesDataset.from_df(data, static_data)[0]
    nf._scalers_fit_transform(dataset)
    normalized_static = dataset.static.numpy()

    for i, col in enumerate(dataset.static_cols):
        col_values = static_data[col].values.reshape(-1, 1).astype(np.float32)
        mean = col_values.mean()
        std = col_values.std()
        expected_normalized = (col_values - mean) / std

        np.testing.assert_allclose(nf.static_scalers_[col].stats_[:, 0], mean, rtol=1e-5)
        np.testing.assert_allclose(nf.static_scalers_[col].stats_[:, 1], std, rtol=1e-5)
        np.testing.assert_allclose(
            normalized_static[:, i],
            expected_normalized.flatten(),
            rtol=1e-5,
        )


def test_minmax_normalization_of_static_exog(data, static_data, config):
    models = [TFT(**config, stat_exog_list=["size", "num_days_open"])]
    nf = NeuralForecast(models=models, freq="D", local_static_scaler_type="minmax")
    
    dataset = TimeSeriesDataset.from_df(data, static_data)[0]
    nf._scalers_fit_transform(dataset)
    normalized_static = dataset.static.numpy()

    for i, col in enumerate(dataset.static_cols):
        col_values = static_data[col].values.reshape(-1, 1).astype(np.float32)
        min_val = col_values.min()
        range_val = col_values.max() - min_val
        expected_normalized = (col_values - min_val) / range_val

        np.testing.assert_allclose(nf.static_scalers_[col].stats_[:, 0], min_val, rtol=1e-5)
        np.testing.assert_allclose(nf.static_scalers_[col].stats_[:, 1], range_val, rtol=1e-5)
        np.testing.assert_allclose(
            normalized_static[:, i],
            expected_normalized.flatten(),
            rtol=1e-5,
        )


# test futr_df contents
def test_future_df_contents(setup_airplane_data):
    AirPassengersPanel_train, AirPassengersPanel_test = setup_airplane_data

    models = [
        NHITS(
            h=6,
            input_size=24,
            max_steps=10,
            hist_exog_list=["trend"],
            futr_exog_list=["trend"],
        )
    ]
    nf = NeuralForecast(models=models, freq="M")
    nf.fit(AirPassengersPanel_train)

    # Test that not enough rows in futr_df raises an error
    with pytest.raises(Exception) as exc_info:
        nf.predict(futr_df=AirPassengersPanel_test.head())
    assert "There are missing combinations" in str(exc_info.value)

    # Test that extra rows issues a warning
    with warnings.catch_warnings(record=True) as issued_warnings:
        warnings.simplefilter("always", UserWarning)
        nf.predict(futr_df=AirPassengersPanel_test)
    assert any("Dropped 12 unused rows" in str(w.message) for w in issued_warnings)

    # Test that models require futr_df and not providing it raises an error
    with pytest.raises(Exception) as exc_info:
        nf.predict()
    assert "Models require the following future exogenous features: {'trend'}" in str(exc_info.value)

    # Test that missing feature in futr_df raises an error
    with pytest.raises(Exception) as exc_info:
        nf.predict(futr_df=AirPassengersPanel_test.drop(columns="trend"))
    assert "missing from `futr_df`: {'trend'}" in str(exc_info.value)

    # Test that null values in futr_df raises an error
    with pytest.raises(Exception) as exc_info:
        nf.predict(futr_df=AirPassengersPanel_test.assign(trend=np.nan))
    assert "Found null values in `futr_df`" in str(exc_info.value)

# Test inplace model fitting
def test_inplace_model_fitting(setup_airplane_data):
    AirPassengersPanel_train, AirPassengersPanel_test = setup_airplane_data

    models = [MLP(h=12, input_size=12, max_steps=1, scaler_type="robust")]
    initial_weights = models[0].mlp[0].weight.detach().clone()
    fcst = NeuralForecast(models=models, freq="M")
    fcst.fit(
        df=AirPassengersPanel_train, static_df=AirPassengersStatic, use_init_models=True
    )
    after_weights = fcst.models_init[0].mlp[0].weight.detach().clone()
    assert np.allclose(initial_weights, after_weights), "init models should not be modified"
    assert len(fcst.models[0].train_trajectories) > 0, (
        "models stored trajectories should not be empty"
    )

@pytest.fixture
def setup_models_for_insample():
    h = 12

    models = [
        NHITS(
            h=h,
            input_size=24,
            loss=MQLoss(level=[80]),
            max_steps=1,
            alias="NHITS",
            scaler_type=None,
        ),
        RNN(h=h, input_size=-1, loss=MAE(), max_steps=1, alias="RNN", scaler_type=None),
    ]
    return models



# Test predict_insample
def test_predict_insample(setup_airplane_data, setup_models_for_insample):
    AirPassengersPanel_train, AirPassengersPanel_test = setup_airplane_data
    models = setup_models_for_insample
    test_size = 12
    h = 12

    nf = NeuralForecast(models=models, freq="M")
    _ = nf.cross_validation(
        df=AirPassengersPanel_train,
        static_df=AirPassengersStatic,
        val_size=0,
        test_size=test_size,
        n_windows=None,
    )

    forecasts = nf.predict_insample(step_size=1)

    expected_size = get_expected_size(AirPassengersPanel_train, h, test_size, step_size=1)
    assert len(forecasts) == expected_size, (
        f"Shape mismatch in predict_insample: {len(forecasts)=}, {expected_size=}"
    )

# Test predict_insample (different lengths)
def test_predict_insample_diff_lengths(setup_models_for_insample):
    models = setup_models_for_insample
    test_size = 12
    n_series = 2
    h = 12
    diff_len_df = generate_series(n_series=n_series, max_length=100)

    nf = NeuralForecast(models=models, freq="D")
    _ = nf.cross_validation(
        df=diff_len_df, val_size=0, test_size=test_size, n_windows=None
    )

    forecasts = nf.predict_insample(step_size=1)
    expected_size = get_expected_size(diff_len_df, h, test_size, step_size=1)
    assert len(forecasts) == expected_size, (
        f"Shape mismatch in predict_insample: {len(forecasts)=}, {expected_size=}"
    )


@pytest.mark.parametrize("step_size", [1, 3])
def test_predict_insample_batches_series_by_length(step_size):
    # Lengths alternate, so batching by length has to put the rows back in order.
    lengths = [60, 80, 60, 80, 75]
    df = pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": f"id_{i}",
                    "ds": pd.date_range("2000-01-01", periods=n, freq="D"),
                    "y": np.sin(np.arange(n) / (i + 2)) + i,
                }
            )
            for i, n in enumerate(lengths)
        ]
    )
    nf = NeuralForecast(
        models=[MLP(h=7, input_size=14, max_steps=2, scaler_type=None)], freq="D"
    )
    nf.fit(df)

    model = nf.models[0]
    with patch.object(model, "predict", wraps=model.predict) as predict:
        batched = nf.predict_insample(step_size=step_size)
    assert predict.call_count == len(set(lengths))

    # Each series must get the same predictions as when it is predicted alone.
    for uid, series_df in df.groupby("unique_id"):
        nf_single = deepcopy(nf)
        nf_single.dataset, nf_single.uids, _, nf_single.ds = (
            TimeSeriesDataset.from_df(series_df)
        )
        single = nf_single.predict_insample(step_size=step_size)
        expected = batched[batched["unique_id"] == uid].reset_index(drop=True)
        pd.testing.assert_frame_equal(single, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("step_size, test_size", [(7, 0), (9, 0), (7, 5), (9, 5)])
def test_predict_insample_step_size(setup_airplane_data, step_size, test_size):
    AirPassengersPanel_train, _ = setup_airplane_data

    h = 12
    train_end = AirPassengersPanel_train['ds'].max()
    sizes = AirPassengersPanel_train['unique_id'].value_counts().to_numpy()

    models = [NHITS(h=h, input_size=12, max_steps=1)]
    nf = NeuralForecast(models=models, freq='M')
    nf.fit(AirPassengersPanel_train)
    # Note: only apply set_test_size() upon nf.fit(), otherwise it would have set the test_size = 0
    nf.models[0].set_test_size(test_size)

    forecasts = nf.predict_insample(step_size=step_size)
    last_cutoff = train_end - test_size * pd.offsets.MonthEnd() - h * pd.offsets.MonthEnd()
    n_expected_cutoffs = (sizes[0] - test_size - nf.h + step_size) // step_size

    # compare cutoff values
    expected_cutoffs = np.flip(np.array([last_cutoff - step_size * i * pd.offsets.MonthEnd() for i in range(n_expected_cutoffs)]))
    actual_cutoffs = np.array([pd.Timestamp(x) for x in forecasts[forecasts['unique_id']==nf.uids[1]]['cutoff'].unique()])
    np.testing.assert_array_equal(expected_cutoffs, actual_cutoffs, err_msg=f"{step_size=},{expected_cutoffs=},{actual_cutoffs=}")

    # check forecast-points count per series
    cutoffs_by_series = forecasts.groupby(['unique_id', 'cutoff']).size().unstack('unique_id')
    pd.testing.assert_series_equal(cutoffs_by_series['Airline1'], cutoffs_by_series['Airline2'], check_names=False)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("horizon", [1, 3])
@pytest.mark.parametrize("step_size", [1, 2, 7, 1000])
@pytest.mark.parametrize("test_size", [0, 5])
def test_sparse_insample_forecasts_keep_available_history(
    engine, horizon, step_size, test_size
):
    frames = []
    for uid, size in [("short", 23), ("long", 34)]:
        time = np.arange(size)
        frames.append(
            pd.DataFrame(
                {"unique_id": uid, "ds": time, "y": time + np.sin(time / 3) + 10}
            )
        )
    data = pd.concat(frames, ignore_index=True)
    if engine == "polars":
        data = pytest.importorskip("polars").from_pandas(data)
    nf = NeuralForecast(
        models=[
            NLinear(
                h=horizon,
                input_size=6,
                max_steps=1,
                val_check_steps=1,
                inference_windows_batch_size=1,
                accelerator="cpu",
                devices=1,
                logger=False,
                enable_checkpointing=False,
                enable_progress_bar=False,
                enable_model_summary=False,
            )
        ],
        freq=1,
    )
    nf.fit(data)
    nf.models[0].set_test_size(test_size)
    dense = nf.predict_insample(step_size=1)
    sparse = nf.predict_insample(step_size=step_size)
    if engine == "polars":
        dense, sparse = dense.to_pandas(), sparse.to_pandas()
    expected = []
    for _, group in dense.groupby("unique_id", sort=False):
        cutoffs = group["cutoff"].drop_duplicates().iloc[::-step_size]
        expected.append(group[group["cutoff"].isin(cutoffs)])
    keys = ["unique_id", "cutoff", "ds"]
    pd.testing.assert_frame_equal(
        sparse.sort_values(keys).reset_index(drop=True),
        pd.concat(expected).sort_values(keys).reset_index(drop=True),
        check_exact=True,
    )


def test_predict_insample_diff_loss(setup_airplane_data):
    AirPassengersPanel_train, _ = setup_airplane_data


    def get_expected_cols(model, level):
        # index columns
        n_cols = 4
        for model in models:
            if isinstance(loss, (DistributionLoss, PMM, GMM, NBMM)):
                if level is None:
                    # Variations of DistributionLoss return the sample mean as well
                    n_cols += len(loss.quantiles) + 1
                else:
                    # Variations of DistributionLoss return the sample mean as well
                    n_cols += 2 * len(level) + 1
            else:
                if level is None:
                    # Other probabilistic models return the sample mean as well
                    n_cols += 1
                # Other probabilistic models return just the levels
                else:
                    n_cols += len(level) + 1
        return n_cols

    for loss in [
        # IQLoss(),
        DistributionLoss(distribution="Normal", level=[80]),
        PMM(level=[80]),
    ]:
        for level in [None, [80, 90]]:
            # Use CPU accelerator on macOS to avoid MPS LSTM projection limitation
            # MPS (Metal Performance Shaders) doesn't support LSTM with projections
            # which are enabled when recurrent=True
            lstm_kwargs = {"h": 12, "input_size": 12, "loss": loss, "max_steps": 1, "recurrent": True}
            if platform.system() == "Darwin":  # macOS
                lstm_kwargs["accelerator"] = "cpu"

            models = [
                NHITS(h=12, input_size=12, loss=loss, max_steps=1),
                LSTM(**lstm_kwargs),
            ]
            nf = NeuralForecast(models=models, freq='D')

            nf.fit(df=AirPassengersPanel_train)
            df = nf.predict_insample(step_size=1, level=level)
            expected_cols = get_expected_cols(models, level)
            assert df.shape[1] == expected_cols, f'Shape mismatch for {loss} and level={level} in predict_insample: cols={df.shape[1]}, expected_cols={expected_cols}'

# Test aliases
def test_aliases(setup_airplane_data):
    AirPassengersPanel_train, AirPassengersPanel_test = setup_airplane_data

    config_drnn = {
        "input_size": tune.choice([-1]),
        "encoder_hidden_size": tune.choice([5, 10]),
        "max_steps": 1,
        "val_check_steps": 1,
        "step_size": 1,
    }
    models = [
        # test Auto
        AutoDilatedRNN(h=12, config=config_drnn, ray_options=RayOptions(cpus=1), num_samples=2, alias="AutoDIL"),
        # test BaseWindows
        NHITS(h=12, input_size=24, loss=MQLoss(level=[80]), max_steps=1, alias="NHITSMQ"),
        # test BaseRecurrent
        RNN(
            h=12,
            input_size=-1,
            encoder_hidden_size=10,
            max_steps=1,
            stat_exog_list=["airline1"],
            futr_exog_list=["trend"],
            hist_exog_list=["y_[lag12]"],
            alias="MyRNN",
        ),
        # test BaseMultivariate
        StemGNN(
            h=12,
            input_size=24,
            n_series=2,
            max_steps=1,
            scaler_type="robust",
            alias="StemMulti",
        ),
        # test model without alias
        NHITS(h=12, input_size=24, max_steps=1),
    ]
    nf = NeuralForecast(models=models, freq="M")
    nf.fit(df=AirPassengersPanel_train, static_df=AirPassengersStatic)
    forecasts = nf.predict(futr_df=AirPassengersPanel_test)
    assert forecasts.columns.to_list() == [
            "unique_id",
            "ds",
            "AutoDIL",
            "NHITSMQ-median",
            "NHITSMQ-lo-80",
            "NHITSMQ-hi-80",
            "MyRNN",
            "StemMulti",
            "NHITS",
        ]

def config_optuna(trial):
    return {
        "input_size": trial.suggest_categorical("input_size", [12, 24]),
        "hist_exog_list": trial.suggest_categorical(
            "hist_exog_list", [["trend"], ["y_[lag12]"], ["trend", "y_[lag12]"]]
        ),
        "futr_exog_list": ["trend"],
        "max_steps": 10,
        "val_check_steps": 5,
    }

def test_training_with_an_iterative_dataset(setup_airplane_data):
    AirPassengersPanel_train, AirPassengersPanel_test = setup_airplane_data

    config_ray = {
        "input_size": tune.choice([12, 24]),
        "hist_exog_list": tune.choice([["trend"], ["y_[lag12]"], ["trend", "y_[lag12]"]]),
        "futr_exog_list": ["trend"],
        "max_steps": 10,
        "val_check_steps": 5,
    }
    # test training with an iterative dataset produces the same results as directly passing in the dataset as a pandas dataframe
    AirPassengersPanel_train["id"] = AirPassengersPanel_train["unique_id"]
    AirPassengersPanel_test["id"] = AirPassengersPanel_test["unique_id"]

    models = [
        NHITS(h=12, input_size=12, max_steps=10, futr_exog_list=["trend"], random_seed=1),
        AutoMLP(
            h=12,
            config=config_optuna,
            num_samples=2,
            backend="optuna",
            search_alg=optuna.samplers.TPESampler(seed=0),
        ),  # type: ignore
        AutoNBEATSx(h=12, config=config_ray, ray_options=RayOptions(cpus=1), num_samples=2),
    ]
    nf = NeuralForecast(models=models, freq="M")

    # fit+predict with pandas dataframe
    nf.fit(
        df=AirPassengersPanel_train.drop(columns="unique_id"),
        use_init_models=True,
        id_col="id",
    )
    pred_dataframe = nf.predict(
        futr_df=AirPassengersPanel_test.drop(columns="unique_id")
    ).reset_index()

    # fit+predict with data directory
    with tempfile.TemporaryDirectory() as tmpdir:
        AirPassengersPanel_train.to_parquet(
            tmpdir, partition_cols=["unique_id"], index=False
        )
        data_directory = sorted([str(path) for path in Path(tmpdir).iterdir()])
        nf.fit(df=data_directory, use_init_models=True, id_col="id")

    pred_df = AirPassengersPanel_train[
        AirPassengersPanel_train["unique_id"] == "Airline2"
    ].drop(columns="unique_id")
    futr_df = AirPassengersPanel_test[
        AirPassengersPanel_test["unique_id"] == "Airline2"
    ].drop(columns="unique_id")

    pred_iterative = nf.predict(df=pred_df, futr_df=futr_df)
    pred_airline2 = pred_dataframe[pred_dataframe["id"] == "Airline2"]
    np.testing.assert_allclose(
        pred_iterative["NHITS"], pred_airline2["NHITS"], rtol=0, atol=1
    )
    np.testing.assert_allclose(
        pred_iterative["AutoMLP"], pred_airline2["AutoMLP"], rtol=0, atol=1
    )
    np.testing.assert_allclose(
        pred_iterative["AutoNBEATSx"], pred_airline2["AutoNBEATSx"], rtol=0, atol=1
    )


# test cross validation no leakage
def test_cross_validation(h=12, test_size=12):
    df = AirPassengersPanel
    static_df = AirPassengersStatic
    if (test_size - h) % 1:
        raise Exception("`test_size - h` should be module `step_size`")

    Y_test_df = df.groupby("unique_id").tail(test_size)
    Y_train_df = df.drop(Y_test_df.index)
    config = {
        "input_size": tune.choice([12, 24]),
        "step_size": 12,
        "hidden_size": 256,
        "max_steps": 1,
        "val_check_steps": 1,
    }
    config_drnn = {
        "input_size": tune.choice([-1]),
        "encoder_hidden_size": tune.choice([5, 10]),
        "max_steps": 1,
        "val_check_steps": 1,
    }
    fcst = NeuralForecast(
        models=[
            AutoDilatedRNN(h=12, config=config_drnn, ray_options=RayOptions(cpus=1), num_samples=1),
            DilatedRNN(h=12, input_size=-1, encoder_hidden_size=5, max_steps=1),
            RNN(
                h=12,
                input_size=-1,
                encoder_hidden_size=5,
                max_steps=1,
                stat_exog_list=["airline1"],
                futr_exog_list=["trend"],
                hist_exog_list=["y_[lag12]"],
            ),
            TCN(
                h=12,
                input_size=-1,
                encoder_hidden_size=5,
                max_steps=1,
                stat_exog_list=["airline1"],
                futr_exog_list=["trend"],
                hist_exog_list=["y_[lag12]"],
            ),
            AutoMLP(h=12, config=config, ray_options=RayOptions(cpus=1), num_samples=1),
            MLP(h=12, input_size=12, max_steps=1, scaler_type="robust"),
            NBEATSx(
                h=12,
                input_size=12,
                max_steps=1,
                stat_exog_list=["airline1"],
                futr_exog_list=["trend"],
                hist_exog_list=["y_[lag12]"],
            ),
            NHITS(h=12, input_size=12, max_steps=1, scaler_type="robust"),
            NHITS(h=12, input_size=12, loss=MQLoss(level=[80]), max_steps=1),
            TFT(h=12, input_size=24, max_steps=1, scaler_type="robust"),
            DLinear(h=12, input_size=24, max_steps=1),
            VanillaTransformer(h=12, input_size=12, max_steps=1, scaler_type=None),
            Informer(h=12, input_size=12, max_steps=1, scaler_type=None),
            Autoformer(h=12, input_size=12, max_steps=1, scaler_type=None),
            FEDformer(h=12, input_size=12, max_steps=1, scaler_type=None),
            PatchTST(h=12, input_size=24, max_steps=1, scaler_type=None),
            TimesNet(h=12, input_size=24, max_steps=1, scaler_type="standard"),
            StemGNN(h=12, input_size=12, n_series=2, max_steps=1, scaler_type="robust"),
            TSMixer(h=12, input_size=12, n_series=2, max_steps=1, scaler_type="robust"),
            TSMixerx(
                h=12, input_size=12, n_series=2, max_steps=1, scaler_type="robust"
            ),
            DeepAR(
                h=12,
                input_size=24,
                max_steps=1,
                stat_exog_list=["airline1"],
                futr_exog_list=["trend"],
            ),
        ],
        freq="M",
    )
    fcst.fit(df=Y_train_df, static_df=static_df)
    Y_hat_df = fcst.predict(futr_df=Y_test_df)
    Y_hat_df = Y_hat_df.merge(Y_test_df, how="left", on=["unique_id", "ds"])
    last_dates = Y_train_df.groupby("unique_id").tail(1)
    last_dates = last_dates[["unique_id", "ds"]].rename(columns={"ds": "cutoff"})
    Y_hat_df = Y_hat_df.merge(last_dates, how="left", on="unique_id")

    # cross validation
    fcst = NeuralForecast(
        models=[
            AutoDilatedRNN(h=12, config=config_drnn, ray_options=RayOptions(cpus=1), num_samples=1),
            DilatedRNN(h=12, input_size=-1, encoder_hidden_size=5, max_steps=1),
            RNN(
                h=12,
                input_size=-1,
                encoder_hidden_size=5,
                max_steps=1,
                stat_exog_list=["airline1"],
                futr_exog_list=["trend"],
                hist_exog_list=["y_[lag12]"],
            ),
            TCN(
                h=12,
                input_size=-1,
                encoder_hidden_size=5,
                max_steps=1,
                stat_exog_list=["airline1"],
                futr_exog_list=["trend"],
                hist_exog_list=["y_[lag12]"],
            ),
            AutoMLP(h=12, config=config, ray_options=RayOptions(cpus=1), num_samples=1),
            MLP(h=12, input_size=12, max_steps=1, scaler_type="robust"),
            NBEATSx(
                h=12,
                input_size=12,
                max_steps=1,
                stat_exog_list=["airline1"],
                futr_exog_list=["trend"],
                hist_exog_list=["y_[lag12]"],
            ),
            NHITS(h=12, input_size=12, max_steps=1, scaler_type="robust"),
            NHITS(h=12, input_size=12, loss=MQLoss(level=[80]), max_steps=1),
            TFT(h=12, input_size=24, max_steps=1, scaler_type="robust"),
            DLinear(h=12, input_size=24, max_steps=1),
            VanillaTransformer(h=12, input_size=12, max_steps=1, scaler_type=None),
            Informer(h=12, input_size=12, max_steps=1, scaler_type=None),
            Autoformer(h=12, input_size=12, max_steps=1, scaler_type=None),
            FEDformer(h=12, input_size=12, max_steps=1, scaler_type=None),
            PatchTST(h=12, input_size=24, max_steps=1, scaler_type=None),
            TimesNet(h=12, input_size=24, max_steps=1, scaler_type="standard"),
            StemGNN(h=12, input_size=12, n_series=2, max_steps=1, scaler_type="robust"),
            TSMixer(h=12, input_size=12, n_series=2, max_steps=1, scaler_type="robust"),
            TSMixerx(
                h=12, input_size=12, n_series=2, max_steps=1, scaler_type="robust"
            ),
            DeepAR(
                h=12,
                input_size=24,
                max_steps=1,
                stat_exog_list=["airline1"],
                futr_exog_list=["trend"],
            ),
        ],
        freq="M",
    )
    Y_hat_df_cv = fcst.cross_validation(
        df, static_df=static_df, test_size=test_size, n_windows=None
    )
    for col in ["ds", "cutoff"]:
        Y_hat_df_cv[col] = pd.to_datetime(Y_hat_df_cv[col].astype(str))
        Y_hat_df[col] = pd.to_datetime(Y_hat_df[col].astype(str))
    pd.testing.assert_frame_equal(
        Y_hat_df[Y_hat_df_cv.columns],
        Y_hat_df_cv,
        check_dtype=False,
        atol=1e-5,
    )


# test cv with series of different sizes
def test_cv_with_series_of_different_sizes():
    series = pd.DataFrame(
        {
            "unique_id": np.repeat([0, 1], [10, 15]),
            "ds": np.arange(25),
            "y": np.random.rand(25),
        }
    )
    nf = NeuralForecast(
        freq=1, models=[MLP(input_size=5, h=5, max_steps=0, enable_progress_bar=False)]
    )
    cv_df = nf.cross_validation(df=series, n_windows=3, step_size=5)
    expected = pd.DataFrame(
        {
            "unique_id": np.repeat([0, 1], [5, 10]),
            "ds": np.hstack([np.arange(5, 10), np.arange(15, 25)]),
            "cutoff": np.repeat([4, 14, 19], 5),
        }
    )
    expected = expected.merge(series, on=["unique_id", "ds"])
    pd.testing.assert_frame_equal(expected, cv_df.drop(columns="MLP"))

# test save and load
def test_save_load(setup_airplane_data):
    AirPassengersPanel_train, AirPassengersPanel_test = setup_airplane_data

    config = {
        "input_size": tune.choice([12, 24]),
        "hidden_size": 256,
        "max_steps": 1,
        "val_check_steps": 1,
        "step_size": 12,
    }

    config_drnn = {
        "input_size": tune.choice([-1]),
        "encoder_hidden_size": tune.choice([5, 10]),
        "max_steps": 1,
        "val_check_steps": 1,
    }

    fcst = NeuralForecast(
        models=[
            AutoRNN(h=12, config=config_drnn, ray_options=RayOptions(cpus=1), num_samples=2, refit_with_val=True),
            DilatedRNN(h=12, input_size=-1, encoder_hidden_size=5, max_steps=1),
            AutoMLP(h=12, config=config, ray_options=RayOptions(cpus=1), num_samples=2),
            NHITS(
                h=12,
                input_size=12,
                max_steps=1,
                futr_exog_list=["trend"],
                hist_exog_list=["y_[lag12]"],
                alias="Model1",
            ),
            StemGNN(h=12, input_size=12, n_series=2, max_steps=1, scaler_type="robust"),
        ],
        freq="M",
    )
    prediction_intervals = PredictionIntervals()
    fcst.fit(AirPassengersPanel_train, prediction_intervals=prediction_intervals)
    forecasts1 = fcst.predict(futr_df=AirPassengersPanel_test, level=[50])
    save_paths = ["./examples/debug_run/"]
    try:
        s3fs.S3FileSystem().ls("s3://nixtla-tmp")
        pyver = f"{sys.version_info.major}_{sys.version_info.minor}"
        sha = git.Repo(search_parent_directories=True).head.object.hexsha
        save_dir = f"{sys.platform}-{pyver}-{sha}"
        save_paths.append(f"s3://nixtla-tmp/neural/{save_dir}")
    except Exception as e:
        print(e)

    for path in save_paths:
        fcst.save(path=path, model_index=None, overwrite=True, save_dataset=True)
        # These paths include an s3:// bucket the test itself just wrote to, so
        # the remote-path gate is opted out of deliberately.
        fcst2 = NeuralForecast.load(path=path, trust_remote=True)
        forecasts2 = fcst2.predict(futr_df=AirPassengersPanel_test, level=[50])
        pd.testing.assert_frame_equal(forecasts1, forecasts2[forecasts1.columns])


# test save and load without dataset
def test_save_load_no_dataset(setup_airplane_data):
    AirPassengersPanel_train, AirPassengersPanel_test = setup_airplane_data

    try:
        shutil.rmtree("examples/debug_run")
    except:
        print("Directory does not exist")

    fcst = NeuralForecast(
        models=[DilatedRNN(h=12, input_size=-1, encoder_hidden_size=5, max_steps=1)],
        freq="M",
    )
    fcst.fit(AirPassengersPanel_train)
    forecasts1 = fcst.predict(futr_df=AirPassengersPanel_test)
    fcst.save(
        path="./examples/debug_run/", model_index=None, overwrite=True, save_dataset=False
    )
    fcst2 = NeuralForecast.load(path="./examples/debug_run/")
    forecasts2 = fcst2.predict(df=AirPassengersPanel_train, futr_df=AirPassengersPanel_test)
    np.testing.assert_allclose(forecasts1["DilatedRNN"], forecasts2["DilatedRNN"])


def test_save_load_with_callbacks(setup_airplane_data, tmp_path):
    """Saving a model with trainer callbacks should not break predict after reload.

    Custom callbacks are not YAML-serializable; without the fix this causes a
    ValueError when PyTorch Lightning's logger tries to log hparams during predict.
    """
    from pytorch_lightning.callbacks import Callback

    class _NonYamlCallback(Callback):
        # lambda attributes are not YAML-safe
        fn = lambda self: None  # noqa: E731

    AirPassengersPanel_train, _ = setup_airplane_data
    model = NHITS(
        h=12,
        input_size=24,
        max_steps=10,
        callbacks=[_NonYamlCallback()],
    )
    nf = NeuralForecast(models=[model], freq="M")
    nf.fit(AirPassengersPanel_train)
    nf.save(str(tmp_path))

    nf2 = NeuralForecast.load(str(tmp_path))
    # Should not raise a ValueError from YAML serialization
    preds = nf2.predict(df=AirPassengersPanel_train)
    assert preds is not None


def test_save_skips_nonzero_ddp_rank(monkeypatch, tmp_path):
    """Only rank 0 should write artifacts when DDP is initialized."""
    dist = pytest.importorskip("torch.distributed")
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 1)

    fcst = NeuralForecast(
        models=[DilatedRNN(h=12, input_size=-1, encoder_hidden_size=5, max_steps=1)],
        freq="M",
    )
    save_path = tmp_path / "ddp_rank_1_save"
    fcst.save(path=str(save_path), model_index=None, overwrite=True, save_dataset=False)

    assert not save_path.exists()


def test_save_runs_on_rank0_ddp(monkeypatch, tmp_path, setup_airplane_data):
    """Rank-0 DDP process must save all artifacts normally."""
    dist = pytest.importorskip("torch.distributed")

    AirPassengersPanel_train, _ = setup_airplane_data
    fcst = NeuralForecast(
        models=[DilatedRNN(h=12, input_size=-1, encoder_hidden_size=5, max_steps=1)],
        freq="M",
    )
    fcst.fit(AirPassengersPanel_train)

    save_path = tmp_path / "ddp_rank_0_save"
    with monkeypatch.context() as m:
        m.setattr(dist, "is_initialized", lambda: True)
        m.setattr(dist, "get_rank", lambda: 0)
        fcst.save(
            path=str(save_path), model_index=None, overwrite=False, save_dataset=False
        )

    assert save_path.exists()
    assert (save_path / "configuration.json").exists()
    assert list(save_path.glob("*.safetensors"))

# test `enable_checkpointing=True` should generate chkpt
def test_enable_checkpointing(setup_airplane_data):
    AirPassengersPanel_train, _ = setup_airplane_data

    try:
        shutil.rmtree("lightning_logs")
    except:
        print("Directory does not exist")

    fcst = NeuralForecast(
        models=[
            MLP(
                h=12,
                input_size=12,
                max_steps=10,
                val_check_steps=5,
                enable_checkpointing=True,
            ),
            RNN(
                h=12,
                input_size=-1,
                max_steps=10,
                val_check_steps=5,
                enable_checkpointing=True,
            ),
        ],
        freq="M",
    )
    fcst.fit(AirPassengersPanel_train)
    last_log = f"lightning_logs/{os.listdir('lightning_logs')[-1]}"
    no_chkpt_found = ~np.any(
        [file.endswith("checkpoints") for file in os.listdir(last_log)]
    )
    assert no_chkpt_found ==  False

# test `enable_checkpointing=False` should not generate chkpt
def test_no_checkpointing(setup_airplane_data):
    AirPassengersPanel_train, _ = setup_airplane_data

    try:
        shutil.rmtree("lightning_logs")
    except:
        print("Directory does not exist")

    fcst = NeuralForecast(
        models=[
            MLP(h=12, input_size=12, max_steps=10, val_check_steps=5),
            RNN(h=12, input_size=-1, max_steps=10, val_check_steps=5),
        ],
        freq="M",
    )
    fcst.fit(AirPassengersPanel_train)
    last_log = f"lightning_logs/{os.listdir('lightning_logs')[-1]}"
    no_chkpt_found = ~np.any(
        [file.endswith("checkpoints") for file in os.listdir(last_log)]
    )
    assert no_chkpt_found == True


# test validation scale BaseWindows
@pytest.mark.parametrize("scaler_type", ["robust", None])
def test_validation_scale_basewindows(setup_airplane_data, scaler_type):
    AirPassengersPanel_train, _ = setup_airplane_data

    models = [NHITS(h=12, input_size=24, max_steps=50, scaler_type=scaler_type)]
    nf = NeuralForecast(models=models, freq="M")
    nf.fit(AirPassengersPanel_train, val_size=12)
    valid_losses = nf.models[0].valid_trajectories
    assert valid_losses[-1][1] < 40, "Validation loss is too high"
    assert valid_losses[-1][1] > 10, "Validation loss is too low"


# test validation scale BaseRecurrent
def test_validation_scale_baserecurrent(setup_airplane_data):
    AirPassengersPanel_train, _ = setup_airplane_data
    nf = NeuralForecast(
        models=[
            LSTM(
                h=12,
                input_size=-1,
                loss=MAE(),
                scaler_type="robust",
                encoder_n_layers=2,
                encoder_hidden_size=128,
                context_size=10,
                decoder_hidden_size=128,
                decoder_layers=2,
                max_steps=50,
                val_check_steps=10,
            )
        ],
        freq="M",
    )
    nf.fit(AirPassengersPanel_train, val_size=12)
    valid_losses = nf.models[0].valid_trajectories
    assert valid_losses[-1][1] < 100, "Validation loss is too high"
    assert valid_losses[-1][1] > 30, "Validation loss is too low"


# Test order of variables does not affect validation loss
@pytest.mark.parametrize("scaler_type", ["robust", None])
def test_order_of_variables_no_effect_on_val_loss(setup_airplane_data, scaler_type):
    AirPassengersPanel_train, _ = setup_airplane_data
    AirPassengersPanel_train["zeros"] = 0
    AirPassengersPanel_train["large_number"] = 100000
    AirPassengersPanel_train["available_mask"] = 1
    AirPassengersPanel_train = AirPassengersPanel_train[
        ["unique_id", "ds", "zeros", "y", "available_mask", "large_number"]
    ]

    models = [NHITS(h=12, input_size=24, max_steps=50, scaler_type=scaler_type)]
    nf = NeuralForecast(models=models, freq="M")
    nf.fit(AirPassengersPanel_train, val_size=12)
    valid_losses = nf.models[0].valid_trajectories
    assert valid_losses[-1][1] < 40, "Validation loss is too high"
    assert valid_losses[-1][1] > 10, "Validation loss is too low"


def test_val_df_parameter_validation(setup_airplane_data):
    AirPassengersPanel_train, _ = setup_airplane_data
    nf = NeuralForecast(
        models=[NHITS(h=12, input_size=24, max_steps=1)], freq="M"
    )
    val_df = (
        AirPassengersPanel_train.groupby("unique_id", observed=True)
        .tail(12)
        .reset_index(drop=True)
    )
    with pytest.raises(ValueError, match="val_df and val_size cannot be set together"):
        nf.fit(AirPassengersPanel_train, val_size=12, val_df=val_df)


@pytest.mark.parametrize("with_mask", [False, True], ids=["no_mask", "masked_val"])
def test_val_df_equivalence_with_val_size(setup_airplane_data, with_mask):
    # Splitting off the last 12 rows per series as val_df and passing them
    # explicitly must produce the same valid_trajectories as using val_size=12
    # on the full training DataFrame (same combined dataset, same random seed).
    AirPassengersPanel_train, _ = setup_airplane_data
    val_size = 12

    df = AirPassengersPanel_train.copy()
    # position from the end of each series, 0 being the last row
    pos = df.groupby("unique_id", observed=True).cumcount(ascending=False)
    is_val = pos < val_size
    if with_mask:
        # mask every other validation point: masked points must be ignored by
        # the validation loss with both val_size and val_df, while the losses
        # stay non-trivial (masking all of them would make them 0)
        df["available_mask"] = np.where(is_val & (pos % 2 == 0), 0.0, 1.0)

    train_df = df[~is_val].reset_index(drop=True)
    val_df = df[is_val].reset_index(drop=True)

    model_kwargs = dict(h=12, input_size=24, max_steps=10, random_seed=42)

    nf_val_size = NeuralForecast(models=[NHITS(**model_kwargs)], freq="M")
    nf_val_size.fit(df, val_size=val_size)

    nf_val_df = NeuralForecast(models=[NHITS(**model_kwargs)], freq="M")
    nf_val_df.fit(train_df, val_df=val_df)

    losses_val_size = nf_val_size.models[0].valid_trajectories
    losses_val_df = nf_val_df.models[0].valid_trajectories

    np.testing.assert_allclose(losses_val_size, losses_val_df, atol=1e-4)


@pytest.mark.parametrize("backend", ["pandas", "polars"])
@pytest.mark.parametrize("ragged", [False, True])
def test_val_df_predict_insample(backend, ragged):
    df = AirPassengersPanel[["unique_id", "ds", "y"]]
    train = df.groupby("unique_id", observed=True).head(120)
    if ragged:
        train = train.drop(train[train.unique_id == "Airline2"].head(12).index)
    val = df.groupby("unique_id", observed=True).tail(24)
    expected = pd.concat([train, val]).sort_values(["unique_id", "ds"])
    # Validation rows need not arrive in series/time order.
    val = val.sample(frac=1, random_state=42)
    if backend == "polars":
        train, val = polars.from_pandas(train), polars.from_pandas(val)

    nf = NeuralForecast(
        models=[
            NHITS(
                h=12,
                input_size=24,
                max_steps=2,
                accelerator="cpu",
                enable_progress_bar=False,
                logger=False,
            )
        ],
        freq="ME" if backend == "pandas" else "1mo",
    )
    nf.fit(train, val_df=val)
    predictions = nf.predict_insample()
    np.testing.assert_array_equal(nf.ds, expected.ds.to_numpy())
    np.testing.assert_array_equal(
        nf.last_dates, expected.groupby("unique_id", observed=True).ds.max()
    )
    if backend == "polars":
        predictions = predictions.to_pandas()
    actuals = predictions[["unique_id", "ds", "y"]].drop_duplicates()
    pd.testing.assert_frame_equal(
        actuals.sort_values(["unique_id", "ds"]).reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
    )
    # cross_validation(df=None) also pairs self.ds with the stored dataset.
    cv = nf.cross_validation(df=None, n_windows=1, step_size=12)
    if backend == "polars":
        cv = cv.to_pandas()
    assert len(cv) == expected.unique_id.nunique() * 12


def _exog_panel(id_kind, n=30):
    # each series has its own level and its own exogenous value
    names = ["c", "a", "b"]
    ids = [3, 1, 2] if id_kind == "int" else names
    df = pd.DataFrame(
        {
            "unique_id": np.repeat(ids, n),
            "ds": np.tile(np.arange(n), 3),
            "y": np.repeat([0.0, 10.0, 20.0], n) + np.tile(np.arange(n), 3) / n,
            "x": np.repeat([0.0, 100.0, 200.0], n),
        }
    )
    if id_kind == "pandas_categorical":
        # the category order is not the lexical order
        df["unique_id"] = pd.Categorical(df["unique_id"], categories=names)
    return df


def _with_ids(df, kind):
    df = df.copy()
    if kind == "str":
        df["unique_id"] = df["unique_id"].astype(str)
    elif kind == "lexical_categorical":
        df["unique_id"] = df["unique_id"].astype(str).astype("category")
    return df.sample(frac=1, random_state=0)


_ID_KINDS = [
    ("str", "str"),
    ("int", "int"),
    ("str", "lexical_categorical"),
    ("pandas_categorical", "pandas_categorical"),
    ("pandas_categorical", "str"),
    ("pandas_categorical", "lexical_categorical"),
]


def _exog_mlp(**kwargs):
    return MLP(
        h=2,
        input_size=4,
        futr_exog_list=["x"],
        max_steps=1,
        accelerator="cpu",
        enable_progress_bar=False,
        logger=False,
        **kwargs,
    )


@pytest.mark.parametrize("df_kind, futr_kind", _ID_KINDS)
def test_futr_df_rows_follow_the_series_in_df(df_kind, futr_kind):
    df = _exog_panel(df_kind)
    nf = NeuralForecast(models=[_exog_mlp()], freq=1)
    nf.fit(df)
    expected = nf.make_future_dataframe()
    x_by_id = df.groupby("unique_id", observed=True)["x"].first()
    expected["x"] = expected["unique_id"].map(x_by_id).astype(float)
    futr_df = _with_ids(expected, futr_kind)

    expected_fcst = nf.predict(futr_df=expected)
    fcst = nf.predict(futr_df=futr_df)
    pd.testing.assert_frame_equal(fcst, expected_fcst)
    # with a new df the series come from that df
    fcst = nf.predict(df=df, futr_df=futr_df)
    pd.testing.assert_frame_equal(fcst, expected_fcst)


@pytest.mark.parametrize("futr_kind", ["str", "lexical_categorical"])
def test_simulate_futr_df_rows_follow_the_series_in_df(futr_kind):
    df = _exog_panel("pandas_categorical")
    nf = NeuralForecast(models=[_exog_mlp(loss=DistributionLoss("Normal"))], freq=1)
    nf.fit(df)
    expected = nf.make_future_dataframe()
    x_by_id = df.groupby("unique_id", observed=True)["x"].first()
    expected["x"] = expected["unique_id"].map(x_by_id).astype(float)

    expected_paths = nf.simulate(futr_df=expected, n_paths=3, seed=0)
    paths = nf.simulate(futr_df=_with_ids(expected, futr_kind), n_paths=3, seed=0)
    pd.testing.assert_frame_equal(paths, expected_paths)


@pytest.mark.parametrize(
    "df_kind, val_kind", _ID_KINDS + [("polars_categorical", "polars_str")]
)
def test_val_df_rows_follow_the_series_in_df(df_kind, val_kind):
    full = _exog_panel(df_kind)
    train = full.groupby("unique_id", observed=True).head(24)
    val = _with_ids(full.groupby("unique_id", observed=True).tail(6), val_kind)
    if df_kind == "polars_categorical":
        full, train = (
            polars.from_pandas(d).with_columns(
                polars.col("unique_id").cast(polars.Categorical)
            )
            for d in (full, train)
        )
        val = polars.from_pandas(val)
    nf = NeuralForecast(models=[_exog_mlp()], freq=1)
    nf.fit(train, val_df=val)

    expected, uids, last_dates, ds = TimeSeriesDataset.from_df(full)
    torch.testing.assert_close(nf.dataset.temporal, expected.temporal)
    np.testing.assert_array_equal(nf.ds, ds)
    np.testing.assert_array_equal(nf.last_dates, last_dates)


@pytest.mark.parametrize(
    "replace, message",
    [
        ({"b": "d"}, r"Missing rows for the series: \['b'\]"),
        ({"b": "a"}, r"Missing rows for the series: \['b'\]"),
        ({}, r"Found rows for unknown series: \['d'\]"),
    ],
    ids=["renamed", "dropped", "extra"],
)
def test_val_df_must_have_the_series_of_df(replace, message):
    full = _exog_panel("str")
    train = full.groupby("unique_id").head(24)
    val = full.groupby("unique_id").tail(6)
    val = val.assign(unique_id=val["unique_id"].replace(replace))
    if not replace:
        val = pd.concat([val, val[val["unique_id"] == "a"].assign(unique_id="d")])
    nf = NeuralForecast(models=[_exog_mlp()], freq=1)
    with pytest.raises(ValueError, match=message):
        nf.fit(train, val_df=val)


# drop_last_loader only drops training batches: with fewer series than
# valid_batch_size, validation must still run
@pytest.mark.parametrize("model_cls, kwargs", [(MLP, {}), (TSMixer, {"n_series": 3})])
@pytest.mark.parametrize(
    "loader_kwargs",
    [
        {"drop_last_loader": True},
        {"dataloader_kwargs": {"drop_last": True}},
    ],
)
def test_drop_last_loader_keeps_validation(model_cls, kwargs, loader_kwargs):
    df = AirPassengersPanel[["unique_id", "ds", "y"]]
    df = pd.concat(
        [df, df[df["unique_id"] == "Airline1"].assign(unique_id="Airline3")]
    )
    model = model_cls(
        h=12,
        input_size=24,
        max_steps=4,
        val_check_steps=2,
        batch_size=2,
        valid_batch_size=4,
        **loader_kwargs,
        **kwargs,
    )
    nf = NeuralForecast(models=[model], freq="ME")
    nf.fit(df, val_size=12)
    assert nf.models[0].valid_trajectories


@pytest.mark.parametrize("explicit", [True, False])
def test_fit_accepts_loader_args_in_dataloader_kwargs(explicit):
    # Keys that are also named datamodule arguments must not be passed twice.
    recorded = {}
    real_datamodule = _base_model.TimeSeriesDataModule

    class _RecordingDataModule(real_datamodule):
        def __init__(self, *args, **kwargs):
            recorded["drop_last"] = kwargs.get("drop_last")
            recorded["shuffle_train"] = kwargs.get("shuffle_train")
            super().__init__(*args, **kwargs)

    df = AirPassengersPanel[["unique_id", "ds", "y"]]
    loader_kwargs = {"drop_last": explicit, "shuffle": explicit, "pin_memory": False}
    model = MLP(
        h=12,
        input_size=24,
        max_steps=2,
        val_check_steps=1,
        # AirPassengersPanel has 2 series: a larger batch with drop_last=True would
        # drop the only training batch.
        batch_size=1,
        drop_last_loader=not explicit,
        dataloader_kwargs=dict(loader_kwargs),
        enable_progress_bar=False,
        logger=False,
    )
    nf = NeuralForecast(models=[model], freq="ME")
    with patch.object(_base_model, "TimeSeriesDataModule", _RecordingDataModule):
        nf.fit(df, val_size=12)

    # `NeuralForecast` fits a copy, so assert on the fitted model, not on `model`.
    assert nf.models[0].dataloader_kwargs == loader_kwargs
    assert nf.models[0].valid_trajectories
    # and pin the direction of the override on the loader the model actually built
    assert recorded == {"drop_last": explicit, "shuffle_train": explicit}


@pytest.mark.parametrize("model,expected_error", [
    (NHITS(h=12, input_size=24, max_steps=50, hist_exog_list=["not_included"], scaler_type="robust"),
     "historical exogenous variables not found in input dataset"),
    (NHITS(h=12, input_size=24, max_steps=50, futr_exog_list=["not_included"], scaler_type="robust"),
     "future exogenous variables not found in input dataset"),
    (NHITS(h=12, input_size=24, max_steps=50, stat_exog_list=["not_included"], scaler_type="robust"),
     "static exogenous variables not found in input dataset"),
    (LSTM(h=12, input_size=24, max_steps=50, hist_exog_list=["not_included"], scaler_type="robust"),
     "historical exogenous variables not found in input dataset"),
    (LSTM(h=12, input_size=24, max_steps=50, futr_exog_list=["not_included"], scaler_type="robust"),
     "future exogenous variables not found in input dataset"),
    (LSTM(h=12, input_size=24, max_steps=50, stat_exog_list=["not_included"], scaler_type="robust"),
     "static exogenous variables not found in input dataset"),
])
def test_neural_forecast_missing_variables(setup_airplane_data, model, expected_error):
    """Test that fit fails appropriately when variables are not in dataframe."""
    AirPassengersPanel_train, _ = setup_airplane_data

    nf = NeuralForecast(models=[model], freq="M")
    with pytest.raises(Exception) as exc_info:
        nf.fit(AirPassengersPanel_train)
    assert expected_error in str(exc_info.value)


def test_neural_forecast_unused_variables(setup_airplane_data):
    """Test that passing unused variables in dataframe does not affect forecasts."""
    AirPassengersPanel_train, _ = setup_airplane_data
    AirPassengersPanel_train['zeros'] = 0
    AirPassengersPanel_train['large_number'] = 100000
    AirPassengersPanel_train['available_mask'] = 1
    AirPassengersPanel_train = AirPassengersPanel_train[['unique_id','ds','zeros','y','available_mask','large_number']]

    models = [
        NHITS(
            h=12, input_size=24, max_steps=5, hist_exog_list=["zeros"], scaler_type="robust"
        )
    ]
    nf = NeuralForecast(models=models, freq="M")
    nf.fit(AirPassengersPanel_train)

    # Test that including unused variables doesn't change predictions
    Y_hat1 = nf.predict(
        df=AirPassengersPanel_train[["unique_id", "ds", "y", "zeros", "large_number"]]
    )
    Y_hat2 = nf.predict(df=AirPassengersPanel_train[["unique_id", "ds", "y", "zeros"]])

    pd.testing.assert_frame_equal(
        Y_hat1,
        Y_hat2,
        check_dtype=False,
    )

    models = [
        LSTM(
            h=12, input_size=24, max_steps=5, hist_exog_list=["zeros"], scaler_type="robust"
        )
    ]
    nf = NeuralForecast(models=models, freq="M")
    nf.fit(AirPassengersPanel_train)

    Y_hat1 = nf.predict(
        df=AirPassengersPanel_train[["unique_id", "ds", "y", "zeros", "large_number"]]
    )
    Y_hat2 = nf.predict(df=AirPassengersPanel_train[["unique_id", "ds", "y", "zeros"]])

    pd.testing.assert_frame_equal(
        Y_hat1,
        Y_hat2,
        check_dtype=False,
    )


def test_neural_forecast_pandas_polars_compatibility(setup_airplane_data, setup_airplane_data_polars):
    """Test that NeuralForecast produces identical results with Pandas and Polars dataframes."""
    AirPassengersPanel_train, _ = setup_airplane_data
    AirPassengers_pl, AirPassengersStatic_pl = setup_airplane_data_polars

    AirPassengersStatic = pd.DataFrame(
        {
            "unique_id": ["Airline1", "Airline2"],
            "airline1": [0, 1],
            "airline2": [1, 0],
        }
    )

    models = [LSTM(h=12, input_size=24, max_steps=5, scaler_type="robust")]

    # Test with Pandas
    nf_pandas = NeuralForecast(models=models, freq="M")
    nf_pandas.fit(AirPassengersPanel_train, static_df=AirPassengersStatic)
    insample_preds = nf_pandas.predict_insample()
    preds = nf_pandas.predict()
    cv_res = nf_pandas.cross_validation(df=AirPassengersPanel_train, static_df=AirPassengersStatic)

    # Test with Polars
    nf_polars = NeuralForecast(models=models, freq="1mo")
    nf_polars.fit(
        AirPassengers_pl,
        static_df=AirPassengersStatic_pl,
        id_col="uid",
        time_col="time",
        target_col="target",
    )
    insample_preds_pl = nf_polars.predict_insample()
    preds_pl = nf_polars.predict()
    cv_res_pl = nf_polars.cross_validation(
        df=AirPassengers_pl,
        static_df=AirPassengersStatic_pl,
        id_col="uid",
        time_col="time",
        target_col="target",
    )

    # Assert that results are identical between Pandas and Polars
    assert_equal_dfs(preds, preds_pl)
    assert_equal_dfs(insample_preds, insample_preds_pl)
    assert_equal_dfs(cv_res, cv_res_pl)


def test_predict_with_full_static_df_on_a_subset_of_series():
    # Extra series in static_df must not shift the static rows of the others.
    model = MLP(
        h=12,
        input_size=24,
        stat_exog_list=["airline1"],
        max_steps=2,
        enable_progress_bar=False,
        logger=False,
    )
    nf = NeuralForecast(models=[model], freq="ME")
    nf.fit(df=AirPassengersPanel, static_df=AirPassengersStatic)
    subset = AirPassengersPanel[AirPassengersPanel["unique_id"] == "Airline2"]

    with_all_rows = nf.predict(df=subset, static_df=AirPassengersStatic)
    with_own_row = nf.predict(
        df=subset,
        static_df=AirPassengersStatic[AirPassengersStatic["unique_id"] == "Airline2"],
    )

    pd.testing.assert_frame_equal(with_all_rows, with_own_row)


def test_predict_insample_step_size_polars(setup_airplane_data_polars):
    """Test predict_insample with different step_size values using Polars dataframes."""
    AirPassengers_pl, _ = setup_airplane_data_polars

    h = 12
    train_end = AirPassengers_pl["time"].max()
    sizes = AirPassengers_pl["uid"].value_counts().to_numpy()

    for step_size, test_size in [(7, 0), (9, 0), (7, 5), (9, 5)]:
        models = [NHITS(h=h, input_size=12, max_steps=1)]
        nf = NeuralForecast(models=models, freq="1mo")
        nf.fit(
            AirPassengers_pl,
            id_col="uid",
            time_col="time",
            target_col="target",
        )
        # Note: only apply set_test_size() upon nf.fit(), otherwise it would have set the test_size = 0
        nf.models[0].set_test_size(test_size)

        forecasts = nf.predict_insample(step_size=step_size)
        n_expected_cutoffs = (sizes[0][1] - test_size - nf.h + step_size) // step_size

        # Compare cutoff values
        last_cutoff = (
            train_end - test_size * pd.offsets.MonthEnd() - h * pd.offsets.MonthEnd()
        )
        expected_cutoffs = np.flip(
            np.array(
                [
                    last_cutoff - step_size * i * pd.offsets.MonthEnd()
                    for i in range(n_expected_cutoffs)
                ]
            )
        )
        pl_cutoffs = (
            forecasts.filter(polars.col("uid") == nf.uids[1])
            .select("cutoff")
            .unique(maintain_order=True)
        )
        actual_cutoffs = np.sort(
            np.array([pd.Timestamp(x["cutoff"]) for x in pl_cutoffs.rows(named=True)])
        )
        np.testing.assert_array_equal(
            expected_cutoffs,
            actual_cutoffs,
            err_msg=f"{step_size=},{expected_cutoffs=},{actual_cutoffs=}",
        )

        # Check forecast-points count per series
        cutoffs_by_series = forecasts.group_by(["uid", "cutoff"]).len()
        polars.testing.assert_frame_equal(
            cutoffs_by_series.filter(polars.col("uid") == "Airline1").select(
                ["cutoff", "len"]
            ),
            cutoffs_by_series.filter(polars.col("uid") == "Airline2").select(
                ["cutoff", "len"]
            ),
            check_row_order=False,
        )


# Test if any of the inputs contains NaNs with available_mask = 1, fit shall raise error
# input type is pandas.DataFrame
# available_mask is explicitly given
def test_masks_pandas():
    n_static_features = 2
    n_temporal_features = 4
    temporal_df, static_df = generate_series(
        n_series=4,
        min_length=50,
        max_length=50,
        n_static_features=n_static_features,
        n_temporal_features=n_temporal_features,
        equal_ends=False,
    )
    temporal_df["available_mask"] = 1
    temporal_df.loc[10:20, "available_mask"] = 0
    models = [NHITS(h=12, input_size=24, max_steps=20)]
    nf = NeuralForecast(models=models, freq="D")

    # test case 1: target has NaN values
    test_df1 = temporal_df.copy()
    test_df1.loc[5:7, "y"] = np.nan

    with pytest.raises(ValueError) as exc_info:
        nf.fit(test_df1)
    assert "Found missing values in ['y']" in str(exc_info.value)

    # test case 2: exogenous has NaN values that are correctly flagged with exception
    test_df2 = temporal_df.copy()
    # temporal_0 won't raise ValueError as available_mask = 0
    test_df2.loc[15:18, "temporal_0"] = np.nan
    test_df2.loc[5, "temporal_1"] = np.nan
    test_df2.loc[25, "temporal_2"] = np.nan

    with pytest.raises(ValueError) as exc_info:
        nf.fit(test_df2),
    assert "Found missing values in ['temporal_1', 'temporal_2']" in str(exc_info.value)

    # test case 3: static column has NaN values
    test_df3 = static_df.copy()
    test_df3.loc[3, "static_1"] = np.nan
    with pytest.raises(ValueError) as exc_info:
        nf.fit(temporal_df, static_df=test_df3),
    assert "Found missing values in ['static_1']" in str(exc_info.value)

# Test if any of the inputs contains NaNs with available_mask = 1, fit shall raise error
# input type is polars.Dataframe
# Note that available_mask is not explicitly provided for this test
def test_polars_nans_with_masks():
    pl_df = polars.DataFrame(
        {
            "unique_id": [1] * 50,
            "y": list(range(50)),
            "temporal_0": list(range(100, 150)),
            "temporal_1": list(range(200, 250)),
            "ds": polars.date_range(
                start=date(2022, 1, 1), end=date(2022, 2, 19), interval="1d", eager=True
            ),
        }
    )

    pl_static_df = polars.DataFrame(
        {
            "unique_id": [1],
            "static_0": [1.2],
            "static_1": [10.9],
        }
    )

    models = [NHITS(h=12, input_size=24, max_steps=20)]
    nf = NeuralForecast(models=models, freq="1d")

    # test case 1: target has NaN values
    test_pl_df1 = pl_df.clone()
    test_pl_df1[3, "y"] = np.nan
    test_pl_df1[4, "y"] = None
    with pytest.raises(ValueError) as exc_info:
        nf.fit(test_pl_df1)
    assert "Found missing values in ['y']" in str(exc_info.value)

    # test case 2: exogenous has NaN values that are correctly flagged with exception
    test_pl_df2 = pl_df.clone()
    test_pl_df2[15, "temporal_0"] = np.nan
    test_pl_df2[5, "temporal_1"] = np.nan
    with pytest.raises(ValueError) as exc_info:
        nf.fit(test_pl_df2),

    assert "Found missing values in ['temporal_0', 'temporal_1']" in str(exc_info.value)


    # test case 3: static column has NaN values
    test_pl_df3 = pl_static_df.clone()
    test_pl_df3[0, "static_1"] = np.nan
    with pytest.raises(ValueError) as exc_info:
        nf.fit(pl_df, static_df=test_pl_df3),
    assert "Found missing values in ['static_1']" in str(exc_info.value)

# test customized optimizer behavior such that the user defined optimizer result should differ from default
# tests consider models implemented using different base classes such as BaseWindows, BaseRecurrent, BaseMultivariate
@pytest.mark.parametrize("model", [NHITS])
def test_customized_behavior(setup_airplane_data, model):
    AirPassengersPanel_train, _ = setup_airplane_data
    # default optimizer is based on Adam
    params = {"h": 12, "input_size": 24, "max_steps": 1}

    models = [model(**params)]
    nf = NeuralForecast(models=models, freq="M")
    nf.fit(AirPassengersPanel_train)
    default_optimizer_predict = nf.predict()
    mean = default_optimizer_predict.loc[:, model.__name__].mean()

    # using a customized optimizer
    params.update(
        {
            "optimizer": torch.optim.Adadelta,
            "optimizer_kwargs": {"rho": 0.45},
        }
    )
    models2 = [model(**params)]
    nf2 = NeuralForecast(models=models2, freq="M")
    nf2.fit(AirPassengersPanel_train)
    customized_optimizer_predict = nf2.predict()
    mean2 = customized_optimizer_predict.loc[:, model.__name__].mean()
    assert mean2 != mean


@pytest.mark.parametrize("model", [NHITS])
def test_neural_forecast_invalid_optimizer(model):
    """Test that invalid optimizers raise appropriate exceptions for different model types."""

    # Test that if the user-defined optimizer is not a subclass of torch.optim.Optimizer,
    # it fails with exception. Tests cover different types of base classes such as
    # BaseWindows, BaseRecurrent, BaseMultivariate

    # Test BaseWindows model (NHITS)
    with pytest.raises(Exception) as exc_info:
        model(h=12, input_size=24, max_steps=10, optimizer=torch.nn.Module)
    assert "optimizer is not a valid subclass of torch.optim.Optimizer" in str(exc_info.value)


@pytest.mark.parametrize("model", [NHITS])
def test_neural_forecast_optimizer_lr_warning(setup_airplane_data, model):
    """Test that passing 'lr' parameter in optimizer_kwargs produces expected warnings."""
    AirPassengersPanel_train, _ = setup_airplane_data

    # Test that if we pass "lr" parameter, we expect warning and it ignores the passed in 'lr' parameter
    # Tests consider models implemented using different base classes such as BaseWindows, BaseRecurrent, BaseMultivariate

    params = {
    "h": 12,
        "input_size": 24,
        "max_steps": 1,
        "optimizer": torch.optim.Adadelta,
        "optimizer_kwargs": {"lr": 0.8, "rho": 0.45},
    }

    models = [model(**params)]
    nf = NeuralForecast(models=models, freq="M")

    with warnings.catch_warnings(record=True) as issued_warnings:
        warnings.simplefilter("always", UserWarning)
        nf.fit(AirPassengersPanel_train)
        assert any(
            "ignoring learning rate passed in optimizer_kwargs, using the model's learning rate"
            in str(w.message)
            for w in issued_warnings
        ), f"Expected learning rate warning not found for {model.__name__}"


# test that if we pass "optimizer_kwargs" but not "optimizer", we expect a warning
# tests consider models implemented using different base classes such as BaseWindows, BaseRecurrent, BaseMultivariate
@pytest.mark.parametrize("model", [NHITS])
def test_neuralforecast_optimizer_kwargs(setup_airplane_data, model):
    AirPassengersPanel_train, _ = setup_airplane_data
    params = {
        "h": 12,
        "input_size": 24,
            "max_steps": 1,
            "optimizer_kwargs": {"lr": 0.8, "rho": 0.45},
        }

    models = [model(**params)]
    nf = NeuralForecast(models=models, freq="M")
    with warnings.catch_warnings(record=True) as issued_warnings:
        warnings.simplefilter("always", UserWarning)
        nf.fit(AirPassengersPanel_train)
        assert any(
            "ignoring optimizer_kwargs as the optimizer is not specified"
            in str(w.message)
            for w in issued_warnings
        )


def test_default_optimizer_is_fused_adam():
    optimizer = NHITS(h=12, input_size=24).configure_optimizers()["optimizer"]
    assert isinstance(optimizer, torch.optim.Adam)
    assert optimizer.defaults["fused"] is True


def test_default_optimizer_allows_clipping_under_mixed_precision(setup_airplane_data):
    # Lightning rejects gradient clipping with fused Adam under mixed precision.
    AirPassengersPanel_train, _ = setup_airplane_data
    model = NHITS(
        h=12,
        input_size=24,
        max_steps=2,
        accelerator="cpu",
        precision="bf16-mixed",
        gradient_clip_val=1.0,
    )
    nf = NeuralForecast(models=[model], freq="M")
    nf.fit(AirPassengersPanel_train)
    assert len(nf.models[0].train_trajectories) == 2


@pytest.mark.parametrize("model", [NHITS])
def test_neuralforecast_customized_lr_scheduler(setup_airplane_data, model):
    """Test customized lr_scheduler behavior to ensure user-defined lr_scheduler results differ from default."""
    AirPassengersPanel_train, _ = setup_airplane_data

    # Test customized lr_scheduler behavior such that the user defined lr_scheduler result should differ from default
    # Tests consider models implemented using different base classes such as BaseWindows, BaseRecurrent, BaseMultivariate

    params = {"h": 12, "input_size": 24, "max_steps": 1}

    # Test with default lr_scheduler
    models = [model(**params)]
    nf = NeuralForecast(models=models, freq="M")
    nf.fit(AirPassengersPanel_train)
    default_optimizer_predict = nf.predict()
    mean = default_optimizer_predict.loc[:, model.__name__].mean()

    # Test with customized lr_scheduler (default is StepLR, using ConstantLR instead)
    params.update(
        {
            "lr_scheduler": torch.optim.lr_scheduler.ConstantLR,
            "lr_scheduler_kwargs": {"factor": 0.78},
        }
    )
    models2 = [model(**params)]
    nf2 = NeuralForecast(models=models2, freq="M")
    nf2.fit(AirPassengersPanel_train)
    customized_optimizer_predict = nf2.predict()
    mean2 = customized_optimizer_predict.loc[:, model.__name__].mean()

    # Assert that customized lr_scheduler produces different results
    assert mean2 != mean, f"Customized lr_scheduler should produce different results for {model.__name__}"

@pytest.mark.parametrize("model", [NHITS])
def test_neuralforecast_invalid_lr_scheduler(model):
    """Test that invalid lr_schedulers raise appropriate exceptions for different model types."""

    # Test that if the user-defined lr_scheduler is not a subclass of torch.optim.lr_scheduler,
    # it fails with exception. Tests cover different types of base classes such as
    # BaseWindows, BaseRecurrent, BaseMultivariate

    # Test BaseWindows model (NHITS)
    with pytest.raises(Exception) as exc_info:
        model(h=12, input_size=24, max_steps=10, lr_scheduler=torch.nn.Module)
    assert "lr_scheduler is not a valid subclass of torch.optim.lr_scheduler.LRScheduler" in str(exc_info.value)

@pytest.mark.parametrize("model", [NHITS])
def test_neuralforecast_lr_scheduler_optimizer_warning(setup_airplane_data, model):
    """Test that passing 'optimizer' parameter in lr_scheduler_kwargs produces expected warnings."""
    AirPassengersPanel_train, _ = setup_airplane_data

    # Test that if we pass in "optimizer" parameter in lr_scheduler_kwargs, we expect warning and it ignores them
    # Tests consider models implemented using different base classes such as BaseWindows, BaseRecurrent, BaseMultivariate

    params = {
        "h": 12,
        "input_size": 24,
        "max_steps": 1,
        "lr_scheduler": torch.optim.lr_scheduler.ConstantLR,
        "lr_scheduler_kwargs": {"optimizer": torch.optim.Adadelta, "factor": 0.22},
    }

    models = [model(**params)]
    nf = NeuralForecast(models=models, freq="M")

    with warnings.catch_warnings(record=True) as issued_warnings:
        warnings.simplefilter("always", UserWarning)
        nf.fit(AirPassengersPanel_train)
        assert any(
            "ignoring optimizer passed in lr_scheduler_kwargs, using the model's optimizer"
            in str(w.message)
            for w in issued_warnings
        ), f"Expected optimizer warning not found for {model.__name__}"


@pytest.mark.parametrize("model", [NHITS])
def test_neuralforecast_lr_scheduler_kwargs_warning(setup_airplane_data, model):
    """Test that passing lr_scheduler_kwargs without lr_scheduler produces expected warnings."""
    AirPassengersPanel_train, _ = setup_airplane_data

    # Test that if we pass in "lr_scheduler_kwargs" but not "lr_scheduler", we expect a warning
    # Tests consider models implemented using different base classes such as BaseWindows, BaseRecurrent, BaseMultivariate
    params = {
        "h": 12,
        "input_size": 24,
        "max_steps": 1,
        "lr_scheduler_kwargs": {"optimizer": torch.optim.Adadelta, "factor": 0.22},
    }

    models = [model(**params)]
    nf = NeuralForecast(models=models, freq="M")

    with warnings.catch_warnings(record=True) as issued_warnings:
        warnings.simplefilter("always", UserWarning)
        nf.fit(AirPassengersPanel_train)
        assert any(
            "ignoring lr_scheduler_kwargs as the lr_scheduler is not specified"
            in str(w.message)
            for w in issued_warnings
        ), f"Expected lr_scheduler_kwargs warning not found for {model.__name__}"


@pytest.mark.parametrize("model", [NHITS])
def test_neuralforecast_conformal_prediction(setup_airplane_data, setup_airplane_data_polars, model):
    """Test conformal prediction, method=conformal_distribution."""
    AirPassengersPanel_train, AirPassengersPanel_test = setup_airplane_data
    AirPassengers_pl, AirPassengersStatic_pl = setup_airplane_data_polars

    prediction_intervals = PredictionIntervals()


    params = {"h": 12, "input_size": 24, "max_steps": 1}
    models = [model(**params)]


    nf = NeuralForecast(models=models, freq="M")
    nf.fit(AirPassengersPanel_train, prediction_intervals=prediction_intervals)
    preds = nf.predict(futr_df=AirPassengersPanel_test, level=[90])

    assert "unique_id" in preds.columns
    assert "ds" in preds.columns
    assert any(col.startswith(model.__name__) for col in preds.columns)

    # test conformal prediction works for polar dataframe
    nf = NeuralForecast(models=models, freq="1mo")
    nf.fit(
        AirPassengers_pl,
        prediction_intervals=prediction_intervals,
        time_col="time",
        id_col="uid",
        target_col="target",
    )
    preds = nf.predict(level=[90])
    assert "uid" in preds.columns
    assert any(col.startswith(model.__name__) for col in preds.columns)

@pytest.mark.parametrize("backend", ["optuna", "ray"])
@pytest.mark.parametrize("use_init_models", [False, True])
def test_auto_model_prediction_intervals_runs_search_once(
    setup_airplane_data, monkeypatch, backend, use_init_models
):
    """Auto model with prediction_intervals must not re-run the hyperparameter search
    after `_conformity_scores` already ran it. With `use_init_models=True`,
    `_reset_models` swaps in fresh clones, so the captured search results must be
    restored onto them or the search runs twice."""
    from neuralforecast.common._base_auto import BaseAuto

    AirPassengersPanel_train, _ = setup_airplane_data

    if backend == "optuna":
        def config(trial):
            return {
                "input_size": trial.suggest_categorical("input_size", [12]),
                "max_steps": 1,
                "val_check_steps": 1,
                "hidden_size": trial.suggest_categorical("hidden_size", [8, 16]),
            }

        tune_method = "_optuna_tune_model"
        auto_kwargs = dict(
            config=config,
            search_alg=optuna.samplers.TPESampler(seed=0),
        )
    else:
        config = {
            "input_size": tune.choice([12]),
            "max_steps": 1,
            "val_check_steps": 1,
            "hidden_size": tune.choice([8, 16]),
        }
        tune_method = "_tune_model"
        auto_kwargs = dict(config=config, ray_options=RayOptions(cpus=1))

    call_count = {"n": 0}
    original = getattr(BaseAuto, tune_method)

    def counting(self, *args, **kwargs):
        call_count["n"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(BaseAuto, tune_method, counting)

    nf = NeuralForecast(
        models=[AutoMLP(h=12, num_samples=2, backend=backend, **auto_kwargs)],
        freq="M",
    )
    nf.fit(
        AirPassengersPanel_train,
        prediction_intervals=PredictionIntervals(n_windows=2),
        use_init_models=use_init_models,
    )

    assert call_count["n"] == 1, (
        f"{backend} hyperparameter search ran {call_count['n']} times with "
        f"use_init_models={use_init_models}, expected 1 (issue #1232; search results "
        "must survive _reset_models)"
    )


def test_neuralforecast_cross_validation_conformal_prediction(setup_airplane_data):
    """Test cross validation can support conformal prediction with proper refit parameter."""
    AirPassengersPanel_train, _ = setup_airplane_data

    # Test cross validation can support conformal prediction
    prediction_intervals = PredictionIntervals()

    # Test that refit=False with conformal predictions raises an error
    nf = NeuralForecast(models=[NHITS(h=12, input_size=24, max_steps=1)], freq="M")
    with pytest.raises(Exception) as exc_info:
        nf.cross_validation(
            AirPassengersPanel_train,
            prediction_intervals=prediction_intervals,
            level=[30, 70]
        )
    assert "Passing prediction_intervals is only supported with refit=True." in str(exc_info.value)

    # Test that refit=True produces conformal predictions outputs
    cv2 = nf.cross_validation(
        AirPassengersPanel_train,
        prediction_intervals=prediction_intervals,
        refit=True,
        level=[30, 70],
    )
    assert all([col in cv2.columns for col in ["NHITS-lo-30", "NHITS-hi-30"]]), \
        "Expected conformal prediction columns not found in cross validation results"

@pytest.mark.parametrize("model", [NHITS])
def test_neuralforecast_quantile_level_prediction(setup_airplane_data, model):
    """Test quantile and level argument in predict for different models and errors."""
    AirPassengersPanel_train, AirPassengersPanel_test = setup_airplane_data

    prediction_intervals = PredictionIntervals(method="conformal_error")

    # Create a simple model with MAE loss and no scaler to avoid MPS compatibility issues
    params = {"h": 12, "input_size": 24, "max_steps": 1, "loss": MAE(), "scaler_type": None}

    model = model(**params)
    nf = NeuralForecast(models=[model], freq="M")
    nf.fit(AirPassengersPanel_train, prediction_intervals=prediction_intervals)

    # Test default prediction
    preds = nf.predict(futr_df=AirPassengersPanel_test)
    assert "unique_id" in preds.columns
    assert "ds" in preds.columns
    assert any(col.startswith(str(model)) for col in preds.columns)

    # Test quantile prediction (with conformal prediction)
    preds_quantile = nf.predict(futr_df=AirPassengersPanel_test, quantiles=[0.2, 0.3])
    assert "unique_id" in preds_quantile.columns
    assert "ds" in preds_quantile.columns
    # Should have quantile columns for conformal predictions
    quantile_cols = [col for col in preds_quantile.columns if "-ql0.2" in col or "-ql0.3" in col]
    assert len(quantile_cols) > 0

    # Test level prediction (with conformal prediction)
    preds_level = nf.predict(futr_df=AirPassengersPanel_test, level=[80, 90])
    assert "unique_id" in preds_level.columns
    assert "ds" in preds_level.columns
    # Should have level columns for conformal predictions
    level_cols = [col for col in preds_level.columns if "-lo-" in col or "-hi-" in col]
    assert len(level_cols) > 0


LEVEL_LOSSES = {
    "normal": lambda: DistributionLoss("Normal"),
    "gmm": lambda: GMM(n_components=2),
    "iqloss": lambda: IQLoss(),
}


@pytest.mark.parametrize("loss", list(LEVEL_LOSSES), ids=list(LEVEL_LOSSES))
@pytest.mark.parametrize(
    "level,expected",
    [
        ([80, 90], ["lo-90", "lo-80", "hi-80", "hi-90"]),
        ([95.0], ["lo-95", "hi-95"]),
        ([80, 80.0], ["lo-80", "hi-80"]),
        ([97.5], ["lo-97.5", "hi-97.5"]),
        ([80.5, 80.2], ["lo-80.5", "lo-80.2", "hi-80.2", "hi-80.5"]),
        ([99.9], ["lo-99.9", "hi-99.9"]),
        ([np.float32(95)], ["lo-95", "hi-95"]),
        ([np.float32(99.9)], ["lo-99.9", "hi-99.9"]),
    ],
)
def test_predict_level_column_names(setup_airplane_data, loss, level, expected):
    """Column names keep the requested level, including non-integer levels."""
    AirPassengersPanel_train, _ = setup_airplane_data
    model = NHITS(h=12, input_size=24, max_steps=1, loss=LEVEL_LOSSES[loss]())
    nf = NeuralForecast(models=[model], freq="ME")
    nf.fit(AirPassengersPanel_train[["unique_id", "ds", "y"]])

    preds = nf.predict(level=level)

    interval_cols = [c for c in preds.columns if "-lo-" in c or "-hi-" in c]
    assert interval_cols == [f"NHITS-{name}" for name in expected]


@pytest.mark.parametrize(
    "request_kwargs, interval_cols",
    [
        ({"level": [80.5]}, ["MLP-lo-80.5", "MLP-hi-80.5"]),
        ({"quantiles": [0.9, 0.1, 0.1]}, ["MLP_ql0.1", "MLP_ql0.9"]),
    ],
)
def test_cross_validation_requested_quantiles(
    setup_airplane_data, request_kwargs, interval_cols
):
    train_df, _ = setup_airplane_data
    df = train_df[["unique_id", "ds", "y"]]
    model = MLP(
        h=4,
        input_size=8,
        hidden_size=8,
        max_steps=1,
        loss=DistributionLoss("Normal", return_params=True),
    )
    expected = ["MLP", *interval_cols, "MLP-loc", "MLP-scale"]
    for refit in (True, False):
        nf = NeuralForecast(models=[model], freq="ME")
        cv = nf.cross_validation(
            df, n_windows=2, step_size=2, refit=refit, **request_kwargs
        )
        assert [col for col in cv if col.startswith("MLP")] == expected
        assert len(cv) == df.unique_id.nunique() * 2 * model.h
        assert (cv[interval_cols[0]] <= cv[interval_cols[1]]).all()


def test_insample_and_cross_validation_keep_non_integer_levels(setup_airplane_data):
    AirPassengersPanel_train, _ = setup_airplane_data
    df = AirPassengersPanel_train[["unique_id", "ds", "y"]]
    model = NHITS(h=12, input_size=24, max_steps=1, loss=DistributionLoss("Normal"))
    nf = NeuralForecast(models=[model], freq="ME")
    expected = ["NHITS-lo-80.5", "NHITS-hi-80.5"]

    cv = nf.cross_validation(df=df, n_windows=1, refit=True, level=[80.5])
    insample = nf.predict_insample(level=[80.5])

    assert [c for c in cv.columns if "-lo-" in c or "-hi-" in c] == expected
    assert [c for c in insample.columns if "-lo-" in c or "-hi-" in c] == expected


@pytest.mark.parametrize("level", [[95.0], [80.5]])
def test_level_column_names_match_across_paths(setup_airplane_data, level):
    """A level gets the same column name from predict, the loss and conformal."""
    AirPassengersPanel_train, _ = setup_airplane_data
    df = AirPassengersPanel_train[["unique_id", "ds", "y"]]
    kwargs = dict(h=12, input_size=24, max_steps=1)

    def interval_cols(preds):
        return [c.split("-", 1)[1] for c in preds.columns if "-lo-" in c or "-hi-" in c]

    nf = NeuralForecast(
        models=[NHITS(loss=DistributionLoss("Normal"), **kwargs)], freq="ME"
    )
    nf.fit(df)
    from_predict = interval_cols(nf.predict(level=level))

    nf = NeuralForecast(
        models=[NHITS(loss=DistributionLoss("Normal", level=level), **kwargs)],
        freq="ME",
    )
    nf.fit(df)
    from_loss = interval_cols(nf.predict())

    nf = NeuralForecast(models=[NHITS(**kwargs)], freq="ME")
    nf.fit(df, prediction_intervals=PredictionIntervals(n_windows=2))
    from_conformal = interval_cols(nf.predict(level=level))

    assert from_predict == from_loss == from_conformal


def test_explainability_forwards_explainer_kwargs(monkeypatch):
    captum_attr = pytest.importorskip("captum.attr")
    df = (
        AirPassengersPanel.groupby("unique_id")
        .head(16)[["unique_id", "ds", "y"]]
        .reset_index(drop=True)
    )
    nf = NeuralForecast(
        models=[
            NHITS(
                h=2,
                input_size=4,
                max_steps=1,
                accelerator="cpu",
                enable_progress_bar=False,
            )
        ],
        freq="ME",
    )
    nf.fit(df=df)

    original_attribute = captum_attr.IntegratedGradients.attribute
    received_kwargs = []

    @functools.wraps(original_attribute)
    def recording_attribute(self, inputs, **kwargs):
        received_kwargs.append(kwargs.copy())
        return original_attribute(self, inputs, **kwargs)

    monkeypatch.setattr(
        captum_attr.IntegratedGradients, "attribute", recording_attribute
    )
    explainer_kwargs = {"n_steps": 2, "method": "riemann_middle"}

    _, explanations = nf.explain(
        horizons=[0],
        explainer=ExplainerEnum.IntegratedGradients,
        explainer_kwargs=explainer_kwargs,
        verbose=False,
    )

    assert received_kwargs
    assert all(kwargs == explainer_kwargs for kwargs in received_kwargs)
    assert explanations["NHITS"]["insample"].shape[:4] == (2, 1, 1, 1)


@pytest.mark.parametrize(
    "explainer_kwargs,expected_exception,match",
    [
        (
            {"unknown_option": 1},
            ValueError,
            "for IntegratedGradients:.*unknown_option.*Accepted keys.*n_steps",
        ),
        ({"baselines": 0}, ValueError, "reserved because NeuralForecast"),
        ({"feature_mask": 0}, ValueError, "reserved because NeuralForecast"),
        ([("n_steps", 2)], TypeError, "must be a dict"),
    ],
)
def test_explainability_validates_explainer_kwargs(
    explainer_kwargs, expected_exception, match
):
    nf = NeuralForecast(
        models=[
            NHITS(
                h=2,
                input_size=4,
                max_steps=1,
                accelerator="cpu",
                enable_progress_bar=False,
            )
        ],
        freq="ME",
    )

    with pytest.raises(expected_exception, match=match):
        nf.explain(explainer_kwargs=explainer_kwargs, verbose=False)


@pytest.fixture(scope="module")
def explain_validation_nf():
    # explain() skips distribution losses, so validation is all that runs
    return NeuralForecast(
        models=[MLP(h=2, input_size=4, loss=DistributionLoss("Normal"))],
        freq="D",
    )


@pytest.mark.parametrize("explainer", [e.value for e in ExplainerEnum])
def test_explain_accepts_supported_explainers(explainer, explain_validation_nf):
    with pytest.raises(ValueError, match="No models support explanations"):
        explain_validation_nf.explain(explainer=explainer)


@pytest.mark.parametrize("explainer", ["Saliency", "Lime"])
def test_explain_rejects_unsupported_explainers(explainer, explain_validation_nf):
    with pytest.raises(ValueError) as exc_info:
        explain_validation_nf.explain(explainer=explainer)

    assert str(exc_info.value) == (
        f"Explainer {explainer} is not supported. Supported explainers are: "
        "IntegratedGradients, ShapleyValueSampling, InputXGradient."
    )


def test_explain_recurrent_model_error_names_the_explainer():
    nf = NeuralForecast(
        models=[RNN(h=2, input_size=4, recurrent=True)],
        freq="D",
    )

    with pytest.raises(ValueError) as exc_info:
        nf.explain(explainer="IntegratedGradients")

    assert "IntegratedGradients is not compatible" in str(exc_info.value)
    assert "ExplainerEnum" not in str(exc_info.value)


@pytest.mark.parametrize("explainer", [ExplainerEnum.IntegratedGradients, ExplainerEnum.InputXGradient])
@pytest.mark.parametrize("use_polars", [True, False])
@pytest.mark.parametrize("horizons", [list(range(12)), [0, 5]])
@pytest.mark.parametrize("recursive_horizon", [True, False])
def test_explainability(explainer, use_polars, horizons, recursive_horizon):
    "Test that explanations are returned or skipped depending on model and configuration"
    Y_train_df = AirPassengersPanel[AirPassengersPanel['ds'] < AirPassengersPanel['ds'].values[-12]].reset_index(drop=True)
    Y_test_df = AirPassengersPanel[AirPassengersPanel['ds'] >= AirPassengersPanel['ds'].values[-12]].reset_index(drop=True)
    futr_df = Y_test_df.drop(columns=["y", "y_[lag12]"])
    static_df = AirPassengersStatic.drop(columns=["airline2"])

    h = 12
    h_train = h
    input_size = 2*h
    n_series = Y_train_df["unique_id"].nunique()
    n_stat_exog = len(static_df.drop(columns="unique_id").columns)

    if recursive_horizon:
        # For recursive test: train with h=6, predict with h=12
        h_train = 6
        input_size = 6

    base_config = {
        "h": h_train,
        "input_size": input_size,
        "scaler_type": "robust",
        "max_steps": 2,
        "accelerator": "cpu",
    }

    models = [
        NHITS(**base_config),
        NHITS(
            **base_config,
            hist_exog_list=["y_[lag12]"],
            futr_exog_list=["trend"],
            stat_exog_list=['airline1'],
            alias="NHITS-exog",
        ),
        NHITS(
            **base_config,
            loss=MQLoss(level=[80]),
            alias="NHITS-MQLoss"
        ),
        NHITS( # Gets skipped because of DistributionLoss
            **base_config,
            loss=DistributionLoss(distribution="Normal", level=[80]),
            alias="NHITS-DistributionLoss"
        ),
        LSTM(
            **base_config,
            recurrent=False,
        ),
        LSTM( # Gets skiped when explainer is IntegratedGradients
            **base_config,
            recurrent=True,
            alias="LSTM-recurrent"
        ),
        TSMixer( # Gets skipped because it's multivariate
            **base_config,
            n_series=2,
        )
    ]
    if recursive_horizon:
        recursive_config = {
            "h": h_train,
            "input_size": input_size,
            "scaler_type": "robust",
            "max_steps": 2,
            "accelerator": "cpu",
        }
        models = [
            NHITS(
                **recursive_config,
                futr_exog_list=["trend"],
                stat_exog_list=['airline1'],
            ),
            LSTM(
                **recursive_config,
                recurrent=False,
            ),
        ]

    freq="ME"
    if use_polars:
        Y_train_df = polars.from_pandas(Y_train_df)
        static_df = polars.from_pandas(static_df)
        futr_df = polars.from_pandas(futr_df)
        freq="1mo"
    nf = NeuralForecast(models=models, freq=freq)
    nf.fit(df=Y_train_df, static_df=static_df)

    outputs = [0]
    preds_df, explanations = nf.explain(
        outputs=outputs, # Get only 1 ouput
        horizons=horizons, # Get all horizons
        static_df=static_df,
        futr_df=futr_df,
        h=h, 
        explainer=explainer
    )

    # Determine which models should have explanations
    expected_explanations = set()
    skipped_models = set()
    
    for model in models:
        model_name = model.alias or model.__class__.__name__

        # Check skip conditions
        if hasattr(model.loss, 'is_distribution_output') and model.loss.is_distribution_output:
            skipped_models.add(model_name)
        elif model.RECURRENT and explainer == ExplainerEnum.IntegratedGradients:
            skipped_models.add(model_name)
        else:
            expected_explanations.add(model_name)
    
    assert set(explanations.keys()) == expected_explanations, f"Expected {expected_explanations}, got {set(explanations.keys())}"

    # Verify skipped models have no explanations
    for model_name in skipped_models:
        assert model_name not in explanations

    # Verify explained models have predictions
    for model_name in expected_explanations:
        assert any(model_name in col for col in preds_df.columns), f"Model {model_name} should have predictions but doesn't"

    # Test explained model
    for model_name in expected_explanations:
        expl = explanations[model_name]
        model_obj = next(m for m in models if (m.alias or m.__class__.__name__) == model_name)

        # Multivariate shape assertions are covered by test_explainability_multivariate
        if model_obj.MULTIVARIATE:
            assert expl["insample"] is not None
            continue

        # Basic structure tests
        assert expl["insample"] is not None
        expected_input_size = input_size
        if model_name == "LSTM-recurrent":
            expected_input_size = input_size + h_train

        batch_size = n_series
        n_series_ = 1
        expected_insample_shape = (
            batch_size,           # batch_size
            len(horizons),        # horizons
            n_series_,            # n_series (1 for univariate)
            len(outputs),         # n_outputs
            expected_input_size,  # n_input_steps
            2                     # (y_attr, mask_attr)
        )
        assert expl["insample"].shape == expected_insample_shape
        
        # Test additivity for additive explainers
        if explainer == "IntegratedGradients":
            expected_baseline_shape = (
                batch_size,           # batch_size
                len(horizons),        # horizons
                n_series_,            # n_series (1 for univariate)
                len(outputs)          # n_outputs
            )
            assert expl["baseline_predictions"] is not None
            assert expl["baseline_predictions"].shape == expected_baseline_shape
            _test_model_additivity(preds_df, expl, model_name, use_polars, n_series, h, horizons)
        else:
            assert expl["baseline_predictions"] is None
            
        
        # Check exogenous if model has them
        if model_obj.futr_exog_list:
            if recursive_horizon:
                futr_temporal_size = model_obj.input_size + model_obj.h
            else:
                futr_temporal_size = model_obj.input_size + h
            expected_futr_shape = (
                batch_size,                     # batch size
                len(horizons),                  # horizons
                n_series_,                      # n_series (1 for univariate)
                len(outputs),                   # n_outputs
                len(model_obj.futr_exog_list),  # number of features
                futr_temporal_size,             # n_input_steps (past + future)
            )
            assert expl["futr_exog"] is not None
            assert expl["futr_exog"].shape == expected_futr_shape
        if model_obj.hist_exog_list:
            expected_hist_shape = (
                batch_size,                     # batch size
                len(horizons),                  # horizons
                n_series_,                      # n_series (1 for univariate)
                len(outputs),                   # n_outputs
                len(model_obj.hist_exog_list),  # number of features
                model_obj.input_size,           # n_input_steps (past)
            )
            assert expl["hist_exog"] is not None
            assert expl["hist_exog"].shape == expected_hist_shape
        if model_obj.stat_exog_list:
            expected_stat_shape = (
                batch_size,    # batch size
                len(horizons), # horizons
                n_series_,     # n_series (1 for univariate)
                len(outputs),  # n_outputs
                n_stat_exog,   # number of features
            )
            assert expl["stat_exog"] is not None
            assert expl["stat_exog"].shape == expected_stat_shape

def _test_model_additivity(preds_df, expl, model_name, use_polars, n_series, h, horizons, rtol=1e-3, is_multivariate=None):
    """Test if sum of attributions and baseline predictions equal forecasts.

    Works for both univariate (n_series=1) and multivariate (n_series>1) models.
    For multivariate, attributions retain the n_series_out dimension so additivity
    holds per series (baseline + sum(attrs) == prediction for each series).

    is_multivariate can be passed explicitly for the partial-series case where
    n_series_out=1 but the model is still multivariate (series=[0] selection).
    """
    pred_col = [col for col in preds_df.columns if col.startswith(model_name)][0]
    if use_polars:
        preds = preds_df[pred_col].to_numpy()
    else:
        preds = preds_df[pred_col].values

    # Detect multivariate via the n_series_out dimension of baseline_predictions,
    # unless the caller overrides (needed when series=[0] gives n_series_out=1).
    if is_multivariate is None:
        is_multivariate = expl["baseline_predictions"].shape[2] > 1

    if is_multivariate:
        # Keep n_series_out: (1, h, n_series, 1) -> sum over n_outputs -> (1, h, n_series)
        baseline = expl["baseline_predictions"].sum(dim=-1)
    else:
        # (1, h, 1, 1) -> sum over n_outputs and n_series -> (1, h)
        baseline = expl["baseline_predictions"].sum(dim=(-1, -2))

    # Sum over all feature dims, keeping (batch, h[, n_series]) shape
    sum_dims = (-1, -2, -3, -4)
    insample_attr = expl["insample"].sum(dim=sum_dims)
    futr_attr = expl["futr_exog"].sum(dim=sum_dims) if expl["futr_exog"] is not None else 0
    hist_attr = expl["hist_exog"].sum(dim=sum_dims) if expl["hist_exog"] is not None else 0

    # Static doesn't have the input_sequence dimension
    sum_dims_stat = (-1, -2, -3)
    stat_attr = expl["stat_exog"].sum(dim=sum_dims_stat) if expl["stat_exog"] is not None else 0

    total_attr = insample_attr + futr_attr + hist_attr + stat_attr

    if is_multivariate:
        # (1, h, n_series_out) -> (n_series_out, h)
        pred_from_attr = (baseline + total_attr).squeeze(0).T
        # preds_df always has all n_series rows; take only the first n_series_out
        # to match a partial-series explanation (e.g. series=[0]).
        n_series_out = pred_from_attr.shape[0]
        preds = preds.reshape(-1, h)[:n_series_out, :]
    else:
        pred_from_attr = baseline + total_attr  # (1, h)
        preds = preds.reshape(n_series, h)

    preds = preds[:, horizons]

    np.testing.assert_allclose(
        pred_from_attr.cpu().numpy(),
        preds,
        rtol=rtol,
        err_msg="Attribution predictions do not match model predictions"
    )

def test_explainability_multivariate():
    """Test that explanations work for multivariate models with all exogenous types (MLPMultivariate)."""
    Y_train_df = AirPassengersPanel[
        AirPassengersPanel["ds"] < AirPassengersPanel["ds"].values[-12]
    ].reset_index(drop=True)
    Y_test_df = AirPassengersPanel[
        AirPassengersPanel["ds"] >= AirPassengersPanel["ds"].values[-12]
    ].reset_index(drop=True)
    futr_df = Y_test_df.drop(columns=["y", "y_[lag12]"])
    static_df = AirPassengersStatic.drop(columns=["airline2"])

    h = 12
    input_size = 24
    n_series = Y_train_df["unique_id"].nunique()  # 2
    n_futr = 1   # "trend"
    n_hist = 1   # "y_[lag12]"

    # MLPMultivariate: piecewise-linear (ReLU), no RevIN, so IG integration is nearly exact
    model = MLPMultivariate(
        h=h,
        input_size=input_size,
        n_series=n_series,
        futr_exog_list=["trend"],
        hist_exog_list=["y_[lag12]"],
        stat_exog_list=["airline1"],
        max_steps=2,
        accelerator="cpu",
    )
    nf = NeuralForecast(models=[model], freq="ME")
    nf.fit(df=Y_train_df, static_df=static_df)

    horizons = list(range(h))
    outputs = [0]
    preds_df, explanations = nf.explain(
        outputs=outputs,
        horizons=horizons,
        futr_df=futr_df,
        static_df=static_df,
        explainer=ExplainerEnum.IntegratedGradients,
    )

    assert "MLPMultivariate" in explanations
    expl = explanations["MLPMultivariate"]

    # For multivariate: batch_size=1 (all series processed in one window).
    # insample gets an extra n_series_in dim for cross-series attributions.
    assert expl["insample"] is not None
    assert expl["insample"].shape == (
        1,           # batch_size
        h,           # n_horizons
        n_series,    # n_series_out
        1,           # n_outputs
        input_size,  # time steps
        n_series,    # n_series_in (cross-series attributions)
        2,           # (y attribution, mask attribution)
    )

    # futr_exog: [Ws, F, L+h, n_series_in]
    assert expl["futr_exog"] is not None
    assert expl["futr_exog"].shape == (
        1,                    # batch_size
        h,                    # n_horizons
        n_series,             # n_series_out
        1,                    # n_outputs
        n_futr,               # n_futr_features
        input_size + h,       # time steps (past + future)
        n_series,             # n_series_in
    )

    # hist_exog: [Ws, X, L, n_series_in]
    assert expl["hist_exog"] is not None
    assert expl["hist_exog"].shape == (
        1,           # batch_size
        h,           # n_horizons
        n_series,    # n_series_out
        1,           # n_outputs
        n_hist,      # n_hist_features
        input_size,  # time steps (past only)
        n_series,    # n_series_in
    )

    n_stat = 1   # "airline1"
    # stat_exog: [Ws, h, n_series_out, n_outputs, n_series_in, S]
    # stat_exog is flattened to [1, n_series * S] for captum, then reshaped back.
    assert expl["stat_exog"] is not None
    assert expl["stat_exog"].shape == (
        1,        # batch_size
        h,        # n_horizons
        n_series, # n_series_out
        1,        # n_outputs
        n_series, # n_series_in (cross-series static attributions)
        n_stat,   # n_static_features
    )

    assert expl["baseline_predictions"] is not None
    assert expl["baseline_predictions"].shape == (1, h, n_series, 1)

    # MLPMultivariate is piecewise linear (ReLU), so IG integration is nearly exact
    # and the default tight tolerance holds.
    _test_model_additivity(preds_df, expl, "MLPMultivariate", False, n_series, h, horizons)

    # --- Partial series selection: series=[0] ---
    preds_df_s0, explanations_s0 = nf.explain(
        outputs=outputs,
        horizons=horizons,
        series=[0],
        futr_df=futr_df,
        static_df=static_df,
        explainer=ExplainerEnum.IntegratedGradients,
    )
    expl_s0 = explanations_s0["MLPMultivariate"]

    # n_series_out is 1; n_series_in is still n_series (cross-series captured)
    assert expl_s0["insample"].shape == (1, h, 1, 1, input_size, n_series, 2)
    assert expl_s0["futr_exog"].shape == (1, h, 1, 1, n_futr, input_size + h, n_series)
    assert expl_s0["hist_exog"].shape == (1, h, 1, 1, n_hist, input_size, n_series)
    assert expl_s0["stat_exog"].shape == (1, h, 1, 1, n_series, n_stat)
    assert expl_s0["baseline_predictions"].shape == (1, h, 1, 1)

    # Additivity holds for the single selected series; pass is_multivariate=True
    # because n_series_out=1 would otherwise be misdetected as univariate.
    _test_model_additivity(preds_df_s0, expl_s0, "MLPMultivariate", False, 1, h, horizons, is_multivariate=True)

    # --- Invalid series index raises ValueError ---
    with pytest.raises(ValueError, match="Invalid series indices"):
        nf.explain(
            outputs=outputs,
            horizons=horizons,
            series=[5],
            futr_df=futr_df,
            static_df=static_df,
        )



def test_compute_valid_loss_distribution_to_quantile_scale():
    """
    Test that when training with DistributionLoss and validating with 
    quantile-based losses, the validation loss is computed on the original scale.
    """
    loss = DistributionLoss(distribution='StudentT', level=[80, 90])
    
    # Simulate normalized model output (mean ~0, scale ~1)
    batch_size, horizon, n_series = 2, 12, 1
    raw_output = (
        torch.ones(batch_size, horizon, n_series) * 5,    
        torch.zeros(batch_size, horizon, n_series),       # mean (normalized)
        torch.zeros(batch_size, horizon, n_series),       # scale (normalized)
    )
    
    # Simulate real data statistics
    loc = torch.ones(batch_size, horizon, n_series) * 400
    scale = torch.ones(batch_size, horizon, n_series) * 100
    
    # Apply scale_decouple (transforms distribution params to original scale)
    distr_args = loss.scale_decouple(raw_output, loc=loc, scale=scale)
    
    # Sample quantiles
    _, _, quants = loss.sample(distr_args)
    
    # Target would be in original scale (around loc)
    target_mean = loc.mean().item()
    quants_mean = quants.mean().item()
    
    ratio = quants_mean / target_mean
    
    # Ratio should be close to 1 - quantiles and target on same scale
    assert 0.8 < ratio < 1.2, (
        f"Quantiles mean ({quants_mean:.2f}) and target mean ({target_mean:.2f}) "
        f"are not on the same scale. Ratio: {ratio:.2f}"
    )


def test_mase_validation_loss_scale(setup_airplane_data):
    """Test that MASE validation loss is correctly computed with proper scaling.

    This test verifies the fix for the scale mismatch bug where insample_y
    was in normalized scale while outsample_y and y_hat were in original scale.
    With the fix, all values passed to MASE should be in the same (original) scale.
    """
    AirPassengersPanel_train, _ = setup_airplane_data

    # Use MLP with standard scaler and MASE validation loss
    model = MLP(
        h=12,
        input_size=24,
        loss=MAE(),
        valid_loss=MASE(seasonality=12),
        scaler_type="standard",
        max_steps=5,
        val_check_steps=1,
    )
    nf = NeuralForecast(models=[model], freq="M")

    # Fit with validation set
    nf.fit(AirPassengersPanel_train, val_size=12)

    # Get validation loss from trajectories (access fitted model from nf.models)
    fitted_model = nf.models[0]
    valid_trajectories = fitted_model.valid_trajectories
    assert len(valid_trajectories) > 0, "No validation trajectories recorded"

    _, valid_loss = valid_trajectories[-1]

    # With the fix, MASE should be reasonable (< 50 for a minimally trained model)
    # Before the fix, MASE was ~200+ due to scale mismatch
    assert valid_loss < 50, (
        f"MASE validation loss is {valid_loss}, which indicates the scale mismatch "
        f"bug may have regressed. Expected < 50 for a properly scaled MASE."
    )


@pytest.mark.parametrize("loss,valid_loss", [
    # DistributionLoss uses NLL — mismatched levels are allowed
    (DistributionLoss(distribution="Normal", level=[80, 90]), DistributionLoss(distribution="Normal", level=[50])),
    # GMM + sCRPS with matching quantiles
    (GMM(n_components=5, level=[80, 90]), sCRPS(level=[80, 90])),
    # MQLoss with matching quantiles
    (MQLoss(level=[80, 90]), MQLoss(level=[80, 90])),
])
def test_loss_valid_loss_quantiles_allowed(loss, valid_loss):
    """Loss/valid_loss combinations that should not raise a quantile mismatch error."""
    model = NHITS(h=12, input_size=24, loss=loss, valid_loss=valid_loss, max_steps=1)
    NeuralForecast(models=[model], freq="M")


@pytest.mark.parametrize("loss,valid_loss", [
    # MQLoss quantiles embedded in loss computation — mismatch must be rejected
    (MQLoss(level=[80, 90]), MQLoss(level=[50])),
    # GMM + sCRPS reproduces the issue
    (GMM(n_components=5, level=[80, 90]), sCRPS(level=[50])),
])
def test_loss_valid_loss_quantiles_mismatch_raises(loss, valid_loss):
    """Loss/valid_loss combinations with mismatched quantiles must raise ValueError."""
    model = NHITS(h=12, input_size=24, loss=loss, valid_loss=valid_loss, max_steps=1)
    with pytest.raises(ValueError, match="quantiles.*do not match"):
        NeuralForecast(models=[model], freq="M")


@pytest.mark.parametrize("method", ["predict", "decompose"])
@pytest.mark.parametrize("fail", [False, True], ids=["success", "failure"])
def test_predict_releases_dataset(setup_airplane_data, monkeypatch, fail, method):
    train_df, _ = setup_airplane_data
    model = NLinear(h=12, input_size=24, accelerator="cpu", logger=False)

    if fail:

        def fail_forward(*args, **kwargs):
            raise RuntimeError("prediction interrupted")

        monkeypatch.setattr(model, "forward", fail_forward)

    def predict():
        dataset, *_ = TimeSeriesDataset.from_df(train_df)
        if fail:
            with pytest.raises(RuntimeError, match="prediction interrupted"):
                getattr(model, method)(dataset)
        else:
            predictions = getattr(model, method)(dataset)
            assert predictions.size > 0
            assert np.isfinite(predictions).all()
        return weakref.ref(dataset)

    dataset_ref = predict()
    gc.collect()
    assert dataset_ref() is None
    assert model.trainer.predict_loop.predictions == []


def test_trainer_caching(setup_airplane_data):
    """Trainer is reused across predict calls and invalidated when kwargs change."""
    AirPassengersPanel_train, _ = setup_airplane_data

    nf = NeuralForecast(
        models=[NHITS(h=12, input_size=24, max_steps=1)], freq="M"
    )
    nf.fit(AirPassengersPanel_train)
    model = nf.models[0]

    # First call creates the cache
    nf.predict()
    assert hasattr(model, "_pred_trainer"), "Trainer should be cached after first predict"
    trainer_1 = model._pred_trainer

    # Second call reuses the same Trainer instance
    nf.predict()
    assert model._pred_trainer is trainer_1, "Trainer should be reused on repeated predict calls"

    # Adding a new key invalidates the cache
    cached_kwargs = model._pred_trainer_kwargs.copy()
    model._pred_trainer_kwargs = {**cached_kwargs, "__dummy__": True}
    nf.predict()
    trainer_2 = model._pred_trainer
    assert trainer_2 is not trainer_1, "Trainer should be replaced when a kwarg is added"

    # Changing an existing value also invalidates the cache
    model._pred_trainer_kwargs = {**model._pred_trainer_kwargs, "enable_checkpointing": True}
    nf.predict()
    assert model._pred_trainer is not trainer_2, "Trainer should be replaced when a kwarg value changes"


def test_predict_insample_uses_correct_static_per_series():
    """Regression: predict_insample built each single-series dataset with the full
    static array, so every series was predicted with the first series' static
    features. Two series with identical history but different static must yield
    different insample predictions."""
    n = 48
    df = pd.DataFrame(
        {
            "unique_id": ["A"] * n + ["B"] * n,
            "ds": np.tile(pd.date_range("2020-01-01", periods=n, freq="D"), 2),
            "y": np.tile(np.arange(n, dtype=float), 2),  # identical history for A and B
        }
    )
    static_df = pd.DataFrame({"unique_id": ["A", "B"], "sval": [0.0, 1000.0]})

    nf = NeuralForecast(
        models=[NHITS(h=6, input_size=12, max_steps=2, stat_exog_list=["sval"])],
        freq="D",
    )
    nf.fit(df, static_df=static_df)
    ins = nf.predict_insample()

    a = ins[ins["unique_id"] == "A"]["NHITS"].to_numpy()
    b = ins[ins["unique_id"] == "B"]["NHITS"].to_numpy()
    # Same history, different static -> predictions must differ once static is aligned.
    assert not np.allclose(a, b), "series B was predicted with series A's static features"


def _masked_gap_panel(gap_rows=(50, 55)):
    df = AirPassengersPanel[["unique_id", "ds", "y"]].copy()
    df["available_mask"] = 1
    gap = df.groupby("unique_id").cumcount().between(*gap_rows)
    df.loc[gap, "y"] = np.nan
    df.loc[gap, "available_mask"] = 0
    return df


def _fit_masked(df, scaler, freq="ME"):
    model = NHITS(
        h=12,
        input_size=24,
        max_steps=2,
        accelerator="cpu",
        enable_progress_bar=False,
        logger=False,
    )
    nf = NeuralForecast(models=[model], freq=freq, local_scaler_type=scaler)
    nf.fit(df)
    return nf


# NaNs in rows with available_mask = 0 pass the NaN check and must not reach
# the scalers or the loss
@pytest.mark.parametrize("scaler", [None, "standard"])
@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_masked_nans_are_filled(scaler, backend):
    df = _masked_gap_panel()
    if backend == "polars":
        nf = _fit_masked(polars.from_pandas(df), scaler, freq="1mo")
    else:
        nf = _fit_masked(df, scaler)
    col = nf.dataset.temporal_cols.get_loc("y")
    assert not torch.isnan(nf.dataset.temporal[:, col]).any()


def test_local_scaler_ignores_masked_rows():
    df = _masked_gap_panel()
    nf = _fit_masked(df, "standard")
    observed = df[df["available_mask"] == 1].groupby("unique_id")["y"]
    expected = np.column_stack([observed.mean(), observed.std(ddof=0)])
    np.testing.assert_allclose(nf.scalers_["y"].stats_, expected, rtol=1e-5)


def test_fully_masked_series_fits():
    df = _masked_gap_panel()
    first = df["unique_id"] == df["unique_id"].iloc[0]
    df.loc[first, "available_mask"] = 0
    nf = _fit_masked(df, "standard")
    assert not torch.isnan(nf.dataset.temporal).any()
