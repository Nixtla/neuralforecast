


__all__ = ['seed', 'test_size', 'FREQ', 'N_SERIES', 'Y_TRAIN_DF', 'Y_TEST_DF',
           'check_loss_functions', 'check_airpassengers', 'check_model']


import pandas as pd

import neuralforecast.losses.pytorch as losses
from neuralforecast.utils import (
    AirPassengersPanel,
    AirPassengersStatic,
    generate_series,
)

from .. import NeuralForecast

seed = 0
test_size = 14
FREQ = "D"

# 5 series, long enough for input_size + val_size
N_SERIES = 5
_df = generate_series(
    n_series=N_SERIES,
    seed=seed,
    freq=FREQ,
    equal_ends=True,
    min_length=70,
    max_length=75,
)
_max_ds = _df.ds.max() - pd.Timedelta(test_size, FREQ)
Y_TRAIN_DF = _df[_df.ds < _max_ds]
Y_TEST_DF = _df[_df.ds >= _max_ds]

# One loss per way a model handles its output: point, scaled by the input
# window, multi-quantile, quantile as input, distribution and mixture. Each
# loss's own maths is tested in tests/test_losses.
LOSSES = (
    losses.MAE,
    lambda: losses.MASE(seasonality=7),
    losses.MQLoss,
    losses.IQLoss,
    lambda: losses.DistributionLoss("Normal"),
    losses.GMM,
)

# Models that reject losses with more than one output per horizon step
POINT_LOSS_ONLY_MODELS = ("DeepNPTS",)


def _run_model_tests(model_class, config):
    if model_class.RECURRENT:
        config["inference_input_size"] = config["input_size"]
    if model_class.MULTIVARIATE:
        config["n_series"] = N_SERIES
    fcst = NeuralForecast(models=[model_class(**config)], freq=FREQ)
    fcst.fit(df=Y_TRAIN_DF, val_size=24)
    fcst.predict(futr_df=Y_TEST_DF)


# Tests a model against one loss of each kind
def check_loss_functions(model_class):
    for make_loss in LOSSES:
        loss = make_loss()
        test_name = f"{model_class.__name__}: checking {loss._get_name()}"
        print(f"{test_name}")
        config = {
            "max_steps": 2,
            "h": 7,
            "input_size": 28,
            "loss": loss,
            "valid_loss": None,
            "enable_progress_bar": False,
            "enable_model_summary": False,
            "val_check_steps": 2,
            "batch_size": 8,
            "windows_batch_size": 8,
            "valid_batch_size": 8,
            "inference_windows_batch_size": 8,
            "accelerator": "cpu",
        }
        if (
            model_class.__name__ in POINT_LOSS_ONLY_MODELS
            and loss.outputsize_multiplier > 1
        ):
            try:
                model_class(**config)
            except Exception:
                continue
            raise Exception(f"{test_name} should reject this loss.")
        try:
            _run_model_tests(model_class, config)
        except Exception as e:
            raise Exception(f"{test_name} failed.") from e


# Tests a model against the AirPassengers dataset
def check_airpassengers(model_class):
    h = 12
    Y_train_df = AirPassengersPanel[
        AirPassengersPanel.ds < AirPassengersPanel["ds"].values[-h]
    ]  # 132 train
    Y_test_df = AirPassengersPanel[
        AirPassengersPanel.ds >= AirPassengersPanel["ds"].values[-h]
    ].reset_index(
        drop=True
    )  # 12 test
    config = {
        "max_steps": 2,
        "h": h,
        "input_size": 24,
        "enable_progress_bar": False,
        "enable_model_summary": False,
        "val_check_steps": 2,
        "batch_size": 8,
        "windows_batch_size": 8,
        "valid_batch_size": 8,
        "inference_windows_batch_size": 8,
    }

    if model_class.MULTIVARIATE:
        config["n_series"] = Y_train_df["unique_id"].nunique()
    # Normal forecast
    fcst = NeuralForecast(models=[model_class(**config)], freq="M")
    fcst.fit(df=Y_train_df, static_df=AirPassengersStatic)
    fcst.predict(futr_df=Y_test_df)

    # Longer horizon forecast
    fcst.predict(h=(h + 3))

    # Cross-validation
    fcst = NeuralForecast(models=[model_class(**config)], freq="M")
    fcst.cross_validation(
        df=AirPassengersPanel, static_df=AirPassengersStatic, n_windows=2, step_size=12
    )


# Add unit test functions to this function
def check_model(model_class, checks=["losses", "airpassengers"]):
    """
    Check model with various tests. Options for checks are:
        "losses": test the model against all loss functions
        "airpassengers": test the model against the airpassengers dataset for forecasting and cross-validation

    Args:
        model_class (nn.Module): Model class to check.
        checks (list): List of checks to run.

    Returns:
        None
    """
    if "losses" in checks:
        check_loss_functions(model_class)
    if "airpassengers" in checks:
        try:
            check_airpassengers(model_class)
        except RuntimeError:
            raise Exception(
                f"{model_class.__name__}: AirPassengers forecast test failed."
            )
