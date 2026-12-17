import numpy as np
import pandas as pd
import pytest

from neuralforecast import NeuralForecast
from neuralforecast.auto import AutoTimeMixer, RayOptions, TimeMixer
from neuralforecast.common._base_auto import MockTrial
from neuralforecast.common._model_checks import check_model

from .test_helpers import check_args


def test_time_mixer_model(suppress_warnings):
    check_model(TimeMixer, ["airpassengers"])

def test_autotimemixer(setup_dataset):
    # Unit test to test that Auto* model contains all required arguments from BaseAuto
    check_args(AutoTimeMixer, exclude_args=['cls_model'])

    # Unit test for situation: Optuna with updated default config
    my_config = AutoTimeMixer.get_default_config(h=12, n_series=1, backend='optuna')
    def my_config_new(trial):
        config = {**my_config(trial)}
        config.update({'max_steps': 1, 'val_check_steps': 1, 'input_size': 12, 'd_model': 16})
        return config

    model = AutoTimeMixer(h=12, n_series=1, config=my_config_new, backend='optuna', num_samples=1)
    assert model.config(MockTrial())['h'] == 12
    model.fit(dataset=setup_dataset)

    # Unit test for situation: Ray with updated default config
    my_config = AutoTimeMixer.get_default_config(h=12, n_series=1, backend='ray')
    my_config['max_steps'] = 1
    my_config['val_check_steps'] = 1
    my_config['input_size'] = 12
    my_config['d_model'] = 16
    model = AutoTimeMixer(h=12, n_series=1, config=my_config, backend='ray', num_samples=1, ray_options=RayOptions(cpus=1))
    model.fit(dataset=setup_dataset)


@pytest.mark.parametrize(
    "input_size, down_sampling_layers, down_sampling_method, decomp_method",
    [
        (25, 1, "avg", "moving_avg"),
        (25, 1, "avg", "dft_decomp"),
        (25, 2, "avg", "moving_avg"),
        (25, 1, "max", "moving_avg"),
        (25, 2, "conv", "moving_avg"),
        (26, 2, "avg", "moving_avg"),
    ],
)
def test_timemixer_odd_input_size(
    input_size, down_sampling_layers, down_sampling_method, decomp_method
):
    # Scale lengths must match what the down-sampling actually produces,
    # also when input_size is not divisible by the window.
    df = pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], 80),
            "ds": np.tile(pd.date_range("2020-01-01", periods=80, freq="D"), 2),
            "y": np.random.default_rng(0).normal(size=160),
        }
    )
    model = TimeMixer(
        h=12,
        input_size=input_size,
        n_series=2,
        down_sampling_layers=down_sampling_layers,
        down_sampling_method=down_sampling_method,
        decomp_method=decomp_method,
        d_model=16,
        max_steps=2,
        accelerator="cpu",
        enable_progress_bar=False,
    )
    nf = NeuralForecast(models=[model], freq="D")
    nf.fit(df)
    preds = nf.predict()
    assert len(preds) == 2 * 12
    assert np.isfinite(preds["TimeMixer"]).all()
