import numpy as np
import pandas as pd
import pytest
import torch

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


@pytest.mark.parametrize("input_size", [25, 26])
@pytest.mark.parametrize("down_sampling_layers", [1, 2])
@pytest.mark.parametrize("down_sampling_method", ["avg", "max", "conv"])
def test_timemixer_marks_match_pooled_length(
    input_size, down_sampling_layers, down_sampling_method
):
    # TimeMixer does not expose futr_exog through the public API, so check the
    # multi-scale step directly: marks must line up with the pooled series,
    # and the embedding (which adds the two) must run on every scale.
    model = TimeMixer(
        h=12,
        input_size=input_size,
        n_series=2,
        down_sampling_window=2,
        down_sampling_layers=down_sampling_layers,
        down_sampling_method=down_sampling_method,
        d_model=16,
        max_steps=1,
        accelerator="cpu",
        enable_progress_bar=False,
    )
    x = torch.randn(3, input_size, 2)
    # calendar indices: month, day, weekday, hour
    x_mark = torch.stack(
        [
            torch.arange(input_size) % 12,
            torch.arange(input_size) % 31,
            torch.arange(input_size) % 7,
            torch.arange(input_size) % 24,
        ],
        dim=-1,
    ).repeat(3, 1, 1)
    xs, marks = model._TimeMixer__multi_scale_process_inputs(x, x_mark)
    assert len(xs) == len(marks) == down_sampling_layers + 1
    for x_i, mark_i in zip(xs, marks):
        assert x_i.shape[1] == mark_i.shape[1]
        model.enc_embedding(x_i, mark_i)
