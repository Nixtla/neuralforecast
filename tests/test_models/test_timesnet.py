import pytest
import torch

from neuralforecast.auto import AutoTimesNet, RayOptions, TimesNet
from neuralforecast.common._base_auto import MockTrial
from neuralforecast.common._model_checks import check_model
from neuralforecast.models.timesnet import FFT_for_Period

from .test_helpers import check_args


def test_timesnet_model(suppress_warnings):
    check_model(TimesNet, ["airpassengers"])


@pytest.mark.parametrize("seq_len", [2, 3, 8, 9, 10, 24])
def test_fft_for_period_never_selects_zero_frequency(seq_len):
    # A series of length T has T // 2 non-zero frequencies. When top_k asks for
    # more, the zero frequency must not be returned as a period of length 0.
    torch.manual_seed(0)
    x = torch.randn(4, seq_len, 3)
    period, period_weight = FFT_for_Period(x, k=5)
    n_periods = min(5, seq_len // 2)
    assert len(period) == n_periods
    assert period_weight.shape == (4, n_periods)
    assert (period >= 1).all()
    assert (period <= seq_len).all()


@pytest.mark.parametrize("h, input_size", [(1, 1), (1, 8), (4, 4), (5, 3)])
def test_timesnet_short_window(h, input_size):
    # input_size + h <= 9 has fewer non-zero frequencies than the default top_k=5
    torch.manual_seed(0)
    model = TimesNet(
        h=h, input_size=input_size, hidden_size=8, conv_hidden_size=8, max_steps=1
    )
    windows_batch = {"insample_y": torch.randn(4, input_size, 1), "futr_exog": None}
    forecast = model(windows_batch)
    assert forecast.shape == (4, h, 1)
    assert torch.isfinite(forecast).all()

def test_autotimesnet(setup_dataset):
    # Unit test to test that Auto* model contains all required arguments from BaseAuto
    check_args(AutoTimesNet, exclude_args=['cls_model'])

    # Unit test for situation: Optuna with updated default config
    my_config = AutoTimesNet.get_default_config(h=12, backend='optuna')
    def my_config_new(trial):
        config = {**my_config(trial)}
        config.update({'max_steps': 2, 'val_check_steps': 1, 'input_size': 12, 'hidden_size': 32})
        return config

    model = AutoTimesNet(h=12, config=my_config_new, backend='optuna', num_samples=1)
    assert model.config(MockTrial())['h'] == 12
    model.fit(dataset=setup_dataset)

    # Unit test for situation: Ray with updated default config
    my_config = AutoTimesNet.get_default_config(h=12, backend='ray')
    my_config['max_steps'] = 2
    my_config['val_check_steps'] = 1
    my_config['input_size'] = 12
    my_config['hidden_size'] = 32
    model = AutoTimesNet(h=12, config=my_config, backend='ray', num_samples=1, ray_options=RayOptions(cpus=1))
    model.fit(dataset=setup_dataset)