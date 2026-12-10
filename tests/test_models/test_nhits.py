import torch
import torch.nn.functional as F

from neuralforecast.auto import AutoNHITS, NHITS, RayOptions
from neuralforecast.common._base_auto import MockTrial
from neuralforecast.common._model_checks import check_model
from neuralforecast.models.nhits import _IdentityBasis

from .test_helpers import (
    assert_drop_redundant_linear,
    assert_prelu_slopes_are_independent,
    check_args,
)


def test_nhits_model(suppress_warnings):
    check_model(NHITS, ["airpassengers"])


def test_autonhits(setup_dataset):
    dataset = setup_dataset

    # Unit test to test that Auto* model contains all required arguments from BaseAuto
    check_args(AutoNHITS, exclude_args=['cls_model'])

    # Unit test for situation: Optuna with updated default config
    my_config = AutoNHITS.get_default_config(h=12, backend='optuna')
    def my_config_new(trial):
        config = {**my_config(trial)}
        config.update({'max_steps': 2, 'val_check_steps': 1, 'input_size': 12, 'mlp_units': 3 * [[8, 8]]})
        return config

    model = AutoNHITS(h=12, config=my_config_new, backend='optuna', num_samples=1)
    assert model.config(MockTrial())['h'] == 12
    model.fit(dataset=dataset)

    # Unit test for situation: Ray with updated default config
    my_config = AutoNHITS.get_default_config(h=12, backend='ray')
    my_config['max_steps'] = 2
    my_config['val_check_steps'] = 1
    my_config['input_size'] = 12
    my_config['mlp_units'] = 3 * [[8, 8]]
    model = AutoNHITS(h=12, config=my_config, backend='ray', num_samples=1, ray_options=RayOptions(cpus=1))
    model.fit(dataset=dataset)


def test_nhits_prelu_slopes_are_independent():
    model = NHITS(h=4, input_size=8, activation="PReLU", max_steps=1)
    for block in model.blocks:
        assert_prelu_slopes_are_independent(block.layers)


def test_identity_basis_cubic_interpolates_one_row(monkeypatch):
    backcast_size, h, n_knots, batch_size = 8, 24, 6, 5
    basis = _IdentityBasis(
        backcast_size=backcast_size, forecast_size=h, interpolation_mode="cubic"
    )
    theta = torch.randn(batch_size, backcast_size + n_knots)
    knots = theta[:, None, None, backcast_size:]
    expected = F.interpolate(knots, size=h, mode="bicubic")[:, 0, 0, :]

    output_shapes = []
    interpolate = F.interpolate

    def recording_interpolate(*args, **kwargs):
        out = interpolate(*args, **kwargs)
        output_shapes.append(tuple(out.shape))
        return out

    monkeypatch.setattr(F, "interpolate", recording_interpolate)
    backcast, forecast = basis(theta)

    assert output_shapes == [(batch_size, 1, 1, h)]
    assert forecast.shape == (batch_size, h, 1)
    torch.testing.assert_close(forecast[:, :, 0], expected)
    torch.testing.assert_close(backcast, theta[:, :backcast_size])


def test_nhits_drop_redundant_linear(tmp_path):
    assert_drop_redundant_linear(NHITS, tmp_path)
