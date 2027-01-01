import torch

from neuralforecast.auto import AutoKAN, KAN, RayOptions
from neuralforecast.common._base_auto import MockTrial
from neuralforecast.common._model_checks import check_model

from .test_helpers import check_args


def test_kan_enable_standalone_scale_spline():
    model_without = KAN(
        h=2,
        input_size=4,
        hidden_size=8,
        grid_size=3,
        spline_order=2,
        enable_standalone_scale_spline=False,
        max_steps=1,
    )
    assert all(
        not layer.enable_standalone_scale_spline for layer in model_without.layers
    )
    assert not any(
        "spline_scaler" in name for name, _ in model_without.named_parameters()
    )

    batch = {
        "insample_y": torch.randn(2, 4, 1),
        "outsample_y": torch.randn(2, 2, 1),
        "futr_exog": torch.empty(2, 6, 0),
        "hist_exog": torch.empty(2, 4, 0),
        "stat_exog": torch.empty(2, 0),
    }
    out = model_without(batch)
    assert out.shape == (2, 2, 1)
    out.sum().backward()

    model_with = KAN(
        h=2,
        input_size=4,
        hidden_size=8,
        grid_size=3,
        spline_order=2,
        enable_standalone_scale_spline=True,
        max_steps=1,
    )
    assert all(layer.enable_standalone_scale_spline for layer in model_with.layers)
    spline_scalers = [
        name for name, _ in model_with.named_parameters() if "spline_scaler" in name
    ]
    assert len(spline_scalers) == len(model_with.layers)


def test_kan_model(suppress_warnings):
    check_model(KAN, checks=["airpassengers"])

def test_autokan(setup_dataset):
    # Unit test to test that Auto* model contains all required arguments from BaseAuto
    check_args(AutoKAN, exclude_args=['cls_model'])

    # Unit test for situation: Optuna with updated default config
    my_config = AutoKAN.get_default_config(h=12, backend='optuna')
    def my_config_new(trial):
        config = {**my_config(trial)}
        config.update({'max_steps': 2, 'val_check_steps': 1, 'input_size': 12})
        return config

    model = AutoKAN(h=12, config=my_config_new, backend='optuna', num_samples=1)
    assert model.config(MockTrial())['h'] == 12
    model.fit(dataset=setup_dataset)

    # Unit test for situation: Ray with updated default config
    my_config = AutoKAN.get_default_config(h=12, backend='ray')
    my_config['max_steps'] = 2
    my_config['val_check_steps'] = 1
    my_config['input_size'] = 12
    model = AutoKAN(h=12, config=my_config, backend='ray', num_samples=1, ray_options=RayOptions(cpus=1))
    model.fit(dataset=setup_dataset)