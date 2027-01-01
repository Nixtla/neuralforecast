import torch

from neuralforecast.auto import AutoBiTCN, BiTCN, RayOptions
from neuralforecast.common._base_auto import MockTrial
from neuralforecast.common._model_checks import check_model

from .test_helpers import check_args


def test_bitcn_input_size_one():
    model = BiTCN(
        h=4,
        input_size=1,
        hidden_size=8,
        hist_exog_list=["h1"],
        stat_exog_list=["s1"],
        futr_exog_list=["f1"],
        max_steps=1,
    )
    assert model.n_layers_bwd == 0
    batch = {
        "insample_y": torch.randn(2, 1, 1),
        "outsample_y": torch.randn(2, 4, 1),
        "hist_exog": torch.randn(2, 1, 1),
        "stat_exog": torch.randn(2, 1),
        "futr_exog": torch.randn(2, 5, 1),
    }
    out = model(batch)
    assert out.shape == (2, 4, 1)
    assert torch.isfinite(out).all()


def test_bitcn(suppress_warnings):
    check_model(BiTCN, ["airpassengers"])


def test_autobitcn(setup_dataset):
    dataset = setup_dataset


    # Unit test to test that Auto* model contains all required arguments from BaseAuto
    check_args(AutoBiTCN, exclude_args=['cls_model'])

    # Unit test for situation: Optuna with updated default config
    my_config = AutoBiTCN.get_default_config(h=12, backend='optuna')
    def my_config_new(trial):
        config = {**my_config(trial)}
        config.update({'max_steps': 1, 'val_check_steps': 1, 'input_size': 12, 'hidden_size': 8})
        return config

    model = AutoBiTCN(h=12, config=my_config_new, backend='optuna', num_samples=1)
    assert model.config(MockTrial())['h'] == 12
    model.fit(dataset=dataset)

    # Unit test for situation: Ray with updated default config
    my_config = AutoBiTCN.get_default_config(h=12, backend='ray')
    my_config['max_steps'] = 1
    my_config['val_check_steps'] = 1
    my_config['input_size'] = 12
    my_config['hidden_size'] = 8
    model = AutoBiTCN(h=12, config=my_config, backend='ray', num_samples=1, ray_options=RayOptions(cpus=1))
    model.fit(dataset=dataset)