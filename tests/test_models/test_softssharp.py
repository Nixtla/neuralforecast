import torch

from neuralforecast.auto import AutoSOFTSSharp, RayOptions, SOFTSSharp
from neuralforecast.common._base_auto import MockTrial
from neuralforecast.common._model_checks import check_model
from neuralforecast.models.softssharp import PositionalEmbedding

from .test_helpers import check_args


def test_softssharp_model(suppress_warnings):
    check_model(SOFTSSharp, ["airpassengers"])


def test_autosoftssharp(setup_dataset):

    check_args(AutoSOFTSSharp, exclude_args=['cls_model'])

    my_config = AutoSOFTSSharp.get_default_config(h=12, n_series=1, backend='optuna')
    def my_config_new(trial):
        config = {**my_config(trial)}
        config.update({
            'max_steps': 1,
            'val_check_steps': 1,
            'input_size': 12,
            'hidden_size': 16,
            'd_core': 16,
        })
        return config

    model = AutoSOFTSSharp(h=12, n_series=1, config=my_config_new, backend='optuna', num_samples=1)
    assert model.config(MockTrial())['h'] == 12
    model.fit(dataset=setup_dataset)

    my_config = AutoSOFTSSharp.get_default_config(h=12, n_series=1, backend='ray')
    my_config['max_steps'] = 1
    my_config['val_check_steps'] = 1
    my_config['input_size'] = 12
    my_config['hidden_size'] = 16
    my_config['d_core'] = 16
    model = AutoSOFTSSharp(h=12, n_series=1, config=my_config, backend='ray', num_samples=1, ray_options=RayOptions(cpus=1))
    model.fit(dataset=setup_dataset)


def test_positional_embedding_ignores_legacy_saved_table():
    embedding = PositionalEmbedding(d_series=8, max_len=16)
    table = embedding.position_embedding.clone()
    assert "position_embedding" not in embedding.state_dict()

    legacy = {"position_embedding": torch.zeros_like(table)}
    embedding.load_state_dict(legacy, strict=True)

    torch.testing.assert_close(embedding.position_embedding, table, rtol=0, atol=0)
