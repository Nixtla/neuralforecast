import pytest
import torch

from neuralforecast.auto import AutoPatchTST, PatchTST, RayOptions
from neuralforecast.common._base_auto import MockTrial
from neuralforecast.common._model_checks import check_model

from .test_helpers import check_args


def test_patchtst_model(suppress_warnings):
    check_model(PatchTST, ["airpassengers"])


@pytest.mark.parametrize("res_attention", [True, False])
def test_patchtst_attention_dropout_only_in_training(res_attention):
    model = PatchTST(
        h=4,
        input_size=16,
        patch_len=4,
        stride=2,
        hidden_size=16,
        n_heads=2,
        dropout=0.0,
        fc_dropout=0.0,
        head_dropout=0.0,
        attn_dropout=0.5,
        res_attention=res_attention,
    )
    windows_batch = {"insample_y": torch.randn(3, 16, 1)}

    model.train()
    assert not torch.equal(model(windows_batch), model(windows_batch))
    model.eval()
    assert torch.equal(model(windows_batch), model(windows_batch))


def test_autopatchtst(setup_dataset):
    # Unit test to test that Auto* model contains all required arguments from BaseAuto
    check_args(AutoPatchTST, exclude_args=['cls_model'])

    # Unit test for situation: Optuna with updated default config
    my_config = AutoPatchTST.get_default_config(h=12, backend='optuna')
    def my_config_new(trial):
        config = {**my_config(trial)}
        config.update({'max_steps': 1, 'val_check_steps': 1, 'input_size': 12, 'hidden_size': 16})
        return config

    model = AutoPatchTST(h=12, config=my_config_new, backend='optuna', num_samples=1)
    assert model.config(MockTrial())['h'] == 12
    model.fit(dataset=setup_dataset)

    # Unit test for situation: Ray with updated default config
    my_config = AutoPatchTST.get_default_config(h=12, backend='ray')
    my_config['max_steps'] = 1
    my_config['val_check_steps'] = 1
    my_config['input_size'] = 12
    my_config['hidden_size'] = 16
    model = AutoPatchTST(h=12, config=my_config, backend='ray', num_samples=1, ray_options=RayOptions(cpus=1))
    model.fit(dataset=setup_dataset)