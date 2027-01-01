import pytest
import torch

from neuralforecast.auto import AutoInformer, Informer, RayOptions
from neuralforecast.common._base_auto import MockTrial
from neuralforecast.common._model_checks import check_model
from neuralforecast.models.informer import ProbAttention

from .test_helpers import check_args


@pytest.mark.parametrize(
    "mask_flag, B, L_Q, L_K, H",
    [
        (False, 2, 4, 1, 2),
        (False, 1, 2, 1, 1),
        (False, 1, 1, 1, 1),
        (False, 2, 1, 4, 2),
        (True, 2, 1, 1, 2),
        (True, 1, 1, 1, 1),
    ],
)
def test_prob_attention_unit_lengths_and_singleton_dims(mask_flag, B, L_Q, L_K, H):
    attn = ProbAttention(mask_flag=mask_flag, factor=3, attention_dropout=0.0)
    q = torch.randn(B, L_Q, H, 4)
    k = torch.randn(B, L_K, H, 4)
    v = torch.randn(B, L_K, H, 4)

    out, _ = attn(q, k, v, None)
    assert out.shape == (B, H, L_Q, 4)
    assert torch.isfinite(out).all()


def test_informer_model():
    check_model(Informer, ["airpassengers"])

def test_autoinformer(setup_dataset):
    # Unit test to test that Auto* model contains all required arguments from BaseAuto
    check_args(AutoInformer, exclude_args=['cls_model'])

    # Unit test for situation: Optuna with updated default config
    my_config = AutoInformer.get_default_config(h=12, backend='optuna')
    def my_config_new(trial):
        config = {**my_config(trial)}
        config.update({'max_steps': 1, 'val_check_steps': 1, 'input_size': 12, 'hidden_size': 8})
        return config

    model = AutoInformer(h=12, config=my_config_new, backend='optuna', num_samples=1)
    assert model.config(MockTrial())['h'] == 12
    model.fit(dataset=setup_dataset)

    # Unit test for situation: Ray with updated default config
    my_config = AutoInformer.get_default_config(h=12, backend='ray')
    my_config['max_steps'] = 1
    my_config['val_check_steps'] = 1
    my_config['input_size'] = 12
    my_config['hidden_size'] = 8
    model = AutoInformer(h=12, config=my_config, backend='ray', num_samples=1, ray_options=RayOptions(cpus=1))
    model.fit(dataset=setup_dataset)