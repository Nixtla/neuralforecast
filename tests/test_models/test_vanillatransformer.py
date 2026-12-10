import torch

from neuralforecast.auto import AutoVanillaTransformer, RayOptions, VanillaTransformer
from neuralforecast.common._base_auto import MockTrial
from neuralforecast.common._model_checks import check_model

from .test_helpers import check_args


def test_vanilla_transformer(suppress_warnings):
    check_model(VanillaTransformer, ["airpassengers"])

def test_autovanillatransformer(setup_dataset):
    dataset = setup_dataset
    # Unit test to test that Auto* model contains all required arguments from BaseAuto
    check_args(AutoVanillaTransformer, exclude_args=['cls_model'])

    # Unit test for situation: Optuna with updated default config
    my_config = AutoVanillaTransformer.get_default_config(h=12, backend='optuna')
    def my_config_new(trial):
        config = {**my_config(trial)}
        config.update({'max_steps': 1, 'val_check_steps': 1, 'input_size': 12, 'hidden_size': 8})
        return config

    model = AutoVanillaTransformer(h=12, config=my_config_new, backend='optuna', num_samples=1)
    assert model.config(MockTrial())['h'] == 12
    model.fit(dataset=dataset)

    # Unit test for situation: Ray with updated default config
    my_config = AutoVanillaTransformer.get_default_config(h=12, backend='ray')
    my_config['max_steps'] = 1
    my_config['val_check_steps'] = 1
    my_config['input_size'] = 12
    my_config['hidden_size'] = 8
    model = AutoVanillaTransformer(h=12, config=my_config, backend='ray', num_samples=1, ray_options=RayOptions(cpus=1))
    model.fit(dataset=dataset)


def test_vanilla_transformer_loads_checkpoint_with_positional_tables():
    torch.manual_seed(0)
    model = VanillaTransformer(h=12, input_size=24).eval()
    batch = dict(
        insample_y=torch.randn(2, 24, 1),
        futr_exog=None,
        hist_exog=None,
        stat_exog=None,
    )
    with torch.no_grad():
        expected = model(batch)

    # checkpoints saved before the tables were non-persistent still hold them
    state = model.state_dict()
    for name in (
        "enc_embedding.position_embedding.pe",
        "dec_embedding.position_embedding.pe",
    ):
        assert name not in state
        state[name] = torch.zeros_like(model.get_buffer(name))
    model.load_state_dict(state, strict=True)

    with torch.no_grad():
        torch.testing.assert_close(model(batch), expected)
