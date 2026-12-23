import pytest
import torch

from neuralforecast.auto import AutoTiDE, RayOptions, TiDE
from neuralforecast.common._base_auto import MockTrial
from neuralforecast.common._model_checks import check_model
from neuralforecast.losses.pytorch import MAE, MQLoss

from .test_helpers import check_args


def test_tide_model(suppress_warnings):
    check_model(TiDE, ["airpassengers"])


def test_autotide(setup_dataset):
    # Unit test to test that Auto* model contains all required arguments from BaseAuto
    check_args(AutoTiDE, exclude_args=['cls_model'])

    # Unit test for situation: Optuna with updated default config
    my_config = AutoTiDE.get_default_config(h=12, backend='optuna')
    def my_config_new(trial):
        config = {**my_config(trial)}
        config.update({'max_steps': 2, 'val_check_steps': 1, 'input_size': 12})
        return config

    model = AutoTiDE(h=12, config=my_config_new, backend='optuna', num_samples=1)
    assert model.config(MockTrial())['h'] == 12
    model.fit(dataset=setup_dataset)

    # Unit test for situation: Ray with updated default config
    my_config = AutoTiDE.get_default_config(h=12, backend='ray')
    my_config['max_steps'] = 2
    my_config['val_check_steps'] = 1
    my_config['input_size'] = 12
    model = AutoTiDE(h=12, config=my_config, backend='ray', num_samples=1, ray_options=RayOptions(cpus=1))
    model.fit(dataset=setup_dataset)


def _tide_and_batch(**kwargs):
    torch.manual_seed(0)
    h, input_size, batch_size = 4, 12, 3
    model = TiDE(
        h=h,
        input_size=input_size,
        hidden_size=16,
        hist_exog_list=["hist"],
        futr_exog_list=["futr"],
        stat_exog_list=["stat"],
        **kwargs,
    )
    batch = dict(
        insample_y=torch.randn(batch_size, input_size, 1),
        insample_mask=torch.ones(batch_size, input_size, 1),
        hist_exog=torch.randn(batch_size, input_size, 1),
        futr_exog=torch.randn(batch_size, input_size + h, 1),
        stat_exog=torch.randn(batch_size, 1),
    )
    return model.eval(), batch


@pytest.mark.parametrize("loss", [MAE(), MQLoss(level=[80])], ids=["MAE", "MQLoss"])
def test_tide_deep_path_and_exogenous_reach_the_forecast(loss):
    model, batch = _tide_and_batch(loss=loss)
    exog = ["hist_exog", "futr_exog", "stat_exog"]
    for name in exog:
        batch[name].requires_grad_(True)

    model(batch).square().sum().backward()

    for name, param in model.named_parameters():
        if name.startswith("loss."):  # fixed quantile levels
            continue
        assert param.grad is not None and param.grad.abs().max() > 0, name
    for name in exog:
        assert batch[name].grad.abs().max() > 0, name


@pytest.mark.parametrize("loss", [MAE(), MQLoss(level=[80])], ids=["MAE", "MQLoss"])
def test_tide_checkpoints_keep_their_temporal_decoder(loss, tmp_path):
    # A checkpoint saved with the normalized temporal decoder has no marker for it.
    legacy, batch = _tide_and_batch(loss=loss, _legacy_temporal_decoder_norm=True)
    with torch.no_grad():
        legacy.temporal_decoder.norm.weight.fill_(2.0)
        legacy.temporal_decoder.norm.bias.fill_(3.0)
    del legacy.hparams["_legacy_temporal_decoder_norm"]
    current, _ = _tide_and_batch(loss=loss)
    assert not current.temporal_decoder.layernorm

    for name, model in [("old", legacy), ("new", current)]:
        model.save(tmp_path / f"{name}.ckpt")
        loaded = TiDE.load(tmp_path / f"{name}.ckpt").eval()
        assert loaded.state_dict().keys() == model.state_dict().keys()
        with torch.no_grad():
            torch.testing.assert_close(loaded(batch), model(batch))
