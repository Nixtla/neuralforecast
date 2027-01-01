import torch

from neuralforecast.auto import AutoFEDformer, FEDformer, RayOptions
from neuralforecast.common._base_auto import MockTrial
from neuralforecast.common._model_checks import check_model
from neuralforecast.models.fedformer import FourierBlock

from .test_helpers import check_args


def test_fourier_block_preserves_frequency_bins():
    block = FourierBlock(
        in_channels=16,
        out_channels=16,
        seq_len=16,
        modes=2,
        mode_select_method="low",
    )
    block.index = [3, 7]
    with torch.no_grad():
        block.weights1.fill_(1.0 + 0.0j)

    t = torch.arange(16, dtype=torch.float32)
    q = torch.zeros(1, 16, 8, 2)
    q[0, :, :, :] = torch.cos(2.0 * torch.pi * 3.0 * t / 16.0).view(16, 1, 1)

    out, _ = block(q, q, q, None)
    spec = torch.fft.rfft(out, dim=-1).abs().mean(dim=(0, 1, 2))
    assert spec[3] > 0
    other_bins = torch.cat([spec[:3], spec[4:]])
    torch.testing.assert_close(other_bins, torch.zeros_like(other_bins))


def test_fedformer_decoder_input_size_multiplier_below_half():
    model = FEDformer(
        h=1,
        input_size=10,
        hidden_size=16,
        conv_hidden_size=16,
        n_head=8,
        modes=32,
        decoder_input_size_multiplier=0.1,
        max_steps=1,
    )
    batch = {
        "insample_y": torch.randn(2, 10, 1),
        "outsample_y": torch.randn(2, 1, 1),
        "futr_exog": torch.empty(2, 11, 0),
        "hist_exog": torch.empty(2, 10, 0),
        "stat_exog": torch.empty(2, 0),
    }
    out = model(batch)
    assert out.shape == (2, 1, 1)
    assert torch.isfinite(out).all()


def test_fedformer(suppress_warnings):
    check_model(FEDformer, ["airpassengers"])


def test_autofedformer(setup_dataset):
    # Unit test to test that Auto* model contains all required arguments from BaseAuto
    check_args(AutoFEDformer, exclude_args=['cls_model'])

    # Unit test for situation: Optuna with updated default config
    my_config = AutoFEDformer.get_default_config(h=12, backend='optuna')
    def my_config_new(trial):
        config = {**my_config(trial)}
        config.update({'max_steps': 1, 'val_check_steps': 1, 'input_size': 12, 'hidden_size': 64})
        return config

    model = AutoFEDformer(h=12, config=my_config_new, backend='optuna', num_samples=1)
    assert model.config(MockTrial())['h'] == 12
    model.fit(dataset=setup_dataset)

    # Unit test for situation: Ray with updated default config
    my_config = AutoFEDformer.get_default_config(h=12, backend='ray')
    my_config['max_steps'] = 1
    my_config['val_check_steps'] = 1
    my_config['input_size'] = 12
    my_config['hidden_size'] = 64
    model = AutoFEDformer(h=12, config=my_config, backend='ray', num_samples=1, ray_options=RayOptions(cpus=1))
    model.fit(dataset=setup_dataset)
