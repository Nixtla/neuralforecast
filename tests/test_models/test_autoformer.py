from neuralforecast.auto import AutoAutoformer, Autoformer, RayOptions
from neuralforecast.common._base_auto import MockTrial
from neuralforecast.common._model_checks import check_model

from .test_helpers import check_args


def test_autoformer(suppress_warnings):
    check_model(Autoformer, ["airpassengers"])

def test_autoautoformer(setup_dataset):
    # Unit test to test that Auto* model contains all required arguments from BaseAuto
    check_args(AutoAutoformer, exclude_args=['cls_model'])

    # Unit test for situation: Optuna with updated default config
    my_config = AutoAutoformer.get_default_config(h=12, backend='optuna')
    def my_config_new(trial):
        config = {**my_config(trial)}
        config.update({'max_steps': 1, 'val_check_steps': 1, 'input_size': 12, 'hidden_size': 8})
        return config

    model = AutoAutoformer(h=12, config=my_config_new, backend='optuna', num_samples=1)
    assert model.config(MockTrial())['h'] == 12
    model.fit(dataset=setup_dataset)

    # Unit test for situation: Ray with updated default config
    my_config = AutoAutoformer.get_default_config(h=12, backend='ray')
    my_config['max_steps'] = 1
    my_config['val_check_steps'] = 1
    my_config['input_size'] = 12
    my_config['hidden_size'] = 8
    model = AutoAutoformer(h=12, config=my_config, backend='ray', num_samples=1, ray_options=RayOptions(cpus=1))
    model.fit(dataset=setup_dataset)


def test_autocorrelation_preserves_odd_sequence_length():
    import torch
    from neuralforecast.models.autoformer import AutoCorrelation

    seq_len = 7
    queries = torch.zeros(1, seq_len, 1, 1)
    keys = torch.zeros(1, seq_len, 1, 1)
    values = torch.arange(seq_len, dtype=torch.float32).view(1, seq_len, 1, 1)
    queries[0, 0, 0, 0] = 1.0
    keys[0, 1, 0, 0] = 1.0

    # Unnormalized circular cross-correlation sum_t Q[t] K[(t - tau) % L]
    # peaks solely at lag tau = L - 1 = 6 with exact value 1.0.
    expected_corr = torch.zeros(1, seq_len, 1, 1)
    expected_corr[0, seq_len - 1, 0, 0] = 1.0
    # With factor=1, top_k = int(log(7)) = 1 selects lag 6 and rolls values by -6 (+1 mod 7).
    expected_out = torch.roll(values, shifts=1, dims=1)

    attn = AutoCorrelation(factor=1, output_attention=True)
    for training in (True, False):
        attn.train(training)
        out, corr = attn(queries, keys, values, attn_mask=None)
        assert out.shape == (1, seq_len, 1, 1)
        assert corr.shape == (1, seq_len, 1, 1)
        torch.testing.assert_close(corr, expected_corr, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out, expected_out, atol=1e-6, rtol=1e-6)
