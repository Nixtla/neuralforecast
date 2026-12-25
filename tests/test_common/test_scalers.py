import numpy as np
import pytest
import torch

from neuralforecast import NeuralForecast
from neuralforecast.common._scalers import (
    TemporalNorm,
    minmax1_statistics,
    minmax_statistics,
)
from neuralforecast.losses.pytorch import GMM, HuberLoss
from neuralforecast.models import NHITS, RNN
from neuralforecast.utils import AirPassengersDF as Y_df


# Unit test for masked predict filtering
# Declare synthetic batch to normalize
@pytest.mark.parametrize("scaler_type", [None, 'identity', 'standard', 'robust', 'minmax', 'minmax1', 'invariant', 'revin'])
def test_temporal_norm(scaler_type):
    x1 = 10**0 * np.arange(36)[:, None]
    x2 = 10**1 * np.arange(36)[:, None]

    np_x = np.concatenate([x1, x2], axis=1)
    np_x = np.repeat(np_x[None, :,:], repeats=2, axis=0)
    np_x[0,:,:] = np_x[0,:,:] + 100

    np_mask = np.ones(np_x.shape)
    np_mask[:, -12:, :] = 0

    # Validate scalers
    x = 1.0*torch.tensor(np_x).unsqueeze(-1)
    mask = torch.tensor(np_mask).unsqueeze(-1)
    scaler = TemporalNorm(scaler_type=scaler_type, dim=1, num_features=np_x.shape[-1])
    x_scaled = scaler.transform(x=x, mask=mask)
    x_recovered = scaler.inverse_transform(x_scaled)
    assert torch.allclose(x, x_recovered, atol=1e-3), f'Recovered data is not the same as original with {scaler_type}'

@pytest.mark.parametrize("scaler_type", ['standard', 'robust', 'minmax', 'minmax1'])
def test_temporal_norm_fully_masked_window(scaler_type):
    np_x = np.arange(36, dtype=np.float32)[None, :, None]
    np_mask = np.zeros(np_x.shape, dtype=np.float32)

    x = torch.tensor(np_x)
    mask = torch.tensor(np_mask)
    scaler = TemporalNorm(scaler_type=scaler_type, dim=1, num_features=np_x.shape[-1])
    x_scaled = scaler.transform(x=x, mask=mask)
    x_recovered = scaler.inverse_transform(x_scaled)
    assert torch.isfinite(x_scaled).all(), f'Scaled data is not finite with {scaler_type}'
    assert torch.isfinite(x_recovered).all(), f'Recovered data is not finite with {scaler_type}'
    assert torch.allclose(x, x_recovered, atol=1e-3), f'Recovered data is not the same as original with {scaler_type}'

@pytest.mark.parametrize("statistics", [minmax_statistics, minmax1_statistics])
def test_minmax_fallback_stays_in_the_empty_window(statistics):
    # Window 0 is fully masked; window 1 has a NaN at a valid point, which is
    # ignored like a masked one, as the standard and robust scalers do.
    x = torch.tensor([[5.0, 6.0, 9.0, 7.0], [1.0, 4.0, float("nan"), 3.0]]).unsqueeze(-1)
    mask = torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 1.0]]).unsqueeze(-1)
    x_min, x_range = statistics(x, mask, dim=1)
    torch.testing.assert_close(x_min.flatten(), torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(x_range.flatten(), torch.tensor([1.0, 2.0]) + 1e-6)

@pytest.fixture
def base_model_params():
    """Common parameters for all models in revin tests."""
    return {
        'h': 12,
        'input_size': 24,
        'max_steps': 1,
        'early_stop_patience_steps': 10,
        'val_check_steps': 50,
        'scaler_type': 'revin',
        'learning_rate': 1e-3
    }


class TestRevinScaler:
    """Test suite for revin scaler functionality across different models."""

    def _run_cross_validation_test(self, model):
        """Helper method to run cross validation test for any model."""
        nf = NeuralForecast(models=[model], freq='MS')
        Y_hat_df = nf.cross_validation(df=Y_df, val_size=12, n_windows=1)

        assert Y_hat_df is not None
        # The model name is used as the prediction column
        model_name = model.__class__.__name__
        assert model_name in Y_hat_df.columns, f"Prediction column {model_name} should be in output"
        assert 'y' in Y_hat_df.columns, "True values column 'y' should be in output"
        assert Y_hat_df.shape[0] > 0, "Should have predictions"
        return Y_hat_df

    def test_nhits_with_huber_loss_basic(self, base_model_params):
        """Test NHITS model with Huber loss (no exogenous variables)."""
        model = NHITS(
            loss=HuberLoss(),
            **base_model_params
        )
        self._run_cross_validation_test(model)

    def test_nhits_with_huber_loss_different_configs(self, base_model_params):
        """Test NHITS model with Huber loss and different configurations."""
        # Test with different input sizes
        configs = [
            {'input_size': 12},
            {'input_size': 36},
            {'learning_rate': 5e-4}
        ]

        for config in configs:
            params = base_model_params.copy()
            params.update(config)
            model = NHITS(
                loss=HuberLoss(),
                **params
            )
            self._run_cross_validation_test(model)

    def test_nhits_with_gmm_loss(self, base_model_params):
        """Test NHITS model with GMM loss."""
        model = NHITS(
            loss=GMM(n_components=10, level=[90]),
            **base_model_params
        )
        self._run_cross_validation_test(model)

    def test_rnn_with_huber_loss(self, base_model_params):
        """Test RNN model with Huber loss."""
        model = RNN(
            loss=HuberLoss(),
            **base_model_params
        )
        self._run_cross_validation_test(model)


def test_base_model_identity_normalization_fast_path_preserves_state():
    # Directly exercises BaseModel._normalization/_inv_normalization/_get_loc_scale
    # (identity fast path) rather than only TemporalNorm.
    import numpy as np
    import pandas as pd

    model = NHITS(
        h=2,
        input_size=4,
        scaler_type="identity",
        max_steps=1,
        hist_exog_list=["x1"],
        stack_types=["identity"],
        n_blocks=[1],
        mlp_units=[[4, 4]],
        n_freq_downsample=[1],
    )
    temporal = torch.randn(4, 6, 3, 2)  # [Ws, L+h, C, n_series]
    temporal_cols = pd.Index(["y", "available_mask", "x1"])
    windows = {"temporal": temporal.clone(), "temporal_cols": temporal_cols.copy()}
    y_idx = np.array([0])

    out = model._normalization(windows, y_idx)
    assert torch.equal(out["temporal"], temporal)
    # temporal_data selects [y, x1] => 2 channels; dim=1 collapsed
    assert model.scaler.x_shift.shape == (4, 1, 2, 2)
    assert model.scaler.x_scale.shape == (4, 1, 2, 2)
    assert model.scaler.x_shift.dtype == torch.float32
    assert model.scaler.x_scale.dtype == torch.float32
    assert model.scaler.x_shift.device == temporal.device
    assert torch.all(model.scaler.x_shift == 0)
    assert torch.all(model.scaler.x_scale == 1)

    y_hat = torch.randn(4, 2, 1, 2)
    inv = model._inv_normalization(y_hat.clone(), y_idx)
    assert torch.equal(inv, y_hat)

    y_loc, y_scale = model._get_loc_scale(y_idx, add_channel_dim=True)
    assert y_loc.shape == (4, 1, 1, 2, 1)
    assert y_scale.shape == (4, 1, 1, 2, 1)
    assert torch.all(y_loc == 0)
    assert torch.all(y_scale == 1)

    # Non-identity scaler must NOT take the fast path.
    model_std = NHITS(
        h=2,
        input_size=4,
        scaler_type="standard",
        max_steps=1,
        hist_exog_list=["x1"],
        stack_types=["identity"],
        n_blocks=[1],
        mlp_units=[[4, 4]],
        n_freq_downsample=[1],
    )
    windows_std = {"temporal": temporal.clone(), "temporal_cols": temporal_cols.copy()}
    out_std = model_std._normalization(windows_std, y_idx)
    assert not torch.equal(out_std["temporal"], temporal)  # standardized
    assert model_std.scaler.x_shift.shape == (4, 1, 2, 2)
    assert model_std.scaler.x_scale.shape == (4, 1, 2, 2)


def _masked_mean_reference(x, mask, dim=-1, keepdim=True):
    # Reference: pre-#1709 nanmean implementation.
    x_nan = x.masked_fill(mask < 1, float("nan"))
    x_mean = x_nan.nanmean(dim=dim, keepdim=keepdim)
    return torch.nan_to_num(x_mean, nan=0.0)


def _std_statistics_reference(x, mask, dim=-1, eps=1e-6):
    x_means = _masked_mean_reference(x=x, mask=mask, dim=dim)
    x_stds = torch.sqrt(
        _masked_mean_reference(x=(x - x_means) ** 2, mask=mask, dim=dim)
    )
    x_stds[x_stds == 0] = 1.0
    return x_means, x_stds + eps


@pytest.mark.parametrize("dim", [1, -1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_masked_mean_semantics_match_reference(dim, dtype):
    from neuralforecast.common._scalers import masked_mean, std_statistics

    torch.manual_seed(0)
    x = torch.randn(4, 6, 3, 2, dtype=dtype)
    mask = torch.ones_like(x)
    cases = []
    # normal + 5% masked
    m = mask.clone()
    m[torch.rand_like(x.float()) < 0.05] = 0
    cases.append((x.clone(), m))
    # all-masked
    cases.append((x.clone(), torch.zeros_like(x)))
    # all-NaN with mask==1
    cases.append((torch.full_like(x, float("nan")), torch.ones_like(x)))
    # mixed NaN with mask==1
    x_nan = x.clone()
    x_nan[0, 0, 0, 0] = float("nan")
    x_nan[1, 2, 1, 0] = float("nan")
    cases.append((x_nan, torch.ones_like(x)))
    # fractional mask (must keep mask<1 semantics)
    m_frac = torch.ones_like(x)
    m_frac[0, 0, 0, 0] = 0.5
    m_frac[0, 1, 0, 0] = float("nan")
    cases.append((x.clone(), m_frac))
    # +/-inf parity
    x_inf = x.clone()
    x_inf[0, 1, 0, 0] = float("inf")
    x_inf[0, 2, 0, 0] = float("-inf")
    cases.append((x_inf, torch.ones_like(x)))
    # broadcast mask [B,T,1,S]
    x_b = torch.randn(4, 6, 3, 2, dtype=dtype)
    m_b = (torch.rand(4, 6, 1, 2) > 0.2).to(dtype)
    cases.append((x_b, m_b))

    for x_case, m_case in cases:
        out = masked_mean(x_case, m_case, dim=dim)
        ref = _masked_mean_reference(x_case, m_case, dim=dim)
        assert torch.equal(torch.isnan(out), torch.isnan(ref))
        assert torch.allclose(
            out.nan_to_num(0.0), ref.nan_to_num(0.0), atol=1e-6, rtol=1e-6
        )

        s_mean, s_std = std_statistics(x_case, m_case, dim=dim)
        r_mean, r_std = _std_statistics_reference(x_case, m_case, dim=dim)
        assert torch.allclose(s_mean, r_mean, atol=1e-6, rtol=1e-6)
        assert torch.allclose(s_std, r_std, atol=1e-6, rtol=1e-6)


def test_masked_mean_float16_bfloat16_parity():
    from neuralforecast.common._scalers import masked_mean, std_statistics

    torch.manual_seed(0)
    for dtype in (torch.float16, torch.bfloat16):
        x = torch.randn(8, 16, 2, dtype=torch.float32).to(dtype)
        mask = (torch.rand(8, 16, 1) > 0.2).to(dtype)
        x[0, 0, 0] = float("nan")
        tol = (
            2e-3 if dtype == torch.float16 else 1e-2
        )  # bf16 has lower mantissa precision
        out = masked_mean(x, mask, dim=1)
        ref = _masked_mean_reference(x, mask, dim=1)
        assert out.dtype == x.dtype
        assert torch.allclose(
            out.float().nan_to_num(0.0), ref.float().nan_to_num(0.0), atol=tol, rtol=tol
        )
        sm, ss = std_statistics(x, mask, dim=1)
        rm, rs = _std_statistics_reference(x, mask, dim=1)
        assert sm.dtype == x.dtype and ss.dtype == x.dtype
        assert torch.allclose(sm.float(), rm.float(), atol=tol, rtol=tol)
        assert torch.allclose(ss.float(), rs.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize("path", ["normal", "mixed_nan", "all_masked"])
def test_masked_mean_autograd_matches_reference(path):
    from neuralforecast.common._scalers import masked_mean

    torch.manual_seed(1)
    x_ref = torch.randn(4, 6, 3, dtype=torch.float32)
    mask = torch.ones_like(x_ref)
    if path == "normal":
        mask[torch.rand_like(x_ref) < 0.2] = 0
    elif path == "mixed_nan":
        x_ref[0, 0, 0] = float("nan")
        mask[1, 2, 1] = 0
    else:
        mask = torch.zeros_like(x_ref)

    x1 = x_ref.clone().requires_grad_(True)
    x2 = x_ref.clone().requires_grad_(True)
    out = masked_mean(x1, mask, dim=1)
    ref = _masked_mean_reference(x2, mask, dim=1)
    loss = out.nan_to_num(0.0).sum()
    loss_ref = ref.nan_to_num(0.0).sum()
    loss.backward()
    loss_ref.backward()
    assert x1.grad is not None and x2.grad is not None
    assert torch.isfinite(x1.grad).all()
    assert torch.equal(torch.isnan(x1.grad), torch.isnan(x2.grad))
    assert torch.allclose(
        x1.grad.nan_to_num(0.0), x2.grad.nan_to_num(0.0), atol=1e-6, rtol=1e-6
    )


def test_identity_normalization_fast_path_preserves_state():
    # Confirms identity fast path sets x_shift/x_scale like identity_statistics
    # and inverse/get_loc_scale remain consistent.
    torch.manual_seed(0)
    x = torch.randn(2, 8, 3, 1)
    mask = torch.ones(2, 8, 1, 1)
    mask[:, -2:, :, :] = 0
    scaler = TemporalNorm(scaler_type="identity", dim=1, num_features=3)
    z = scaler.transform(x=x, mask=mask)
    assert torch.allclose(z, x)
    assert scaler.x_shift.shape == (2, 1, 3, 1)
    assert scaler.x_scale.shape == (2, 1, 3, 1)
    assert torch.all(scaler.x_shift == 0)
    assert torch.all(scaler.x_scale == 1)
    x_back = scaler.inverse_transform(z)
    assert torch.allclose(x_back, x)
