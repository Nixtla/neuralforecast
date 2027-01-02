import warnings

import torch

import pytest

from neuralforecast.losses.pytorch import (
    BaseISQF,
    MAE,
    MAPE,
    MASE,
    MQLoss,
    MSE,
    GMM,
    NBMM,
    PMM,
    RMSE,
    SMAPE,
    DistributionLoss,
    FreDF,
    HuberMQLoss,
    HuberIQLoss,
    IQLoss,
    QuantileLoss,
    TukeyLoss,
    sCRPS,
    _divide_no_nan,
    _weighted_mean,
    weighted_average,
)


# Unit tests to check MQLoss' stored quantiles
# attribute is correctly instantiated
def test_MQLoss_level():
    check = MQLoss(level=[80, 90])
    assert len(check.quantiles) == 5


def test_MQLoss_quantiles():
    check = MQLoss(quantiles=[0.0100, 0.1000, 0.5, 0.9000, 0.9900])
    assert len(check.quantiles) == 5

    check = MQLoss(quantiles=[0.0100, 0.1000, 0.9000, 0.9900])
    assert len(check.quantiles) == 4


# Unit tests
# Check that default quantile is set to 0.5 at initialization
def test_IQLoss_default_and_update_quantile():
    check = IQLoss()
    assert check.q == 0.5

    check.update_quantile([0.7])
    assert check.q == 0.7


# Unit tests to check DistributionLoss' stored quantiles
# attribute is correctly instantiated
def test_DistributionLoss_level():
    check = DistributionLoss(distribution="Normal", level=[80, 90])
    assert len(check.quantiles), 5


@pytest.mark.parametrize(
    "loss",
    [
        DistributionLoss("Normal", level=[80]),
        DistributionLoss("Normal", quantiles=[0.2, 0.8]),
        PMM(level=[80]),
        GMM(level=[80]),
        NBMM(level=[80]),
    ],
    ids=["DistributionLoss-level", "DistributionLoss-quantiles", "PMM", "GMM", "NBMM"],
)
def test_update_quantile_none_restores_constructor_quantiles(loss):
    quantiles = loss.quantiles.detach().clone()
    output_names = list(loss.output_names)

    loss.update_quantile(q=[0.1, 0.9])
    assert loss.output_names != output_names

    loss.update_quantile(q=None)
    assert torch.equal(loss.quantiles, quantiles)
    assert loss.output_names == output_names


def test_DistributionLoss_quantiles():
    check = DistributionLoss(
        distribution="Normal", quantiles=[0.0100, 0.1000, 0.5, 0.9000, 0.9900]
    )
    assert len(check.quantiles) == 5

    check = DistributionLoss(
        distribution="Normal", quantiles=[0.0100, 0.1000, 0.9000, 0.9900]
    )
    assert len(check.quantiles) == 4


# Unit tests to check DistributionLoss' horizon weight
def test_DistributionLoss_horizon_weight():
    batch_size, horizon, n_outputs = 10, 3, 2
    y_hat = torch.rand(batch_size, horizon, n_outputs).chunk(2, dim=-1)
    y = torch.rand(batch_size, horizon, 1)
    y_loc = torch.rand(batch_size, 1, 1)
    y_scale = torch.rand(batch_size, 1, 1)

    loss = DistributionLoss(distribution="Normal", level=[80, 90])
    loss_with_hweights = DistributionLoss(
        distribution="Normal", level=[80, 90], horizon_weight=torch.ones(horizon)
    )

    distr_args = loss.scale_decouple(y_hat, y_loc, y_scale)
    distr_args_weighted = loss_with_hweights.scale_decouple(y_hat, y_loc, y_scale)

    assert loss(y, distr_args) == loss_with_hweights(y, distr_args_weighted)


# Unit tests to check PMM's stored quantiles
# attribute is correctly instantiated
def test_PMM_level():
    check = PMM(n_components=2, level=[80, 90])
    assert len(check.quantiles) == 5


def test_PMM_quantiles():
    check = PMM(n_components=2, quantiles=[0.0100, 0.1000, 0.5, 0.9000, 0.9900])
    assert len(check.quantiles) == 5

    check = PMM(n_components=2, quantiles=[0.0100, 0.1000, 0.9000, 0.9900])
    assert len(check.quantiles) == 4


# Unit tests to check NBMM anchors its mean on loc and scale
def _NBMM_distr_args(weighted, raw_mu, raw_alpha, loc, scale):
    loss = NBMM(n_components=1, weighted=weighted)
    raw = [raw_mu, raw_alpha] + ([0.0] if weighted else [])
    out = torch.tensor(raw).repeat(1, 3, 1).requires_grad_()
    distr_args = loss.scale_decouple(
        loss.domain_map(out),
        loc=torch.full((1, 3, 1), loc),
        scale=torch.full((1, 3, 1), scale),
    )
    return loss, out, distr_args


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("scale", [1.0, 4.0])
@pytest.mark.parametrize("loc", [100.0, 0.0, -5.0])
def test_NBMM_mean_and_total_count_anchored_on_loc_and_scale(loc, scale, weighted):
    raw_mu, raw_alpha = 3.0, 0.5
    loss, out, distr_args = _NBMM_distr_args(weighted, raw_mu, raw_alpha, loc, scale)
    distr = loss.get_distribution(distr_args)

    softplus = torch.nn.functional.softplus
    expected_mean = softplus(torch.tensor(raw_mu * scale + loc)).item()
    expected_total_count = (
        (softplus(torch.tensor(raw_alpha)) + 1e-8) / (scale + 1)
    ) ** -1
    total_count = distr_args[0]
    assert distr.mean.flatten()[0].item() == pytest.approx(expected_mean, rel=1e-4)
    assert total_count.flatten()[0].item() == pytest.approx(
        expected_total_count.item(), rel=1e-5
    )

    # loc = 0 comes from the identity scaler, negative loc from a standard
    # scaler on negative data; the mean must stay learnable in both cases.
    y = torch.full((1, 3, 1), 50.0)
    (grad,) = torch.autograd.grad(loss(y=y, distr_args=distr_args), out)
    assert grad[0, 0, 0].item() != 0.0


@pytest.mark.parametrize("weighted", [False, True])
def test_NBMM_mean_has_no_floor(weighted):
    loss, _, distr_args = _NBMM_distr_args(weighted, -30.0, 0.0, loc=0.0, scale=1.0)

    assert loss.get_distribution(distr_args).mean.flatten()[0].item() < 1e-6


# Unit tests to check the mixture losses sample from the mixture
def _mixture_distr_args(loss_cls, weighted, B=4, h=6, seed=0):
    torch.manual_seed(seed)
    loss = loss_cls(n_components=3, weighted=weighted)
    out = loss.domain_map(torch.randn(B, h, loss.outputsize_multiplier))
    distr_args = loss.scale_decouple(
        out, loc=torch.full((B, h, 1), 50.0), scale=torch.full((B, h, 1), 5.0)
    )
    return loss, distr_args


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("loss_cls", [PMM, GMM, NBMM])
def test_mixture_sample_matches_mixture_moments(loss_cls, weighted):
    B, h = 4, 6
    loss, distr_args = _mixture_distr_args(loss_cls, weighted, B=B, h=h)
    distr = loss.get_distribution(distr_args)
    num_samples = 4000

    torch.manual_seed(1)
    samples, sample_mean, quants = loss.sample(distr_args, num_samples=num_samples)

    assert samples.shape == (B, h, 1, num_samples)
    assert sample_mean.shape == (B, h, 1, 1)
    assert quants.shape == (B, h, 1, len(loss.quantiles))
    mean, var = distr.mean, distr.variance
    z = (samples.mean(-1) - mean) / (var / num_samples).sqrt()
    assert z.abs().max() < 5
    assert (samples.var(-1) / var).mean().item() == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize("loss_cls", [PMM, GMM, NBMM])
def test_mixture_sample_picks_components_by_weight(loss_cls):
    # Two components far apart, weighted 1:3. Every draw must come from one
    # of them, and three quarters from the second.
    shape = (2, 3, 1)
    weights = torch.tensor([0.25, 0.75]).expand(*shape, 2)
    if loss_cls is PMM:
        distr_args = (torch.tensor([1.0, 1000.0]).expand(*shape, 2), weights)
    elif loss_cls is GMM:
        means = torch.tensor([0.0, 1000.0]).expand(*shape, 2)
        distr_args = (means, torch.ones(*shape, 2), weights)
    else:
        # total_count 100, means 1 and 1000
        probs = torch.tensor([1 / 101, 10 / 11]).expand(*shape, 2)
        distr_args = (torch.full((*shape, 2), 100.0), probs, weights)
    loss = loss_cls(n_components=2, weighted=True)

    torch.manual_seed(0)
    samples, _, _ = loss.sample(distr_args, num_samples=5000)

    high = samples > 500
    assert torch.all(torch.where(high, samples > 600, samples < 50))
    assert high.float().mean().item() == pytest.approx(0.75, abs=0.02)


# Unit tests
# Check that default quantile is set to 0.5 at initialization
def test_HuberIQLoss_init_and_update():
    check = HuberIQLoss()
    assert check.q == 0.5

    check.update_quantile([0.7])
    assert check.q == 0.7


# Once predict() has fixed the quantile, eval mode keeps using it and
# training mode samples quantiles again.
@pytest.mark.parametrize("loss_cls", [IQLoss, HuberIQLoss])
def test_IQLoss_samples_quantiles_in_train_mode_after_update_quantile(loss_cls):
    check = loss_cls()
    y_hat = torch.zeros(4, 3, 1)

    check.update_quantile([0.7])
    check.eval()
    check.domain_map(y_hat)
    assert check.q == 0.7

    check.train()
    check.domain_map(y_hat)
    assert isinstance(check.q, torch.Tensor)
    assert not check.has_predicted


# Each 1 is an error, there are 6 datapoints.
def test_MAE_complete_mask():
    y = torch.Tensor([[0, 0, 0], [0, 0, 0]]).unsqueeze(-1)
    y_hat = torch.Tensor([[0, 0, 1], [1, 0, 1]]).unsqueeze(-1)

    # Complete mask and horizon_weight
    mask = torch.Tensor([[1, 1, 1], [1, 1, 1]]).unsqueeze(-1)
    horizon_weight = torch.Tensor([1, 1, 1])

    mae = MAE(horizon_weight=horizon_weight)
    loss = mae(y=y, y_hat=y_hat, mask=mask)
    assert loss == (3 / 6), "Should be 3/6"


# Incomplete mask and complete horizon_weight
def test_MAE_incomplete_mask():
    # Only 1 error and points is masked.
    y = torch.Tensor([[0, 0, 0], [0, 0, 0]]).unsqueeze(-1)
    y_hat = torch.Tensor([[0, 0, 1], [1, 0, 1]]).unsqueeze(-1)

    mask = torch.Tensor([[1, 1, 1], [0, 1, 1]]).unsqueeze(-1)
    horizon_weight = torch.Tensor([1, 1, 1])
    mae = MAE(horizon_weight=horizon_weight)
    loss = mae(y=y, y_hat=y_hat, mask=mask)
    assert loss == (2 / 5), "Should be 2/5"

    # Complete mask and incomplete horizon_weight
    mask = torch.Tensor([[1, 1, 1], [1, 1, 1]]).unsqueeze(-1)
    horizon_weight = torch.Tensor([1, 1, 0])  # 2 errors and points are masked.
    mae = MAE(horizon_weight=horizon_weight)
    loss = mae(y=y, y_hat=y_hat, mask=mask)
    assert loss == (1 / 4), "Should be 1/4"

    # Incomplete mask and incomplete horizon_weight
    mask = torch.Tensor([[0, 1, 1], [1, 1, 1]]).unsqueeze(-1)
    horizon_weight = torch.Tensor([1, 1, 0])  # 2 errors are masked, and 3 points.
    mae = MAE(horizon_weight=horizon_weight)
    loss = mae(y=y, y_hat=y_hat, mask=mask)
    assert loss == (1 / 3), "Should be 1/3"


def test_duplicate_level_and_quantiles_dedup():
    # Duplicate levels should be deduplicated with a warning
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        check = MQLoss(level=[80, 80])
        assert len(w) == 1
        assert "Duplicate levels" in str(w[0].message)
    # [80] produces lo-80 and hi-80, plus median -> 3 quantiles
    assert len(check.quantiles) == 3

    # Duplicate quantiles should be deduplicated with a warning
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        check = MQLoss(quantiles=[0.1, 0.1, 0.5, 0.9])
        assert len(w) == 1
        assert "Duplicate quantiles" in str(w[0].message)
    assert len(check.quantiles) == 3

    # No duplicates should produce no warning
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        check = MQLoss(level=[80, 90])
        assert len(w) == 0
    assert len(check.quantiles) == 5


def test_fredf_alpha0_equals_mse():
    """When alpha=0, FreDF should reduce to pure time-domain MSE."""
    loss_fn = FreDF(alpha=0.0)

    y = torch.tensor([[[1.0], [2.0], [3.0]]])  # [1, 3, 1]
    y_hat = torch.tensor([[[2.0], [2.0], [2.0]]])

    loss = loss_fn(y, y_hat)

    # MSE = mean((1-2)^2, (2-2)^2, (3-2)^2) = mean(1, 0, 1) = 2/3
    expected = torch.tensor(2.0 / 3.0)
    assert torch.isclose(loss, expected, atol=1e-5), (
        f"Expected {expected.item():.6f}, got {loss.item():.6f}"
    )


def test_fredf_alpha1_equals_freq_mae():
    """When alpha=1, FreDF should reduce to pure frequency-domain MAE."""
    loss_fn = FreDF(alpha=1.0)

    y = torch.tensor([[[1.0], [2.0], [3.0]]])  # [1, 3, 1]
    y_hat = torch.tensor([[[2.0], [2.0], [2.0]]])

    loss = loss_fn(y, y_hat)

    # rfft(y)     = [6+0j, -1.5+0.866j]
    # rfft(y_hat) = [6+0j, 0+0j]
    # |diff|      = [0.0, 1.732]
    # MAE         = mean(0.0, 1.732) = 0.866
    expected = torch.tensor(0.866025)
    assert torch.isclose(loss, expected, atol=1e-4), (
        f"Expected {expected.item():.6f}, got {loss.item():.6f}"
    )


def test_fredf_perfect_forecast_zero_loss():
    """Perfect forecast should give zero loss for any alpha."""
    y = torch.tensor([[[1.0], [2.0], [3.0]]])

    for alpha in [0.0, 0.5, 1.0]:
        loss_fn = FreDF(alpha=alpha)
        loss = loss_fn(y, y)
        assert torch.isclose(loss, torch.tensor(0.0), atol=1e-6), (
            f"alpha={alpha}: expected 0.0, got {loss.item():.6f}"
        )


# ---------------------------------------------------------------------------
# Non-finite losses must survive the reduction (issue #1601).
#
# `_divide_no_nan` used to sanitize the quotient rather than guard the
# denominator, so any inf/nan loss reduced to 0.0 -- the lowest possible value.
# A diverged trial then won every Auto search it took part in.
# ---------------------------------------------------------------------------


def test_divide_no_nan_guards_denominator_only():
    a = torch.tensor([1.0, 1.0, float("inf"), float("-inf"), float("nan")])
    b = torch.tensor([0.0, 2.0, 2.0, 2.0, 2.0])

    out = _divide_no_nan(a, b)

    assert out[0] == 0.0, "division by zero should yield 0"
    assert out[1] == 0.5
    assert torch.isposinf(out[2]), "an infinite numerator must be preserved"
    assert torch.isneginf(out[3]), "a -inf numerator must be preserved"
    assert torch.isnan(out[4]), "a nan numerator must be preserved"


def test_divide_no_nan_no_nan_gradient_on_zero_denominator():
    a = torch.tensor([1.0, 1.0], requires_grad=True)
    b = torch.tensor([0.0, 2.0])

    _divide_no_nan(a, b).sum().backward()

    assert torch.isfinite(a.grad).all(), "zero denominator must not poison backward"
    assert a.grad.tolist() == [0.0, 0.5]


@pytest.mark.parametrize(
    "loss_cls",
    [
        MAE,
        MSE,
        RMSE,
        MAPE,
        lambda: QuantileLoss(q=0.5),
        lambda: TukeyLoss(normalize=False),
    ],
)
@pytest.mark.parametrize("bad_value", [float("inf"), float("-inf"), float("nan")])
def test_losses_do_not_hide_diverged_predictions(loss_cls, bad_value):
    y = torch.tensor([[[10.0], [20.0]]])
    y_hat = torch.full_like(y, bad_value)

    loss = loss_cls()(y=y, y_hat=y_hat)

    assert not torch.isfinite(loss), f"{loss_cls} reported {loss.item()}"


def test_masked_out_infinity_does_not_leak():
    # The masked-out point is +inf; inf * 0 = nan would contaminate the whole
    # reduction, so zero-weight entries have to be dropped before multiplying.
    y = torch.tensor([[[10.0], [20.0]]])
    y_hat = torch.tensor([[[11.0], [float("inf")]]])
    mask = torch.tensor([[[1.0], [0.0]]])

    loss = MAE()(y=y, y_hat=y_hat, mask=mask)

    assert loss == 1.0, "only the unmasked point should count"


def test_fully_masked_batch_is_zero():
    y = torch.tensor([[[10.0], [20.0]]])
    y_hat = torch.tensor([[[11.0], [21.0]]])

    loss = MAE()(y=y, y_hat=y_hat, mask=torch.zeros_like(y))

    assert loss == 0.0, "no weighted points means no loss, not a division by zero"


def test_weighted_mean_normalizes_by_total_weight():
    losses = torch.tensor([1.0, 3.0])
    weights = torch.tensor([0.25, 0.25])

    # Total weight is 0.5, so the mean is 2.0 -- not 1.0, which is what
    # clamping the denominator to a minimum of 1 would give.
    assert _weighted_mean(losses=losses, weights=weights) == 2.0


def test_weighted_average_normalizes_by_total_weight():
    x = torch.tensor([1.0, 3.0])
    weights = torch.tensor([0.25, 0.25])

    assert weighted_average(x, weights=weights) == 2.0


def test_weighted_average_honors_dim_zero():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    weights = torch.ones_like(x)

    # dim=0 is falsy; a truthiness check silently reduced over everything.
    assert weighted_average(x, weights=weights, dim=0).tolist() == [2.0, 3.0]


def test_weighted_average_zero_weights_is_zero():
    x = torch.tensor([float("nan"), float("inf")])

    assert weighted_average(x, weights=torch.zeros(2)) == 0.0


# ---------------------------------------------------------------------------
# ...while the deliberate divide-by-zero skips stay intact. These guard the
# regressions that a naive fix to `_divide_no_nan` introduces.
# ---------------------------------------------------------------------------


def test_mape_skips_zero_targets():
    # scale = 1 / |y|, so y == 0 contributes nothing rather than inf.
    y = torch.tensor([[[0.0], [20.0]]])
    y_hat = torch.tensor([[[1.0], [22.0]]])

    loss = MAPE()(y=y, y_hat=y_hat)

    assert torch.isclose(loss, torch.tensor(0.05)), "a zero in y must not give inf"


def test_smape_handles_zero_targets():
    y = torch.tensor([[[0.0], [20.0]]])
    y_hat = torch.tensor([[[1.0], [22.0]]])

    loss = SMAPE()(y=y, y_hat=y_hat)

    assert torch.isfinite(loss)
    assert torch.isclose(loss, torch.tensor(1.047619), atol=1e-5)


def test_mase_skips_zero_scale():
    # A constant insample series has seasonal scale 0.
    y = torch.tensor([[[10.0], [20.0]]])
    y_hat = torch.tensor([[[11.0], [21.0]]])
    y_insample = torch.tensor([[5.0, 5.0, 5.0]])

    loss = MASE(seasonality=1)(y=y, y_hat=y_hat, y_insample=y_insample)

    assert loss == 0.0, "a flat insample series must not give inf"


def test_mase_scales_each_series_by_its_own_insample_errors():
    # Models pass y_insample as [B, L, N]. The scales are 1 and 100, and the
    # forecast errors are 1 and 100, so every scaled error is exactly 1.
    y_insample = torch.tensor([[1.0, 2.0, 3.0], [100.0, 200.0, 300.0]]).unsqueeze(-1)
    y = torch.tensor([[4.0, 5.0], [400.0, 500.0]]).unsqueeze(-1)
    y_hat = y + torch.tensor([[1.0, 1.0], [100.0, 100.0]]).unsqueeze(-1)

    loss = MASE(seasonality=1)(y=y, y_hat=y_hat, y_insample=y_insample)

    assert torch.isclose(loss, torch.tensor(1.0))

    mask = torch.tensor([[1.0, 0.0], [1.0, 1.0]]).unsqueeze(-1)
    loss = MASE(seasonality=1)(y=y, y_hat=y_hat, y_insample=y_insample, mask=mask)

    assert torch.isclose(loss, torch.tensor(1.0))


def test_mase_scales_each_series_in_multivariate_batches():
    # [B=2, L=3, N=2], with a different scale per window and series.
    y_insample = torch.tensor(
        [
            [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]],
            [[2.0, 20.0], [4.0, 40.0], [6.0, 60.0]],
        ]
    )
    scale = torch.tensor([[[1.0, 10.0]], [[2.0, 20.0]]])
    y = torch.zeros(2, 4, 2)
    y_hat = y + scale

    loss = MASE(seasonality=1)(y=y, y_hat=y_hat, y_insample=y_insample)

    assert torch.isclose(loss, torch.tensor(1.0))


def test_mape_gradient_is_finite_with_zero_targets():
    y = torch.tensor([[[0.0], [20.0]]])
    y_hat = torch.tensor([[[1.0], [22.0]]], requires_grad=True)

    MAPE()(y=y, y_hat=y_hat).backward()

    assert torch.isfinite(y_hat.grad).all()
    assert y_hat.grad.flatten()[0] == 0.0, "the zero-target point gets no gradient"


@pytest.mark.parametrize("num_quantiles", [1, 3, 5])
def test_mqloss_matches_average_pinball_loss(num_quantiles):
    quantiles = (
        [0.5]
        if num_quantiles == 1
        else torch.linspace(0.1, 0.9, steps=num_quantiles).tolist()
    )
    q = torch.tensor(quantiles)[None, None, None, :]
    y = torch.tensor([[[1.0], [2.0]]])
    y_hat = torch.linspace(0.0, 3.0, steps=2 * num_quantiles).reshape(
        1, 2, 1, num_quantiles
    )

    actual = MQLoss(quantiles=quantiles)(y=y, y_hat=y_hat)
    error = y.unsqueeze(-1) - y_hat
    pinball = torch.maximum(q * error, (q - 1) * error)
    expected = pinball.mean()

    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("num_quantiles", [1, 3, 5])
def test_huber_mqloss_matches_average_quantile_loss(num_quantiles):
    quantiles = (
        [0.5]
        if num_quantiles == 1
        else torch.linspace(0.1, 0.9, steps=num_quantiles).tolist()
    )
    q = torch.tensor(quantiles)[None, None, None, :]
    y = torch.tensor([[[1.0], [2.0]]])
    y_hat = torch.linspace(0.0, 3.0, steps=2 * num_quantiles).reshape(
        1, 2, 1, num_quantiles
    )

    actual = HuberMQLoss(quantiles=quantiles)(y=y, y_hat=y_hat)
    error = y_hat - y.unsqueeze(-1)
    lower = torch.maximum(-error, torch.zeros_like(error))
    upper = torch.maximum(error, torch.zeros_like(error))
    zero = torch.zeros_like(error)
    losses = torch.nn.functional.huber_loss(
        q * lower, zero, reduction="none"
    ) + torch.nn.functional.huber_loss(
        (1 - q) * upper, zero, reduction="none"
    )
    expected = losses.mean()

    torch.testing.assert_close(actual, expected)


def test_MQLoss_normalization_with_mask_and_horizon_weight():
    quantiles = torch.tensor([0.1, 0.5, 0.9])
    y = torch.tensor([[[2.0], [4.0], [8.0]]])
    y_hat = torch.tensor(
        [[[[1.0, 2.0, 3.0]], [[2.0, 4.0, 6.0]], [[6.0, 8.0, 10.0]]]]
    )
    mask = torch.tensor([[[1.0], [0.0], [1.0]]])
    horizon_weight = torch.tensor([1.0, 2.0, 3.0])

    actual = MQLoss(
        quantiles=quantiles.tolist(), horizon_weight=horizon_weight
    )(y=y, y_hat=y_hat, mask=mask)

    error = y.unsqueeze(-1) - y_hat
    pinball = torch.maximum(quantiles * error, (quantiles - 1) * error)
    pointwise_mean = pinball.mean(dim=-1)
    weights = mask * horizon_weight[None, :, None]
    expected = (pointwise_mean * weights).sum() / weights.sum()

    torch.testing.assert_close(actual, expected)


def test_sCRPS_matches_mean_quantile_pinball_reference():
    quantiles = [0.1, 0.5, 0.9]
    y = torch.tensor([[[1.0], [2.0], [4.0]]])
    y_hat = torch.tensor(
        [[[[0.0, 1.0, 2.0]], [[1.0, 2.0, 3.0]], [[2.0, 4.0, 5.0]]]]
    )
    mask = torch.ones_like(y)
    q = torch.tensor(quantiles)

    error = y.unsqueeze(-1) - y_hat
    pinball = torch.maximum(q * error, (q - 1) * error)
    expected = 2 * pinball.mean(dim=-1).sum() / y.abs().sum()

    actual = sCRPS(quantiles=quantiles)(
        y=y, y_hat=y_hat, y_insample=torch.zeros_like(y), mask=mask
    )

    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("shape", [(2, 4, 1), (3, 6, 3)])
def test_scrps_without_mask_matches_all_ones_mask(shape):
    torch.manual_seed(0)
    y = torch.rand(*shape)
    y_hat = torch.rand(*shape, 5)
    loss = sCRPS(level=[80, 90])

    no_mask = loss(y=y, y_hat=y_hat, y_insample=None)
    ones_mask = loss(y=y, y_hat=y_hat, y_insample=None, mask=torch.ones_like(y))

    assert torch.isfinite(no_mask)
    assert torch.equal(no_mask, ones_mask)


def test_scrps_norm_ignores_masked_points():
    torch.manual_seed(0)
    y = torch.rand(1, 4, 1)
    y_hat = torch.rand(1, 4, 1, 5)
    mask = torch.tensor([[[1.0], [1.0], [0.0], [0.0]]])
    loss = sCRPS(level=[80, 90])

    base = loss(y=y, y_hat=y_hat, y_insample=None, mask=mask)
    y_big = y.clone()
    y_big[:, 2:] = 1e6  # masked points must not inflate the normalisation
    changed = loss(y=y_big, y_hat=y_hat, y_insample=None, mask=mask)

    assert torch.isclose(base, changed)

    # sCRPS on only the unmasked steps pins both the mask and the denominator
    unmasked = loss(y=y[:, :2], y_hat=y_hat[:, :2], y_insample=None)
    torch.testing.assert_close(base, unmasked)


# The distribution mean is only needed at prediction, so the training loss must
# not compute it. For ISQF it is a 1000-sample estimate.
def test_DistributionLoss_training_step_skips_distribution_mean():
    torch.manual_seed(0)
    loss = DistributionLoss("ISQF", level=[80, 90])
    out = loss.domain_map(torch.randn(4, 6, loss.outputsize_multiplier))
    distr_args = loss.scale_decouple(
        out, loc=torch.zeros(4, 6, 1), scale=torch.ones(4, 6, 1)
    )
    y = torch.rand(4, 6, 1)

    rng_state = torch.get_rng_state()
    loss(y=y, distr_args=distr_args)

    assert torch.equal(torch.get_rng_state(), rng_state)
    assert not hasattr(loss, "distr_mean")


@pytest.mark.parametrize("loss_name", ["Normal", "PMM", "GMM", "NBMM"])
def test_sample_sets_distribution_mean(loss_name):
    torch.manual_seed(0)
    if loss_name == "Normal":
        loss = DistributionLoss("Normal", level=[80, 90])
    else:
        loss = {"PMM": PMM, "GMM": GMM, "NBMM": NBMM}[loss_name](n_components=2)
    out = loss.domain_map(torch.randn(4, 6, loss.outputsize_multiplier))
    distr_args = loss.scale_decouple(
        out, loc=torch.full((4, 6, 1), 5.0), scale=torch.ones(4, 6, 1)
    )
    loss(y=torch.rand(4, 6, 1), distr_args=distr_args)
    assert not hasattr(loss, "distr_mean")

    loss.sample(distr_args, num_samples=10)

    expected = loss.get_distribution(distr_args).mean
    torch.testing.assert_close(loss.distr_mean, expected)
    assert not loss.distr_mean.requires_grad


@pytest.mark.parametrize("num_pieces", [1, 5])
def test_isqf_zero_height_piece_has_finite_loss_and_grad(num_pieces):
    # Quantile knot increments of ~tol on top of a ~1e4 first knot round to the
    # same float32 value, so a spline piece has zero height (#1813).
    loss = DistributionLoss("ISQF", level=[80, 90], num_pieces=num_pieces)
    x = torch.zeros(2, 3, loss.outputsize_multiplier)
    num_qk = sum("quantile_knot" in name for name in loss.param_names)
    x[..., -num_qk] = 1e4
    x[..., -num_qk + 1 :] = -20.0
    x.requires_grad_(True)
    y = torch.full((2, 3, 1), 1e4)
    mask = torch.ones_like(y)
    mask[0] = 0
    value = loss(y, loss.scale_decouple(loss.domain_map(x)), mask=mask)
    value.backward()
    assert torch.isfinite(value)
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("num_pieces", [1, 5])
@pytest.mark.parametrize("qk_y", [[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 1.0, 3.0]])
def test_isqf_matches_numerical_reference(num_pieces, qk_y):
    # The second case has a zero-height interval next to intervals with height.
    # Observations: left tail, below, at and above the knot at 1, and right tail.
    z = torch.tensor([-1.0, 0.5, 1.0, 1.5, 2.5, 4.0], dtype=torch.float64)
    generator = torch.Generator().manual_seed(0)
    knots, heights = torch.randn(
        2, 3, num_pieces, dtype=torch.float64, generator=generator
    )
    distr = BaseISQF(
        spline_knots=knots.expand(len(z), -1, -1),
        spline_heights=heights.expand(len(z), -1, -1),
        beta_l=torch.full_like(z, 1.5),
        beta_r=torch.full_like(z, 2.0),
        qk_y=torch.tensor(qk_y, dtype=torch.float64).expand(len(z), -1),
        qk_x=torch.tensor([0.1, 0.3, 0.6, 0.9], dtype=torch.float64).expand(
            len(z), -1
        ),
    )

    # The CRPS is the integral over alpha of twice the quantile loss.
    n = 100_000
    alpha = ((torch.arange(n, dtype=torch.float64) + 0.5) / n).unsqueeze(-1)
    quantiles = distr.quantile(alpha.expand(-1, len(z)))
    crps = (2 * (alpha - (z < quantiles).double()) * (z - quantiles)).mean(dim=0)
    cdf = (quantiles <= z).double().mean(dim=0)

    torch.testing.assert_close(distr.crps(z), crps, atol=1e-4, rtol=0)
    torch.testing.assert_close(distr.cdf(z), cdf, atol=1e-4, rtol=0)


def test_isqf_crps_is_accurate_in_float32():
    # Narrow pieces at a large target scale. The CRPS lost its precision there and
    # could become negative, so the model trained on rounding errors.
    generator = torch.Generator().manual_seed(0)
    n, num_qk, num_pieces = 1_000, 5, 5
    knots, heights = 5 * torch.randn(
        2, n, num_qk - 1, num_pieces, generator=generator
    )
    beta_l, beta_r, u = torch.rand(3, n, generator=generator)
    qk_y = 1_000 * (torch.rand(n, num_qk, generator=generator) + 0.01).cumsum(-1)
    qk_x = torch.tensor([0.05, 0.1, 0.5, 0.9, 0.95]).expand(n, -1)
    z = qk_y[:, 0] + u * (qk_y[:, -1] - qk_y[:, 0])
    args = (knots, heights, beta_l + 0.1, beta_r + 0.1, qk_y, qk_x)

    crps = BaseISQF(*args).crps(z)
    expected = BaseISQF(*(arg.double() for arg in args)).crps(z.double())
    assert (crps > 0).all()
    torch.testing.assert_close(crps.double(), expected, atol=1e-2, rtol=0)
