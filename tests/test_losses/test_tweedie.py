import pytest
import torch
import torch.nn.functional as F

from neuralforecast import NeuralForecast
from neuralforecast.losses.pytorch import DistributionLoss, Tweedie
from neuralforecast.models import MLP
from neuralforecast.utils import generate_series

from tests.helpers.mps import args_on_mps, assert_on_mps, requires_mps


def _distr_args(loss, x, loc, scale):
    loc, scale = torch.full((1, 1, 1), loc), torch.full((1, 1, 1), scale)
    return loss.scale_decouple(output=loss.domain_map(x), loc=loc, scale=scale)


def test_mean_follows_the_scaled_output():
    loss = DistributionLoss(distribution="Tweedie", rho=1.5)
    x = torch.tensor([-4.9, -2.0, 0.0, 3.0, 200.0]).reshape(1, 5, 1).requires_grad_()
    loc, scale, y = 10.0, 2.0, 3.0

    distr_args = _distr_args(loss, x, loc, scale)
    mean = loss.get_distribution(distr_args).mean
    torch.testing.assert_close(mean, F.softplus(x * scale + loc))
    assert (mean < loc).any()

    loss(y=torch.full_like(mean, y), distr_args=distr_args).backward()
    assert torch.equal(x.grad.sign(), (mean - y).sign())


def test_very_negative_outputs_stay_finite():
    loss = DistributionLoss(distribution="Tweedie", rho=1.5)
    x = torch.tensor([-1e4, -100.0, -20.0]).reshape(1, 3, 1).requires_grad_()

    distr_args = _distr_args(loss, x, loc=0.0, scale=1.0)
    assert (loss.get_distribution(distr_args).mean > 0).all()
    value = loss(y=torch.full_like(x, 5.0), distr_args=distr_args)
    value.backward()
    assert torch.isfinite(value) and torch.isfinite(x.grad).all()


def test_identity_scaler_forecasts_are_not_constant():
    df = generate_series(n_series=2, freq="D", min_length=100, max_length=100, seed=0)
    model = MLP(
        h=7,
        input_size=14,
        loss=DistributionLoss(distribution="Tweedie", rho=1.5),
        scaler_type="identity",
        max_steps=20,
        random_seed=0,
        accelerator="cpu",
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    nf = NeuralForecast(models=[model], freq="D")
    nf.fit(df)
    assert nf.predict()["MLP"].std() > 0.5 * df["y"].std()


@pytest.mark.parametrize("rho", [1.2, 1.5, 1.8])
def test_variance_matches_the_sampler(rho):
    torch.manual_seed(0)
    dist = Tweedie(log_mu=torch.log(torch.tensor([0.5, 2.0, 10.0])), rho=rho)
    samples = dist.sample((200_000,))
    torch.testing.assert_close(samples.var(0), dist.variance, rtol=0.05, atol=0)
    torch.testing.assert_close(dist.stddev, dist.variance.sqrt())


@pytest.mark.parametrize("rho", [1.1, 1.5])
def test_sample_has_the_compound_poisson_zero_mass(rho):
    # A Tweedie draw is exactly 0 when its Poisson count is 0, with probability
    # exp(-lambda), lambda = mu ** (2 - rho) / (2 - rho).
    torch.manual_seed(0)
    mu = torch.tensor([0.1, 0.5, 2.0])
    samples = Tweedie(mu.log(), rho=rho).sample((200_000,))
    expected = torch.exp(-mu.pow(2 - rho) / (2 - rho))
    torch.testing.assert_close((samples == 0).float().mean(0), expected, rtol=0, atol=0.01)
    assert (samples >= 0).all()


@requires_mps
def test_distribution_loss_sample_draws_poisson_on_the_cpu_for_mps(
    poisson_without_mps_fallback,
):
    loss = DistributionLoss(distribution="Tweedie", rho=1.5)
    distr_args = args_on_mps(loss)

    samples, sample_mean, quants = loss.sample(distr_args, num_samples=8)

    assert samples.shape == (3, 4, 1, 8)
    assert_on_mps(samples, sample_mean, quants)
    assert poisson_without_mps_fallback
    assert set(poisson_without_mps_fallback) == {"cpu"}


@requires_mps
def test_tweedie_sample_draws_poisson_on_the_cpu_for_mps(
    poisson_without_mps_fallback,
):
    distr = Tweedie(log_mu=torch.full((4,), 2.0, device="mps"), rho=1.5)

    samples = distr.sample((8,))

    assert samples.shape == (8, 4)
    assert samples.device.type == "mps"
    assert (samples >= 0).all()
    assert poisson_without_mps_fallback
    assert set(poisson_without_mps_fallback) == {"cpu"}
