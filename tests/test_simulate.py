"""Tests for neuralforecast simulation."""

import warnings

import numpy as np
import pandas as pd
import pytest
import torch

from neuralforecast.losses.pytorch import HuberIQLoss, IQLoss
from tests.helpers.iqloss import calibrated_iqloss_nf


def _get_model_cols(df):
    """Get model columns (everything except unique_id, ds, sample_id)."""
    return [c for c in df.columns if c not in ("unique_id", "ds", "sample_id")]


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_sample_frame_preserves_keys_and_path_order(backend, monkeypatch):
    from neuralforecast import NeuralForecast
    from neuralforecast.losses.pytorch import MQLoss
    from neuralforecast.models import MLP

    df = pd.DataFrame(
        {
            "series": np.repeat(["alpha", "beta"], 20),
            "time": np.tile(2**53 + np.arange(20), 2),
            "y": np.arange(40, dtype=np.float32),
        }
    )
    if backend == "polars":
        pl = pytest.importorskip("polars")
        df = pl.from_pandas(df).with_columns(
            pl.col("series").cast(pl.Enum(["alpha", "beta"]))
        )
    nf = NeuralForecast(
        [MLP(h=3, input_size=6, hidden_size=8, max_steps=1, loss=MQLoss(level=[80]))],
        freq=1,
    )
    nf.fit(df, id_col="series", time_col="time")
    future = nf.make_future_dataframe()
    if backend == "polars":

        def fail_conversion(*args, **kwargs):
            pytest.fail("Polars simulation converted the frame to pandas")

        monkeypatch.setattr(pl.DataFrame, "to_pandas", fail_conversion)
    result = nf.simulate(n_paths=3, seed=0)
    for col in ("series", "time"):
        assert result[col].to_list() == future[col].to_list() * 3
    assert (
        result["sample_id"].to_list() == np.repeat(np.arange(3), len(future)).tolist()
    )
    if backend == "pandas":
        assert result["series"].dtype == future["series"].dtype
        assert result["MLP"].dtype == np.float32
    else:
        assert result.schema["series"] == future.schema["series"]
        assert result.schema["MLP"] == pl.Float32


class TestSimulation:
    # ------------------------------------------------------------------
    # Fixtures
    # ------------------------------------------------------------------
    @pytest.fixture
    def fitted_nf_distribution(self):
        """Small NHITS model with DistributionLoss(Normal) on AirPassengers."""
        from neuralforecast import NeuralForecast
        from neuralforecast.losses.pytorch import DistributionLoss
        from neuralforecast.models import NHITS
        from neuralforecast.utils import AirPassengersDF

        model = NHITS(
            h=12,
            input_size=24,
            max_steps=5,
            loss=DistributionLoss(distribution="Normal"),
            accelerator="cpu",
            devices=1,
        )
        nf = NeuralForecast(models=[model], freq="MS")
        nf.fit(df=AirPassengersDF)
        return nf

    @pytest.fixture
    def fitted_nf_mqloss(self):
        """Small NHITS model with MQLoss on AirPassengers."""
        from neuralforecast import NeuralForecast
        from neuralforecast.losses.pytorch import MQLoss
        from neuralforecast.models import NHITS
        from neuralforecast.utils import AirPassengersDF

        model = NHITS(
            h=12,
            input_size=24,
            max_steps=5,
            loss=MQLoss(level=[90]),
            accelerator="cpu",
            devices=1,
        )
        nf = NeuralForecast(models=[model], freq="MS")
        nf.fit(df=AirPassengersDF)
        return nf

    @pytest.fixture
    def fitted_nf_gmm(self):
        """Small NHITS model with GMM loss on AirPassengers."""
        from neuralforecast import NeuralForecast
        from neuralforecast.losses.pytorch import GMM
        from neuralforecast.models import NHITS
        from neuralforecast.utils import AirPassengersDF

        model = NHITS(
            h=12,
            input_size=24,
            max_steps=5,
            loss=GMM(n_components=2),
            accelerator="cpu",
            devices=1,
        )
        nf = NeuralForecast(models=[model], freq="MS")
        nf.fit(df=AirPassengersDF)
        return nf

    @pytest.fixture
    def fitted_nf_recurrent(self):
        """Small RNN model with DistributionLoss(Normal) on AirPassengers."""
        from neuralforecast import NeuralForecast
        from neuralforecast.losses.pytorch import DistributionLoss
        from neuralforecast.models import RNN
        from neuralforecast.utils import AirPassengersDF

        model = RNN(
            h=6,
            input_size=12,
            max_steps=5,
            loss=DistributionLoss(distribution="Normal"),
            recurrent=True,
            accelerator="cpu",
            devices=1,
        )
        nf = NeuralForecast(models=[model], freq="MS")
        nf.fit(df=AirPassengersDF)
        return nf

    @pytest.fixture
    def fitted_nf_iqloss(self):
        """Small NHITS model with IQLoss on AirPassengers."""
        from neuralforecast import NeuralForecast
        from neuralforecast.losses.pytorch import IQLoss
        from neuralforecast.models import NHITS
        from neuralforecast.utils import AirPassengersDF

        model = NHITS(
            h=12,
            input_size=24,
            max_steps=5,
            loss=IQLoss(),
            accelerator="cpu",
            devices=1,
        )
        nf = NeuralForecast(models=[model], freq="MS")
        nf.fit(df=AirPassengersDF)
        return nf

    @pytest.fixture
    def fitted_nf_mae_conformal(self):
        """Small NHITS model with MAE + conformal prediction intervals."""
        from neuralforecast import NeuralForecast
        from neuralforecast.losses.pytorch import MAE
        from neuralforecast.models import NHITS
        from neuralforecast.utils import AirPassengersDF, PredictionIntervals

        model = NHITS(
            h=12,
            input_size=24,
            max_steps=5,
            loss=MAE(),
            accelerator="cpu",
            devices=1,
        )
        nf = NeuralForecast(models=[model], freq="MS")
        nf.fit(
            df=AirPassengersDF,
            prediction_intervals=PredictionIntervals(
                n_windows=2, method="conformal_error"
            ),
        )
        return nf

    @pytest.fixture
    def fitted_nf_multivariate(self):
        """TSMixer multivariate model on AirPassengersPanel."""
        from neuralforecast import NeuralForecast
        from neuralforecast.losses.pytorch import DistributionLoss
        from neuralforecast.models import TSMixer
        from neuralforecast.utils import AirPassengersPanel

        model = TSMixer(
            h=12,
            input_size=24,
            n_series=2,
            max_steps=5,
            loss=DistributionLoss(distribution="Normal"),
            accelerator="cpu",
            devices=1,
        )
        nf = NeuralForecast(models=[model], freq="MS")
        nf.fit(df=AirPassengersPanel)
        return nf

    @pytest.fixture
    def fitted_nf_multi_model(self):
        """Multiple models with different loss types fitted together."""
        from neuralforecast import NeuralForecast
        from neuralforecast.losses.pytorch import DistributionLoss, MQLoss
        from neuralforecast.models import NHITS
        from neuralforecast.utils import AirPassengersDF

        models = [
            NHITS(
                h=12,
                input_size=24,
                max_steps=5,
                loss=DistributionLoss(distribution="Normal"),
                alias="NHITS_Normal",
                accelerator="cpu",
                devices=1,
            ),
            NHITS(
                h=12,
                input_size=24,
                max_steps=5,
                loss=MQLoss(level=[90]),
                alias="NHITS_MQ",
                accelerator="cpu",
                devices=1,
            ),
        ]
        nf = NeuralForecast(models=models, freq="MS")
        nf.fit(df=AirPassengersDF)
        return nf

    @pytest.fixture
    def fitted_nf_multi_series(self):
        """DistributionLoss model on a multi-series dataset (2 unique_ids)."""
        from neuralforecast import NeuralForecast
        from neuralforecast.losses.pytorch import DistributionLoss
        from neuralforecast.models import NHITS
        from neuralforecast.utils import AirPassengersPanel

        model = NHITS(
            h=12,
            input_size=24,
            max_steps=5,
            loss=DistributionLoss(distribution="Normal"),
            accelerator="cpu",
            devices=1,
        )
        nf = NeuralForecast(models=[model], freq="MS")
        nf.fit(df=AirPassengersPanel)
        return nf

    # ------------------------------------------------------------------
    # Existing tests
    # ------------------------------------------------------------------
    def test_simulate_not_fitted(self):
        from neuralforecast import NeuralForecast
        from neuralforecast.losses.pytorch import DistributionLoss
        from neuralforecast.models import NHITS

        model = NHITS(
            h=12, input_size=24, max_steps=1,
            loss=DistributionLoss(distribution="Normal"),
            accelerator="cpu", devices=1,
        )
        nf = NeuralForecast(models=[model], freq="MS")
        with pytest.raises(Exception, match="must fit"):
            nf.simulate(n_paths=5)

    def test_output_format(self, fitted_nf_distribution):
        result = fitted_nf_distribution.simulate(n_paths=10, seed=0)
        assert isinstance(result, pd.DataFrame)
        assert "unique_id" in result.columns
        assert "ds" in result.columns
        assert "sample_id" in result.columns
        model_cols = _get_model_cols(result)
        assert len(model_cols) >= 1

    def test_output_shape(self, fitted_nf_distribution):
        n_paths = 10
        h = 12
        result = fitted_nf_distribution.simulate(n_paths=n_paths, seed=0)
        n_series = result["unique_id"].nunique()
        assert len(result) == n_series * n_paths * h
        assert result["sample_id"].nunique() == n_paths

    def test_seed_reproducibility(self, fitted_nf_distribution):
        r1 = fitted_nf_distribution.simulate(n_paths=5, seed=42)
        r2 = fitted_nf_distribution.simulate(n_paths=5, seed=42)
        model_cols = _get_model_cols(r1)
        for col in model_cols:
            np.testing.assert_array_equal(r1[col].values, r2[col].values)

    def test_different_seeds(self, fitted_nf_distribution):
        r1 = fitted_nf_distribution.simulate(n_paths=5, seed=1)
        r2 = fitted_nf_distribution.simulate(n_paths=5, seed=2)
        model_cols = _get_model_cols(r1)
        for col in model_cols:
            assert not np.allclose(r1[col].values, r2[col].values)

    def test_mqloss_smoke(self, fitted_nf_mqloss):
        """Gaussian Copula works with MQLoss (not just DistributionLoss)."""
        result = fitted_nf_mqloss.simulate(n_paths=10, seed=0)
        assert isinstance(result, pd.DataFrame)
        assert result["sample_id"].nunique() == 10
        model_cols = _get_model_cols(result)
        assert len(model_cols) >= 1

    @pytest.mark.parametrize("method", ["gaussian_copula", "schaake_shuffle"])
    def test_mqloss_level_keeps_lower_quantiles(self, method):
        """MQLoss(level=...) lists the median first, the samples must still span all levels."""
        from neuralforecast import NeuralForecast
        from neuralforecast.losses.pytorch import MQLoss
        from neuralforecast.models import NHITS
        from neuralforecast.utils import AirPassengersDF

        nf = NeuralForecast(
            models=[
                NHITS(
                    h=12,
                    input_size=24,
                    max_steps=1,
                    loss=MQLoss(level=[80, 90]),
                    accelerator="cpu",
                    devices=1,
                )
            ],
            freq="MS",
        )
        nf.fit(df=AirPassengersDF)
        model = nf.models[0]
        levels = model.loss.quantiles.detach().numpy()
        # A calibrated stub: the q-quantile forecast is always 100 * q.
        model.predict = lambda dataset, quantiles, random_seed, **kwargs: np.tile(
            100 * levels, (12, 1)
        )

        samples = nf.simulate(n_paths=2000, seed=0, method=method)[repr(model)]

        assert samples.min() == pytest.approx(5.0, abs=1.0)
        assert samples.max() == pytest.approx(95.0, abs=1.0)
        assert np.median(samples) == pytest.approx(50.0, abs=5.0)

    def test_gmm_smoke(self, fitted_nf_gmm):
        result = fitted_nf_gmm.simulate(n_paths=10, seed=0)
        assert isinstance(result, pd.DataFrame)
        assert result["sample_id"].nunique() == 10

    def test_recurrent_smoke(self, fitted_nf_recurrent):
        result = fitted_nf_recurrent.simulate(n_paths=5, seed=0)
        assert isinstance(result, pd.DataFrame)
        assert result["sample_id"].nunique() == 5
        n_series = result["unique_id"].nunique()
        assert len(result) == n_series * 5 * 6  # h=6

    def test_recurrent_path_divergence(self, fitted_nf_recurrent):
        """Paths should show variation across samples."""
        result = fitted_nf_recurrent.simulate(n_paths=50, seed=0)
        model_col = _get_model_cols(result)[0]
        uid = result["unique_id"].iloc[0]
        series_df = result[result["unique_id"] == uid]
        by_sample = series_df.pivot_table(
            index="sample_id", columns="ds", values=model_col,
        )
        stds = by_sample.std(axis=0).values
        assert stds[-1] >= stds[0] * 0.5

    def test_mean_plausibility(self, fitted_nf_distribution):
        result = fitted_nf_distribution.simulate(n_paths=100, seed=0)
        model_cols = _get_model_cols(result)
        for col in model_cols:
            assert not np.any(np.isnan(result[col].values))
            assert not np.any(np.isinf(result[col].values))

    def test_ds_matches_predict(self, fitted_nf_distribution):
        """The ds values should match those from predict()."""
        sim_df = fitted_nf_distribution.simulate(n_paths=3, seed=0)
        pred_df = fitted_nf_distribution.predict()
        sim_sample0 = sim_df[sim_df["sample_id"] == 0].sort_values(
            ["unique_id", "ds"]
        )
        pred_sorted = pred_df.sort_values(["unique_id", "ds"])
        np.testing.assert_array_equal(
            sim_sample0["ds"].values, pred_sorted["ds"].values
        )
        np.testing.assert_array_equal(
            sim_sample0["unique_id"].values, pred_sorted["unique_id"].values
        )

    def test_custom_quantile_grid(self, fitted_nf_distribution):
        """Custom quantile grid should work."""
        result = fitted_nf_distribution.simulate(
            n_paths=5, seed=0, quantiles=[0.1, 0.5, 0.9],
        )
        assert isinstance(result, pd.DataFrame)
        assert result["sample_id"].nunique() == 5

    # ------------------------------------------------------------------
    # Multivariate model (TSMixer)
    # ------------------------------------------------------------------
    def test_multivariate_smoke(self, fitted_nf_multivariate):
        """TSMixer multivariate model produces valid simulation output."""
        result = fitted_nf_multivariate.simulate(n_paths=5, seed=0)
        assert isinstance(result, pd.DataFrame)
        assert "sample_id" in result.columns
        assert result["sample_id"].nunique() == 5
        model_cols = _get_model_cols(result)
        assert len(model_cols) >= 1

    def test_multivariate_shape(self, fitted_nf_multivariate):
        """Multivariate output should have rows for all series × paths × H."""
        n_paths = 5
        h = 12
        result = fitted_nf_multivariate.simulate(n_paths=n_paths, seed=0)
        n_uids = result["unique_id"].nunique()
        assert n_uids == 2  # AirPassengersPanel has 2 series
        assert len(result) == n_uids * n_paths * h

    def test_multivariate_no_nan(self, fitted_nf_multivariate):
        """Multivariate simulations should contain no NaN or Inf."""
        result = fitted_nf_multivariate.simulate(n_paths=10, seed=0)
        model_cols = _get_model_cols(result)
        for col in model_cols:
            assert not np.any(np.isnan(result[col].values))
            assert not np.any(np.isinf(result[col].values))

    def test_multivariate_ds_matches_predict(self, fitted_nf_multivariate):
        """Multivariate ds/unique_id values should match predict()."""
        sim_df = fitted_nf_multivariate.simulate(n_paths=3, seed=0)
        pred_df = fitted_nf_multivariate.predict()
        sim_sample0 = sim_df[sim_df["sample_id"] == 0].sort_values(
            ["unique_id", "ds"]
        )
        pred_sorted = pred_df.sort_values(["unique_id", "ds"])
        np.testing.assert_array_equal(
            sim_sample0["ds"].values, pred_sorted["ds"].values
        )
        np.testing.assert_array_equal(
            sim_sample0["unique_id"].values, pred_sorted["unique_id"].values
        )

    # ------------------------------------------------------------------
    # Schaake shuffle method
    # ------------------------------------------------------------------
    def test_schaake_shuffle_smoke(self, fitted_nf_distribution):
        """Schaake shuffle method produces valid output."""
        result = fitted_nf_distribution.simulate(
            n_paths=10, seed=0, method="schaake_shuffle"
        )
        assert isinstance(result, pd.DataFrame)
        assert result["sample_id"].nunique() == 10
        model_cols = _get_model_cols(result)
        assert len(model_cols) >= 1

    def test_schaake_shuffle_shape(self, fitted_nf_distribution):
        """Schaake shuffle has same shape as gaussian_copula."""
        n_paths = 10
        r_copula = fitted_nf_distribution.simulate(
            n_paths=n_paths, seed=0, method="gaussian_copula"
        )
        r_schaake = fitted_nf_distribution.simulate(
            n_paths=n_paths, seed=0, method="schaake_shuffle"
        )
        assert r_copula.shape == r_schaake.shape
        assert list(r_copula.columns) == list(r_schaake.columns)

    def test_schaake_shuffle_differs_from_copula(self, fitted_nf_distribution):
        """Schaake shuffle and gaussian_copula should produce different paths."""
        r_copula = fitted_nf_distribution.simulate(
            n_paths=20, seed=42, method="gaussian_copula"
        )
        r_schaake = fitted_nf_distribution.simulate(
            n_paths=20, seed=42, method="schaake_shuffle"
        )
        model_col = _get_model_cols(r_copula)[0]
        assert not np.allclose(r_copula[model_col].values, r_schaake[model_col].values)

    def test_schaake_shuffle_reproducible(self, fitted_nf_distribution):
        """Schaake shuffle with same seed produces identical results."""
        r1 = fitted_nf_distribution.simulate(
            n_paths=5, seed=42, method="schaake_shuffle"
        )
        r2 = fitted_nf_distribution.simulate(
            n_paths=5, seed=42, method="schaake_shuffle"
        )
        model_cols = _get_model_cols(r1)
        for col in model_cols:
            np.testing.assert_array_equal(r1[col].values, r2[col].values)

    def test_schaake_shuffle_no_nan(self, fitted_nf_distribution):
        """Schaake shuffle should produce no NaN or Inf."""
        result = fitted_nf_distribution.simulate(
            n_paths=50, seed=0, method="schaake_shuffle"
        )
        model_cols = _get_model_cols(result)
        for col in model_cols:
            assert not np.any(np.isnan(result[col].values))
            assert not np.any(np.isinf(result[col].values))

    # ------------------------------------------------------------------
    # IQLoss
    # ------------------------------------------------------------------
    def test_iqloss_smoke(self, fitted_nf_iqloss):
        """IQLoss model produces valid simulation output."""
        result = fitted_nf_iqloss.simulate(n_paths=10, seed=0)
        assert isinstance(result, pd.DataFrame)
        assert result["sample_id"].nunique() == 10
        model_cols = _get_model_cols(result)
        assert len(model_cols) >= 1

    def test_iqloss_no_nan(self, fitted_nf_iqloss):
        """IQLoss simulations should contain no NaN or Inf."""
        result = fitted_nf_iqloss.simulate(n_paths=10, seed=0)
        model_cols = _get_model_cols(result)
        for col in model_cols:
            assert not np.any(np.isnan(result[col].values))
            assert not np.any(np.isinf(result[col].values))

    @pytest.mark.parametrize("loss", [IQLoss, HuberIQLoss])
    @pytest.mark.parametrize("crossing", [False, True])
    def test_iqloss_follows_the_requested_quantiles(self, loss, crossing):
        """IQLoss marginals match the model's quantile forecasts, also when they cross."""
        nf = calibrated_iqloss_nf(loss, crossing=crossing)
        sims = nf.simulate(n_paths=5000, seed=0)

        for _, step in sims.groupby(["unique_id", "ds"]):
            assert np.allclose(
                np.percentile(step["MLP"], [10, 50, 90]), [10, 50, 90], atol=3
            )

    # ------------------------------------------------------------------
    # MAE + conformal prediction
    # ------------------------------------------------------------------
    def test_mae_conformal_smoke(self, fitted_nf_mae_conformal):
        """MAE model with conformal intervals produces valid simulation."""
        result = fitted_nf_mae_conformal.simulate(n_paths=10, seed=0)
        assert isinstance(result, pd.DataFrame)
        assert result["sample_id"].nunique() == 10
        model_cols = _get_model_cols(result)
        assert len(model_cols) >= 1

    def test_mae_conformal_no_nan(self, fitted_nf_mae_conformal):
        """MAE + conformal simulations should contain no NaN or Inf."""
        result = fitted_nf_mae_conformal.simulate(n_paths=10, seed=0)
        model_cols = _get_model_cols(result)
        for col in model_cols:
            assert not np.any(np.isnan(result[col].values))
            assert not np.any(np.isinf(result[col].values))

    def test_mae_without_conformal_raises(self):
        """MAE model WITHOUT conformal intervals should raise on simulate."""
        from neuralforecast import NeuralForecast
        from neuralforecast.losses.pytorch import MAE
        from neuralforecast.models import NHITS
        from neuralforecast.utils import AirPassengersDF

        model = NHITS(h=12, input_size=24, max_steps=5, loss=MAE(), accelerator="cpu", devices=1)
        nf = NeuralForecast(models=[model], freq="MS")
        nf.fit(df=AirPassengersDF)
        with pytest.raises(ValueError, match="prediction_intervals"):
            nf.simulate(n_paths=5)

    # ------------------------------------------------------------------
    # Invalid method
    # ------------------------------------------------------------------
    def test_invalid_method_raises(self, fitted_nf_distribution):
        """Unknown method string should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown simulation method"):
            fitted_nf_distribution.simulate(n_paths=5, method="bogus")

    # ------------------------------------------------------------------
    # Multiple models simultaneously
    # ------------------------------------------------------------------
    def test_multi_model_output(self, fitted_nf_multi_model):
        """Simulate with multiple models produces columns for each model."""
        result = fitted_nf_multi_model.simulate(n_paths=5, seed=0)
        model_cols = _get_model_cols(result)
        assert "NHITS_Normal" in model_cols
        assert "NHITS_MQ" in model_cols
        assert result["sample_id"].nunique() == 5

    def test_multi_model_no_nan(self, fitted_nf_multi_model):
        """Multi-model simulations should contain no NaN or Inf."""
        result = fitted_nf_multi_model.simulate(n_paths=10, seed=0)
        model_cols = _get_model_cols(result)
        for col in model_cols:
            assert not np.any(np.isnan(result[col].values))
            assert not np.any(np.isinf(result[col].values))

    # ------------------------------------------------------------------
    # Multi-series (>1 unique_id, univariate model)
    # ------------------------------------------------------------------
    def test_multi_series_shape(self, fitted_nf_multi_series):
        """Univariate model on multi-series dataset has correct shape."""
        n_paths = 5
        h = 12
        result = fitted_nf_multi_series.simulate(n_paths=n_paths, seed=0)
        n_uids = result["unique_id"].nunique()
        assert n_uids == 2
        assert len(result) == n_uids * n_paths * h

    def test_multi_series_per_uid_paths(self, fitted_nf_multi_series):
        """Each unique_id should have exactly n_paths * H rows."""
        n_paths = 5
        h = 12
        result = fitted_nf_multi_series.simulate(n_paths=n_paths, seed=0)
        for uid in result["unique_id"].unique():
            uid_df = result[result["unique_id"] == uid]
            assert len(uid_df) == n_paths * h
            assert uid_df["sample_id"].nunique() == n_paths

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------
    def test_single_path(self, fitted_nf_distribution):
        """n_paths=1 should work and produce exactly 1 sample."""
        result = fitted_nf_distribution.simulate(n_paths=1, seed=0)
        assert isinstance(result, pd.DataFrame)
        assert result["sample_id"].nunique() == 1
        n_series = result["unique_id"].nunique()
        assert len(result) == n_series * 12  # 1 path × H

    def test_schaake_shuffle_with_mqloss(self, fitted_nf_mqloss):
        """Schaake shuffle works with MQLoss (not just DistributionLoss)."""
        result = fitted_nf_mqloss.simulate(
            n_paths=10, seed=0, method="schaake_shuffle"
        )
        assert isinstance(result, pd.DataFrame)
        assert result["sample_id"].nunique() == 10

    def test_schaake_shuffle_mae_conformal(self, fitted_nf_mae_conformal):
        """Schaake shuffle works for MAE + conformal path."""
        result = fitted_nf_mae_conformal.simulate(
            n_paths=10, seed=0, method="schaake_shuffle"
        )
        assert isinstance(result, pd.DataFrame)
        assert result["sample_id"].nunique() == 10

    def test_n_paths_zero_raises(self, fitted_nf_distribution):
        """n_paths=0 should raise ValueError."""
        with pytest.raises(ValueError, match="positive integer"):
            fitted_nf_distribution.simulate(n_paths=0, seed=0)

    def test_n_paths_negative_raises(self, fitted_nf_distribution):
        """Negative n_paths should raise ValueError."""
        with pytest.raises(ValueError, match="positive integer"):
            fitted_nf_distribution.simulate(n_paths=-1, seed=0)

    # ------------------------------------------------------------------
    # Future exogenous variables
    # ------------------------------------------------------------------
    @pytest.fixture
    def fitted_nf_futr_exog(self):
        """NHITS with DistributionLoss and a future exogenous variable."""
        from neuralforecast import NeuralForecast
        from neuralforecast.losses.pytorch import DistributionLoss
        from neuralforecast.models import NHITS
        from neuralforecast.utils import AirPassengersDF

        df = AirPassengersDF.copy()
        df["trend"] = range(len(df))
        model = NHITS(
            h=12,
            input_size=24,
            max_steps=5,
            loss=DistributionLoss(distribution="Normal"),
            futr_exog_list=["trend"],
            accelerator="cpu",
            devices=1,
        )
        nf = NeuralForecast(models=[model], freq="MS")
        nf.fit(df=df)
        # Build futr_df covering the forecast horizon
        last_ds = df["ds"].max()
        future_dates = pd.date_range(
            start=last_ds + pd.offsets.MonthBegin(1), periods=12, freq="MS"
        )
        futr_df = pd.DataFrame({
            "unique_id": df["unique_id"].iloc[0],
            "ds": future_dates,
            "trend": range(len(df), len(df) + 12),
        })
        return nf, futr_df

    def test_futr_exog_smoke(self, fitted_nf_futr_exog):
        """Simulate works when future exogenous variables are provided."""
        nf, futr_df = fitted_nf_futr_exog
        result = nf.simulate(n_paths=5, seed=0, futr_df=futr_df)
        assert isinstance(result, pd.DataFrame)
        assert result["sample_id"].nunique() == 5
        model_cols = _get_model_cols(result)
        assert len(model_cols) >= 1

    def test_futr_exog_shape(self, fitted_nf_futr_exog):
        """Output shape is correct with future exogenous variables."""
        nf, futr_df = fitted_nf_futr_exog
        n_paths = 10
        h = 12
        result = nf.simulate(n_paths=n_paths, seed=0, futr_df=futr_df)
        n_series = result["unique_id"].nunique()
        assert len(result) == n_series * n_paths * h

    def test_futr_exog_no_nan(self, fitted_nf_futr_exog):
        """Simulations with future exogenous contain no NaN or Inf."""
        nf, futr_df = fitted_nf_futr_exog
        result = nf.simulate(n_paths=10, seed=0, futr_df=futr_df)
        model_cols = _get_model_cols(result)
        for col in model_cols:
            assert not np.any(np.isnan(result[col].values))
            assert not np.any(np.isinf(result[col].values))

    def test_futr_exog_missing_raises(self, fitted_nf_futr_exog):
        """Omitting futr_df when model requires it should raise ValueError."""
        nf, _ = fitted_nf_futr_exog
        with pytest.raises(ValueError, match="future exogenous"):
            nf.simulate(n_paths=5, seed=0)

    def test_futr_exog_ds_matches_predict(self, fitted_nf_futr_exog):
        """ds values from simulate match those from predict with futr_df."""
        nf, futr_df = fitted_nf_futr_exog
        sim_df = nf.simulate(n_paths=3, seed=0, futr_df=futr_df)
        pred_df = nf.predict(futr_df=futr_df)
        sim_sample0 = sim_df[sim_df["sample_id"] == 0].sort_values(
            ["unique_id", "ds"]
        )
        pred_sorted = pred_df.sort_values(["unique_id", "ds"])
        np.testing.assert_array_equal(
            sim_sample0["ds"].values, pred_sorted["ds"].values
        )

    # ------------------------------------------------------------------
    # Other
    # ------------------------------------------------------------------
    def test_simulate_with_df_argument(self, fitted_nf_distribution):
        """Passing df= explicitly should work."""
        from neuralforecast.utils import AirPassengersDF

        result = fitted_nf_distribution.simulate(
            df=AirPassengersDF, n_paths=3, seed=0
        )
        assert isinstance(result, pd.DataFrame)
        assert result["sample_id"].nunique() == 3
        n_series = result["unique_id"].nunique()
        assert len(result) == n_series * 3 * 12


# ------------------------------------------------------------------
# Unit tests for utility functions
# ------------------------------------------------------------------
def _ar1(phi, n=20_000):
    """Simulate an AR(1) series with coefficient phi."""
    noise = np.random.default_rng(0).standard_normal(n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = phi * y[t - 1] + noise[t]
    return torch.from_numpy(y)


class TestEstimateAR1Rho:
    def test_constant_series(self):
        """Constant series should return rho=0."""
        from neuralforecast.utils import estimate_ar1_rho

        y = torch.tensor([5.0, 5.0, 5.0, 5.0, 5.0])
        rho = estimate_ar1_rho(y)
        assert rho.item() == pytest.approx(0.0)

    def test_short_series(self):
        """Series with fewer than 3 elements should return 0."""
        from neuralforecast.utils import estimate_ar1_rho

        assert estimate_ar1_rho(torch.tensor([1.0, 2.0])).item() == 0.0
        assert estimate_ar1_rho(torch.tensor([1.0])).item() == 0.0
        assert estimate_ar1_rho(torch.tensor([])).item() == 0.0

    def test_nan_filtering(self):
        """NaN values should be removed before estimation."""
        from neuralforecast.utils import estimate_ar1_rho

        y = torch.tensor([1.0, float("nan"), 2.0, float("nan")])
        # After NaN removal: [1.0, 2.0] → length 2 < 3 → returns 0
        assert estimate_ar1_rho(y).item() == 0.0

    def test_rho_clamped(self):
        """Output should always be in (-0.99, 0.99)."""
        from neuralforecast.utils import estimate_ar1_rho

        y = torch.arange(100, dtype=torch.float64)
        rho = estimate_ar1_rho(y)
        assert -0.99 <= rho.item() <= 0.99

    def test_alternating_series(self):
        """Series that alternates between two values should be clamped to -0.99."""
        from neuralforecast.utils import estimate_ar1_rho

        y = torch.tensor([0.0, 1.0] * 10)
        assert estimate_ar1_rho(y).item() == pytest.approx(-0.99)

    def test_nan_gap_joins_neighbours(self):
        """Values on both sides of a gap are treated as adjacent."""
        from neuralforecast.utils import estimate_ar1_rho

        y = torch.tensor([float("nan"), 0.0, 1.0, float("nan"), 0.0, 1.0, 0.0, 1.0])
        assert estimate_ar1_rho(y).item() == pytest.approx(-0.99)

    @staticmethod
    def _panel(dtype):
        g = torch.Generator().manual_seed(0)
        walk = torch.cumsum(torch.randn(50, generator=g, dtype=dtype), 0)
        gaps = walk.clone()
        gaps[[3, 4, 10, 25, 26, 27]] = float("nan")
        leading = walk.clone()
        leading[:20] = float("nan")
        return [
            walk,
            gaps,
            leading,
            walk[:7] * 1e3,
            torch.full((10,), 5.0, dtype=dtype),
            torch.tensor([1.0, 2.0], dtype=dtype),
            torch.tensor([], dtype=dtype),
        ]

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_batch_matches_each_series_alone(self, dtype):
        """Padding a series next to longer or shorter ones doesn't change its rho."""
        from neuralforecast.utils import estimate_ar1_rho, estimate_ar1_rho_batch

        y_hist = self._panel(dtype)
        expected = torch.stack([estimate_ar1_rho(y) for y in y_hist])
        result = estimate_ar1_rho_batch(y_hist)
        assert result.dtype == dtype
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize("max_chunk_values", [1, 60, 120])
    def test_chunking_does_not_change_result(self, max_chunk_values):
        from neuralforecast.utils import estimate_ar1_rho_batch

        y_hist = self._panel(torch.float64)
        torch.testing.assert_close(
            estimate_ar1_rho_batch(y_hist, max_chunk_values=max_chunk_values),
            estimate_ar1_rho_batch(y_hist),
        )

    def test_batch_of_no_series(self):
        from neuralforecast.utils import estimate_ar1_rho_batch

        assert estimate_ar1_rho_batch([]).shape == (0,)

    def test_random_walk(self):
        """Random walk should have rho close to 1."""
        from neuralforecast.utils import estimate_ar1_rho

        g = torch.Generator().manual_seed(42)
        y = torch.cumsum(torch.randn(200, generator=g), dim=0)
        assert estimate_ar1_rho(y).item() > 0.9

    @pytest.mark.parametrize("phi", [-0.5, 0.0, 0.5, 0.9])
    def test_recovers_ar1_coefficient(self, phi):
        """Estimate should match the coefficient used to simulate the series."""
        from neuralforecast.utils import estimate_ar1_rho

        assert estimate_ar1_rho(_ar1(phi)).item() == pytest.approx(phi, abs=0.03)

    def test_constant_series_at_large_level(self):
        """Float32 rounding at a large level should not look like correlation."""
        from neuralforecast.utils import estimate_ar1_rho

        y = torch.full((1_000,), 1234567.8, dtype=torch.float32)
        assert estimate_ar1_rho(y).item() == 0.0


def test_extract_y_hist_matches_indptr_slices():
    """`extract_y_hist` should return the `indptr` slices of the target column."""
    from types import SimpleNamespace

    from neuralforecast.utils import extract_y_hist

    sizes = np.array([3, 1, 5, 2])
    indptr = np.append(0, sizes.cumsum())
    temporal = torch.randn(int(indptr[-1]), 3)
    dataset = SimpleNamespace(
        temporal=temporal, y_idx=1, indptr=indptr, n_groups=len(sizes)
    )
    y_hist = extract_y_hist(dataset)
    assert len(y_hist) == len(sizes)
    for i, y in enumerate(y_hist):
        assert torch.equal(y, temporal[indptr[i] : indptr[i + 1], 1])


class TestInterp2D:
    def test_no_non_contiguous_warning(self):
        """searchsorted should get 1-D boundaries, so no warning is raised."""
        from neuralforecast.utils import interp_2d

        xp = torch.linspace(0.1, 0.9, 5)
        fp = torch.sort(torch.randn(4, 5), dim=1).values
        x = torch.rand(4, 6) * 0.8 + 0.1
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            interp_2d(x, xp, fp)

    def test_exact_knots(self):
        """Querying at knot positions should return exact knot values."""
        from neuralforecast.utils import interp_2d

        xp = torch.tensor([0.1, 0.5, 0.9])
        fp = torch.tensor([[10.0, 50.0, 90.0]])  # (1, 3)
        x = torch.tensor([[0.1, 0.5, 0.9]])  # (1, 3)
        result = interp_2d(x, xp, fp)
        np.testing.assert_allclose(result.numpy(), fp.numpy(), atol=1e-10)

    def test_midpoint_interpolation(self):
        """Midpoint between two knots should be the average."""
        from neuralforecast.utils import interp_2d

        xp = torch.tensor([0.0, 1.0])
        fp = torch.tensor([[0.0, 10.0]])  # (1, 2)
        x = torch.tensor([[0.5]])  # (1, 1)
        result = interp_2d(x, xp, fp)
        assert result.item() == pytest.approx(5.0)

    def test_multiple_rows(self):
        """Each row should be interpolated independently."""
        from neuralforecast.utils import interp_2d

        xp = torch.tensor([0.0, 1.0])
        fp = torch.tensor([[0.0, 10.0], [0.0, 20.0]])  # (2, 2)
        x = torch.tensor([[0.5], [0.5]])  # (2, 1)
        result = interp_2d(x, xp, fp)
        np.testing.assert_allclose(result.numpy(), [[5.0], [10.0]], atol=1e-10)

    def test_duplicate_knots_no_crash(self):
        """Duplicate knot positions should not produce NaN."""
        from neuralforecast.utils import interp_2d

        xp = torch.tensor([0.1, 0.1, 0.5, 0.9])
        fp = torch.tensor([[10.0, 10.0, 50.0, 90.0]])  # (1, 4)
        x = torch.tensor([[0.1, 0.3, 0.9]])  # (1, 3)
        result = interp_2d(x, xp, fp)
        assert not torch.any(torch.isnan(result))
        assert not torch.any(torch.isinf(result))


class TestGaussianCopulaSample:
    def test_output_shape(self):
        """Output should have correct shape."""
        from neuralforecast.utils import gaussian_copula_sample

        Q = 5
        n_series, H, n_paths = 2, 4, 10
        qp = torch.linspace(0.1, 0.9, Q)
        qv = torch.randn(n_series, H, Q, dtype=torch.float64).cumsum(dim=-1)
        y_hist = [torch.randn(20, dtype=torch.float64) for _ in range(n_series)]
        result = gaussian_copula_sample(qp, qv, y_hist, n_paths, seed=42)
        assert result.shape == (n_series, n_paths, H)

    def test_reproducible_with_seed(self):
        """Same seed should produce identical results."""
        from neuralforecast.utils import gaussian_copula_sample

        Q = 5
        qp = torch.linspace(0.1, 0.9, Q)
        qv = torch.randn(1, 3, Q, dtype=torch.float64).cumsum(dim=-1)
        y_hist = [torch.randn(20, dtype=torch.float64)]
        r1 = gaussian_copula_sample(qp, qv, y_hist, 5, seed=42)
        r2 = gaussian_copula_sample(qp, qv, y_hist, 5, seed=42)
        torch.testing.assert_close(r1, r2)

    def test_no_nan_inf(self):
        """Output should contain no NaN or Inf."""
        from neuralforecast.utils import gaussian_copula_sample

        Q = 10
        qp = torch.linspace(0.05, 0.95, Q)
        qv = torch.arange(Q, dtype=torch.float64).unsqueeze(0).unsqueeze(0).expand(
            2, 6, Q
        )
        y_hist = [torch.randn(30, dtype=torch.float64) for _ in range(2)]
        result = gaussian_copula_sample(qp, qv, y_hist, 20, seed=0)
        assert not torch.any(torch.isnan(result))
        assert not torch.any(torch.isinf(result))

    @pytest.mark.parametrize("phi", [-0.5, 0.0, 0.5, 0.9])
    def test_paths_match_history_correlation(self, phi):
        """Consecutive steps of the paths should be as correlated as the history."""
        from neuralforecast.utils import gaussian_copula_sample

        H = 8
        levels = torch.linspace(0.01, 0.99, 99, dtype=torch.float64)
        # Uniform marginals, so corrcoef gives the rank correlation
        paths = gaussian_copula_sample(
            levels, levels.expand(1, H, -1), [_ar1(phi)], n_paths=4_000, seed=0
        )[0]
        corr = np.corrcoef(paths.numpy(), rowvar=False).diagonal(1).mean()
        # Rank correlation of a bivariate normal with correlation phi
        expected = 6 / np.pi * np.arcsin(phi / 2)
        assert corr == pytest.approx(expected, abs=0.04)


class TestSchaakeShuffleSample:
    def test_output_shape(self):
        """Output should have correct shape."""
        from neuralforecast.utils import schaake_shuffle_sample

        Q = 5
        n_series, H, n_paths = 2, 4, 10
        qp = torch.linspace(0.1, 0.9, Q)
        qv = torch.randn(n_series, H, Q, dtype=torch.float64).cumsum(dim=-1)
        gen = torch.Generator().manual_seed(0)
        y_hist = [
            torch.randn(20, generator=gen, dtype=torch.float64)
            for _ in range(n_series)
        ]
        result = schaake_shuffle_sample(qp, qv, y_hist, n_paths, seed=42)
        assert result.shape == (n_series, n_paths, H)

    def test_reproducible_with_seed(self):
        """Same seed should produce identical results."""
        from neuralforecast.utils import schaake_shuffle_sample

        Q = 5
        qp = torch.linspace(0.1, 0.9, Q)
        qv = torch.randn(1, 3, Q, dtype=torch.float64).cumsum(dim=-1)
        gen = torch.Generator().manual_seed(0)
        y_hist = [torch.randn(20, generator=gen, dtype=torch.float64)]
        r1 = schaake_shuffle_sample(qp, qv, y_hist, 5, seed=42)
        r2 = schaake_shuffle_sample(qp, qv, y_hist, 5, seed=42)
        torch.testing.assert_close(r1, r2)

    def test_short_history_raises(self):
        """History shorter than horizon should raise ValueError."""
        from neuralforecast.utils import schaake_shuffle_sample

        Q = 3
        H = 10
        qp = torch.linspace(0.1, 0.9, Q)
        qv = torch.randn(1, H, Q, dtype=torch.float64).cumsum(dim=-1)
        gen = torch.Generator().manual_seed(0)
        y_hist = [torch.randn(5, generator=gen, dtype=torch.float64)]  # 5 < 10
        with pytest.raises(ValueError, match="shorter than horizon"):
            schaake_shuffle_sample(qp, qv, y_hist, 3, seed=0)

    def test_reorder_direction_is_gather_not_scatter(self, monkeypatch):
        """Each path must carry the rank vector of *its own* template.

        Pinning the template draw to the identity permutation makes the expected
        output exact: path ``p`` gets window ``p``, so the output rank matrix
        must equal the template rank matrix element-wise. This is the property
        that distinguishes the correct reordering from its inverse -- scattering
        ``sorted_samples`` into ``template_ranks`` instead of gathering from it
        yields the inverse permutation per step, which preserves each step's
        marginal and so passes shape/NaN/quantile checks.

        The history is deliberately non-monotone: for a monotone history every
        window's rank vector is the identity, which is its own inverse, and both
        the correct and the inverted reordering would agree.
        """
        from neuralforecast.utils import schaake_shuffle_sample

        monkeypatch.setattr(
            torch, "randperm", lambda n, generator=None: torch.arange(n)
        )

        Q = 99
        H = 3
        T = 40
        n_paths = T - H + 1  # == max_start, so templates are drawn without
        qp = torch.linspace(0.01, 0.99, Q)  # replacement: every window once
        # Monotonically increasing quantile values per step
        qv = torch.linspace(0, 100, Q).unsqueeze(0).unsqueeze(0).expand(
            1, H, Q
        ).clone().to(torch.float64)
        gen = torch.Generator().manual_seed(0)
        y = torch.randn(T, generator=gen, dtype=torch.float64).cumsum(0)
        result = schaake_shuffle_sample(qp, qv, [y], n_paths, seed=42)
        assert result.shape == (1, n_paths, H)
        assert not torch.any(torch.isnan(result))

        def ranks(x):  # (H, n_paths) -> ranks across paths, per step
            return torch.argsort(torch.argsort(x, dim=1), dim=1)

        templates = y.unfold(0, H, 1).T  # (H, n_paths): every window, in order
        # Guard the fixture: a rank structure that is its own inverse would make
        # this test blind to the direction of the reordering.
        assert not torch.equal(
            ranks(templates), torch.argsort(templates, dim=1)
        ), "history is too monotone to distinguish a permutation from its inverse"
        assert torch.equal(ranks(result[0].T), ranks(templates))

    def test_rank_structure_preserved(self):
        """The set of paths must reproduce the set of historical templates.

        With ``n_paths == max_start`` every window is used exactly once, so the
        multiset of per-path rank vectors is fully determined by the history and
        does not depend on the order the templates were drawn in. Unlike
        ``test_reorder_direction_is_gather_not_scatter`` this makes no
        assumption about which path receives which template.
        """
        from neuralforecast.utils import schaake_shuffle_sample

        Q = 99
        H = 3
        T = 40
        n_paths = T - H + 1
        qp = torch.linspace(0.01, 0.99, Q)
        # Monotonically increasing quantile values per step
        qv = torch.linspace(0, 100, Q).unsqueeze(0).unsqueeze(0).expand(
            1, H, Q
        ).clone().to(torch.float64)
        gen = torch.Generator().manual_seed(0)
        y = torch.randn(T, generator=gen, dtype=torch.float64).cumsum(0)
        result = schaake_shuffle_sample(qp, qv, [y], n_paths, seed=42)
        # Result should have correct shape and no NaN
        assert result.shape == (1, n_paths, H)
        assert not torch.any(torch.isnan(result))

        def rank_vectors(x):  # (H, n_paths) -> sorted per-path rank tuples
            ranks = torch.argsort(torch.argsort(x, dim=1), dim=1)
            return sorted(map(tuple, ranks.T.tolist()))

        templates = y.unfold(0, H, 1).T  # (H, n_paths): every window, in order
        assert rank_vectors(result[0].T) == rank_vectors(templates)

    def test_marginals_preserved(self):
        """Reordering must permute the draws of each step, never alter them.

        The other half of the Schaake contract: the shuffle induces temporal
        dependence without disturbing any horizon step's marginal distribution.
        """
        from neuralforecast.utils import schaake_shuffle_sample

        Q = 99
        H = 3
        T = 40
        n_paths = T - H + 1
        qp = torch.linspace(0.01, 0.99, Q)
        qv = torch.linspace(0, 100, Q).unsqueeze(0).unsqueeze(0).expand(
            1, H, Q
        ).clone().to(torch.float64)
        gen = torch.Generator().manual_seed(0)
        y = torch.randn(T, generator=gen, dtype=torch.float64).cumsum(0)
        shuffled = schaake_shuffle_sample(qp, qv, [y], n_paths, seed=42)[0]

        # The uniform draws are made before any history-dependent code runs, so
        # the same seed gives the same draws for a different history. A monotone
        # history yields identity rank templates, i.e. the sorted draws
        # themselves -- the reference multiset for each step.
        y_monotone = torch.arange(T, dtype=torch.float64)
        reference = schaake_shuffle_sample(
            qp, qv, [y_monotone], n_paths, seed=42
        )[0]
        for h in range(H):
            torch.testing.assert_close(
                torch.sort(shuffled[:, h]).values,
                torch.sort(reference[:, h]).values,
            )

    def test_temporal_dependence_matches_history(self):
        """Paths must inherit the step-to-step rank dependence of the history.

        A random-walk history has near-perfectly rank-correlated consecutive
        steps; reordering by its templates must carry that into the paths.
        Independent marginals alone would give a rank correlation near zero,
        and so does the inverse reordering, since it re-pairs each step's ranks
        across paths independently.
        """
        from neuralforecast.utils import schaake_shuffle_sample

        Q = 99
        H = 4
        n_paths = 2000
        qp = torch.linspace(0.01, 0.99, Q)
        qv = torch.linspace(0, 100, Q).unsqueeze(0).unsqueeze(0).expand(
            1, H, Q
        ).clone().to(torch.float64)
        gen = torch.Generator().manual_seed(0)
        # n_paths + H - 1 observations give exactly n_paths windows
        y = torch.randn(
            n_paths + H - 1, generator=gen, dtype=torch.float64
        ).cumsum(0)
        result = schaake_shuffle_sample(qp, qv, [y], n_paths, seed=42)[0]

        def spearman(a, b):
            ra = torch.argsort(torch.argsort(a)).to(torch.float64)
            rb = torch.argsort(torch.argsort(b)).to(torch.float64)
            return torch.corrcoef(torch.stack([ra, rb]))[0, 1].item()

        for lag in range(1, H):
            assert spearman(result[:, 0], result[:, lag]) > 0.9

    def test_history_equals_horizon(self):
        """Edge case: history length exactly equals horizon.

        Only one window exists, so ``max_start < n_paths`` and templates are
        drawn with replacement -- every path reuses that single template. Ranks
        are taken across paths within a step, so a template that is constant
        across paths carries no cross-path information and the result degenerates
        to comonotone paths: path ``p`` gets the ``p``-th smallest draw at every
        step. This is inherent to having a single template, not a defect.
        """
        from neuralforecast.utils import schaake_shuffle_sample

        Q = 5
        H = 4
        n_paths = 3
        qp = torch.linspace(0.1, 0.9, Q)
        qv = torch.randn(1, H, Q, dtype=torch.float64).cumsum(dim=-1)
        gen = torch.Generator().manual_seed(0)
        y_hist = [torch.randn(H, generator=gen, dtype=torch.float64)]  # exactly H
        result = schaake_shuffle_sample(qp, qv, y_hist, n_paths, seed=0)
        assert result.shape == (1, n_paths, H)

        ranks = torch.argsort(torch.argsort(result[0].T, dim=1), dim=1)
        identity = torch.arange(n_paths).expand(H, n_paths)
        assert torch.equal(ranks, identity)

    def test_nan_history_filtered(self):
        """NaNs in the history are dropped, and the length check uses the rest.

        A series padded with NaNs must behave exactly like the same series
        without them, and the ``ValueError`` must fire on the filtered length.
        """
        from neuralforecast.utils import schaake_shuffle_sample

        Q = 5
        H = 3
        n_paths = 4
        qp = torch.linspace(0.1, 0.9, Q)
        qv = torch.randn(1, H, Q, dtype=torch.float64).cumsum(dim=-1)
        gen = torch.Generator().manual_seed(0)
        y = torch.randn(20, generator=gen, dtype=torch.float64)

        padded = torch.cat([torch.full((5,), float("nan"), dtype=y.dtype), y])
        clean = schaake_shuffle_sample(qp, qv, [y], n_paths, seed=7)
        with_nans = schaake_shuffle_sample(qp, qv, [padded], n_paths, seed=7)
        torch.testing.assert_close(clean, with_nans)

        # 2 non-NaN observations for H=3: the filtered length is what counts.
        too_short = torch.cat(
            [torch.full((10,), float("nan"), dtype=y.dtype), y[:2]]
        )
        with pytest.raises(ValueError, match="history length 2 is shorter"):
            schaake_shuffle_sample(qp, qv, [too_short], n_paths, seed=7)


class TestSampleFromQuantiles:
    """Test the shared sample_from_quantiles dispatcher."""

    @pytest.mark.parametrize("method", ["gaussian_copula", "schaake_shuffle"])
    def test_sample_dtype_follows_quantile_forecasts(self, method, setup_dataset):
        from neuralforecast.utils import sample_from_quantiles

        values = np.tile([1.0, 2.0, 4.0], (setup_dataset.n_groups, 3, 1))
        kwargs = dict(
            quantile_positions=[0.1, 0.5, 0.9],
            dataset=setup_dataset,
            n_paths=5,
            seed=7,
            method=method,
        )
        double = sample_from_quantiles(quantile_values=values, **kwargs)
        single = sample_from_quantiles(
            quantile_values=values.astype(np.float32), **kwargs
        )
        assert double.dtype == np.float64
        assert single.dtype == np.float32
        np.testing.assert_array_equal(single, double.astype(np.float32))

    @pytest.mark.parametrize("method", ["gaussian_copula", "schaake_shuffle"])
    def test_blocks_of_series_match_one_block(self, method, monkeypatch):
        import neuralforecast.utils as utils

        rng = np.random.default_rng(0)
        n_series, H, n_paths = 5, 4, 6
        values = np.sort(rng.normal(size=(n_series, H, 3)), axis=-1)
        kwargs = dict(
            quantile_positions=torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64),
            quantile_values=torch.as_tensor(values),
            y_hist=[torch.as_tensor(rng.normal(size=20).cumsum()) for _ in range(5)],
            n_paths=n_paths,
            seed=0,
        )
        sampler = getattr(utils, f"{method}_sample")
        one_block = sampler(**kwargs)
        # Two series per block, so the last block is partial.
        monkeypatch.setattr(utils, "_SAMPLER_BLOCK_VALUES", 2 * H * n_paths)
        torch.testing.assert_close(sampler(**kwargs), one_block, rtol=0, atol=0)

    def test_invalid_method_raises(self):
        from neuralforecast.utils import sample_from_quantiles

        with pytest.raises(ValueError, match="Unknown simulation method"):
            sample_from_quantiles(
                quantile_positions=[0.1, 0.5, 0.9],
                quantile_values=np.zeros((1, 3, 3)),
                dataset=None,  # will fail before reaching dataset access
                n_paths=5,
                method="bogus",
            )

    def test_valid_methods_accepted(self):
        """Both valid methods should be accepted (tested via integration)."""
        from neuralforecast.utils import VALID_SIMULATION_METHODS

        assert "gaussian_copula" in VALID_SIMULATION_METHODS
        assert "schaake_shuffle" in VALID_SIMULATION_METHODS

    @pytest.mark.parametrize("method", ["gaussian_copula", "schaake_shuffle"])
    def test_level_order_does_not_change_samples(self, method):
        """An unsorted quantile grid must give the same paths as a sorted one."""
        from neuralforecast.tsdataset import TimeSeriesDataset
        from neuralforecast.utils import AirPassengersPanel, sample_from_quantiles

        dataset, *_ = TimeSeriesDataset.from_df(
            AirPassengersPanel[["unique_id", "ds", "y"]]
        )
        n_series, h = dataset.n_groups, 12
        q = np.array([0.05, 0.1, 0.5, 0.9, 0.95])
        perm = np.array([2, 0, 1, 3, 4])
        vals = np.tile(100 * q, (n_series, h, 1))

        a = sample_from_quantiles(q, vals, dataset, n_paths=500, seed=0, method=method)
        b = sample_from_quantiles(
            q[perm], vals[..., perm], dataset, n_paths=500, seed=0, method=method
        )

        np.testing.assert_allclose(a, b)


class TestConstants:
    def test_default_quantile_grid(self):
        from neuralforecast.utils import DEFAULT_QUANTILE_GRID

        assert len(DEFAULT_QUANTILE_GRID) == 99
        assert DEFAULT_QUANTILE_GRID[0] == 0.01
        assert DEFAULT_QUANTILE_GRID[-1] == 0.99
        # Should be strictly increasing
        for i in range(len(DEFAULT_QUANTILE_GRID) - 1):
            assert DEFAULT_QUANTILE_GRID[i] < DEFAULT_QUANTILE_GRID[i + 1]
