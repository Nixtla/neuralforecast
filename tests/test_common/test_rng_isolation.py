"""Building, loading and predicting with a model must leave the caller's RNG state alone.

`BaseModel.__init__` seeds Python, NumPy and PyTorch with `random_seed` so that
weight initialisation is reproducible, and `predict` reseeds PyTorch so that
sampling is. Neither may leak: a program that has seeded its own experiment must
get the same random numbers whether or not a forecasting model was built, loaded
or queried in between.
"""

import random

import numpy as np
import pytest
import torch

from neuralforecast import NeuralForecast
from neuralforecast.losses.pytorch import DistributionLoss
from neuralforecast.models import MLP, NBEATS, NLinear
from neuralforecast.tsdataset import TimeSeriesDataset
from neuralforecast.utils import AirPassengersDF, AirPassengersPanel


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _draw():
    return random.random(), float(np.random.rand()), float(torch.rand(1))


def _expected(seed):
    """What the caller draws after seeding, with no model in between."""
    _seed(seed)
    return _draw()


def _model(**kwargs):
    return NLinear(h=2, input_size=4, max_steps=1, **kwargs)


def _same_weights(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


_TRAINER_KWARGS = dict(
    max_steps=1, enable_progress_bar=False, logger=False, enable_checkpointing=False
)


def _fit(model):
    nf = NeuralForecast(models=[model], freq="ME")
    nf.fit(AirPassengersPanel)
    return nf


@pytest.fixture(scope="module")
def fitted_point():
    return _fit(NLinear(h=2, input_size=4, **_TRAINER_KWARGS))


@pytest.fixture(scope="module")
def fitted_probabilistic():
    """Predictions are sampled, so they depend on the seed `predict` sets."""
    return _fit(
        MLP(h=2, input_size=4, loss=DistributionLoss("Normal"), **_TRAINER_KWARGS)
    )


@pytest.mark.parametrize("seed", [7, 8])
def test_construction_keeps_the_callers_rng_state(seed):
    expected = _expected(seed)
    _seed(seed)
    _model()
    assert _draw() == expected


def test_two_caller_seeds_stay_different_after_construction():
    draws = []
    for seed in (7, 8):
        _seed(seed)
        _model()
        draws.append(_draw())
    assert draws[0] != draws[1]


def test_weights_depend_on_random_seed_only():
    _seed(7)
    a = _model(random_seed=1)
    _seed(8)
    b = _model(random_seed=1)
    c = _model(random_seed=2)
    assert _same_weights(a, b)
    assert not _same_weights(a, c)


def test_hyperparameters_are_still_collected_through_subclasses():
    class Custom(NLinear):
        def __init__(self, extra=1, **kwargs):
            super().__init__(**kwargs)
            self.extra = extra

    model = Custom(extra=5, h=2, input_size=4, max_steps=1, random_seed=3)
    assert model.hparams["h"] == 2
    assert model.hparams["random_seed"] == 3
    assert model.hparams["extra"] == 5


def test_model_load_keeps_the_callers_rng_state(tmp_path):
    path = str(tmp_path / "model.ckpt")
    _model().save(path)
    expected = _expected(7)
    _seed(7)
    NLinear.load(path)
    assert _draw() == expected


def test_core_load_keeps_the_callers_rng_state(fitted_point, tmp_path):
    fitted_point.save(str(tmp_path), overwrite=True)
    expected = _expected(7)
    _seed(7)
    NeuralForecast.load(str(tmp_path))
    assert _draw() == expected


@pytest.mark.parametrize("fixture", ["fitted_point", "fitted_probabilistic"])
def test_predict_keeps_the_callers_rng_state(fixture, request):
    nf = request.getfixturevalue(fixture)
    expected = _expected(7)
    _seed(7)
    nf.predict()
    assert _draw() == expected


def test_sampled_predictions_are_still_reproducible(fitted_probabilistic):
    _seed(7)
    first = fitted_probabilistic.predict()
    _seed(8)
    second = fitted_probabilistic.predict()
    assert first.equals(second)


def test_decompose_keeps_the_callers_rng_state():
    dataset, *_ = TimeSeriesDataset.from_df(AirPassengersDF)
    model = NBEATS(
        h=12,
        input_size=24,
        max_steps=1,
        accelerator="cpu",
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
    )
    expected = _expected(7)
    _seed(7)
    model.decompose(dataset=dataset)
    assert _draw() == expected
