from unittest.mock import patch

import numpy as np
import pandas as pd
import polars as pl
import pytest

from neuralforecast import core
from neuralforecast.models import NHITS


@pytest.fixture(
    params=[pytest.param(pd.DataFrame, id="pandas"), pytest.param(pl.DataFrame, id="polars")]
)
def dataframe(request):
    return request.param


@pytest.fixture
def forecast():
    return core.NeuralForecast(models=[NHITS(h=1, input_size=2, max_steps=1)], freq=1)


@pytest.mark.parametrize("mask", [None, [1, 0]], ids=["no-mask", "masked"])
def test_check_nan_skips_dataframe_filter(forecast, dataframe, mask):
    data = {"unique_id": [1, 1], "ds": [0, 1], "y": [1.0, 2.0]}
    if mask is not None:
        data["available_mask"] = mask
    df = dataframe(data)

    with patch.object(
        core.ufp, "filter_with_mask", wraps=core.ufp.filter_with_mask
    ) as filter_rows:
        forecast._check_nan(df, None, "unique_id", "ds", "y")

    filter_rows.assert_not_called()


@pytest.mark.parametrize("missing", [np.nan, None], ids=["nan", "null"])
@pytest.mark.parametrize(
    "availability", [None, 1, 0], ids=["no-mask", "available", "unavailable"]
)
def test_check_nan_respects_available_mask(forecast, dataframe, missing, availability):
    data = {"unique_id": [1, 1], "ds": [0, 1], "y": [1.0, missing]}
    if availability is not None:
        data["available_mask"] = [1, availability]
    df = dataframe(data)

    if availability == 0:
        forecast._check_nan(df, None, "unique_id", "ds", "y")
    else:
        with pytest.raises(ValueError, match=r"Found missing values in \['y'\]"):
            forecast._check_nan(df, None, "unique_id", "ds", "y")


@pytest.mark.parametrize("availability", [0, 1], ids=["unavailable", "available"])
@pytest.mark.parametrize(
    ("weight", "error"),
    [
        pytest.param(np.nan, "contains NaN values", id="nan"),
        pytest.param(None, "contains NaN values", id="null"),
        pytest.param(-1.0, "must be non-negative", id="negative"),
    ],
)
def test_check_nan_respects_sample_weight_mask(
    forecast, dataframe, availability, weight, error
):
    df = dataframe(
        {
            "unique_id": [1, 1],
            "ds": [0, 1],
            "y": [1.0, 2.0],
            "available_mask": [1, availability],
            "sample_weight": [1.0, weight],
        }
    )

    if availability:
        with pytest.raises(ValueError, match=f"sample_weight column {error}"):
            forecast._check_nan(df, None, "unique_id", "ds", "y")
    else:
        forecast._check_nan(df, None, "unique_id", "ds", "y")
