import tracemalloc

import numpy as np
import pandas as pd
import polars as pl
import pytest

from neuralforecast import core
from neuralforecast.models import NHITS


@pytest.fixture(
    params=[
        pytest.param(pd.DataFrame, id="pandas"),
        pytest.param(pl.DataFrame, id="polars"),
    ]
)
def dataframe(request):
    return request.param


@pytest.fixture
def forecast():
    return core.NeuralForecast(models=[NHITS(h=1, input_size=2, max_steps=1)], freq=1)


@pytest.mark.parametrize("masked", [False, True], ids=["no-mask", "masked"])
def test_check_nan_does_not_copy_the_frame(forecast, masked):
    n = 1_000_000
    rng = np.random.default_rng(0)
    data = {
        "unique_id": np.zeros(n, dtype=np.int64),
        "ds": np.arange(n),
        "y": rng.random(n),
        **{f"x{i}": rng.random(n) for i in range(4)},
    }
    if masked:
        data["available_mask"] = (rng.random(n) < 0.8).astype(np.int64)
        data["available_mask"][0] = 0
        data["y"][0] = np.nan
    df = pd.DataFrame(data)
    frame_bytes = df.memory_usage(index=False).sum()

    tracemalloc.start()
    try:
        forecast._check_nan(df, None, "unique_id", "ds", "y")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak < frame_bytes / 4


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


@pytest.mark.parametrize("availability", [0, 1], ids=["unavailable", "available"])
def test_check_nan_polars_string_column_respects_mask(forecast, availability):
    df = pl.DataFrame(
        {
            "unique_id": [1, 1],
            "ds": [0, 1],
            "y": [1.0, 2.0],
            "available_mask": [1, availability],
            "store": ["a", None],
        }
    )

    if availability:
        with pytest.raises(ValueError, match=r"Found missing values in \['store'\]"):
            forecast._check_nan(df, None, "unique_id", "ds", "y")
    else:
        forecast._check_nan(df, None, "unique_id", "ds", "y")
