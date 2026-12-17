from urllib.parse import unquote

import numpy as np
import pandas as pd
import polars
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from neuralforecast._serialization import decode_dataset, encode_dataset
from neuralforecast.tsdataset import (
    LocalFilesTimeSeriesDataset,
    TimeSeriesDataModule,
    TimeSeriesDataset,
)
from neuralforecast.utils import generate_series


@pytest.fixture
def setup_data():
    temporal_df = generate_series(
        n_series=1000, n_temporal_features=0, equal_ends=False
    )
    sorted_temporal_df = temporal_df.sort_values(["unique_id", "ds"])
    unsorted_temporal_df = sorted_temporal_df.sample(frac=1.0)

    return temporal_df, sorted_temporal_df, unsorted_temporal_df


# Testing sort_df=True functionality
def test_sort_df(setup_data):
    temporal_df, sorted_temporal_df, unsorted_temporal_df = setup_data
    dataset, indices, dates, ds = TimeSeriesDataset.from_df(df=unsorted_temporal_df)

    np.testing.assert_allclose(
        dataset.temporal[:, :-1],
        sorted_temporal_df.drop(columns=["unique_id", "ds"]).values,
    )
    np.testing.assert_array_equal(indices, pd.Series(sorted_temporal_df["unique_id"].unique()))
    np.testing.assert_array_equal(dates, temporal_df.groupby("unique_id", observed=True)["ds"].max().values)


def test_data_module(setup_data):
    temporal_df, sorted_temporal_df, unsorted_temporal_df = setup_data
    dataset, indices, dates, ds = TimeSeriesDataset.from_df(df=unsorted_temporal_df)

    batch_size = 128

    data = TimeSeriesDataModule(dataset=dataset, batch_size=batch_size, drop_last=True)
    for batch in data.train_dataloader():
        assert batch["temporal"].shape[:2] == (batch_size, 2)
        assert batch["temporal"].shape[2] <= dataset.max_size
        np.testing.assert_array_equal(batch["temporal_cols"], ["y", "available_mask"])


@pytest.mark.parametrize(
    "n_series, train_batches, valid_batches",
    [(5, [2, 2], [4, 1]), (3, [2], [3])],
)
def test_data_module_drop_last_keeps_every_validation_series(
    n_series, train_batches, valid_batches
):
    # `drop_last` is for training batches: validation must still see every series.
    temporal_df = generate_series(n_series=n_series, n_temporal_features=0)
    dataset, *_ = TimeSeriesDataset.from_df(df=temporal_df)

    data = TimeSeriesDataModule(
        dataset=dataset, batch_size=2, valid_batch_size=4, drop_last=True
    )

    assert [len(b["temporal"]) for b in data.train_dataloader()] == train_batches
    assert [len(b["temporal"]) for b in data.val_dataloader()] == valid_batches


@pytest.mark.parametrize(
    "kwargs, fit_persistent, predict_persistent",
    [
        ({}, False, False),
        ({"num_workers": 0}, False, False),
        ({"num_workers": 1}, True, False),
        ({"num_workers": 1, "persistent_workers": False}, False, False),
        ({"num_workers": 1, "persistent_workers": True}, True, True),
    ],
)
def test_persistent_workers(setup_dataset, kwargs, fit_persistent, predict_persistent):
    module = TimeSeriesDataModule(setup_dataset, **kwargs)
    assert module.train_dataloader().persistent_workers is fit_persistent
    assert module.val_dataloader().persistent_workers is fit_persistent
    assert module.predict_dataloader().persistent_workers is predict_persistent


def test_static_features(setup_data):
    temporal_df, sorted_temporal_df, unsorted_temporal_df = setup_data
    batch_size = 128
    n_static_features = 2
    n_temporal_features = 4
    temporal_df, static_df = generate_series(
        n_series=1000,
        n_static_features=n_static_features,
        n_temporal_features=n_temporal_features,
        equal_ends=False,
    )

    dataset, indices, dates, ds = TimeSeriesDataset.from_df(
        df=temporal_df, static_df=static_df
    )
    data = TimeSeriesDataModule(dataset=dataset, batch_size=batch_size, drop_last=True)

    for batch in data.train_dataloader():
        assert batch["temporal"].shape[:2] == (batch_size, n_temporal_features + 2)
        assert batch["temporal"].shape[2] <= dataset.max_size
        np.testing.assert_array_equal(
            batch["temporal_cols"],
            ["y"]
            + [f"temporal_{i}" for i in range(n_temporal_features)]
            + ["available_mask"],
        )

        assert batch["static"].shape == (batch_size, n_static_features)
        np.testing.assert_array_equal(batch["static_cols"], [f"static_{i}" for i in range(n_static_features)])


# Testing sort_df=True functionality
def test_sort_df_mask():
    temporal_df = generate_series(n_series=2, n_temporal_features=2, equal_ends=True)
    temporal_df = temporal_df.groupby("unique_id").tail(10)
    temporal_df = temporal_df.reset_index()
    temporal_full_df = temporal_df.sort_values(["unique_id", "ds"]).reset_index(
        drop=True
    )
    temporal_full_df.loc[temporal_full_df.ds > "2001-05-11", ["y", "temporal_0"]] = None

    split1_df = temporal_full_df.loc[temporal_full_df.ds <= "2001-05-11"]
    split2_df = temporal_full_df.loc[temporal_full_df.ds > "2001-05-11"]
    # Testing available mask
    temporal_df_w_mask = temporal_df.copy()
    temporal_df_w_mask["available_mask"] = 1

    # Mask with all 1's
    dataset, indices, dates, ds = TimeSeriesDataset.from_df(df=temporal_df_w_mask)
    mask_average = dataset.temporal[:, -1].mean()
    np.testing.assert_almost_equal(mask_average, 1.0000)

    # Add 0's to available mask
    temporal_df_w_mask.loc[temporal_df_w_mask.ds > "2001-05-11", "available_mask"] = 0
    dataset, indices, dates, ds = TimeSeriesDataset.from_df(df=temporal_df_w_mask)
    mask_average = dataset.temporal[:, -1].mean()
    np.testing.assert_almost_equal(mask_average, 0.7000)

    # Available mask not in last column
    temporal_df_w_mask = temporal_df_w_mask[
        ["unique_id", "ds", "y", "available_mask", "temporal_0", "temporal_1"]
    ]
    dataset, indices, dates, ds = TimeSeriesDataset.from_df(df=temporal_df_w_mask)
    mask_average = dataset.temporal[:, 1].mean()
    np.testing.assert_almost_equal(mask_average, 0.7000)

    # To test correct future_df wrangling of the `update_df` method
    # We are checking that we are able to recover the AirPassengers dataset
    # using the dataframe or splitting it into parts and initializing.

    # FULL DATASET
    dataset_full, indices_full, dates_full, ds_full = TimeSeriesDataset.from_df(
        df=temporal_full_df
    )
    # SPLIT_1 DATASET
    dataset_1, indices_1, dates_1, ds_1 = TimeSeriesDataset.from_df(df=split1_df)
    dataset_1 = dataset_1.update_dataset(dataset_1, split2_df)
    np.testing.assert_almost_equal(
        dataset_full.temporal.numpy(), dataset_1.temporal.numpy()
    )
    np.testing.assert_almost_equal(dataset_full.max_size, dataset_1.max_size)
    np.testing.assert_almost_equal(dataset_full.indptr, dataset_1.indptr)

@pytest.fixture
def temporal_df():
    n_static_features = 0
    n_temporal_features = 2

    return generate_series(n_series=100,
                                  min_length=50,
                                  max_length=100,
                                  n_static_features=n_static_features,
                                  n_temporal_features=n_temporal_features,
                                  equal_ends=False)


# Testing trim_dataset functionality
def test_trim_dataset(temporal_df):

    n_static_features = 2
    n_temporal_features = 4
    _, static_df = generate_series(n_series=1000,
                                            n_static_features=n_static_features,
                                            n_temporal_features=n_temporal_features,
                                            equal_ends=False)
    dataset, indices, dates, ds = TimeSeriesDataset.from_df(
        df=temporal_df, static_df=static_df
    )
    left_trim = 10
    right_trim = 20
    dataset_trimmed = dataset.trim_dataset(
        dataset, left_trim=left_trim, right_trim=right_trim
    )

    np.testing.assert_almost_equal(
        dataset.temporal[
            dataset.indptr[50] + left_trim : dataset.indptr[51] - right_trim
        ].numpy(),
        dataset_trimmed.temporal[
            dataset_trimmed.indptr[50] : dataset_trimmed.indptr[51]
        ].numpy(),
    )


def test_polars_integration(temporal_df):
    _, static_df = generate_series(n_series=1000,
                                   n_static_features=2,
                                   n_temporal_features=4,
                                   equal_ends=False)
    dataset, indices, dates, ds = TimeSeriesDataset.from_df(df=temporal_df, static_df=static_df)



    temporal_df2 = temporal_df.copy()
    for col in ('unique_id', 'temporal_0', 'temporal_1'):
        temporal_df2[col] = temporal_df2[col].cat.codes
    temporal_pl = polars.from_pandas(temporal_df2).sample(fraction=1.0)
    dataset_pl, indices_pl, dates_pl, ds_pl = TimeSeriesDataset.from_df(df=temporal_pl, static_df=static_df)

    # Compare array-like attributes with .all()
    for attr in ('static_cols', 'temporal_cols'):
        assert getattr(dataset, attr).equals(getattr(dataset_pl, attr))

    # Compare scalar attributes directly
    for attr in ('min_size', 'max_size', 'n_groups'):
        assert getattr(dataset, attr) == getattr(dataset_pl, attr)

    torch.testing.assert_close(dataset.temporal, dataset_pl.temporal)
    torch.testing.assert_close(dataset.static, dataset_pl.static)
    pd.testing.assert_series_equal(indices.astype('int64'), indices_pl.to_pandas().astype('int64'))
    pd.testing.assert_index_equal(dates, pd.Index(dates_pl, name='ds'))
    np.testing.assert_array_equal(ds, ds_pl)
    np.testing.assert_array_equal(dataset.indptr, dataset_pl.indptr)


def _static_alignment_frames(id_kind):
    # Series s0..s11, each with a static value equal to its number. The numeric
    # category order differs from the alphabetical one (s0, s1, s10, s11, s2, ...).
    names = [f"s{i}" for i in range(12)]
    n = 3
    if id_kind == "int":
        series_ids, static_ids = list(range(12)), list(range(12))
    else:
        series_ids, static_ids = names, names
    df = pd.DataFrame(
        {
            "unique_id": np.repeat(series_ids, n),
            "ds": np.tile(np.arange(n), 12),
            "y": 1.0,
        }
    )
    # static_df is shuffled and holds an extra series that is not in df
    extra = 99 if id_kind == "int" else "extra"
    static_df = pd.DataFrame(
        {
            "unique_id": static_ids[::-1] + [extra],
            "group": list(np.arange(12, dtype=float)[::-1]) + [-1.0],
        }
    )
    if id_kind == "pandas_categorical":
        df["unique_id"] = pd.Categorical(df["unique_id"], categories=names)
    if id_kind == "polars_categorical":
        df = polars.from_pandas(df).with_columns(
            polars.col("unique_id").cast(polars.Categorical)
        )
        static_df = polars.from_pandas(static_df)
    return df, static_df


@pytest.mark.parametrize(
    "id_kind", ["str", "int", "pandas_categorical", "polars_categorical"]
)
def test_static_features_follow_the_series_in_df(id_kind):
    df, static_df = _static_alignment_frames(id_kind)

    dataset, uids, *_ = TimeSeriesDataset.from_df(df=df, static_df=static_df)

    expected = [float(str(uid).lstrip("s")) for uid in uids.to_list()]
    np.testing.assert_array_equal(dataset.static.numpy()[:, 0], expected)


@pytest.mark.parametrize(
    "static_ids, message",
    [
        (["b"], r"missing: \['c'\]"),
        (["a", "b"], r"missing: \['c'\]"),
        (["b", "c", "c"], r"duplicated: \['c'\]"),
        (["b", "b"], r"missing: \['c'\]; duplicated: \['b'\]"),
    ],
    ids=["short", "wrong", "dup", "dup_for_missing"],
)
def test_static_df_must_cover_each_series_once(static_ids, message):
    df = pd.DataFrame(
        {
            "unique_id": ["b", "b", "c", "c"],
            "ds": [1, 2, 1, 2],
            "y": [1.0, 2.0, 3.0, 4.0],
        }
    )
    static_df = pd.DataFrame(
        {"unique_id": static_ids, "group": np.arange(len(static_ids), dtype=float)}
    )

    with pytest.raises(ValueError, match=message):
        TimeSeriesDataset.from_df(df=df, static_df=static_df)


def test_static_df_ids_must_have_the_type_of_df_ids():
    df = pd.DataFrame({"unique_id": [1, 1], "ds": [1, 2], "y": [1.0, 2.0]})
    static_df = pd.DataFrame({"unique_id": ["1"], "group": [1.0]})

    with pytest.raises(ValueError, match="same type"):
        TimeSeriesDataset.from_df(df=df, static_df=static_df)


def _partition_names(ids):
    # the string form pyarrow writes into partition directory names
    return pa.Array.from_pandas(pd.Series(ids)).cast(pa.string()).to_pylist()


@pytest.mark.parametrize("with_extra", [False, True], ids=["same_ids", "extra_id"])
@pytest.mark.parametrize("order", ["sorted", "reversed"])
@pytest.mark.parametrize(
    "id_kind",
    [
        "str",
        "int",
        "float",
        "datetime",
        "pandas_categorical",
        "polars",
        "url_encoded",
    ],
)
def test_local_files_static_features_follow_the_directories(
    tmp_path, id_kind, order, with_extra
):
    if id_kind == "int":
        ids = list(range(12))
    elif id_kind == "float":
        # whole floats are written as "1", others as "2.5"
        ids = [i + 0.5 if i % 2 else float(i) for i in range(12)]
    elif id_kind == "datetime":
        ids = list(pd.date_range("2024-01-01", periods=12, freq="7h"))
    elif id_kind == "url_encoded":
        ids = [f"s {i}" for i in range(12)]
    else:
        ids = [f"s{i}" for i in range(12)]
    df = pd.DataFrame(
        {"unique_id": np.repeat(ids, 3), "ds": np.tile(np.arange(3), 12), "y": 1.0}
    )
    df.to_parquet(tmp_path, partition_cols=["unique_id"], index=False)
    directories = sorted(str(path) for path in tmp_path.iterdir())
    if order == "reversed":
        directories = directories[::-1]
    # static_df is in another order, and may hold a series without a directory
    static_df = pd.DataFrame(
        {"unique_id": ids[::-1], "group": np.arange(12, dtype=float)[::-1]}
    )
    if with_extra:
        extra = pd.DataFrame(
            {
                "unique_id": [
                    {
                        "int": 99,
                        "float": 99.5,
                        "datetime": pd.Timestamp("2030-01-01"),
                    }.get(id_kind, "extra")
                ],
                "group": [-1.0],
            }
        )
        static_df = pd.concat([static_df, extra], ignore_index=True)
    if id_kind == "pandas_categorical":
        static_df["unique_id"] = pd.Categorical(
            static_df["unique_id"], categories=static_df["unique_id"]
        )
    if id_kind == "polars":
        static_df = polars.from_pandas(static_df)
    original = static_df.clone() if id_kind == "polars" else static_df.copy()

    dataset = LocalFilesTimeSeriesDataset.from_data_directories(
        directories, static_df=static_df
    )

    names = _partition_names(ids)
    expected = [names.index(unquote(path.split("=")[-1])) for path in directories]
    np.testing.assert_array_equal(dataset.static.numpy()[:, 0], expected)
    if id_kind == "polars":
        assert static_df.equals(original)
    else:
        pd.testing.assert_frame_equal(static_df, original)


def test_local_files_static_df_must_cover_each_directory(tmp_path):
    df = pd.DataFrame({"unique_id": ["a", "b"], "ds": [1, 1], "y": [1.0, 2.0]})
    df.to_parquet(tmp_path, partition_cols=["unique_id"], index=False)
    directories = sorted(str(path) for path in tmp_path.iterdir())
    static_df = pd.DataFrame({"unique_id": ["a"], "group": [1.0]})

    with pytest.raises(ValueError, match=r"missing: \['b'\]"):
        LocalFilesTimeSeriesDataset.from_data_directories(
            directories, static_df=static_df
        )


def test_local_files_static_features_with_bool_ids(tmp_path):
    df = pd.DataFrame({"unique_id": [True, False], "ds": [1, 1], "y": [1.0, 2.0]})
    df.to_parquet(tmp_path, partition_cols=["unique_id"], index=False)
    directories = sorted(str(path) for path in tmp_path.iterdir())
    static_df = pd.DataFrame({"unique_id": [True, False], "group": [1.0, 0.0]})

    dataset = LocalFilesTimeSeriesDataset.from_data_directories(
        directories, static_df=static_df
    )

    # directories are named unique_id=false and unique_id=true
    np.testing.assert_array_equal(dataset.static.numpy()[:, 0], [0.0, 1.0])


def test_eq_same_values(setup_data):
    temporal_df, sorted_temporal_df, unsorted_temporal_df = setup_data
    dataset, *_ = TimeSeriesDataset.from_df(df=unsorted_temporal_df)
    replica, *_ = TimeSeriesDataset.from_df(df=sorted_temporal_df)

    assert dataset == dataset
    assert dataset == replica


def test_eq_differing_values(setup_data):
    temporal_df, *_ = setup_data
    dataset, *_ = TimeSeriesDataset.from_df(df=temporal_df)

    modified_df = temporal_df.copy()
    modified_df.loc[modified_df.index[0], "y"] += 1.0
    modified, *_ = TimeSeriesDataset.from_df(df=modified_df)

    assert dataset != modified


def test_eq_static_features(setup_data):
    temporal_df, *_ = setup_data
    _, static_df = generate_series(
        n_series=1000, n_static_features=2, n_temporal_features=0, equal_ends=False
    )
    with_static, *_ = TimeSeriesDataset.from_df(df=temporal_df, static_df=static_df)
    replica, *_ = TimeSeriesDataset.from_df(df=temporal_df, static_df=static_df)
    without_static, *_ = TimeSeriesDataset.from_df(df=temporal_df)

    assert with_static == replica
    assert with_static != without_static


def test_eq_non_dataset_returns_false(setup_data):
    temporal_df, *_ = setup_data
    dataset, *_ = TimeSeriesDataset.from_df(df=temporal_df)

    assert (dataset == "not-a-dataset") is False


def _dataset(temporal, indptr, cols=("y",), y_idx=0, static=None, static_cols=None):
    return TimeSeriesDataset(
        temporal=temporal,
        temporal_cols=list(cols),
        indptr=np.array(indptr),
        y_idx=y_idx,
        static=static,
        static_cols=static_cols,
    )


def test_eq_requires_exact_values():
    """A near-equal value is a different dataset: equality carries no tolerance."""
    base = torch.tensor([[112.0], [113.0]])
    dataset = _dataset(base, [0, 2])
    nudged = _dataset(torch.tensor([[112.001], [113.0]]), [0, 2])

    assert dataset != nudged


def test_eq_treats_a_matching_nan_as_equal():
    """equal_nan=True is a stated design choice: the same NaN compares equal."""
    nan = float("nan")
    left = _dataset(torch.tensor([[1.0], [nan]]), [0, 2])
    right = _dataset(torch.tensor([[1.0], [nan]]), [0, 2])

    assert left == right


def test_eq_compares_the_series_boundaries():
    """Same flat values split into different series are different datasets."""
    flat = torch.tensor([[1.0], [2.0], [3.0]])
    one_series = _dataset(flat, [0, 3])
    two_series = _dataset(flat.clone(), [0, 1, 3])

    assert one_series != two_series


def test_eq_compares_the_column_names():
    """Same values under a different column name are a different dataset."""
    values = torch.tensor([[1.0], [2.0]])
    target = _dataset(values, [0, 2], cols=("y",))
    renamed = _dataset(values.clone(), [0, 2], cols=("target",))

    assert target != renamed


def test_eq_compares_static_values():
    """The same static columns with different values are a different dataset."""
    temporal = torch.tensor([[1.0], [2.0]])
    left = _dataset(temporal, [0, 2], static=torch.tensor([[10.0]]), static_cols=["s"])
    right = _dataset(
        temporal.clone(), [0, 2], static=torch.tensor([[11.0]]), static_cols=["s"]
    )

    assert left != right


def test_eq_compares_the_static_column_names():
    """The same static values under different names are a different dataset."""
    temporal, static = torch.tensor([[1.0], [2.0]]), torch.tensor([[10.0]])
    left = _dataset(temporal, [0, 2], static=static, static_cols=["a"])
    right = _dataset(temporal.clone(), [0, 2], static=static.clone(), static_cols=["b"])

    assert left != right


def test_eq_compares_y_idx():
    """Datasets that differ only in which column is the target are different."""
    values = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    assert _dataset(values, [0, 2], cols=("y", "x")) != _dataset(
        values.clone(), [0, 2], cols=("y", "x"), y_idx=1
    )


def test_eq_allows_static_without_column_names():
    """static set with static_cols=None compares values and does not raise."""
    temporal = torch.tensor([[1.0], [2.0]])
    left = _dataset(temporal, [0, 2], static=torch.tensor([[10.0]]))
    same = _dataset(temporal.clone(), [0, 2], static=torch.tensor([[10.0]]))
    other = _dataset(temporal.clone(), [0, 2], static=torch.tensor([[11.0]]))

    assert left == same
    assert left != other


def _write_chunks(series_dir, ds, bounds):
    # chunk k covers ds[bounds[k]:bounds[k+1]] and is saved as part-<k>.parquet
    series_dir.mkdir()
    for k, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        pd.DataFrame({"ds": ds[lo:hi], "y": np.arange(lo, hi, dtype=float)}).to_parquet(
            series_dir / f"part-{k}.parquet"
        )


def test_local_files_dataset_reads_chunks_in_time_order(tmp_path):
    # part-0, part-1, part-10, part-11, part-2, ... sorts differently from time
    ds = pd.date_range("2024-01-01", periods=120, freq="D")
    series_dir = tmp_path / "unique_id=a"
    _write_chunks(series_dir, ds, list(range(0, 121, 10)))
    # the last chunk is written with several row groups
    pd.DataFrame({"ds": ds[110:], "y": np.arange(110, 120, dtype=float)}).to_parquet(
        series_dir / "part-11.parquet", row_group_size=3
    )
    assert pq.read_metadata(series_dir / "part-11.parquet").num_row_groups > 1
    dataset = LocalFilesTimeSeriesDataset.from_data_directories([str(series_dir)])
    assert dataset.last_times[0] == ds[-1]
    assert dataset.max_size == 120
    assert dataset[0]["temporal"][0].tolist() == list(range(120))


def test_local_files_dataset_keeps_time_order_after_save_and_load(tmp_path):
    ds = pd.date_range("2024-01-01", periods=120, freq="D")
    series_dir = tmp_path / "unique_id=a"
    _write_chunks(series_dir, ds, list(range(0, 121, 10)))
    dataset = LocalFilesTimeSeriesDataset.from_data_directories([str(series_dir)])

    # `series_files` isn't saved, so loading rebuilds it from the files
    loaded = decode_dataset(*encode_dataset(dataset))

    assert loaded.series_files == dataset.series_files
    assert loaded[0]["temporal"][0].tolist() == list(range(120))


def test_local_files_dataset_raises_on_series_without_files(tmp_path):
    ds = pd.date_range("2024-01-01", periods=20, freq="D")
    series_dir = tmp_path / "unique_id=a"
    _write_chunks(series_dir, ds, [0, 10, 20])
    meta, tensors = encode_dataset(
        LocalFilesTimeSeriesDataset.from_data_directories([str(series_dir)])
    )
    meta["fields"]["files_ds"] = [str(tmp_path / "unique_id=missing")]

    with pytest.raises(ValueError, match="No parquet files found"):
        decode_dataset(meta, tensors)


def test_local_files_dataset_raises_on_overlapping_chunks(tmp_path):
    ds = pd.date_range("2024-01-01", periods=120, freq="D")
    series_dir = tmp_path / "unique_id=a"
    _write_chunks(series_dir, ds, [0, 60])
    pd.DataFrame({"ds": ds[50:], "y": np.arange(50, 120, dtype=float)}).to_parquet(
        series_dir / "part-1.parquet"
    )
    with pytest.raises(ValueError, match="overlap"):
        LocalFilesTimeSeriesDataset.from_data_directories([str(series_dir)])
    # a chunk starting exactly at the previous chunk's last time overlaps too
    pd.DataFrame({"ds": ds[59:], "y": np.arange(59, 120, dtype=float)}).to_parquet(
        series_dir / "part-1.parquet"
    )
    with pytest.raises(ValueError, match="overlap"):
        LocalFilesTimeSeriesDataset.from_data_directories([str(series_dir)])


def _to_df_cls(df, df_cls):
    return polars.from_pandas(df) if df_cls is polars.DataFrame else df


def _align_mask(new_df, df_cls):
    df = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2024-01-01", periods=6, freq="D"),
            "y": np.arange(6.0),
            "available_mask": 1.0,
        }
    )
    dataset, *_ = TimeSeriesDataset.from_df(_to_df_cls(df, df_cls))
    aligned = dataset.align(
        _to_df_cls(new_df, df_cls), id_col="unique_id", time_col="ds", target_col="y"
    )
    mask_idx = aligned.temporal_cols.get_loc("available_mask")
    return aligned.temporal[:, mask_idx].tolist()


@pytest.mark.parametrize(
    "df_cls", [pd.DataFrame, polars.DataFrame], ids=["pandas", "polars"]
)
def test_align_keeps_user_available_mask(df_cls):
    val_df = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2024-01-07", periods=4, freq="D"),
            "y": [0.0, 7.0, 0.0, 9.0],
            "available_mask": [0.0, 1.0, 0.0, 1.0],
        }
    )
    assert _align_mask(val_df, df_cls) == [0.0, 1.0, 0.0, 1.0]


@pytest.mark.parametrize(
    "df_cls", [pd.DataFrame, polars.DataFrame], ids=["pandas", "polars"]
)
def test_align_fills_missing_available_mask(df_cls):
    futr_df = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2024-01-07", periods=3, freq="D"),
        }
    )
    assert _align_mask(futr_df, df_cls) == [1.0, 1.0, 1.0]


def _uneven_df():
    lengths = {"a": 5, "b": 8, "c": 40, "d": 6}
    return pd.concat(
        pd.DataFrame(
            {
                "unique_id": uid,
                "ds": pd.date_range("2024-01-01", periods=n, freq="D"),
                "y": np.arange(1, n + 1, dtype=float),
            }
        )
        for uid, n in lengths.items()
    )


def test_loader_pads_to_longest_series_in_batch():
    dataset, *_ = TimeSeriesDataset.from_df(_uneven_df())
    assert dataset.max_size == 40
    # items are stored unpadded
    assert [dataset[i]["temporal"].shape[-1] for i in range(4)] == [5, 8, 40, 6]
    loader = TimeSeriesDataModule(
        dataset, batch_size=2, shuffle_train=False
    ).train_dataloader()
    widths = [b["temporal"].shape[-1] for b in loader]
    assert widths == [8, 40]
    # padding sits on the left and is masked out
    batch = next(iter(loader))
    mask_idx = batch["temporal_cols"].get_loc("available_mask")
    assert batch["temporal"][0, mask_idx].tolist() == [0.0] * 3 + [1.0] * 5
    assert batch["temporal"][1, mask_idx].tolist() == [1.0] * 8


def test_local_files_loader_pads_to_longest_series_in_batch(tmp_path):
    dirs = []
    for uid, n in {"a": 5, "b": 8, "c": 40}.items():
        d = tmp_path / f"unique_id={uid}"
        d.mkdir()
        pd.DataFrame(
            {
                "ds": pd.date_range("2024-01-01", periods=n, freq="D"),
                "y": np.arange(1, n + 1, dtype=float),
            }
        ).to_parquet(d / "part-0.parquet")
        dirs.append(str(d))
    dataset = LocalFilesTimeSeriesDataset.from_data_directories(dirs)
    assert dataset.max_size == 40
    assert dataset[0]["temporal"].shape[-1] == 5
    loader = TimeSeriesDataModule(
        dataset, batch_size=2, shuffle_train=False
    ).train_dataloader()
    assert [b["temporal"].shape[-1] for b in loader] == [8, 40]
