


__all__ = ['TimeSeriesLoader', 'BaseTimeSeriesDataset', 'TimeSeriesDataset', 'LocalFilesTimeSeriesDataset',
           'TimeSeriesDataModule']


from collections.abc import Mapping
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import utilsforecast.processing as ufp
from torch.utils.data import DataLoader, Dataset
from utilsforecast.compat import DataFrame, pl_Series


class TimeSeriesLoader(DataLoader):
    """TimeSeriesLoader DataLoader.

    Small change to PyTorch's Data loader.
    Combines a dataset and a sampler, and provides an iterable over the given dataset.

    The class `~torch.utils.data.DataLoader` supports both map-style and
    iterable-style datasets with single- or multi-process loading, customizing
    loading order and optional automatic batching (collation) and memory pinning.

    Args:
        dataset: Dataset to load data from.
        batch_size (int, optional): How many samples per batch to load. Defaults to 1.
        shuffle (bool, optional): Set to True to have the data reshuffled at every epoch. Defaults to False.
        sampler (Sampler or Iterable, optional): Defines the strategy to draw samples from the dataset. 
        Can be any Iterable with __len__ implemented. If specified, shuffle must not be specified. Defaults to None.
        drop_last (bool, optional): Set to True to drop the last incomplete batch. Defaults to False.
        **kwargs: Additional keyword arguments for DataLoader.
    """

    def __init__(self, dataset, **kwargs):
        if "collate_fn" in kwargs:
            kwargs.pop("collate_fn")
        kwargs_ = {**kwargs, **dict(collate_fn=self._collate_fn)}
        DataLoader.__init__(self, dataset=dataset, **kwargs_)

    def _collate_fn(self, batch):
        elem = batch[0]
        elem_type = type(elem)

        if isinstance(elem, torch.Tensor):
            if len(batch) == 1:
                return elem.unsqueeze(0)
            out = None
            if torch.utils.data.get_worker_info() is not None:
                # If we're in a background process, concatenate directly into a
                # shared memory tensor to avoid an extra copy
                numel = sum(x.numel() for x in batch)
                storage = elem._typed_storage()._new_shared(
                    numel, device=elem.device
                )
                out = elem.new(storage).resize_(len(batch), *list(elem.size()))
            return torch.stack(batch, 0, out=out)

        elif isinstance(elem, Mapping):
            # Series are stored unpadded; left-pad to the longest series in
            # this batch so a long series does not inflate every batch.
            batch = list(batch)
            width = max(d["temporal"].shape[-1] for d in batch)
            if any(d["temporal"].shape[-1] != width for d in batch):
                padded = []
                for d in batch:
                    t = d["temporal"]
                    if t.shape[-1] != width:
                        t = torch.nn.functional.pad(t, (width - t.shape[-1], 0))
                    padded.append({**d, "temporal": t})
                batch = padded
            # Training windows depend on the dataset-wide length, see
            # BaseModel._create_windows.
            max_size = self.dataset.max_size
            if elem["static"] is None:
                return dict(
                    max_size=max_size,
                    temporal=self.collate_fn([d["temporal"] for d in batch]),
                    temporal_cols=elem["temporal_cols"],
                    y_idx=elem["y_idx"],
                )

            return dict(
                max_size=max_size,
                static=self.collate_fn([d["static"] for d in batch]),
                static_cols=elem["static_cols"],
                temporal=self.collate_fn([d["temporal"] for d in batch]),
                temporal_cols=elem["temporal_cols"],
                y_idx=elem["y_idx"],
            )

        raise TypeError(f"Unknown {elem_type}")


class BaseTimeSeriesDataset(Dataset):
    """Base class for time series datasets.

    Args:
        temporal_cols: Column names for temporal features.
        max_size (int): Maximum size of time series.
        min_size (int): Minimum size of time series.
        y_idx (int): Index of target variable.
        static (Optional): Static features array.
        static_cols (Optional): Column names for static features.
    """

    def __init__(
        self,
        temporal_cols,
        max_size: int,
        min_size: int,
        y_idx: int,
        static=None,
        static_cols=None,
    ):
        super().__init__()
        self.temporal_cols = pd.Index(list(temporal_cols))

        if static is not None:
            self.static = self._as_torch_copy(static)
            self.static_cols = static_cols
        else:
            self.static = static
            self.static_cols = static_cols

        self.max_size = max_size
        self.min_size = min_size
        self.y_idx = y_idx

        # Upadated flag. To protect consistency, dataset can only be updated once
        self.updated = False

    def __len__(self):
        return self.n_groups

    def _as_torch_copy(
        self,
        x: Union[np.ndarray, torch.Tensor],
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        return x.to(dtype, copy=False).clone()

    @staticmethod
    def _ensure_available_mask(data: np.ndarray, temporal_cols):
        if "available_mask" not in temporal_cols:
            available_mask = np.ones((len(data), 1), dtype=np.float32)
            temporal_cols = temporal_cols.append(pd.Index(["available_mask"]))
            data = np.append(data, available_mask, axis=1)
        return data, temporal_cols

    @staticmethod
    def _extract_static_features(static_df, id_col, sort=True):
        if static_df is not None:
            if sort:
                static_df = ufp.sort(static_df, by=id_col)
            static_cols = [col for col in static_df.columns if col != id_col]
            static = ufp.to_numpy(static_df[static_cols])
            static_cols = pd.Index(static_cols)
        else:
            static = None
            static_cols = None
        return static, static_cols


def _exact_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit-exact equality of two stored tensors, with NaN equal to NaN.

    Datasets always store float32 tensors, so equal inputs hold
    identical bits; a tolerance would let different datasets compare equal and
    would break transitivity.
    """
    return a.shape == b.shape and torch.allclose(a, b, rtol=0, atol=0, equal_nan=True)


class TimeSeriesDataset(BaseTimeSeriesDataset):
    """Time series dataset implementation.

    Args:
        temporal: Temporal data array.
        temporal_cols: Column names for temporal features.
        indptr: Index pointers for time series grouping.
        y_idx (int): Index of target variable.
        static (Optional): Static features array.
        static_cols (Optional): Column names for static features.
    """

    def __init__(
        self,
        temporal,
        temporal_cols,
        indptr,
        y_idx: int,
        static=None,
        static_cols=None,
        *,
        _owns_temporal: bool = False,
    ):
        # Internal builders can transfer a fresh buffer. Caller inputs must stay independent.
        if _owns_temporal:
            if isinstance(temporal, np.ndarray):
                temporal = torch.from_numpy(temporal)
            self.temporal = temporal.float()
        else:
            self.temporal = self._as_torch_copy(temporal)
        self.indptr = indptr
        self.n_groups = self.indptr.size - 1
        sizes = np.diff(indptr)
        super().__init__(
            temporal_cols=temporal_cols,
            max_size=sizes.max().item(),
            min_size=sizes.min().item(),
            y_idx=y_idx,
            static=static,
            static_cols=static_cols,
        )

    def __getitem__(self, idx):
        if isinstance(idx, int):
            # Parse temporal data
            # Padding to the batch's longest series happens in the loader
            temporal = self.temporal[self.indptr[idx] : self.indptr[idx + 1]]
            temporal = temporal.permute(1, 0)

            # Add static data if available
            static = None if self.static is None else self.static[idx, :]

            item = dict(
                temporal=temporal,
                temporal_cols=self.temporal_cols,
                static=static,
                static_cols=self.static_cols,
                y_idx=self.y_idx,
            )

            return item
        raise ValueError(f"idx must be int, got {type(idx)}")

    def __repr__(self):
        return f"TimeSeriesDataset(n_data={self.temporal.shape[0]:,}, n_groups={self.n_groups:,})"

    def __eq__(self, other):
        if not isinstance(other, TimeSeriesDataset):
            return NotImplemented
        # The static checks are cheap and come before the full temporal scan:
        # datasets that differ only there return without comparing every value.
        if (
            self.y_idx != other.y_idx
            or not np.array_equal(self.indptr, other.indptr)
            or not self.temporal_cols.equals(other.temporal_cols)
            or (self.static is None) != (other.static is None)
        ):
            return False
        if self.static is not None and not (
            pd.Index([] if self.static_cols is None else self.static_cols).equals(
                pd.Index([] if other.static_cols is None else other.static_cols)
            )
            and _exact_equal(self.static, other.static)
        ):
            return False
        return _exact_equal(self.temporal, other.temporal)

    # The scalers modify a dataset in place, so it stays unhashable (#1712);
    # state it explicitly so nobody later adds a hash based on the data.
    # Assigning None is the documented way to disable hashing, but mypy sees
    # object.__hash__ as a callable, hence the ignore.
    __hash__ = None  # type: ignore[assignment]

    def align(
        self, df: DataFrame, id_col: str, time_col: str, target_col: str
    ) -> "TimeSeriesDataset":
        # Protect consistency
        df = ufp.copy_if_pandas(df, deep=False)

        # Fill missing columns with NaN, or 1.0 for a missing available_mask
        temporal_cols = self.temporal_cols.copy()
        for col in temporal_cols:
            if col not in df.columns:
                fill_value = 1.0 if col == "available_mask" else np.nan
                df = ufp.assign_columns(df, col, fill_value)

        # Sort columns to match self.temporal_cols
        df = df[[id_col, time_col] + temporal_cols.tolist()]

        # Process future_df
        dataset, *_ = TimeSeriesDataset.from_df(
            df=df,
            id_col=id_col,
            time_col=time_col,
            target_col=target_col,
        )
        return dataset

    def append(self, futr_dataset: "TimeSeriesDataset") -> "TimeSeriesDataset":
        """Add future observations to the dataset.

        Args:
            futr_dataset (TimeSeriesDataset): Future dataset to append.

        Returns:
            TimeSeriesDataset: Copy of dataset with future observations appended.

        Raises:
            ValueError: If datasets have different number of groups.
        """
        if self.indptr.size != futr_dataset.indptr.size:
            raise ValueError(
                "Cannot append `futr_dataset` with different number of groups."
            )
        # Define and fill new temporal with updated information
        len_temporal, col_temporal = self.temporal.shape
        len_futr = futr_dataset.temporal.shape[0]
        new_temporal = torch.empty(size=(len_temporal + len_futr, col_temporal))
        new_indptr = self.indptr + futr_dataset.indptr

        for i in range(self.n_groups):
            curr_slice = slice(self.indptr[i], self.indptr[i + 1])
            curr_size = curr_slice.stop - curr_slice.start
            futr_slice = slice(futr_dataset.indptr[i], futr_dataset.indptr[i + 1])
            new_temporal[new_indptr[i] : new_indptr[i] + curr_size] = self.temporal[
                curr_slice
            ]
            new_temporal[new_indptr[i] + curr_size : new_indptr[i + 1]] = (
                futr_dataset.temporal[futr_slice]
            )

        # Define new dataset
        return TimeSeriesDataset(
            temporal=new_temporal,
            temporal_cols=self.temporal_cols.copy(),
            indptr=new_indptr,
            static=self.static,
            y_idx=self.y_idx,
            static_cols=self.static_cols,
            _owns_temporal=True,
        )

    @staticmethod
    def update_dataset(
        dataset, futr_df, id_col="unique_id", time_col="ds", target_col="y"
    ):
        futr_dataset = dataset.align(
            futr_df, id_col=id_col, time_col=time_col, target_col=target_col
        )
        return dataset.append(futr_dataset)

    @staticmethod
    def trim_dataset(dataset, left_trim: int = 0, right_trim: int = 0):
        """Trim temporal information from a dataset.

        Returns temporal indexes [t+left:t-right] for all series.

        Args:
            dataset: Dataset to trim.
            left_trim (int, optional): Number of observations to trim from the left. Defaults to 0.
            right_trim (int, optional): Number of observations to trim from the right. Defaults to 0.

        Returns:
            TimeSeriesDataset: Trimmed dataset.

        Raises:
            Exception: If trim size exceeds minimum series length.
        """
        if dataset.min_size <= left_trim + right_trim:
            raise Exception(
                f"left_trim + right_trim ({left_trim} + {right_trim}) \
                                must be lower than the shorter time series ({dataset.min_size})"
            )

        # Define and fill new temporal with trimmed information
        len_temporal, col_temporal = dataset.temporal.shape
        total_trim = (left_trim + right_trim) * dataset.n_groups
        new_temporal = torch.zeros(size=(len_temporal - total_trim, col_temporal))
        new_indptr = [0]

        acum = 0
        for i in range(dataset.n_groups):
            series_length = dataset.indptr[i + 1] - dataset.indptr[i]
            new_length = series_length - left_trim - right_trim
            new_temporal[acum : (acum + new_length), :] = dataset.temporal[
                dataset.indptr[i] + left_trim : dataset.indptr[i + 1] - right_trim, :
            ]
            acum += new_length
            new_indptr.append(acum)

        # Define new dataset
        return TimeSeriesDataset(
            temporal=new_temporal,
            temporal_cols=dataset.temporal_cols.copy(),
            indptr=np.array(new_indptr, dtype=np.int32),
            y_idx=dataset.y_idx,
            static=dataset.static,
            static_cols=dataset.static_cols,
            _owns_temporal=True,
        )

    @staticmethod
    def _align_static_df(static_df, ids, id_col):
        """Return one row of `static_df` per series, in the order of `ids`.

        Static features are looked up by series position, so rows are matched to
        series by id rather than by sorting both sides.
        """
        static_ids = pd.Index(static_df[id_col].to_list())
        series_ids = pd.Index(ids.to_list())
        in_df = np.flatnonzero(static_ids.isin(series_ids))
        static_ids = static_ids[in_df]
        duplicated = static_ids[static_ids.duplicated()].unique().to_list()
        if not duplicated:
            rows = static_ids.get_indexer(series_ids)
            missing = series_ids[rows == -1].to_list()
        else:
            missing = series_ids[~series_ids.isin(static_ids)].to_list()
        if duplicated or missing:
            details = []
            if missing:
                details.append(f"missing: {missing[:5]}")
            if duplicated:
                details.append(f"duplicated: {duplicated[:5]}")
            raise ValueError(
                "`static_df` must have exactly one row for each series in `df` "
                f"({'; '.join(details)}). The id column must have the same type "
                "in `df` and `static_df`."
            )
        return ufp.take_rows(static_df, in_df[rows])

    @staticmethod
    def from_df(df, static_df=None, id_col="unique_id", time_col="ds", target_col="y"):
        ids, times, data, indptr, sort_idxs = ufp.process_df(
            df, id_col, time_col, target_col
        )
        if static_df is not None:
            static_df = TimeSeriesDataset._align_static_df(static_df, ids, id_col)
        static, static_cols = TimeSeriesDataset._extract_static_features(
            static_df, id_col, sort=False
        )
        # processor sets y as the first column
        temporal_cols = pd.Index(
            [target_col]
            + [c for c in df.columns if c not in (id_col, time_col, target_col)]
        )
        indices = ids
        if isinstance(df, pd.DataFrame):
            dates = pd.Index(times, name=time_col)
        else:
            dates = pl_Series(time_col, times)

        # Add Available mask efficiently (without adding column to df)
        temporal, temporal_cols = TimeSeriesDataset._ensure_available_mask(
            data, temporal_cols
        )

        dataset = TimeSeriesDataset(
            temporal=temporal,
            temporal_cols=temporal_cols,
            static=static,
            static_cols=static_cols,
            indptr=indptr,
            y_idx=0,
            _owns_temporal=temporal is not data,
        )
        ds = df[time_col].to_numpy()
        if sort_idxs is not None:
            ds = ds[sort_idxs]
        return dataset, indices, dates, ds


class _FilesDataset:
    def __init__(
        self,
        files: Sequence[str],
        temporal_cols,
        id_col: str,
        time_col: str,
        target_col: str,
        min_size: int,
        static_cols: Optional[List[str]] = None,
    ):
        self.files = files
        self.temporal_cols = pd.Index(temporal_cols)
        self.static_cols = pd.Index(static_cols) if static_cols is not None else None
        self.id_col = id_col
        self.time_col = time_col
        self.target_col = target_col
        self.min_size = min_size


class LocalFilesTimeSeriesDataset(BaseTimeSeriesDataset):
    """Time series dataset that loads data from local files.

    Args:
        files_ds (List[str]): List of file paths.
        temporal_cols: Column names for temporal features.
        id_col (str): Name of ID column.
        time_col (str): Name of time column.
        target_col (str): Name of target column.
        last_times: Last time for each time series.
        indices: Series indices.
        max_size (int): Maximum size of time series.
        min_size (int): Minimum size of time series.
        y_idx (int): Index of target variable.
        static (Optional): Static features array.
        static_cols (Optional): Column names for static features.
        series_files (Optional): For each series, its files sorted by time. Read from
            the metadata of the files in `files_ds` when not given.
    """

    def __init__(
        self,
        files_ds: List[str],
        temporal_cols,
        id_col: str,
        time_col: str,
        target_col: str,
        last_times,
        indices,
        max_size: int,
        min_size: int,
        y_idx: int,
        static=None,
        static_cols=None,
        series_files=None,
    ):
        super().__init__(
            temporal_cols=temporal_cols,
            max_size=max_size,
            min_size=min_size,
            y_idx=y_idx,
            static=static,
            static_cols=static_cols,
        )
        self.files_ds = files_ds
        # Files of each series, sorted by time. Rebuilt from the metadata when a
        # saved dataset is loaded.
        if series_files is None:
            series_files = [
                self._sort_files(series_dir, self._read_bounds(series_dir, time_col))
                for series_dir in files_ds
            ]
        self.series_files = series_files
        self.id_col = id_col
        self.time_col = time_col
        self.target_col = target_col
        # array with the last time for each timeseries
        self.last_times = last_times
        self.indices = indices
        self.n_groups = len(files_ds)

    @staticmethod
    def _file_bounds(meta, time_col):
        rg = meta.row_group(0)
        pos = [rg.column(i).path_in_schema for i in range(rg.num_columns)].index(
            time_col
        )
        stats = [
            meta.row_group(i).column(pos).statistics for i in range(meta.num_row_groups)
        ]
        return min(s.min for s in stats), max(s.max for s in stats)

    @staticmethod
    def _read_bounds(series_dir, time_col):
        """Map each parquet file of one series to its (min, max) time."""
        import pyarrow.parquet as pq

        return {
            str(file): LocalFilesTimeSeriesDataset._file_bounds(
                pq.read_metadata(file), time_col
            )
            for file in Path(series_dir).glob("*.parquet")
        }

    @staticmethod
    def _sort_files(series_dir, bounds):
        """Sort the files of one series by time. `bounds` maps file -> (min, max)."""
        if not bounds:
            raise ValueError(f"No parquet files found in {series_dir}.")
        files = sorted(bounds, key=lambda f: bounds[f][0])
        for prev, cur in zip(files, files[1:]):
            if bounds[cur][0] <= bounds[prev][1]:
                raise ValueError(
                    f"Files of the same series overlap in time: {cur} starts at "
                    f"{bounds[cur][0]}, but {prev} ends at {bounds[prev][1]}."
                )
        return files

    def __getitem__(self, idx):
        if not isinstance(idx, int):
            raise ValueError(f"idx must be int, got {type(idx)}")

        import pyarrow.parquet as pq

        temporal_cols = self.temporal_cols.copy()
        data = (
            pq.read_table(self.series_files[idx], columns=temporal_cols.tolist())
            .to_pandas()
            .to_numpy()
        )
        data, temporal_cols = TimeSeriesDataset._ensure_available_mask(
            data, temporal_cols
        )
        data = self._as_torch_copy(data)

        temporal = data.permute(1, 0)

        # Add static data if available
        static = None if self.static is None else self.static[idx, :]

        item = dict(
            temporal=temporal,
            temporal_cols=temporal_cols,
            static=static,
            static_cols=self.static_cols,
            y_idx=self.y_idx,
        )

        return item

    @staticmethod
    def from_data_directories(
        directories,
        static_df=None,
        exogs=[],
        id_col="unique_id",
        time_col="ds",
        target_col="y",
    ):
        """Create dataset from data directories.

        Expects directories to be a list of directories of the form [unique_id=id_0, unique_id=id_1, ...].
        Each directory should contain the timeseries corresponding to that unique_id, represented as a
        pandas or polars DataFrame. The timeseries can be entirely contained in one parquet file or
        split between multiple, but within each parquet files the timeseries should be sorted by time.

        Args:
            directories: List of directory paths.
            static_df (Optional): Static features DataFrame.
            exogs (List, optional): List of exogenous variable names. Defaults to [].
            id_col (str, optional): Name of ID column. Defaults to "unique_id".
            time_col (str, optional): Name of time column. Defaults to "ds".
            target_col (str, optional): Name of target column. Defaults to "y".

        Returns:
            LocalFilesTimeSeriesDataset: Dataset created from directories.
        """
        import pyarrow as pa

        # Define indices if not given and then extract static features
        static, static_cols = TimeSeriesDataset._extract_static_features(
            static_df, id_col
        )

        max_size = 0
        min_size = float("inf")
        last_times = []
        ids = []
        series_files = []
        expected_temporal = {target_col, *exogs}
        available_mask_seen = True

        for dir in directories:
            dir_path = Path(dir)
            if not dir_path.is_dir():
                raise ValueError(f"paths must be directories, {dir} is not.")
            uid = dir_path.name.split("=")[-1]
            total_rows = 0
            bounds = {}
            for file in dir_path.glob("*.parquet"):
                meta = pa.parquet.read_metadata(file)
                rg = meta.row_group(0)
                col2pos = {
                    rg.column(i).path_in_schema: i for i in range(rg.num_columns)
                }
                bounds[str(file)] = LocalFilesTimeSeriesDataset._file_bounds(
                    meta, time_col
                )
                total_rows += sum(
                    meta.row_group(i).num_rows for i in range(meta.num_row_groups)
                )

                # Check all the temporal columns are present
                missing_cols = expected_temporal - col2pos.keys()
                if missing_cols:
                    raise ValueError(
                        f"Temporal columns: {missing_cols} not found in the file: {file}."
                    )

                if "available_mask" not in col2pos.keys():
                    available_mask_seen = False
                elif not available_mask_seen:
                    # If this is triggered the available_mask column is present in this file but has been missing from previous files.
                    raise ValueError(
                        "The available_mask column is present in some files but is missing in others."
                    )
                else:
                    expected_temporal.add("available_mask")

            series_files.append(
                LocalFilesTimeSeriesDataset._sort_files(dir_path, bounds)
            )
            max_size = max(total_rows, max_size)
            min_size = min(total_rows, min_size)
            ids.append(uid)
            last_times.append(max(end for _, end in bounds.values()))

        last_times = pd.Index(last_times, name=time_col)
        ids = pd.Series(ids, name=id_col)

        if "available_mask" in expected_temporal:
            exogs = ["available_mask", *exogs]
        temporal_cols = pd.Index([target_col, *exogs])

        dataset = LocalFilesTimeSeriesDataset(
            files_ds=directories,
            temporal_cols=temporal_cols,
            id_col=id_col,
            time_col=time_col,
            target_col=target_col,
            last_times=last_times,
            indices=ids,
            min_size=min_size,
            max_size=max_size,
            y_idx=0,
            static=static,
            static_cols=static_cols,
            series_files=series_files,
        )
        return dataset


class TimeSeriesDataModule(pl.LightningDataModule):
    """PyTorch Lightning data module for time series datasets.

    Args:
        dataset (BaseTimeSeriesDataset): Time series dataset.
        batch_size (int, optional): Batch size for training. Defaults to 32.
        valid_batch_size (int, optional): Batch size for validation. Defaults to 1024.
        drop_last (bool, optional): Whether to drop the last incomplete training batch. Defaults to False.
        shuffle_train (bool, optional): Whether to shuffle training data. Defaults to True.
        **dataloaders_kwargs: Additional keyword arguments for data loaders. Training
            and validation keep workers across epochs by default when num_workers > 0.
    """

    def __init__(
        self,
        dataset: BaseTimeSeriesDataset,
        batch_size=32,
        valid_batch_size=1024,
        drop_last=False,
        shuffle_train=True,
        **dataloaders_kwargs
    ):
        super().__init__()
        self.dataset = dataset
        self.batch_size = batch_size
        self.valid_batch_size = valid_batch_size
        self.drop_last = drop_last
        self.shuffle_train = shuffle_train
        self.dataloaders_kwargs = dataloaders_kwargs

    @property
    def _fit_dataloader_kwargs(self):
        return {
            "persistent_workers": self.dataloaders_kwargs.get("num_workers", 0) > 0,
            **self.dataloaders_kwargs,
        }

    def train_dataloader(self):
        loader = TimeSeriesLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle_train,
            drop_last=self.drop_last,
            **self._fit_dataloader_kwargs
        )
        return loader

    def val_dataloader(self):
        loader = TimeSeriesLoader(
            self.dataset,
            batch_size=self.valid_batch_size,
            shuffle=False,
            **self._fit_dataloader_kwargs
        )
        return loader

    def predict_dataloader(self):
        loader = TimeSeriesLoader(
            self.dataset,
            batch_size=self.valid_batch_size,
            shuffle=False,
            **self.dataloaders_kwargs
        )
        return loader


class _FullPanelLoader(TimeSeriesLoader):
    """Collate the full panel once per fit, then index it in sampler order."""

    def __init__(self, dataset, device, **kwargs):
        super().__init__(dataset, **kwargs)
        self._device = device
        self._panel = None

    def __iter__(self):
        # Creating the iterator and drawing from the sampler consume the same
        # RNG as the ordinary loader, so the series order matches it each epoch.
        super().__iter__()
        if self._panel is None:
            items = [self.dataset[i] for i in range(len(self.dataset))]
            panel = self._collate_fn(items)
            self._panel = {
                key: value.to(self._device) if torch.is_tensor(value) else value
                for key, value in panel.items()
            }
        for indices in self.batch_sampler:
            # Indexing copies, so in-place batch changes leave the cache intact.
            idx = torch.as_tensor(indices, device=self._device)
            yield {
                key: value[idx] if torch.is_tensor(value) else value
                for key, value in self._panel.items()
            }


class _MultivariateTimeSeriesDataModule(TimeSeriesDataModule):
    def train_dataloader(self):
        # Only a complete in-memory panel repeats every step. Keep custom
        # datasets, samplers and worker settings on the normal path.
        if (
            type(self.dataset) is not TimeSeriesDataset
            or self.dataloaders_kwargs
            or not 0 < len(self.dataset) <= self.batch_size
            or (self.drop_last and self.batch_size != len(self.dataset))
        ):
            return super().train_dataloader()
        return _FullPanelLoader(
            self.dataset,
            device=self.trainer.strategy.root_device,
            batch_size=self.batch_size,
            shuffle=self.shuffle_train,
            drop_last=self.drop_last,
            **self._fit_dataloader_kwargs,
        )

    def _release_panel(self):
        # Lightning can retain the loader through a reference cycle after fit.
        loader = self.trainer.train_dataloader
        if isinstance(loader, _FullPanelLoader):
            loader._panel = None

    def teardown(self, stage):
        self._release_panel()

    def on_exception(self, exception):
        self._release_panel()


class _DistributedTimeSeriesDataModule(TimeSeriesDataModule):
    def __init__(
        self,
        dataset: _FilesDataset,
        batch_size=32,
        valid_batch_size=1024,
        drop_last=False,
        shuffle_train=True,
        **dataloaders_kwargs
    ):
        super(TimeSeriesDataModule, self).__init__()
        self.files_ds = dataset
        self.batch_size = batch_size
        self.valid_batch_size = valid_batch_size
        self.drop_last = drop_last
        self.shuffle_train = shuffle_train
        self.dataloaders_kwargs = dataloaders_kwargs

    def setup(self, stage):
        import torch.distributed as dist

        df = pd.read_parquet(self.files_ds.files[dist.get_rank()])
        if self.files_ds.static_cols is not None:
            static_df = (
                df[[self.files_ds.id_col] + self.files_ds.static_cols.tolist()]
                .groupby(self.files_ds.id_col, observed=True)
                .head(1)
            )
            df = df.drop(columns=self.files_ds.static_cols)
        else:
            static_df = None
        self.dataset, *_ = TimeSeriesDataset.from_df(
            df=df,
            static_df=static_df,
            id_col=self.files_ds.id_col,
            time_col=self.files_ds.time_col,
            target_col=self.files_ds.target_col,
        )
