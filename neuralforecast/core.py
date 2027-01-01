__all__ = ['NeuralForecast']


import functools
import inspect
import io
import json
import os
import pickle
import warnings
from copy import deepcopy
from itertools import chain
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import fsspec
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import utilsforecast.processing as ufp
from coreforecast.grouped_array import GroupedArray
from coreforecast.scalers import (
    LocalBoxCoxScaler,
    LocalMinMaxScaler,
    LocalRobustScaler,
    LocalStandardScaler,
)
from utilsforecast.compat import DataFrame, DFType, Series, pl_DataFrame, pl_Series
from utilsforecast.validation import validate_freq
from neuralforecast._serialization import (
    decode_dataset,
    decode_mapping,
    encode_dataset,
    encode_mapping,
    ensure_trusted_path,
    load_tensors,
    save_tensors,
)
from neuralforecast.common.enums import ALL_EXPLAINERS, ExplainerEnum
from neuralforecast.models import (
    GRU,
    KAN,
    LSTM,
    MLP,
    NBEATS,
    NHITS,
    RNN,
    SOFTS,
    SOFTSSharp,
    TCN,
    TFT,
    Autoformer,
    BiTCN,
    DeepAR,
    DeepNPTS,
    DilatedRNN,
    DLinear,
    FEDformer,
    Informer,
    MLPMultivariate,
    NBEATSx,
    NLinear,
    PatchTST,
    RMoK,
    StemGNN,
    TiDE,
    TimeLLM,
    TimeMixer,
    TimesNet,
    TimeXer,
    TSMixer,
    TSMixerx,
    VanillaTransformer,
    XLinear,
    iTransformer,
    xLSTM,
)
from neuralforecast.tsdataset import (
    LocalFilesTimeSeriesDataset,
    TimeSeriesDataset,
    _FilesDataset,
)
from neuralforecast.utils import (
    DEFAULT_QUANTILE_GRID,
    PredictionIntervals,
    VALID_SIMULATION_METHODS,
    _format_level,
    get_prediction_interval_method,
    level_to_quantiles,
    sample_from_quantiles,
    uncross_quantiles,
)

from .common._base_auto import BaseAuto, MockTrial
from .common._base_model import DistributedConfig, MULTIQUANTILE_LOSSES
from .compat import SparkDataFrame
from .losses.pytorch import HuberIQLoss, IQLoss, sCRPS

# this disables warnings about the number of workers in the dataloaders
# which the user can't control
warnings.filterwarnings("ignore", category=pl.utilities.warnings.PossibleUserWarning)


def _fsspec_entry_path(entry: Union[str, Dict[str, Any]]) -> str:
    """Normalize an ``fs.ls`` entry to a path string.

    Some filesystems (notably Databricks DBFS via fsspec) return detail dicts
    from ``ls`` even when callers expect plain path strings.
    """
    if isinstance(entry, dict):
        name = entry.get("name")
        if name is None:
            raise ValueError(f"Cannot determine path from fsspec ls entry: {entry}")
        return name
    return entry


def _fsspec_listdir(fs, path: str) -> List[str]:
    """List paths from fsspec, always returning path strings."""
    try:
        entries = fs.ls(path, detail=False)
    except TypeError:
        # Implementations that do not accept ``detail``
        entries = fs.ls(path)
    return [_fsspec_entry_path(entry) for entry in entries]


def _dbfs_path_for_pandas(path: str) -> str:
    """Prefer the Databricks ``/dbfs`` FUSE mount when available.

    Spark commonly writes with ``dbfs:/...`` URIs while pandas on the driver
    reads more reliably from ``/dbfs/...`` when that mount exists.
    """
    import os

    if not path.startswith("dbfs:"):
        return path

    rest = path.split(":", 1)[1]
    while rest.startswith("//"):
        rest = rest[1:]
    if not rest.startswith("/"):
        rest = f"/{rest}"
    fuse_path = rest if rest.startswith("/dbfs/") else f"/dbfs{rest}"
    if os.path.isdir("/dbfs"):
        return fuse_path
    return path


def _as_distributed_file_uri(protocol: str, path: str) -> str:
    """Build a readable URI/path for a distributed parquet partition."""
    if path.startswith("/dbfs/") or path.startswith("dbfs:") or "://" in path:
        return _dbfs_path_for_pandas(path)
    if protocol == "dbfs":
        dbfs_path = path if path.startswith("/") else f"/{path}"
        return _dbfs_path_for_pandas(f"dbfs:{dbfs_path}")
    return f"{protocol}://{path}"


def _list_distributed_parquet_files(fs, partitions_path: str) -> List[str]:
    """List parquet partition files for distributed training.

    Handles fsspec backends that return detail dicts from ``ls`` and normalizes
    Databricks DBFS paths for pandas reads.
    """
    protocol = fs.protocol
    if isinstance(protocol, tuple):
        protocol = protocol[0]

    files = []
    for file in _fsspec_listdir(fs, partitions_path):
        if not file.endswith("parquet"):
            continue
        files.append(_as_distributed_file_uri(protocol, file))
    return files


def _insample_times(
    times: np.ndarray,
    uids: Series,
    indptr: np.ndarray,
    h: int,
    freq: Union[int, str, pd.offsets.BaseOffset],
    step_size: int = 1,
    id_col: str = "unique_id",
    time_col: str = "ds",
) -> DataFrame:
    sizes = np.diff(indptr)
    if (sizes < h).any():
        raise ValueError("`sizes` should be greater or equal to `h`.")
    # TODO: we can just truncate here instead of raising an error
    ns, resids = np.divmod(sizes - h, step_size)
    if (resids != 0).any():
        raise ValueError("`sizes - h` should be multiples of `step_size`")
    windows_per_serie = ns + 1
    # determine the offsets for the cutoffs, e.g. 2 means the 3rd training date is a cutoff
    cutoffs_offsets = step_size * np.hstack([np.arange(w) for w in windows_per_serie])
    # start index of each serie, e.g. [0, 17] means the the second serie starts on the 18th entry
    # we repeat each of these as many times as we have windows, e.g. windows_per_serie = [2, 3]
    # would yield [0, 0, 17, 17, 17]
    start_idxs = np.repeat(indptr[:-1], windows_per_serie)
    # determine the actual indices of the cutoffs, we repeat the cutoff for the complete horizon
    # e.g. if we have two series and h=2 this could be [0, 0, 1, 1, 17, 17, 18, 18]
    # which would have the first two training dates from each serie as the cutoffs
    cutoff_idxs = np.repeat(start_idxs + cutoffs_offsets, h)
    cutoffs = times[cutoff_idxs]
    total_windows = windows_per_serie.sum()
    # determine the offsets for the actual dates. this is going to be [0, ..., h] repeated
    ds_offsets = np.tile(np.arange(h), total_windows)
    # determine the actual indices of the times
    # e.g. if we have two series and h=2 this could be [0, 1, 1, 2, 17, 18, 18, 19]
    ds_idxs = cutoff_idxs + ds_offsets
    ds = times[ds_idxs]
    if isinstance(uids, pl_Series):
        df_constructor = pl_DataFrame
    else:
        df_constructor = pd.DataFrame
    out = df_constructor(
        {
            id_col: ufp.repeat(uids, h * windows_per_serie),
            time_col: ds,
            "cutoff": cutoffs,
        }
    )
    # the first cutoff is before the first train date
    actual_cutoffs = ufp.offset_times(out["cutoff"], freq, -1)
    out = ufp.assign_columns(out, "cutoff", actual_cutoffs)
    return out


MODEL_FILENAME_DICT = {
    "autoformer": Autoformer,
    "autoautoformer": Autoformer,
    "deepar": DeepAR,
    "autodeepar": DeepAR,
    "dlinear": DLinear,
    "autodlinear": DLinear,
    "nlinear": NLinear,
    "autonlinear": NLinear,
    "dilatedrnn": DilatedRNN,
    "autodilatedrnn": DilatedRNN,
    "fedformer": FEDformer,
    "autofedformer": FEDformer,
    "gru": GRU,
    "autogru": GRU,
    "informer": Informer,
    "autoinformer": Informer,
    "lstm": LSTM,
    "autolstm": LSTM,
    "mlp": MLP,
    "automlp": MLP,
    "nbeats": NBEATS,
    "autonbeats": NBEATS,
    "nbeatsx": NBEATSx,
    "autonbeatsx": NBEATSx,
    "nhits": NHITS,
    "autonhits": NHITS,
    "patchtst": PatchTST,
    "autopatchtst": PatchTST,
    "rnn": RNN,
    "autornn": RNN,
    "stemgnn": StemGNN,
    "autostemgnn": StemGNN,
    "tcn": TCN,
    "autotcn": TCN,
    "tft": TFT,
    "autotft": TFT,
    "timesnet": TimesNet,
    "autotimesnet": TimesNet,
    "vanillatransformer": VanillaTransformer,
    "autovanillatransformer": VanillaTransformer,
    "timellm": TimeLLM,
    "tsmixer": TSMixer,
    "autotsmixer": TSMixer,
    "tsmixerx": TSMixerx,
    "autotsmixerx": TSMixerx,
    "mlpmultivariate": MLPMultivariate,
    "automlpmultivariate": MLPMultivariate,
    "itransformer": iTransformer,
    "autoitransformer": iTransformer,
    "bitcn": BiTCN,
    "autobitcn": BiTCN,
    "tide": TiDE,
    "autotide": TiDE,
    "deepnpts": DeepNPTS,
    "autodeepnpts": DeepNPTS,
    "softs": SOFTS,
    "autosofts": SOFTS,
    "softssharp": SOFTSSharp,
    "autosoftssharp": SOFTSSharp,
    "timemixer": TimeMixer,
    "autotimemixer": TimeMixer,
    "kan": KAN,
    "autokan": KAN,
    "rmok": RMoK,
    "autormok": RMoK,
    "timexer": TimeXer,
    "autotimexer": TimeXer,
    "xlstm": xLSTM,
    "autoxlstm": xLSTM,
    "xlinear": XLinear,
    "autoxlinear": XLinear,
}



class _RestrictedUnpickler(pickle.Unpickler):
    """Reconstructs only an explicit set of classes.

    Best-effort for the two legacy sidecars whose contents allow it, not a
    general hardening of pickle: `dataset.pkl` holds tensors, so restoring it
    needs `torch.storage._load_from_bytes` -- itself an unrestricted load -- and
    is refused outright instead. Allowlist additions are security review.
    """

    def find_class(self, module, name):
        full = f"{module}.{name}"
        if full in _V1_SIDECAR_DENIED:
            raise pickle.UnpicklingError(
                f"{full} is explicitly denied: reconstructing it would re-open "
                f"the unrestricted deserialization this reader exists to avoid."
            )
        allowed = _v1_sidecar_allowlist()
        if full not in allowed:
            raise pickle.UnpicklingError(
                f"{full} is not on the allowlist for restricted loading."
            )
        return allowed[full]


# Globals that may never be allowlisted, whatever a future contributor needs.
_V1_SIDECAR_DENIED = frozenset(
    {
        "torch.storage._load_from_bytes",
        "pandas._libs.internals._unpickle_block",
        "pandas._libs.arrays.__pyx_unpickle_NDArrayBacked",
    }
)

# Withheld pending security review: a `configuration.pkl` holding fitted
# scalers, conformity scores or an index also needs numpy and pandas helpers.
_V1_SIDECAR_EXTRA: dict = {}


def _v1_sidecar_allowlist():
    allowed = {
        "neuralforecast.utils.PredictionIntervals": PredictionIntervals,
    }
    for factory in _type2scaler.values():
        cls = type(factory())
        allowed[f"{cls.__module__}.{cls.__qualname__}"] = cls
    allowed.update(_V1_SIDECAR_EXTRA)
    return allowed


def _restricted_pickle_load(path, what):
    with fsspec.open(path, "rb") as f:
        data = f.read()
    try:
        return _RestrictedUnpickler(io.BytesIO(data)).load()
    except Exception as e:
        raise ValueError(
            f"Cannot safely load the legacy {what} at {path}. {e} Convert the "
            f"directory from a trusted environment with "
            f"`python -m neuralforecast.migrate {os.path.dirname(path)}`, or pass "
            f"`allow_pickle=True` to read it with pickle, which executes any code "
            f"the files contain."
        ) from e


def _warn_pickle(path):
    warnings.warn(
        f"Reading {path} with pickle, which executes any code it contains. Only "
        f"load directories from a trusted source. Convert it with "
        f"`python -m neuralforecast.migrate {os.path.dirname(path)}`.",
        UserWarning,
        stacklevel=3,
    )


def _load_v2_configuration(path, files):
    with fsspec.open(f"{path}/configuration.json", "r") as f:
        document = json.load(f)
    tensors = {}
    if "configuration.safetensors" in files:
        with fsspec.open(f"{path}/configuration.safetensors", "rb") as f:
            tensors, _ = load_tensors(f.read())
    return decode_mapping(document["configuration"], tensors)


def _load_v2_dataset(path, files, trust_remote):
    if "dataset.json" not in files:
        return None
    with fsspec.open(f"{path}/dataset.json", "r") as f:
        meta = json.load(f)
    with fsspec.open(f"{path}/dataset.safetensors", "rb") as f:
        tensors, _ = load_tensors(f.read())
    return decode_dataset(meta, tensors, trust_remote=trust_remote)


def _load_v1_alias_to_model(path, allow_pickle):
    target = f"{path}/alias_to_model.pkl"
    try:
        if allow_pickle:
            _warn_pickle(target)
            with fsspec.open(target, "rb") as f:
                return pickle.load(f)
        return _restricted_pickle_load(target, "alias map")
    except FileNotFoundError:
        return {}


def _load_v1_configuration(path, allow_pickle):
    target = f"{path}/configuration.pkl"
    try:
        if allow_pickle:
            _warn_pickle(target)
            with fsspec.open(target, "rb") as f:
                return pickle.load(f)
        return _restricted_pickle_load(target, "configuration")
    except FileNotFoundError:
        raise Exception("No configuration found in directory.")


def _v1_dataset_refusal(target):
    return ValueError(
        f"Refusing to load the legacy dataset at {target}. It stores torch "
        f"tensors inside a plain pickle, so there is no way to read it without "
        f"allowing arbitrary code execution. Convert the directory from a "
        f"trusted environment with `python -m neuralforecast.migrate "
        f"{os.path.dirname(target)}`, or save with `save_dataset=False` and pass "
        f"`df` to `predict()`. Passing `allow_pickle=True` reads it with pickle, "
        f"which executes any code the file contains."
    )


def _load_v1_dataset(path, files, allow_pickle):
    target = f"{path}/dataset.pkl"
    if "dataset.pkl" not in files:
        return None
    if not allow_pickle:
        raise _v1_dataset_refusal(target)
    _warn_pickle(target)
    with fsspec.open(target, "rb") as f:
        return pickle.load(f)


_RESERVED_EXPLAINER_KWARGS = {
    "inputs",
    "baselines",
    "target",
    "additional_forward_args",
    "return_convergence_delta",
    "feature_mask",
}


def _validate_explainer_kwargs(explainer_class, explainer_kwargs):
    reserved = sorted(_RESERVED_EXPLAINER_KWARGS.intersection(explainer_kwargs))
    if reserved:
        raise ValueError(
            f"The explainer_kwargs keys {reserved} are reserved because "
            "NeuralForecast builds the inputs itself and relies on Captum's defaults."
        )
    params = inspect.signature(explainer_class.attribute).parameters
    accepted = set(params) - _RESERVED_EXPLAINER_KWARGS - {"self"}
    unknown = sorted(set(explainer_kwargs) - accepted)
    if unknown:
        name = explainer_class.__name__
        hint = (
            f"Accepted keys are: {sorted(accepted)}."
            if accepted
            else f"{name} takes no extra arguments."
        )
        raise ValueError(f"Unknown explainer_kwargs for {name}: {unknown}. {hint}")


_type2scaler = {
    "standard": LocalStandardScaler,
    "robust": lambda: LocalRobustScaler(scale="mad"),
    "robust-iqr": lambda: LocalRobustScaler(scale="iqr"),
    "minmax": LocalMinMaxScaler,
    "boxcox": lambda: LocalBoxCoxScaler(method="loglik", lower=0.0),
}


def _restore_scalers(method):
    """Restore the fitted scalers after `method`, which refits them when it gets a new `df`.

    This also covers the case where `method` raises, so that later calls without `df`
    still use the scalers fitted on the training data.
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        if not self._fitted:
            # nothing to restore, `method` raises its own error
            return method(self, *args, **kwargs)
        saved = self.scalers_, self.static_scalers_
        try:
            return method(self, *args, **kwargs)
        finally:
            self.scalers_, self.static_scalers_ = saved

    return wrapper


def _named_parameters(model):
    # HINT wraps a model and isn't a module itself
    if not isinstance(model, torch.nn.Module):
        return {}
    return dict(model.named_parameters())


def _rebuild_model(model):
    """Build a new, untrained model from the hyperparameters of `model`."""
    return type(model)(**deepcopy(dict(model.hparams)))


def _model_to_template(model):
    """Copy `model` without its weights if they can be recreated exactly.

    The weights of an untrained model depend only on its hyperparameters, which
    include the seed, so they don't have to be stored. A model whose weights can't
    be recreated (e.g. it was already trained) is returned unchanged.
    """
    params = _named_parameters(model)
    if not params:  # e.g. Auto* models, which have no weights before `fit`
        return model
    try:
        rebuilt = _named_parameters(_rebuild_model(model))
        reproducible = params.keys() == rebuilt.keys() and all(
            torch.equal(param, rebuilt[name]) for name, param in params.items()
        )
    except Exception:
        reproducible = False
    if not reproducible:
        return model
    # Copy the hyperparameters first: they are needed to rebuild the model and can
    # share parameters with it (e.g. those of a distribution loss).
    memo: Dict[int, Any] = {}
    deepcopy(dict(model.hparams), memo)
    # `memo` makes deepcopy use the empty parameters instead of copying the weights
    for param in params.values():
        if id(param) not in memo:
            memo[id(param)] = torch.nn.Parameter(
                param.detach().to("meta"), requires_grad=param.requires_grad
            )
    return deepcopy(model, memo)


def _model_from_template(template):
    """Create an independent model from the output of `_model_to_template`."""
    params = _named_parameters(template)
    if not any(param.is_meta for param in params.values()):
        return deepcopy(template)
    rebuilt = _named_parameters(_rebuild_model(template))
    memo = {
        id(param): rebuilt[name].requires_grad_(param.requires_grad)
        for name, param in params.items()
    }
    return deepcopy(template, memo)


class NeuralForecast:
    models: List[Any]

    def __init__(
        self,
        models: List[Any],
        freq: Union[str, int],
        local_scaler_type: Optional[str] = None,
        local_static_scaler_type: Optional[str] = None,
    ):
        """The `core.StatsForecast` class allows you to efficiently fit multiple `NeuralForecast` models
        for large sets of time series. It operates with a pandas DataFrame `df` that identifies series
        and datestamps with the `unique_id` and `ds` columns. The `y` column denotes the target
        time series variable.

        Args:
            models (List[typing.Any]): Instantiated `neuralforecast.models`
                see [collection here](./models.html).
            freq (str or int): Frequency of the data. Must be a valid pandas or polars offset alias, or an integer.
            local_scaler_type (str, optional): Scaler to apply per-serie to temporal features before fitting, which is inverted after predicting.
                Can be 'standard', 'robust', 'robust-iqr', 'minmax' or 'boxcox'.
            local_static_scaler_type (str, optional): Scaler to apply to static exogenous features before fitting.
                Can be 'standard', 'robust', 'robust-iqr', 'minmax' or 'boxcox'.

        Returns:
            NeuralForecast: Returns instantiated `NeuralForecast` class.
        """
        assert all(
            model.h == models[0].h for model in models
        ), "All models should have the same horizon"

        for model in models:
            valid_loss = getattr(model, "valid_loss", None)
            if isinstance(valid_loss, sCRPS):
                valid_qs = valid_loss.mql.quantiles
            elif isinstance(valid_loss, MULTIQUANTILE_LOSSES):
                valid_qs = valid_loss.quantiles
            else:
                continue
            loss = getattr(model, "loss", None)
            loss_qs = getattr(loss, "quantiles", None)
            if loss_qs is None:
                continue
            if sorted(loss_qs.tolist()) != sorted(valid_qs.tolist()):
                raise ValueError(
                    f"{model.__class__.__name__}: `loss` ({loss.__class__.__name__}) "
                    f"quantiles {loss_qs.tolist()} do not match `valid_loss` "
                    f"({valid_loss.__class__.__name__}) quantiles {valid_qs.tolist()}. "
                    f"Ensure both use the same `level` or `quantiles` argument."
                )

        self.h = models[0].h
        self._model_templates = [_model_to_template(model) for model in models]
        self.freq = freq
        if local_scaler_type is not None and local_scaler_type not in _type2scaler:
            raise ValueError(f"scaler_type must be one of {_type2scaler.keys()}")
        if local_static_scaler_type is not None and local_static_scaler_type not in _type2scaler:
            raise ValueError(f"static_scaler_type must be one of {_type2scaler.keys()}")
        self.local_scaler_type = local_scaler_type
        self.local_static_scaler_type = local_static_scaler_type
        self.scalers_: Dict
        self.static_scalers_: Dict
        self.categorical_vocab_: Dict[str, Dict] = {}

        # Flags and attributes
        self._fitted = False
        self._reset_models()
        self._add_level = False

    def _get_categorical_exog(self) -> Dict[str, int]:
        """Aggregate categorical exogenous features declared across models.

        Auto* models store their hyperparameters in `config` (a dict for Ray, a
        callable for Optuna), so `cat_exog_list` / `categorical_cardinalities` are
        read from there, mirroring `_get_needed_futr_exog`. If several models
        declare the same column they must agree on its cardinality.
        """
        cardinalities: Dict[str, int] = {}
        for m in self.models:
            if isinstance(m, BaseAuto):
                config = m.config if isinstance(m.config, dict) else m.config(MockTrial())
                raw_cols = config.get("cat_exog_list", []) or []
                if hasattr(raw_cols, "categories"):  # tuned search space
                    raw_cols = raw_cols.categories
                cat_cols = []
                for c in raw_cols:
                    cat_cols.append(c) if isinstance(c, str) else cat_cols.extend(c)
                model_cards = config.get("categorical_cardinalities", {}) or {}
            else:
                cat_cols = list(getattr(m, "cat_exog_list", []) or [])
                model_cards = getattr(m, "categorical_cardinalities", {}) or {}
            for col in cat_cols:
                card = model_cards.get(col)
                if card is None:
                    continue
                if col in cardinalities and cardinalities[col] != card:
                    raise ValueError(
                        f"Models declare conflicting `categorical_cardinalities` for "
                        f"'{col}': {cardinalities[col]} and {card}. All models must "
                        "agree on a feature's cardinality."
                    )
                cardinalities[col] = card
        return cardinalities

    def _has_categorical(self) -> bool:
        return len(self._get_categorical_exog()) > 0

    def _build_categorical_vocab(self, df: DataFrame, static_df=None) -> None:
        """Build the panel-wide value->index vocabulary (index 0 = OOV/unseen).

        A categorical column may live in the temporal frame (`df`) or, for static
        categorical features, in `static_df`; each column is read from whichever
        frame contains it.
        """
        self.categorical_vocab_ = {}
        for col, max_card in self._get_categorical_exog().items():
            frame = static_df if (static_df is not None and col in static_df.columns) else df
            if isinstance(frame, SparkDataFrame):
                from pyspark.sql import functions as spark_F

                rows = (
                    frame.select(col)
                    .where(spark_F.col(col).isNotNull())
                    .distinct()
                    .collect()
                )
                uniques = [r[0] for r in rows]
            elif isinstance(frame, pl_DataFrame):
                uniques = frame.get_column(col).drop_nulls().unique().to_list()
            else:
                uniques = frame[col].dropna().unique().tolist()
            uniques = sorted(uniques)
            if len(uniques) > max_card:
                raise ValueError(
                    f"Categorical feature '{col}' has {len(uniques)} distinct values in "
                    f"the training data but `categorical_cardinalities` declares only "
                    f"{max_card}. Increase the declared cardinality."
                )
            self.categorical_vocab_[col] = {val: i + 1 for i, val in enumerate(uniques)}

    def _encode_categoricals(self, df: DFType) -> DFType:
        """Map declared categorical columns to integer indices (unseen -> 0)."""
        if not self.categorical_vocab_:
            return df
        cols = [c for c in self.categorical_vocab_ if c in df.columns]
        if not cols:
            return df
        if isinstance(df, SparkDataFrame):
            from pyspark.sql import functions as spark_F

            for col in cols:
                vocab = self.categorical_vocab_[col]
                mapping = spark_F.create_map(
                    [spark_F.lit(x) for kv in vocab.items() for x in kv]
                )
                # Unseen / null categories map to 0 (the reserved OOV index).
                df = df.withColumn(
                    col,
                    spark_F.coalesce(
                        mapping[spark_F.col(col)], spark_F.lit(0)
                    ).cast("long"),
                )
            return df
        if isinstance(df, pl_DataFrame):
            import polars as pl

            return df.with_columns(
                [
                    pl.col(col).replace_strict(
                        self.categorical_vocab_[col],
                        default=0,
                        return_dtype=pl.Int64,
                    )
                    for col in cols
                ]
            )
        df = ufp.copy_if_pandas(df, deep=False)
        for col in cols:
            # map from object: a category dtype can't take the fill value 0
            df[col] = (
                df[col]
                .astype(object)
                .map(self.categorical_vocab_[col])
                .fillna(0)
                .astype(np.int64)
            )
        return df

    def _fit_temporal_scalers(
        self,
        dataset: TimeSeriesDataset,
        test_size: int = 0,
        step_size: int = 1,
        previous_scalers: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        scalers: Dict[str, Any] = {}
        if self.local_scaler_type is None:
            return scalers

        # Fit on the available rows only, so masked rows don't move the stats.
        mask_idx = dataset.temporal_cols.get_loc("available_mask")
        fit_rows = dataset.temporal[:, mask_idx].numpy().astype(bool)
        if test_size:
            lengths = np.diff(dataset.indptr)
            sizes = lengths - test_size
            # A short series enters CV at the first step with available history.
            late = sizes <= 0
            sizes[late] = np.minimum(lengths[late], (sizes[late] - 1) % step_size + 1)
            for start, size, end in zip(dataset.indptr[:-1], sizes, dataset.indptr[1:]):
                fit_rows[start + size : end] = False
        fit_indptr = np.append(0, np.cumsum(fit_rows))[dataset.indptr]

        skip = ("available_mask", "sample_weight", *self.categorical_vocab_)
        for i, col in enumerate(dataset.temporal_cols):
            if col in skip:
                continue
            values = dataset.temporal[:, i].numpy()
            ga = GroupedArray(values, dataset.indptr)
            if previous_scalers:
                # A stored dataset already uses the scale of its previous fit.
                values = previous_scalers[col].inverse_transform(ga)
                ga = GroupedArray(values, dataset.indptr)
            fit_ga = GroupedArray(values[fit_rows], fit_indptr)
            scalers[col] = _type2scaler[self.local_scaler_type]().fit(fit_ga)
            dataset.temporal[:, i] = torch.from_numpy(scalers[col].transform(ga))
        return scalers

    def _scalers_fit_transform(
        self, dataset: TimeSeriesDataset, test_size: int = 0, step_size: int = 1
    ) -> None:
        self.scalers_ = self._fit_temporal_scalers(dataset, test_size, step_size)
        self.static_scalers_ = {}
        if self.local_static_scaler_type is not None and dataset.static is not None:
            for i, col in enumerate(dataset.static_cols):
                if col in self.categorical_vocab_:
                    continue
                ga = GroupedArray(dataset.static[:, i].numpy(), np.array([0, dataset.static.shape[0]]))
                self.static_scalers_[col] = _type2scaler[self.local_static_scaler_type]().fit(ga)
                dataset.static[:, i] = torch.from_numpy(self.static_scalers_[col].transform(ga))

    def _scalers_transform(self, dataset: TimeSeriesDataset) -> None:
        if self.scalers_:
            for i, col in enumerate(dataset.temporal_cols):
                if col in self.categorical_vocab_:
                    continue
                scaler = self.scalers_.get(col, None)
                if scaler is None:
                    continue
                ga = GroupedArray(dataset.temporal[:, i].numpy(), dataset.indptr)
                dataset.temporal[:, i] = torch.from_numpy(scaler.transform(ga))
        if self.static_scalers_ and dataset.static is not None:
            for i, col in enumerate(dataset.static_cols):
                if col in self.categorical_vocab_:
                    continue
                scaler = self.static_scalers_.get(col, None)
                if scaler is None:
                    continue
                ga = GroupedArray(dataset.static[:, i].numpy(), np.array([0, dataset.static.shape[0]]))
                dataset.static[:, i] = torch.from_numpy(scaler.transform(ga))

    def _scalers_target_inverse_transform(
        self, data: np.ndarray, indptr: np.ndarray
    ) -> np.ndarray:
        if not self.scalers_:
            return data
        for i in range(data.shape[1]):
            ga = GroupedArray(data[:, i], indptr)
            data[:, i] = self.scalers_[self.target_col].inverse_transform(ga)
        return data

    def _prepare_fit(
        self, df, static_df, id_col, time_col, target_col, test_size=0, step_size=1
    ):
        # TODO: uids, last_dates and ds should be properties of the dataset class. See github issue.
        self.id_col = id_col
        self.time_col = time_col
        self.target_col = target_col
        self._check_nan(df, static_df, id_col, time_col, target_col)

        if self._has_categorical():
            if not self.categorical_vocab_:
                self._build_categorical_vocab(df, static_df)
            df = self._encode_categoricals(df)
            if static_df is not None:
                static_df = self._encode_categoricals(static_df)

        dataset, uids, last_dates, ds = TimeSeriesDataset.from_df(
            df=df,
            static_df=static_df,
            id_col=id_col,
            time_col=time_col,
            target_col=target_col,
        )
        self._scalers_fit_transform(dataset, test_size, step_size)
        # `_check_nan` only allows missing values in rows with available_mask == 0.
        dataset.temporal.masked_fill_(dataset.temporal.isnan(), 0.0)
        return dataset, uids, last_dates, ds

    @staticmethod
    def _has_missing(s, mask=None) -> bool:
        if isinstance(s, pd.Series):
            missing = s.isna().to_numpy()
        elif isinstance(s, pl_Series) and not s.dtype.is_numeric():
            missing = s.is_null()
        else:
            missing = ufp.is_nan_or_none(s)
        if not missing.any():
            return False
        return mask is None or bool((missing & mask).any())

    def _check_nan(self, df, static_df, id_col, time_col, target_col):
        cols_with_nans = []

        temporal_cols = [target_col] + [
            c for c in df.columns if c not in (id_col, time_col, target_col)
        ]
        available_mask = None
        if "available_mask" in temporal_cols:
            available_mask = df["available_mask"]
            if isinstance(available_mask, pd.Series):
                available_mask = available_mask.to_numpy()
            available_mask = available_mask != 0

        if "sample_weight" in temporal_cols:
            sw_vals = df["sample_weight"]
            if available_mask is not None:
                sw_vals = ufp.filter_with_mask(sw_vals, available_mask)
            if self._has_missing(sw_vals):
                raise ValueError("sample_weight column contains NaN values.")
            if (sw_vals.to_numpy() < 0).any():
                raise ValueError("sample_weight column must be non-negative.")

        for col in temporal_cols:
            if col == "sample_weight":
                continue
            if self._has_missing(df[col], available_mask):
                cols_with_nans.append(col)

        if static_df is not None:
            for col in [x for x in static_df.columns if x != id_col]:
                if self._has_missing(static_df[col]):
                    cols_with_nans.append(col)

        if cols_with_nans:
            raise ValueError(f"Found missing values in {cols_with_nans}.")

    def _prepare_fit_distributed(
        self,
        df: SparkDataFrame,
        static_df: Optional[SparkDataFrame],
        id_col: str,
        time_col: str,
        target_col: str,
        distributed_config: Optional[DistributedConfig],
    ):
        if distributed_config is None:
            raise ValueError(
                "Must set `distributed_config` when using a spark dataframe"
            )
        if self.local_scaler_type is not None:
            raise ValueError(
                "Historic scaling isn't supported in distributed. "
                "Please open an issue if this would be valuable to you."
            )
        if self.local_static_scaler_type is not None:
            raise ValueError(
                "Static scaling isn't supported in distributed. "
                "Please open an issue if this would be valuable to you."
            )
        # Categorical features are encoded to integer indices on the driver so
        # the parquet partitions (read directly by the training workers) hold
        # embeddable ints rather than raw strings.
        if self._has_categorical():
            self._build_categorical_vocab(df, static_df)
            df = self._encode_categoricals(df)
            if static_df is not None:
                static_df = self._encode_categoricals(static_df)
        temporal_cols = [c for c in df.columns if c not in (id_col, time_col)]
        if static_df is not None:
            static_cols = [c for c in static_df.columns if c != id_col]
            df = df.join(static_df, on=[id_col], how="left")
        else:
            static_cols = None
        self.id_col = id_col
        self.time_col = time_col
        self.target_col = target_col
        self.scalers_, self.static_scalers_ = {}, {}
        num_partitions = distributed_config.num_nodes * distributed_config.devices
        df = df.repartitionByRange(num_partitions, id_col)
        df.write.parquet(path=distributed_config.partitions_path, mode="overwrite")
        fs, _, _ = fsspec.get_fs_token_paths(distributed_config.partitions_path)
        files = _list_distributed_parquet_files(fs, distributed_config.partitions_path)
        return _FilesDataset(
            files=files,
            temporal_cols=temporal_cols,
            static_cols=static_cols,
            id_col=id_col,
            time_col=time_col,
            target_col=target_col,
            min_size=df.groupBy(id_col).count().agg({"count": "min"}).first()[0],
        )

    def _prepare_fit_for_local_files(
        self,
        files_list: Sequence[str],
        static_df: Optional[DataFrame],
        id_col: str,
        time_col: str,
        target_col: str,
    ):
        if self.local_scaler_type is not None:
            raise ValueError(
                "Historic scaling isn't supported when the dataset is split between files. "
                "Please open an issue if this would be valuable to you."
            )
        if self.local_static_scaler_type is not None:
            raise ValueError(
                "Static scaling isn't supported when the dataset is split between files. "
                "Please open an issue if this would be valuable to you."
            )

        self.id_col = id_col
        self.time_col = time_col
        self.target_col = target_col
        self.scalers_, self.static_scalers_ = {}, {}

        exogs = self._get_needed_exog()
        return LocalFilesTimeSeriesDataset.from_data_directories(
            directories=files_list,
            static_df=static_df,
            exogs=exogs,
            id_col=id_col,
            time_col=time_col,
            target_col=target_col,
        )

    def fit(
        self,
        df: Optional[Union[DataFrame, SparkDataFrame, Sequence[str]]] = None,
        static_df: Optional[Union[DataFrame, SparkDataFrame]] = None,
        val_size: Optional[int] = 0,
        val_df: Optional[DataFrame] = None,
        use_init_models: bool = False,
        verbose: bool = False,
        id_col: str = "unique_id",
        time_col: str = "ds",
        target_col: str = "y",
        distributed_config: Optional[DistributedConfig] = None,
        prediction_intervals: Optional[PredictionIntervals] = None,
    ) -> None:
        """Fit the core.NeuralForecast

        Fit `models` to a large set of time series from DataFrame `df`
        and store fitted models for later inspection.

        Args:
            df (pandas, polars or spark DataFrame, or a list of parquet files containing the series, optional): DataFrame with columns [`unique_id`, `ds`, `y`] and exogenous variables.
                If None, a previously stored dataset is required.
            static_df (pandas, polars or spark DataFrame, optional): DataFrame with columns [`unique_id`] and static exogenous.
            val_size (int, optional): Size of validation set. Cannot be used together with `val_df`.
            val_df (pandas or polars DataFrame, optional): Explicit validation DataFrame with columns [`unique_id`, `ds`, `y`] and exogenous variables.
                `val_df` can be temporally independent (no requirement that it starts immediately after `df`).
                Cannot be used together with `val_size`. Only supported when `df` is a pandas or polars DataFrame.
                All series in `val_df` must have the same length.
            use_init_models (bool, optional): If True, discards any previously fitted weights
                and reinitializes the models from the configs passed at `NeuralForecast(__init__)`.
                Use this to start training from scratch. Defaults to False.
            verbose (bool): Print processing steps.
            id_col (str): Column that identifies each serie.
            time_col (str): Column that identifies each timestep, its values can be timestamps or integers.
            target_col (str): Column that contains the target.
            distributed_config (neuralforecast.DistributedConfig): Configuration to use for DDP training. Currently only spark is supported.
            prediction_intervals (PredictionIntervals, optional): Configuration to calibrate prediction intervals (Conformal Prediction).

        Returns:
            NeuralForecast: Returns `NeuralForecast` class with fitted `models`.
        """
        if (df is None) and not (hasattr(self, "dataset")):
            raise Exception("You must pass a DataFrame or have one stored.")

        if val_df is not None and val_size != 0:
            raise ValueError(
                "val_df and val_size cannot be set together. "
                "Set val_size=0 (default) when providing val_df."
            )

        if val_df is not None and not isinstance(val_df, (pd.DataFrame, pl_DataFrame)):
            raise ValueError("val_df must be a pandas or polars DataFrame.")

        # Model and datasets interactions protections
        if (
            any(model.early_stop_patience_steps > 0 for model in self.models)
            and val_size == 0
            and val_df is None
        ):
            raise Exception("Set val_size>0 or provide a val_df if early stopping is enabled.")

        if (val_size is not None) and (0 < val_size < self.h):
            raise ValueError(
                f"val_size must be either 0 or greater than or equal to the horizon: {self.h}"
            )

        self._cs_df: Optional[DataFrame] = None
        self.prediction_intervals: Optional[PredictionIntervals] = None

        # Categorical exogenous features are supported for pandas/polars and
        # spark DataFrames. `df=None` reuses the stored dataset and its existing
        # vocabulary. Only the list-of-files input (read directly into tensors,
        # so there is no encoding hook) is rejected here.
        if (
            self._has_categorical()
            and df is not None
            and not isinstance(df, (pd.DataFrame, pl_DataFrame, SparkDataFrame))
        ):
            raise NotImplementedError(
                "Categorical exogenous features are only supported with pandas, "
                "polars or spark DataFrames (not a list of parquet files)."
            )

        # Process and save new dataset (in self)
        if isinstance(df, (pd.DataFrame, pl_DataFrame)):
            # Rebuild the categorical vocabulary from this training panel
            # `df=None` keeps the stored one.
            self.categorical_vocab_ = {}
            validate_freq(df[time_col], self.freq)
            self.dataset, self.uids, self.last_dates, self.ds = self._prepare_fit(
                df=df,
                static_df=static_df,
                id_col=id_col,
                time_col=time_col,
                target_col=target_col,
            )
            if prediction_intervals is not None:
                self.prediction_intervals = prediction_intervals
                # Conformal calibration retrains the models via cross-validation.
                # Forward the same validation size used for the final fit.
                conformal_val_size = val_size or 0
                if val_df is not None:
                    conformal_val_size = self.dataset.align(
                        val_df,
                        id_col=id_col,
                        time_col=time_col,
                        target_col=target_col,
                    ).min_size
                # The internal conformal CV rebuilds the cat vocab
                # from the training split. Restore the full-panel vocabulary
                # so the final models match a plain fit
                _saved_vocab = self.categorical_vocab_
                self._cs_df = self._conformity_scores(
                    df=df,
                    id_col=id_col,
                    time_col=time_col,
                    target_col=target_col,
                    static_df=static_df,
                    val_size=conformal_val_size,
                )
                self.categorical_vocab_ = _saved_vocab

        elif isinstance(df, SparkDataFrame):
            if static_df is not None and not isinstance(static_df, SparkDataFrame):
                raise ValueError(
                    "`static_df` must be a spark dataframe when `df` is a spark dataframe."
                )
            # Rebuild the categorical vocabulary from this training panel.
            self.categorical_vocab_ = {}
            self.dataset = self._prepare_fit_distributed(
                df=df,
                static_df=static_df,
                id_col=id_col,
                time_col=time_col,
                target_col=target_col,
                distributed_config=distributed_config,
            )

            if prediction_intervals is not None:
                raise NotImplementedError(
                    "Prediction intervals are not supported for distributed training."
                )

        elif isinstance(df, Sequence):
            if not all(isinstance(val, str) for val in df):
                raise ValueError(
                    "All entries in the list of files must be of type string"
                )
            self.dataset = self._prepare_fit_for_local_files(
                files_list=df,
                static_df=static_df,
                id_col=id_col,
                time_col=time_col,
                target_col=target_col,
            )
            self.uids = self.dataset.indices
            self.last_dates = self.dataset.last_times

            if prediction_intervals is not None:
                raise NotImplementedError(
                    "Prediction intervals are not supported for local files."
                )

        elif df is None:
            if verbose:
                print("Using stored dataset.")
        else:
            raise ValueError(
                f"`df` must be a pandas, polars or spark DataFrame, or a list of parquet files containing the series, or `None`, got: {type(df)}"
            )

        if val_df is not None:
            if isinstance(df, (SparkDataFrame,)) or (
                isinstance(df, Sequence) and not isinstance(df, str)
            ):
                raise ValueError(
                    "val_df is only supported when df is a pandas or polars DataFrame."
                )
            # Encode categoricals with the vocabulary fitted on the training data
            val_df = self._encode_categoricals(val_df)
            val_dataset = self.dataset.align(
                val_df, id_col=id_col, time_col=time_col, target_col=target_col
            )
            if val_dataset.min_size != val_dataset.max_size:
                raise ValueError(
                    "All series in val_df must be of equal length. "
                    "Found series lengths ranging from "
                    f"{val_dataset.min_size} to {val_dataset.max_size}"
                )
            val_size = val_dataset.min_size
            train_indptr = self.dataset.indptr
            self.dataset = self.dataset.append(val_dataset)
            _, _, self.last_dates, val_ds = TimeSeriesDataset.from_df(
                df=val_df, id_col=id_col, time_col=time_col, target_col=target_col
            )
            # Match append's per-series order: training followed by validation.
            self.ds = np.concatenate(
                [
                    np.concatenate(
                        (
                            self.ds[train_indptr[i] : train_indptr[i + 1]],
                            val_ds[val_dataset.indptr[i] : val_dataset.indptr[i + 1]],
                        )
                    )
                    for i in range(self.dataset.n_groups)
                ]
            )

        if val_size is not None:
            if self.dataset.min_size < val_size:
                warnings.warn(
                    "Validation set size is larger than the shorter time-series."
                )

        for model in self.models:
            input_size = getattr(model, "input_size", None)
            if input_size is None:
                continue  # Auto models have a tunable input_size; skip validation
            train_size = self.dataset.min_size - (val_size or 0)
            start_padding_enabled = getattr(model, "start_padding_enabled", False)
            min_required = 1 if start_padding_enabled else input_size
            if train_size < min_required:
                raise ValueError(
                    f"{model.__class__.__name__} requires at least {min_required} training "
                    f"timestamp(s) (input_size={input_size}, start_padding_enabled="
                    f"{start_padding_enabled}), but the shortest series has only "
                    f"{train_size} timestamp(s) available for training after removing val_size."
                )

        # `_conformity_scores` (above) already ran the Auto* search and left the
        # results on the current models. Capture them before any reset so the search
        # can be reused for the final fit instead of rerunning on the full dataset.
        auto_search_results = [
            getattr(model, "results", None) if isinstance(model, BaseAuto) else None
            for model in self.models
        ]

        # Recover initial model if use_init_models
        if use_init_models:
            self._reset_models()

        # When `_conformity_scores` has already run the Auto* search, mark the
        # Auto* models so the search is reused instead of rerunning on the full dataset.
        reuse_auto_search = self._cs_df is not None
        for i, model in enumerate(self.models):
            if reuse_auto_search and isinstance(model, BaseAuto):
                # `_reset_models` swaps in fresh clones without results; restore the
                # captured search results so the reuse guard in BaseAuto.fit passes.
                if auto_search_results[i] is not None:
                    model.results = auto_search_results[i]
                model._reuse_search = True
            try:
                self.models[i] = model.fit(
                    self.dataset, val_size=val_size, distributed_config=distributed_config
                )
            finally:
                if isinstance(model, BaseAuto):
                    model._reuse_search = False

        self._fitted = True

    def make_future_dataframe(
        self, df: Optional[DFType] = None, h: Optional[int] = None
    ) -> DFType:
        """Create a dataframe with all ids and future times in the forecasting horizon.

        Args:
            df (pandas or polars DataFrame, optional): DataFrame with columns [`unique_id`, `ds`, `y`] and exogenous variables.
                Only required if this is different than the one used in the fit step.
        """
        if not self._fitted:
            raise Exception("You must fit the model first.")
        if df is not None:
            # only the last time of each series is needed, so sort the
            # aggregated frame (one row per series) instead of the whole df
            last_times_by_id = ufp.sort(
                ufp.group_by_agg(df, by=self.id_col, aggs={self.time_col: "max"}),
                by=self.id_col,
            )
            uids = last_times_by_id[self.id_col]
            last_times = last_times_by_id[self.time_col]
        else:
            uids = self.uids
            last_times = self.last_dates
        if h is None:
            h = self.h
        return ufp.make_future_dataframe(
            uids=uids,
            last_times=last_times,
            freq=self.freq,
            h=h,
            id_col=self.id_col,
            time_col=self.time_col,
        )

    def get_missing_future(
        self, futr_df: DFType, df: Optional[DFType] = None, h: Optional[int] = None
    ) -> DFType:
        """Get the missing ids and times combinations in `futr_df`.

        Args:
            futr_df (pandas or polars DataFrame): DataFrame with [`unique_id`, `ds`] columns and `df`'s future exogenous.
            df (pandas or polars DataFrame, optional): DataFrame with columns [`unique_id`, `ds`, `y`] and exogenous variables.
                Only required if this is different than the one used in the fit step. Defaults to None.
        """
        expected = self.make_future_dataframe(df, h=h)
        ids = [self.id_col, self.time_col]
        return ufp.anti_join(expected, futr_df[ids], on=ids)

    def _get_needed_futr_exog(self):
        futr_exogs = []
        for m in self.models:
            if isinstance(m, BaseAuto):
                if isinstance(m.config, dict):  # ray
                    exogs = m.config.get("futr_exog_list", [])
                    if hasattr(
                        exogs, "categories"
                    ):  # features are being tuned, get possible values
                        exogs = exogs.categories
                else:  # optuna
                    exogs = m.config(MockTrial()).get("futr_exog_list", [])
            else:  # regular model, extract them directly
                exogs = getattr(m, "futr_exog_list", [])

            for exog in exogs:
                if isinstance(exog, str):
                    futr_exogs.append(exog)
                else:
                    futr_exogs.extend(exog)

        return set(futr_exogs)

    def _get_needed_exog(self):
        futr_exog = self._get_needed_futr_exog()

        hist_exog = []
        for m in self.models:
            if isinstance(m, BaseAuto):
                if isinstance(m.config, dict):  # ray
                    exogs = m.config.get("hist_exog_list", [])
                    if hasattr(
                        exogs, "categories"
                    ):  # features are being tuned, get possible values
                        exogs = exogs.categories
                else:  # optuna
                    exogs = m.config(MockTrial()).get("hist_exog_list", [])
            else:  # regular model, extract them directly
                exogs = getattr(m, "hist_exog_list", [])

            for exog in exogs:
                if isinstance(exog, str):
                    hist_exog.append(exog)
                else:
                    hist_exog.extend(exog)

        return futr_exog | set(hist_exog)

    def _models_with_names(self):
        count_names = {"model": 0}
        for model in self.models:
            model_name = repr(model)
            count_names[model_name] = count_names.get(model_name, -1) + 1
            if count_names[model_name] > 0:
                model_name += str(count_names[model_name])
            yield model, model_name

    def _get_model_names(self, add_level=False) -> List[str]:
        names: List[str] = []
        for model, model_name in self._models_with_names():
            if add_level and (
                model.loss.outputsize_multiplier > 1
                or isinstance(model.loss, (IQLoss, HuberIQLoss))
            ):
                continue

            names.extend(model_name + n for n in model.loss.output_names)
        return names

    def _predict_distributed(
        self,
        df: Optional[SparkDataFrame],
        static_df: Optional[SparkDataFrame],
        futr_df: Optional[SparkDataFrame],
        engine,
        h: Optional[int] = None,
    ):
        import fugue.api as fa

        def _predict(
            df: pd.DataFrame,
            static_cols,
            futr_exog_cols,
            models,
            freq,
            id_col,
            time_col,
            target_col,
            h,
        ) -> pd.DataFrame:
            from neuralforecast import NeuralForecast

            nf = NeuralForecast(models=models, freq=freq)
            nf.id_col = id_col
            nf.time_col = time_col
            nf.target_col = target_col
            nf.scalers_ = {}
            nf.static_scalers_ = {}
            nf._fitted = True
            if futr_exog_cols:
                # if we have futr_exog we'll have extra rows with the future values
                futr_rows = df[target_col].isnull()
                futr_df = df.loc[
                    futr_rows, [self.id_col, self.time_col] + futr_exog_cols
                ].copy()
                df = df[~futr_rows].copy()
            else:
                futr_df = None
            if static_cols:
                static_df = (
                    df[[self.id_col] + static_cols]
                    .groupby(self.id_col, observed=True)
                    .head(1)
                )
                df = df.drop(columns=static_cols)
            else:
                static_df = None
            return nf.predict(df=df, static_df=static_df, futr_df=futr_df, h=h)

        # df
        if isinstance(df, SparkDataFrame):
            # A user-provided frame holds raw categories; encode it driver-side
            # so it matches the integer-encoded parquet history.
            df = self._encode_categoricals(df)
            repartition = True
        else:
            if engine is None:
                raise ValueError("engine is required for distributed inference")
            df = engine.read.parquet(*self.dataset.files)
            # parquet history is already encoded at fit time
            # we save the datataset with partitioning
            repartition = False

        # static
        static_cols = set(
            chain.from_iterable(getattr(m, "stat_exog_list", []) for m in self.models)
        )
        if static_df is not None:
            if not isinstance(static_df, SparkDataFrame):
                raise ValueError(
                    "`static_df` must be a spark dataframe when `df` is a spark dataframe "
                    "or the models were trained in a distributed setting.\n"
                    "You can also provide local dataframes (pandas or polars) as `df` and `static_df`."
                )
            missing_static = static_cols - set(static_df.columns)
            if missing_static:
                raise ValueError(
                    f"The following static columns are missing from the static_df: {missing_static}"
                )
            static_df = self._encode_categoricals(static_df)
            # join is supposed to preserve the partitioning
            df = df.join(static_df, on=[self.id_col], how="left")

        # exog
        if futr_df is not None:
            if not isinstance(futr_df, SparkDataFrame):
                raise ValueError(
                    "`futr_df` must be a spark dataframe when `df` is a spark dataframe "
                    "or the models were trained in a distributed setting.\n"
                    "You can also provide local dataframes (pandas or polars) as `df` and `futr_df`."
                )
            if self.target_col in futr_df.columns:
                raise ValueError("`futr_df` must not contain the target column.")
            futr_df = self._encode_categoricals(futr_df)
            # df has the statics, historic exog and target at this point, futr_df doesnt
            df = df.unionByName(futr_df, allowMissingColumns=True)
            # union doesn't guarantee preserving the partitioning
            repartition = True

        if repartition:
            df = df.repartitionByRange(df.rdd.getNumPartitions(), self.id_col)

        # predict
        base_schema = fa.get_schema(df).extract([self.id_col, self.time_col])
        models_schema = {model: "float" for model in self._get_model_names()}
        return fa.transform(
            df=df,
            using=_predict,
            schema=base_schema.append(models_schema),
            params=dict(
                static_cols=list(static_cols),
                futr_exog_cols=list(self._get_needed_futr_exog()),
                models=self.models,
                freq=self.freq,
                id_col=self.id_col,
                time_col=self.time_col,
                target_col=self.target_col,
                h=h,
            ),
        )

    @_restore_scalers
    def predict(
        self,
        df: Optional[Union[DataFrame, SparkDataFrame]] = None,
        static_df: Optional[Union[DataFrame, SparkDataFrame]] = None,
        futr_df: Optional[Union[DataFrame, SparkDataFrame]] = None,
        verbose: bool = False,
        engine=None,
        level: Optional[List[Union[int, float]]] = None,
        quantiles: Optional[List[float]] = None,
        h: Optional[int] = None,
        **data_kwargs,
    ):
        """Predict with core.NeuralForecast.

        Use stored fitted `models` to predict large set of time series from DataFrame `df`.

        Args:
            df (pandas, polars or spark DataFrame, optional): DataFrame with columns [`unique_id`, `ds`, `y`] and exogenous variables.
                If a DataFrame is passed, it is used to generate forecasts.
            static_df (pandas, polars or spark DataFrame, optional): DataFrame with columns [`unique_id`] and static exogenous.
            futr_df (pandas, polars or spark DataFrame, optional): DataFrame with [`unique_id`, `ds`] columns and `df`'s future exogenous.
            verbose (bool): Print processing steps.
            engine (spark session): Distributed engine for inference. Only used if df is a spark dataframe or if fit was called on a spark dataframe.
            level (list of ints or floats, optional): Confidence levels between 0 and 100.
            quantiles (list of floats, optional): Alternative to level, target quantiles to predict.
            h (int, optional): Forecasting horizon. If None, uses the horizon of the fitted models.
            data_kwargs (kwargs): Extra arguments to be passed to the dataset within each model.

        Returns:
            fcsts_df (pandas or polars DataFrame): DataFrame with insample `models` columns for point predictions and probabilistic
                predictions for all fitted `models`.
        """
        if df is None and not hasattr(self, "dataset"):
            raise Exception("You must pass a DataFrame or have one stored.")

        if not self._fitted:
            raise Exception("You must fit the model before predicting.")

        if h is not None:
            if h > self.h:
                # if only cross_validation called without fit() called first, prediction_intervals
                # attribute is not defined
                if getattr(self, "prediction_intervals", None) is not None:
                    raise ValueError(
                        f"The specified horizon h={h} is larger than the horizon of the fitted models: {self.h}. "
                        "Forecast with prediction intervals is not supported."
                    )

                for model in self.models:
                    if model.hist_exog_list:
                        raise NotImplementedError(
                            f"Model {model} has historic exogenous features, "
                            "which is not compatible with setting a larger horizon during prediction."
                        )
            elif h < self.h:
                raise ValueError(
                    f"The specified horizon h={h} must be greater than the horizon of the fitted models: {self.h}."
                )
            else:
                h = self.h
        else:
            h = self.h

        quantiles_, level_ = self._prediction_quantiles(level, quantiles)
        has_level = level is not None

        needed_futr_exog = self._get_needed_futr_exog()
        if needed_futr_exog:
            if futr_df is None:
                raise ValueError(
                    f"Models require the following future exogenous features: {needed_futr_exog}. "
                    "Please provide them through the `futr_df` argument."
                )
            else:
                missing = needed_futr_exog - set(futr_df.columns)
                if missing:
                    raise ValueError(
                        f"The following features are missing from `futr_df`: {missing}"
                    )

        # distributed df or NeuralForecast instance was trained with a distributed input and no df is provided
        # we assume the user wants to perform distributed inference as well
        is_files_dataset = isinstance(getattr(self, "dataset", None), _FilesDataset)
        is_dataset_local_files = isinstance(
            getattr(self, "dataset", None), LocalFilesTimeSeriesDataset
        )
        if isinstance(df, SparkDataFrame) or (df is None and is_files_dataset):
            return self._predict_distributed(
                df=df,
                static_df=static_df,
                futr_df=futr_df,
                engine=engine,
                h=h,
            )

        if is_dataset_local_files and df is None:
            raise ValueError(
                "When the model has been trained on a dataset that is split between multiple files, you must pass in a specific dataframe for prediction."
            )

        if df is not None:
            validate_freq(df[self.time_col], self.freq)

        # Placeholder dataframe for predictions with unique_id and ds
        fcsts_df = self.make_future_dataframe(df, h=h)

        # Update and define new forecasting dataset
        if futr_df is None:
            futr_df = fcsts_df
        else:
            futr_orig_rows = futr_df.shape[0]
            futr_df = ufp.join(futr_df, fcsts_df, on=[self.id_col, self.time_col])
            if futr_df.shape[0] < fcsts_df.shape[0]:
                if df is None:
                    if h != self.h:
                        expected_cmd = f"make_future_dataframe(h={h})"
                        missing_cmd = f"get_missing_future(futr_df, h={h})"
                    else:
                        expected_cmd = "make_future_dataframe()"
                        missing_cmd = "get_missing_future(futr_df)"
                else:
                    if h != self.h:
                        expected_cmd = f"make_future_dataframe(df, h={h})"
                        missing_cmd = f"get_missing_future(futr_df, df, h={h})"
                    else:
                        expected_cmd = "make_future_dataframe(df)"
                        missing_cmd = "get_missing_future(futr_df, df)"
                raise ValueError(
                    "There are missing combinations of ids and times in `futr_df`.\n"
                    f"You can run the `{expected_cmd}` method to get the expected combinations or "
                    f"the `{missing_cmd}` method to get the missing combinations."
                )
            if futr_orig_rows > futr_df.shape[0]:
                dropped_rows = futr_orig_rows - futr_df.shape[0]
                warnings.warn(f"Dropped {dropped_rows:,} unused rows from `futr_df`.")
            if any(ufp.is_none(futr_df[col]).any() for col in needed_futr_exog):
                raise ValueError("Found null values in `futr_df`")

        # Process new dataset but does not store it. When df is provided the scalers are refitted
        # on the new data, and `_restore_scalers` puts the training ones back afterwards.
        if df is not None:
            dataset, uids, _, _ = self._prepare_fit(
                df=df,
                static_df=static_df,
                id_col=self.id_col,
                time_col=self.time_col,
                target_col=self.target_col,
            )
        else:
            dataset = self.dataset
            uids = self.uids
            if verbose:
                print("Using stored dataset.")

        futr_df = self._encode_categoricals(futr_df)
        futr_dataset = dataset.align(
            futr_df,
            id_col=self.id_col,
            time_col=self.time_col,
            target_col=self.target_col,
        )
        self._scalers_transform(futr_dataset)
        dataset = dataset.append(futr_dataset)

        fcsts, cols = self._generate_forecasts(
            dataset=dataset,
            uids=uids,
            quantiles_=quantiles_,
            level_=level_,
            has_level=has_level,
            h=h,
            **data_kwargs,
        )

        if self.scalers_:
            indptr = np.append(0, np.full(len(uids), h).cumsum())
            fcsts = self._scalers_target_inverse_transform(fcsts, indptr)

        # Declare predictions pd.DataFrame
        if isinstance(fcsts_df, pl_DataFrame):
            fcsts = pl_DataFrame(dict(zip(cols, fcsts.T)))
        else:
            fcsts = pd.DataFrame(fcsts, columns=cols)
        fcsts_df = ufp.horizontal_concat([fcsts_df, fcsts])

        return fcsts_df

    def _simulate_distributed(
        self,
        df: Optional[SparkDataFrame],
        static_df: Optional[SparkDataFrame],
        futr_df: Optional[SparkDataFrame],
        engine,
        n_paths: int = 100,
        quantiles: Optional[List[float]] = None,
        seed: Optional[int] = None,
        method: str = "gaussian_copula",
        **data_kwargs,
    ):
        import fugue.api as fa

        def _simulate(
            df: pd.DataFrame,
            static_cols,
            futr_exog_cols,
            models,
            freq,
            id_col,
            time_col,
            target_col,
            n_paths,
            quantiles,
            seed,
            method,
            data_kwargs,
        ) -> pd.DataFrame:
            from neuralforecast import NeuralForecast

            nf = NeuralForecast(models=models, freq=freq)
            nf.id_col = id_col
            nf.time_col = time_col
            nf.target_col = target_col
            nf.scalers_ = {}
            nf.static_scalers_ = {}
            nf._fitted = True
            if futr_exog_cols:
                futr_rows = df[target_col].isnull()
                futr_df = df.loc[
                    futr_rows, [id_col, time_col] + futr_exog_cols
                ].copy()
                df = df[~futr_rows].copy()
            else:
                futr_df = None
            if static_cols:
                static_df = (
                    df[[id_col] + static_cols]
                    .groupby(id_col, observed=True)
                    .head(1)
                )
                df = df.drop(columns=static_cols)
            else:
                static_df = None
            return nf.simulate(
                df=df,
                static_df=static_df,
                futr_df=futr_df,
                n_paths=n_paths,
                quantiles=quantiles,
                seed=seed,
                method=method,
                **data_kwargs,
            )

        # df
        if isinstance(df, SparkDataFrame):
            # A user-provided frame holds raw categories; encode it driver-side
            # so it matches the integer-encoded parquet history.
            df = self._encode_categoricals(df)
            repartition = True
        else:
            if engine is None:
                raise ValueError("engine is required for distributed simulation")
            df = engine.read.parquet(*self.dataset.files)
            # parquet history is already encoded at fit time
            repartition = False

        # static
        static_cols = set(
            chain.from_iterable(getattr(m, "stat_exog_list", []) for m in self.models)
        )
        if static_df is not None:
            if not isinstance(static_df, SparkDataFrame):
                raise ValueError(
                    "`static_df` must be a spark dataframe when `df` is a spark dataframe "
                    "or the models were trained in a distributed setting.\n"
                    "You can also provide local dataframes (pandas or polars) as `df` and `static_df`."
                )
            missing_static = static_cols - set(static_df.columns)
            if missing_static:
                raise ValueError(
                    f"The following static columns are missing from the static_df: {missing_static}"
                )
            static_df = self._encode_categoricals(static_df)
            df = df.join(static_df, on=[self.id_col], how="left")

        # exog
        if futr_df is not None:
            if not isinstance(futr_df, SparkDataFrame):
                raise ValueError(
                    "`futr_df` must be a spark dataframe when `df` is a spark dataframe "
                    "or the models were trained in a distributed setting.\n"
                    "You can also provide local dataframes (pandas or polars) as `df` and `futr_df`."
                )
            if self.target_col in futr_df.columns:
                raise ValueError("`futr_df` must not contain the target column.")
            futr_df = self._encode_categoricals(futr_df)
            df = df.unionByName(futr_df, allowMissingColumns=True)
            repartition = True

        if repartition:
            df = df.repartitionByRange(df.rdd.getNumPartitions(), self.id_col)

        # simulate
        # simulate() emits one sample-path column per model (named by repr(model),
        # deduplicated), not the quantile-expanded names from _get_model_names().
        base_model_names: List[str] = []
        count_names = {"model": 0}
        for model in self.models:
            name = repr(model)
            count_names[name] = count_names.get(name, -1) + 1
            if count_names[name] > 0:
                name += str(count_names[name])
            base_model_names.append(name)

        base_schema = fa.get_schema(df).extract([self.id_col, self.time_col])
        models_schema = {"sample_id": "int"}
        models_schema.update({name: "float" for name in base_model_names})
        return fa.transform(
            df=df,
            using=_simulate,
            schema=base_schema.append(models_schema),
            params=dict(
                static_cols=list(static_cols),
                futr_exog_cols=list(self._get_needed_futr_exog()),
                models=self.models,
                freq=self.freq,
                id_col=self.id_col,
                time_col=self.time_col,
                target_col=self.target_col,
                n_paths=n_paths,
                quantiles=quantiles,
                seed=seed,
                method=method,
                data_kwargs=data_kwargs,
            ),
        )

    def _simulate_conformal(
        self,
        model,
        dataset,
        n_series,
        h,
        n_paths,
        seed,
        method,
        quantiles=None,
        **data_kwargs,
    ):
        """Build quantile grid from conformal scores and sample via copula.

        Used for point-loss models (MAE, MSE, etc.) that have conformal
        prediction intervals calibrated during ``fit()``.

        Returns:
            samples (np.ndarray): Array of shape ``[n_series, n_paths, H]``.
        """

        if quantiles is None:
            quantiles = DEFAULT_QUANTILE_GRID

        # Get point forecasts
        point_fcsts = model.predict(
            dataset=dataset,
            random_seed=seed,
            **data_kwargs,
        )  # (n_series * H, 1)

        # Build quantile grid from conformal scores
        model_name = repr(model)
        prediction_interval_method = get_prediction_interval_method(
            self.prediction_intervals.method
        )
        fcsts_with_intervals, _ = prediction_interval_method(
            point_fcsts,
            self._cs_df,
            model=model_name,
            cs_n_windows=self.prediction_intervals.n_windows,
            n_series=n_series,
            horizon=h,
            quantiles=quantiles,
        )
        # fcsts_with_intervals: (n_series * H, 1 + n_quantiles)
        # col 0 = point forecast, cols 1..Q = quantile forecasts
        n_quantiles = len(quantiles)
        quantile_fcsts = fcsts_with_intervals[:, 1 : 1 + n_quantiles]
        quantile_values = quantile_fcsts.reshape(n_series, h, n_quantiles)

        # Sample via shared helper
        return sample_from_quantiles(
            quantile_positions=quantiles,
            quantile_values=quantile_values,
            dataset=dataset,
            n_paths=n_paths,
            seed=seed,
            method=method,
        )  # (n_series, n_paths, H)

    @_restore_scalers
    def simulate(
        self,
        df: Optional[Union[DataFrame, SparkDataFrame]] = None,
        static_df: Optional[Union[DataFrame, SparkDataFrame]] = None,
        futr_df: Optional[Union[DataFrame, SparkDataFrame]] = None,
        n_paths: int = 100,
        quantiles: Optional[List[float]] = None,
        seed: Optional[int] = None,
        method: str = "gaussian_copula",
        verbose: bool = False,
        engine=None,
        **data_kwargs,
    ) -> DataFrame:
        """Generate sample paths with temporal correlation.

        Produces ``n_paths`` simulated future trajectories per series per model.
        Works with any model that supports quantile output
        (``DistributionLoss``, ``MQLoss``, mixture losses).

        Args:
            df (pandas, polars or spark DataFrame, optional): DataFrame with
                columns [``unique_id``, ``ds``, ``y``] and exogenous variables.
                If None, uses the stored dataset from ``fit()``.
            static_df (pandas, polars or spark DataFrame, optional): DataFrame
                with columns [``unique_id``] and static exogenous variables.
            futr_df (pandas, polars or spark DataFrame, optional): DataFrame
                with [``unique_id``, ``ds``] and future exogenous variables.
            n_paths (int): Number of sample paths to generate. Default: 100.
            quantiles (list of float, optional): Quantile grid for marginals.
                Defaults to ``[0.01, 0.02, ..., 0.99]``.
            seed (int, optional): Random seed for reproducibility.
            method (str): Simulation method, one of ``"gaussian_copula"``
                (parametric AR(1) dependence) or ``"schaake_shuffle"``
                (nonparametric dependence from historical templates, which
                requires at least ``h`` non-NaN historical values per series).
                Default: ``"gaussian_copula"``.
            verbose (bool): Print progress information.
            engine (spark session): Distributed engine for simulation. Only used
                if df is a spark dataframe or if fit was called on a spark
                dataframe.
            data_kwargs: Extra arguments passed to the dataset within each model.

        Returns:
            pandas or polars DataFrame: Long-format DataFrame with columns
                [``unique_id``, ``ds``, ``sample_id``, model_1, model_2, ...].
                Contains ``n_series * n_paths * H`` rows. Float32 quantile
                forecasts produce float32 samples.
        """
        if not self._fitted:
            raise Exception("You must fit the model before simulating.")
        if not isinstance(n_paths, int) or n_paths < 1:
            raise ValueError(
                f"`n_paths` must be a positive integer, got {n_paths!r}."
            )
        if method not in VALID_SIMULATION_METHODS:
            raise ValueError(
                f"Unknown simulation method '{method}'. "
                f"Valid methods: {sorted(VALID_SIMULATION_METHODS)}"
            )

        # Distributed simulation for Spark DataFrames
        is_files_dataset = isinstance(getattr(self, "dataset", None), _FilesDataset)
        if isinstance(df, SparkDataFrame) or (df is None and is_files_dataset):
            return self._simulate_distributed(
                df=df,
                static_df=static_df,
                futr_df=futr_df,
                engine=engine,
                n_paths=n_paths,
                quantiles=quantiles,
                seed=seed,
                method=method,
                **data_kwargs,
            )

        h = self.h

        if df is not None:
            validate_freq(df[self.time_col], self.freq)

        # Build future exogenous dataset
        needed_futr_exog = self._get_needed_futr_exog()
        if needed_futr_exog:
            if futr_df is None:
                raise ValueError(
                    f"Models require future exogenous features: {needed_futr_exog}. "
                    "Please provide them through the `futr_df` argument."
                )
            missing = needed_futr_exog - set(futr_df.columns)
            if missing:
                raise ValueError(
                    f"The following features are missing from `futr_df`: {missing}"
                )

        fcsts_df = self.make_future_dataframe(df, h=h)

        # Update and define new forecasting dataset (mirrors predict()'s validation)
        if futr_df is None:
            futr_df = fcsts_df
        else:
            futr_orig_rows = futr_df.shape[0]
            futr_df = ufp.join(futr_df, fcsts_df, on=[self.id_col, self.time_col])
            if futr_df.shape[0] < fcsts_df.shape[0]:
                if df is None:
                    expected_cmd = "make_future_dataframe()"
                    missing_cmd = "get_missing_future(futr_df)"
                else:
                    expected_cmd = "make_future_dataframe(df)"
                    missing_cmd = "get_missing_future(futr_df, df)"
                raise ValueError(
                    "There are missing combinations of ids and times in `futr_df`.\n"
                    f"You can run the `{expected_cmd}` method to get the expected combinations or "
                    f"the `{missing_cmd}` method to get the missing combinations."
                )
            if futr_orig_rows > futr_df.shape[0]:
                dropped_rows = futr_orig_rows - futr_df.shape[0]
                warnings.warn(f"Dropped {dropped_rows:,} unused rows from `futr_df`.")
            if any(ufp.is_none(futr_df[col]).any() for col in needed_futr_exog):
                raise ValueError("Found null values in `futr_df`")

        # Prepare dataset. When df is provided the scalers are refitted on the new data,
        # and `_restore_scalers` puts the training ones back afterwards.
        if df is not None:
            dataset, uids, _, _ = self._prepare_fit(
                df=df,
                static_df=static_df,
                id_col=self.id_col,
                time_col=self.time_col,
                target_col=self.target_col,
            )
        else:
            dataset = self.dataset
            uids = self.uids
            if verbose:
                print("Using stored dataset.")

        # Encode categoricals with the vocabulary fitted on the training data
        # (the df-provided path already encodes via _prepare_fit).
        futr_df = self._encode_categoricals(futr_df)
        futr_dataset = dataset.align(
            futr_df,
            id_col=self.id_col,
            time_col=self.time_col,
            target_col=self.target_col,
        )
        self._scalers_transform(futr_dataset)
        full_dataset = dataset.append(futr_dataset)

        n_series = len(uids)

        # Collect model samples: each is (n_series, n_paths, H)
        model_names = []
        model_samples = []
        count_names = {"model": 0}
        for model in self.models:
            model_name = repr(model)
            count_names[model_name] = count_names.get(model_name, -1) + 1
            if count_names[model_name] > 0:
                model_name += str(count_names[model_name])

            old_test_size = model.get_test_size()
            model.set_test_size(h)

            if verbose:
                print(f"Simulate: sampling {n_paths} paths for {model_name}...")

            is_point_loss = (
                not model.loss.is_distribution_output
                and not isinstance(model.loss, (IQLoss, HuberIQLoss))
                and model.loss.outputsize_multiplier == 1
            )

            try:
                if is_point_loss:
                    # Point-loss model: use conformal prediction intervals
                    # to build quantile grid, then sample via copula
                    if self.prediction_intervals is None:
                        raise ValueError(
                            f"Model '{model_name}' uses point loss "
                            f"{type(model.loss).__name__}. "
                            "Set `prediction_intervals` during fit() to "
                            "enable simulation for point-loss models."
                        )
                    samples = self._simulate_conformal(
                        model=model,
                        dataset=full_dataset,
                        n_series=n_series,
                        h=h,
                        n_paths=n_paths,
                        seed=seed,
                        method=method,
                        quantiles=quantiles,
                        **data_kwargs,
                    )
                else:
                    samples = model.simulate(
                        dataset=full_dataset,
                        n_paths=n_paths,
                        random_seed=seed,
                        quantiles=quantiles,
                        method=method,
                        **data_kwargs,
                    )
            finally:
                model.set_test_size(old_test_size)

            # samples is numpy (n_series, n_paths, H)
            # Apply NF-level scaler inverse transform
            if self.scalers_:
                indptr = np.append(0, np.full(n_series, h).cumsum())
                # Reshape (n_series, n_paths, H) → (n_series*H, n_paths) for
                # a single call instead of looping over n_paths
                flat = samples.transpose(0, 2, 1).reshape(-1, n_paths)
                flat = self._scalers_target_inverse_transform(flat, indptr)
                samples = flat.reshape(n_series, h, n_paths).transpose(0, 2, 1)

            model_names.append(model_name)
            model_samples.append(samples)

        # Each path repeats the same ordered series and time columns.
        if isinstance(fcsts_df, pd.DataFrame):
            tiled = pd.concat([fcsts_df] * n_paths, ignore_index=True)
        else:
            tiled = ufp.vertical_concat([fcsts_df] * n_paths, match_categories=False)
        tiled = ufp.assign_columns(
            tiled, "sample_id", np.repeat(np.arange(n_paths), len(fcsts_df))
        )

        # Flatten each model's samples to match tiled row order:
        # tiled: sample_id=0 (all series × H), sample_id=1 (all series × H), ...
        for name, samples in zip(model_names, model_samples):
            # samples: (n_series, n_paths, H) → (n_paths, n_series, H) → flat
            tiled = ufp.assign_columns(
                tiled, name, samples.transpose(1, 0, 2).reshape(-1)
            )
        return tiled

    def explain(
        self,
        horizons: Optional[list[int]] = None,
        outputs: list[int] = [0],
        series: Optional[list[int]] = None,
        explainer: str = ExplainerEnum.IntegratedGradients,
        df: Optional[Union[DataFrame, SparkDataFrame]] = None,
        static_df: Optional[Union[DataFrame, SparkDataFrame]] = None,
        futr_df: Optional[Union[DataFrame, SparkDataFrame]] = None,
        h: Optional[int] = None,
        verbose: bool = True,
        engine=None,
        level: Optional[List[Union[int, float]]] = None,
        quantiles: Optional[List[float]] = None,
        explainer_kwargs: Optional[dict] = None,
        **data_kwargs,
    ):
        """(BETA) - Explain with core.NeuralForecast.

        Use stored fitted `models` to explain large set of time series from DataFrame `df`.

        Args:
            horizons (list of int, optional): List of horizons to explain. If None, all horizons are explained. Defaults to None.
            outputs (list of int, optional): List of outputs to explain for models with multiple outputs. Defaults to [0] (first output).
            series (list of int, optional): List of series indices to explain. If None, all series are explained. Defaults to None.
            explainer (str): Name of the explainer to use. Options are 'IntegratedGradients', 'ShapleyValueSampling', 'InputXGradient'. Defaults to 'IntegratedGradients'.
                For categorical features, attributions are aggregated back to one value per feature by summing over the learned embedding dimensions. Note that 'ShapleyValueSampling' perturbs individual embedding dimensions, so its categorical attributions are approximate.
            df (pandas, polars or spark DataFrame, optional): DataFrame with columns [`unique_id`, `ds`, `y`] and exogenous variables.
            If a DataFrame is passed, it is used to generate forecasts.
            static_df (pandas, polars or spark DataFrame, optional): DataFrame with columns [`unique_id`] and static exogenous.
            futr_df (pandas, polars or spark DataFrame, optional): DataFrame with [`unique_id`, `ds`] columns and `df`'s future exogenous.
            h (int): The forecast horizon. Can be larger than the horizon set during training.
            verbose (bool): Print processing steps.
            engine (spark session): Distributed engine for inference. Only used if df is a spark dataframe or if fit was called on a spark dataframe.
            level (list of ints or floats, optional): Confidence levels between 0 and 100.
            quantiles (list of floats, optional): Alternative to level, target quantiles to predict.
            explainer_kwargs (dict, optional): Keyword arguments passed to the Captum
                explainer's `attribute` method, for example `n_steps` or
                `internal_batch_size` for IntegratedGradients, and
                `perturbations_per_eval` or `n_samples` for ShapleyValueSampling.
                Keys that NeuralForecast sets itself, such as `inputs` and
                `baselines`, raise a `ValueError`.
            data_kwargs (kwargs): Extra arguments to be passed to the dataset within each model.

        Returns:
            fcsts_df (pandas or polars DataFrame): DataFrame with insample `models` columns for point predictions and probabilistic
            predictions for all fitted `models`.
            explanations (dict): Dictionary of explanations for the predictions.
        """
        if explainer_kwargs is None:
            explainer_kwargs = {}
        elif not isinstance(explainer_kwargs, dict):
            raise TypeError("explainer_kwargs must be a dict or None.")
        else:
            explainer_kwargs = explainer_kwargs.copy()

        warnings.warn("This function is beta and subject to change.")

        if h is None:
            h_explain = self.h  # Default to model's training horizon
        else:
            h_explain = h

        # Validate and set horizons
        if horizons is None:
            horizons = list(range(h_explain))
        elif not horizons or len(horizons) > h_explain or any(h < 0 or h >= h_explain for h in horizons):
            raise ValueError(
                f"Invalid indices. Make sure to select horizon steps within {list(range(h_explain))} or set it to None to explain all horizon steps"
            )

        try:
            import captum
        except ImportError:
            raise ImportError(
                "Captum is not installed. Please install it with `pip install captum`."
            )
        if not hasattr(captum.attr, explainer):
            raise ValueError(f"Explainer {explainer} is not available in captum.")
        if explainer not in ALL_EXPLAINERS:
            all_explainers = ", ".join(ALL_EXPLAINERS)
            raise ValueError(
                f"Explainer {explainer} is not supported. Supported explainers are: {all_explainers}."
            )

        explainer_class = captum.attr.__dict__[explainer]
        _validate_explainer_kwargs(explainer_class, explainer_kwargs)

        models_to_explain = []
        skipped_models = []

        for model in self.models:
            model_name = model.hparams.alias if hasattr(model.hparams, 'alias') and model.hparams.alias else model.__class__.__name__

            # Check for DistributionLoss
            if hasattr(model.loss, 'is_distribution_output') and model.loss.is_distribution_output:
                loss_name = model.loss.__class__.__name__
                skipped_models.append(model_name)
                if verbose:
                    warnings.warn(
                        f"Skipping {model_name}: Explanations are not currently supported for {model_name} with {loss_name}. "
                        f"Please use a point loss (MAE, MSE, etc.) or a non-parametric probabilistic loss (MQLoss, IQLoss, etc.). "
                        f"Point losses and non-parametric probabilistic losses are listed here: "
                        f"https://nixtlaverse.nixtla.io/neuralforecast/docs/capabilities/objectives.html"
                    )
                continue

            # Check for recurrent models with incompatible configurations
            if model.RECURRENT:
                # Check for IntegratedGradients incompatibility
                if explainer == "IntegratedGradients":
                    skipped_models.append(model_name)
                    if verbose:
                        warnings.warn(
                            f"Skipping {model_name}: IntegratedGradients is not compatible with recurrent models. "
                            f"Either set recurrent=False when initializing the model, or use a different explainer."
                        )
                    continue

                # Check for InputXGradient + GPU incompatibility (cudnn error)
                if explainer == "InputXGradient":
                    using_gpu = False
                    if hasattr(model, 'trainer_kwargs'):
                        accelerator = model.trainer_kwargs.get('accelerator', 'auto')
                        using_gpu = (accelerator == 'gpu' or
                                    (accelerator == 'auto' and torch.cuda.is_available()))
                    elif torch.cuda.is_available():
                        using_gpu = True

                    if using_gpu:
                        skipped_models.append(model_name)
                        if verbose:
                            warnings.warn(
                                f"Skipping {model_name}: InputXGradient with recurrent models on GPU causes cudnn errors. "
                                f"To fix this, either: 1) Set recurrent=False when initializing the model, "
                                f"2) Use ShapleyValueSampling instead, or "
                                f"3) Set accelerator='cpu' and devices=1 when initializing the model."
                            )
                        continue

            if (
                explainer == ExplainerEnum.IntegratedGradients
                and getattr(model.hparams, "revin", None)
                and verbose
            ):
                warnings.warn(
                    f"{model_name}: RevIN is enabled, which can produce unreliable attributions with IntegratedGradients. "
                    f"For accurate explanations, initialize the model with revin=False."
                )

            models_to_explain.append(model)

        if not models_to_explain:
            # Build a more specific error message based on what was skipped
            error_msg = "No models support explanations with the current configuration. "
            if any(model.RECURRENT for model in self.models) and explainer == ExplainerEnum.IntegratedGradients:
                error_msg += (
                    f"{ExplainerEnum.IntegratedGradients.value} is not compatible with recurrent models. "
                    "Either set recurrent=False or use a different explainer. "
                )
            error_msg += (
                f"The following models were skipped: {', '.join(skipped_models)}. "
            )
            raise ValueError(error_msg)

        # Determine minimum outputs across all models
        min_outputs = min(
            model.loss.outputsize_multiplier if hasattr(model.loss, 'outputsize_multiplier')
            else len(model.loss.output_names) if hasattr(model.loss, 'output_names')
            else 1
            for model in models_to_explain
        )

        # Validate outputs
        if outputs is None:
            outputs = [0]  # Default to first output
        elif not outputs or any(o < 0 or o >= min_outputs for o in outputs):
            raise ValueError(
                f"Invalid output indices. Based on the models being explained, valid outputs are in {list(range(min_outputs))}. "
                f"You must set valid output indices for all models, which is the minimum number of ouputs amongst all models. "
                f"You can always set outputs=None to default to [0] (first output)."
            )

        # Validate series. All multivariate models share the same n_series;
        # univariate models always use [0] and ignore this parameter.
        mv_models = [m for m in models_to_explain if m.MULTIVARIATE]
        n_series = mv_models[0].n_series if mv_models else 1

        if series is None:
            series = list(range(n_series))
        elif not series or any(s < 0 or s >= n_series for s in series):
            raise ValueError(
                f"Invalid series indices. Valid indices are {list(range(n_series))}. "
                f"Set series=None to explain all series."
            )

        # Temporarily replace self.models with only explainable models
        original_models = self.models
        self.models = models_to_explain

        explainer_config = {
            "explainer": explainer_class,
            "explainer_kwargs": explainer_kwargs,
            "horizons": horizons,
            "output_index": outputs,
            "series": series,
        }

        try:
            fcsts_df = self.predict(
                df=df,
                static_df=static_df,
                futr_df=futr_df,
                h=h_explain,
                verbose=verbose,
                engine=engine,
                level=level,
                quantiles=quantiles,
                explainer_config=explainer_config,
                **data_kwargs,
            )
        finally:
            # Restore original models
            self.models = original_models

        if self.scalers_:
            warnings.warn(
                "You used a global scaler, so explanations will be scaled. Additivity may not hold, but the relative importance is still correct. "
                "To have explanations in the same scale as the original data, use window scaling by setting scaler_type when initializing a model instead of local_scaler_type in the NeuralForecast object. "
                "Read more on the two types of temporal scaling here: https://nixtlaverse.nixtla.io/neuralforecast/docs/capabilities/time_series_scaling.html "
            )

        # Collect explanations from models that were explained
        explanations = {}
        for model in models_to_explain:
            if hasattr(model, "explanations") and model.explanations is not None:
                model_name = model.hparams.alias if hasattr(model.hparams, 'alias') and model.hparams.alias else model.__class__.__name__

                # Univariate models store exog tensors as (..., temporal, features).
                # Multivariate models store them as (..., features, temporal, n_series_in).
                # Normalize univariate to (..., features, temporal) so callers don't need
                # to branch on model.MULTIVARIATE to interpret the trailing dimensions.
                futr_exog = model.explanations["futr_exog_explanations"]
                hist_exog = model.explanations["hist_exog_explanations"]
                if not model.MULTIVARIATE:
                    if futr_exog is not None:
                        futr_exog = futr_exog.transpose(-2, -1)
                    if hist_exog is not None:
                        hist_exog = hist_exog.transpose(-2, -1)

                explanations[model_name] = {
                    "insample": model.explanations["insample_explanations"],  # [batch_size, horizon, n_series, n_output, temporal, 2] univariate / [..., n_series_in, temporal, 2] multivariate
                    "futr_exog": futr_exog,                                   # [batch_size, horizon, n_series, n_output, n_features, temporal] univariate / [..., n_features, temporal, n_series_in] multivariate
                    "hist_exog": hist_exog,                                   # [batch_size, horizon, n_series, n_output, n_features, temporal] univariate / [..., n_features, temporal, n_series_in] multivariate
                    "stat_exog": model.explanations["stat_exog_explanations"],         # [batch_size, horizon, n_series, n_output, n_static_features] univariate / [..., n_series_in, n_static_features] multivariate
                    "baseline_predictions": model.explanations["baseline_predictions"] # [batch_size, horizon, n_series, n_output]
                }
                # Delete explanations attribute once extracted
                delattr(model, "explanations")

        return fcsts_df, explanations

    @property
    def models_init(self):
        """New copies of the models as they were given at initialization."""
        return [_model_from_template(template) for template in self._model_templates]

    def _reset_models(self):
        self.models = self.models_init
        if self._fitted:
            warnings.warn(
                "Deleting previously fitted models because `use_init_models=True` "
                "was passed; fitted weights will be discarded and models reinitialized "
                "from the configs given at `NeuralForecast(__init__)`.",
                stacklevel=2,
            )

    def _no_refit_cross_validation(
        self,
        df: Optional[DataFrame],
        static_df: Optional[DataFrame],
        n_windows: int,
        step_size: int,
        val_size: Optional[int],
        test_size: int,
        use_fitted: bool,
        verbose: bool,
        id_col: str,
        time_col: str,
        target_col: str,
        h: int,
        level: Optional[List[Union[int, float]]] = None,
        quantiles: Optional[List[float]] = None,
        **data_kwargs,
    ) -> DataFrame:
        if (df is None) and not (hasattr(self, "dataset")):
            raise Exception("You must pass a DataFrame or have one stored.")

        # When use_fitted=True we evaluate the already-fitted model on a new
        # holdout `df` without retraining.
        # Conformal calibration also needs the full training dataset and its
        # scalers back for the final fit after the internal backtest.
        restore_fitted_state = use_fitted or (
            self._add_level and self.local_scaler_type is not None
        )
        _snapshot: Dict[str, object] = {}
        if restore_fitted_state:
            _snapshot = {
                attr: getattr(self, attr)
                for attr in (
                    "scalers_",
                    "static_scalers_",
                    "categorical_vocab_",
                    "dataset",
                    "uids",
                    "last_dates",
                    "ds",
                    "id_col",
                    "time_col",
                    "target_col",
                )
            }

        try:
            # Process and save new dataset in self
            if df is not None:
                validate_freq(df[time_col], self.freq)
                # Reset any stale vocabulary and build it from the training
                # portion only.
                self.categorical_vocab_ = {}
                if self._has_categorical():
                    _, train_only, _ = next(
                        iter(
                            ufp.backtest_splits(
                                df,
                                n_windows=1,
                                h=test_size,
                                id_col=id_col,
                                time_col=time_col,
                                freq=self.freq,
                                step_size=test_size,
                                input_size=None,
                            )
                        )
                    )
                    self._build_categorical_vocab(train_only, static_df)
                self.dataset, self.uids, self.last_dates, self.ds = (
                    self._prepare_fit(
                        df=df,
                        static_df=static_df,
                        id_col=id_col,
                        time_col=time_col,
                        target_col=target_col,
                        test_size=test_size,
                        step_size=step_size,
                    )
                )
            else:
                if self.scalers_:
                    dataset = deepcopy(self.dataset)
                    self.scalers_ = self._fit_temporal_scalers(
                        dataset, test_size, step_size, previous_scalers=self.scalers_
                    )
                    self.dataset = dataset
                id_col, time_col, target_col = (
                    self.id_col,
                    self.time_col,
                    self.target_col,
                )
                if verbose:
                    print("Using stored dataset.")

            if val_size is not None:
                if self.dataset.min_size < (val_size + test_size):
                    warnings.warn(
                        "Validation and test sets are larger than the shorter time-series."
                    )

            fcsts_df = ufp.cv_times(
                times=self.ds,
                uids=self.uids,
                indptr=self.dataset.indptr,
                h=h,
                test_size=test_size,
                step_size=step_size,
                id_col=id_col,
                time_col=time_col,
            )
            # the cv_times is sorted by window and then id
            fcsts_df = ufp.sort(fcsts_df, [id_col, "cutoff", time_col])

            fcsts_list: List = []
            cols = []
            quantiles_, level_ = self._prediction_quantiles(level, quantiles)
            for model, model_name in self._models_with_names():
                if self._add_level and (
                    model.loss.outputsize_multiplier > 1
                    or isinstance(model.loss, (IQLoss, HuberIQLoss))
                ):
                    continue

                if use_fitted:
                    old_test_size = model.get_test_size()
                    model.set_test_size(test_size)
                else:
                    model.fit(
                        dataset=self.dataset,
                        val_size=val_size,
                        test_size=test_size,
                    )
                try:
                    model_fcsts, model_cols = self._model_forecasts(
                        model,
                        model_name,
                        quantiles_,
                        level_,
                        n_series=len(self.uids),
                        dataset=self.dataset,
                        step_size=step_size,
                        h=h,
                        **data_kwargs,
                    )
                finally:
                    if use_fitted:
                        model.set_test_size(old_test_size)
                cols.extend(model_cols)
                fcsts_list.append(model_fcsts)

            fcsts = np.concatenate(fcsts_list, axis=-1)
            # we may have allocated more space than needed
            # each serie can produce at most (serie.size - 1) // self.h CV windows
            effective_sizes = ufp.counts_by_id(fcsts_df, id_col)["counts"].to_numpy()
            needs_trim = effective_sizes.sum() != fcsts.shape[0]
            if self.scalers_ or needs_trim:
                indptr = np.arange(
                    0,
                    n_windows * h * (self.dataset.n_groups + 1),
                    n_windows * h,
                    dtype=np.int32,
                )
                if self.scalers_:
                    fcsts = self._scalers_target_inverse_transform(fcsts, indptr)
                if needs_trim:
                    # we keep only the effective samples of each serie from the cv results
                    trimmed = np.empty_like(
                        fcsts, shape=(effective_sizes.sum(), fcsts.shape[1])
                    )
                    cv_indptr = np.append(0, effective_sizes).cumsum(dtype=np.int32)
                    for i in range(fcsts.shape[1]):
                        ga = GroupedArray(fcsts[:, i], indptr)
                        trimmed[:, i] = ga._tails(cv_indptr)
                    fcsts = trimmed

            self._fitted = True

            # Add predictions to forecasts DataFrame
            if isinstance(self.uids, pl_Series):
                fcsts = pl_DataFrame(dict(zip(cols, fcsts.T)))
            else:
                fcsts = pd.DataFrame(fcsts, columns=cols)
            fcsts_df = ufp.horizontal_concat([fcsts_df, fcsts])

            # Add original input df's y to forecasts DataFrame
            if df is None:
                # Reconstruct the target from the stored dataset. The dataset's
                # temporal values are scaled, so undo any target scaling.
                target_column = self.dataset.temporal[:, self.dataset.y_idx]
                if self.scalers_:
                    target_values = self._scalers_target_inverse_transform(
                        target_column.clone().numpy().reshape(-1, 1),
                        self.dataset.indptr,
                    ).reshape(-1)
                else:
                    target_values = target_column.numpy()
                df = type(fcsts_df)(
                    {
                        id_col: ufp.repeat(self.uids, np.diff(self.dataset.indptr)),
                        time_col: self.ds,
                        target_col: target_values,
                    }
                )
            return ufp.join(
                fcsts_df,
                df[[id_col, time_col, target_col]],
                how="left",
                on=[id_col, time_col],
            )
        finally:
            if restore_fitted_state:
                for attr, value in _snapshot.items():
                    setattr(self, attr, value)

    def cross_validation(
        self,
        df: Optional[DataFrame] = None,
        static_df: Optional[DataFrame] = None,
        n_windows: Optional[int] = 1,
        step_size: int = 1,
        val_size: Optional[int] = 0,
        test_size: Optional[int] = None,
        use_init_models: bool = False,
        use_fitted: bool = False,
        verbose: bool = False,
        refit: Union[bool, int] = False,
        id_col: str = "unique_id",
        time_col: str = "ds",
        target_col: str = "y",
        prediction_intervals: Optional[PredictionIntervals] = None,
        level: Optional[List[Union[int, float]]] = None,
        quantiles: Optional[List[float]] = None,
        h: Optional[int] = None,
        **data_kwargs,
    ) -> DataFrame:
        """Temporal Cross-Validation with core.NeuralForecast.

        `core.NeuralForecast`'s cross-validation efficiently fits a list of NeuralForecast
        models through multiple windows, in either chained or rolled manner.

        Args:
            df (pandas or polars DataFrame, optional): DataFrame with columns [`unique_id`, `ds`, `y`] and exogenous variables.
                If None, a previously stored dataset is required.
            static_df (pandas or polars DataFrame, optional): DataFrame with columns [`unique_id`] and static exogenous. Defaults to None.
            n_windows (int, None): Number of windows used for cross validation. If None, define `test_size`.
            step_size (int): Step size between each window.
            val_size (int, optional): Length of validation size. If passed, set `n_windows=None`. Defaults to 0.
            test_size (int, optional): Length of test size. If passed, set `n_windows=None`.
            use_init_models (bool, optional): If True, discards any previously fitted weights
                and reinitializes the models from the configs passed at `NeuralForecast(__init__)`.
                Use this to start cross-validation from scratch. Defaults to False.
            use_fitted (bool, optional): Evaluate the already-fitted model on `df` without retraining
                (transfer-learning cross-validation). Requires a previous `fit` call, `refit=False`,
                `use_init_models=False`, and `prediction_intervals=None`. Local scalers, if any, are
                refit on the history before the first forecast for each series. The fitted model,
                dataset and scalers are restored after CV completes. Defaults to False.
            verbose (bool): Print processing steps.
            refit (bool or int): Retrain model for each cross validation window.
                If False, the models and local temporal scalers are fitted once using the history
                before the first forecast, then reused for the remaining windows.
                If positive int, the models are retrained every `refit` windows.
            id_col (str): Column that identifies each serie.
            time_col (str): Column that identifies each timestep, its values can be timestamps or integers. Defaults to 'ds'.
            target_col (str): Column that contains the target.
            prediction_intervals (PredictionIntervals, optional): Configuration to calibrate prediction intervals (Conformal Prediction). Defaults to None.
            level (list of ints or floats, optional): Confidence levels between 0 and 100.
            quantiles (list of floats, optional): Alternative to level, target quantiles to predict.
            h (int, optional): Forecasting horizon. If None, uses the horizon of the fitted models.
            data_kwargs (kwargs): Extra arguments to be passed to the dataset within each model.

        Returns:
            fcsts_df (pandas or polars DataFrame): DataFrame with insample `models` columns for point predictions and probabilistic
                predictions for all fitted `models`.
        """
        if h is not None:
            if h > self.h:
                # if only cross_validation called without fit() called first, prediction_intervals
                # attribute is not defined
                if getattr(self, "prediction_intervals", None) is not None:
                    raise ValueError(
                        f"The specified horizon h={h} is larger than the horizon of the fitted models: {self.h}. "
                        "Forecast with prediction intervals is not supported."
                    )

                for model in self.models:
                    if model.hist_exog_list:
                        raise NotImplementedError(
                            f"Model {model} has historic exogenous features, "
                            "which is not compatible with setting a larger horizon during cross-validation."
                        )
                # Refit is not supported with cross-validation on longer horizons than the trained horizon
                if not refit:
                    raise ValueError(
                        f"The specified horizon h={h} is larger than the horizon of the fitted models: {self.h}. "
                        "Set refit=True in this setting."
                    )
            elif h < self.h:
                raise ValueError(
                    f"The specified horizon h={h} must be greater than the horizon of the fitted models: {self.h}."
                )
            else:
                h = self.h
        else:
            h = self.h

        if n_windows is None and test_size is None:
            raise Exception("you must define `n_windows` or `test_size`.")
        if test_size is None and h is not None:
            assert n_windows is not None
            test_size = h + step_size * (n_windows - 1)
        elif n_windows is None:
            assert test_size is not None
            assert h is not None
            if (test_size - h) % step_size:
                raise Exception("`test_size - h` must be divisible by `step_size`")
            n_windows = int((test_size - h) / step_size) + 1
        else:
            raise Exception("you must define `n_windows` or `test_size` but not both")

        assert n_windows is not None
        assert test_size is not None

        if use_fitted:
            if not self._fitted:
                raise ValueError(
                    "`use_fitted=True` requires a model previously fitted with `fit`."
                )
            if refit:
                raise ValueError(
                    "`use_fitted=True` is only supported with `refit=False`."
                )
            if use_init_models:
                raise ValueError(
                    "`use_fitted=True` cannot be combined with `use_init_models=True`; "
                    "`use_init_models` discards the fitted weights that `use_fitted` relies on."
                )
            if (
                prediction_intervals is not None
                or getattr(self, "prediction_intervals", None) is not None
            ):
                raise ValueError(
                    "`use_fitted=True` is not supported with `prediction_intervals` "
                    "(calibration requires retraining). This applies whether the "
                    "intervals were passed here or configured during the prior `fit` call."
                )

        # Recover initial model if use_init_models.
        if use_init_models:
            self._reset_models()

        # Checks for prediction intervals
        if prediction_intervals is not None:
            if level is None and quantiles is None:
                raise Exception(
                    "When passing prediction_intervals you need to set the level or quantiles argument."
                )
            if not refit:
                raise Exception(
                    "Passing prediction_intervals is only supported with refit=True."
                )

        if level is not None and quantiles is not None:
            raise ValueError("You can't set both level and quantiles argument.")

        if not refit:

            return self._no_refit_cross_validation(
                df=df,
                static_df=static_df,
                n_windows=n_windows,
                step_size=step_size,
                val_size=val_size,
                test_size=test_size,
                use_fitted=use_fitted,
                verbose=verbose,
                id_col=id_col,
                time_col=time_col,
                target_col=target_col,
                h=h,
                level=level,
                quantiles=quantiles,
                **data_kwargs,
            )
        if df is None:
            raise ValueError("Must specify `df` with `refit!=False`.")
        validate_freq(df[time_col], self.freq)
        splits = ufp.backtest_splits(
            df,
            n_windows=n_windows,
            h=h,
            id_col=id_col,
            time_col=time_col,
            freq=self.freq,
            step_size=step_size,
            input_size=None,
        )
        results = []
        for i_window, (cutoffs, train, test) in enumerate(splits):
            should_fit = i_window == 0 or (refit > 0 and i_window % refit == 0)
            if should_fit:
                self.fit(
                    df=train,
                    static_df=static_df,
                    val_size=val_size,
                    use_init_models=False,
                    verbose=verbose,
                    id_col=id_col,
                    time_col=time_col,
                    target_col=target_col,
                    prediction_intervals=prediction_intervals,
                )
                predict_df: Optional[DataFrame] = None
            else:
                predict_df = train
            needed_futr_exog = self._get_needed_futr_exog()
            if needed_futr_exog:
                futr_df: Optional[DataFrame] = test
            else:
                futr_df = None
            preds = self.predict(
                df=predict_df,
                static_df=static_df,
                futr_df=futr_df,
                verbose=verbose,
                level=level,
                quantiles=quantiles,
                h=h,
                **data_kwargs,
            )
            preds = ufp.join(preds, cutoffs, on=id_col, how="left")
            fold_result = ufp.join(
                preds, test[[id_col, time_col, target_col]], on=[id_col, time_col]
            )
            results.append(fold_result)
        out = ufp.vertical_concat(results, match_categories=False)
        out = ufp.drop_index_if_pandas(out)
        # match order of cv with no refit
        first_out_cols = [id_col, time_col, "cutoff"]
        remaining_cols = [
            c for c in out.columns if c not in first_out_cols + [target_col]
        ]
        cols_order = first_out_cols + remaining_cols + [target_col]
        return ufp.sort(out[cols_order], by=[id_col, "cutoff", time_col])

    def predict_insample(
        self,
        step_size: int = 1,
        level: Optional[List[Union[int, float]]] = None,
        quantiles: Optional[List[float]] = None,
    ):
        """Predict insample with core.NeuralForecast.

        `core.NeuralForecast`'s `predict_insample` uses stored fitted `models`
        to predict historic values of a time series from the stored dataframe.

        Args:
            step_size (int): Step size between each window.
            level (list of ints or floats, optional): Confidence levels between 0 and 100.
            quantiles (list of floats, optional): Alternative to level, target quantiles to predict.

        Returns:
            fcsts_df (pandas.DataFrame): DataFrame with insample predictions for all fitted `models`.
        """
        if not self._fitted:
            raise Exception(
                "The models must be fitted first with `fit` or `cross_validation`."
            )
        test_size = self.models[0].get_test_size()

        quantiles_, level_ = self._prediction_quantiles(level, quantiles)
        has_level = level is not None
        if quantiles_ is not None and self._cs_df is not None:
            arg = "level" if has_level else "quantiles"
            raise NotImplementedError(
                "One or more models has been trained with conformal prediction "
                "intervals. They are not supported for insample predictions. "
                f"Set {arg}=None"
            )

        for model in self.models:
            if model.MULTIVARIATE:
                raise NotImplementedError(
                    f"Model {model} is multivariate. Insample predictions are not supported for multivariate models."
                )

        # Each series keeps its history up to `stop`, and its forecast span starts
        # `forefront_offset` steps in so the windows end on the last insample step.
        sizes = np.diff(self.dataset.indptr)
        _, forefront_offsets = np.divmod(sizes - test_size - self.h, step_size)
        starts = self.dataset.indptr[:-1]
        stops = self.dataset.indptr[1:] - test_size
        forecast_sizes = stops - starts - forefront_offsets

        times_idxs = np.concatenate(
            [
                np.arange(start + offset, stop)
                for start, offset, stop in zip(starts, forefront_offsets, stops)
            ]
        )
        fcsts_df = _insample_times(
            times=self.ds[times_idxs],
            uids=self.uids,
            indptr=np.append(0, np.cumsum(forecast_sizes)),
            h=self.h,
            freq=self.freq,
            step_size=step_size,
            id_col=self.id_col,
            time_col=self.time_col,
        )

        # Series with the same trimmed length and forecast span produce the same
        # windows, so they can be predicted together instead of one at a time.
        groups: Dict[Tuple[int, int], List[int]] = {}
        for i, key in enumerate(zip(stops - starts, forecast_sizes)):
            groups.setdefault(key, []).append(i)

        h_backup = self.h
        series_fcsts: List[Optional[np.ndarray]] = [None] * self.dataset.n_groups
        for (trimmed_size, forecast_size), idxs in groups.items():
            idxs_arr = np.array(idxs)
            temporal_idxs = np.concatenate(
                [np.arange(starts[i], stops[i]) for i in idxs]
            )
            trimmed_dataset = TimeSeriesDataset(
                temporal=self.dataset.temporal[temporal_idxs],
                temporal_cols=self.dataset.temporal_cols,
                static=None
                if self.dataset.static is None
                else self.dataset.static[idxs_arr],
                static_cols=self.dataset.static_cols,
                indptr=np.arange(len(idxs) + 1) * trimmed_size,
                y_idx=self.dataset.y_idx,
            )
            # The forecast span excludes the earlier context kept in the dataset.
            self.h = int(forecast_size)
            fcsts, cols = self._generate_forecasts(
                dataset=trimmed_dataset,
                uids=ufp.take_rows(self.uids, idxs_arr),
                quantiles_=quantiles_,
                level_=level_,
                has_level=has_level,
                step_size=step_size,
                h=None,
            )
            # Rows come out series by series, in the order of `idxs`.
            for i, series_fcst in zip(idxs, np.split(fcsts, len(idxs))):
                series_fcsts[i] = series_fcst
        self.h = h_backup
        fcsts = np.vstack(series_fcsts)

        # Add original y values
        original_y = {
            self.id_col: ufp.repeat(self.uids, np.diff(self.dataset.indptr)),
            self.time_col: self.ds,
            self.target_col: self.dataset.temporal[:, 0].numpy(),
        }

        # Declare predictions pd.DataFrame
        if isinstance(fcsts_df, pl_DataFrame):
            fcsts = pl_DataFrame(dict(zip(cols, fcsts.T)))
            Y_df = pl_DataFrame(original_y)
        else:
            fcsts = pd.DataFrame(fcsts, columns=cols)
            Y_df = pd.DataFrame(original_y).reset_index(drop=True)

        fcsts_df = ufp.horizontal_concat([fcsts_df, fcsts])
        fcsts_df = ufp.join(fcsts_df, Y_df, how="left", on=[self.id_col, self.time_col])

        if self.scalers_:
            sizes = ufp.counts_by_id(fcsts_df, self.id_col)["counts"].to_numpy()
            indptr = np.append(0, sizes.cumsum())
            invert_cols = cols + [self.target_col]
            fcsts_df[invert_cols] = self._scalers_target_inverse_transform(
                fcsts_df[invert_cols].to_numpy(), indptr
            )

        return fcsts_df

    def save(
        self,
        path: str,
        model_index: Optional[List] = None,
        save_dataset: bool = True,
        overwrite: bool = False,
    ):
        """Save NeuralForecast core class.

        `core.NeuralForecast`'s method to save current status of models, dataset, and configuration.
        Note that by default the `models` are not saving training checkpoints to save disk memory,
        to get them change the individual model `**trainer_kwargs` to include `enable_checkpointing=True`.

        Args:
            path (str): Directory to save current status.
            model_index (list, optional): List to specify which models from list of self.models to save.
            save_dataset (bool): Whether to save dataset or not.
            overwrite (bool): Whether to overwrite files or not.
        """
        # In distributed training (DDP), only rank 0 should save
        try:
            import torch.distributed as dist

            if dist.is_initialized() and dist.get_rank() != 0:
                return
        except (ImportError, RuntimeError):
            pass

        # Standardize path without '/'
        if path[-1] == "/":
            path = path[:-1]

        # Model index list
        if model_index is None:
            model_index = list(range(len(self.models)))

        fs, _, _ = fsspec.get_fs_token_paths(path)
        existing = _fsspec_listdir(fs, path) if fs.exists(path) else []
        if existing and not overwrite:
            raise Exception(
                "Directory is not empty. Set `overwrite=True` to overwrite files."
            )

        # Encode everything first: a failure must not leave an existing
        # artifact half-deleted.
        payloads = {}
        count_names = {"model": 0}
        alias_to_model = {}
        for i, model in enumerate(self.models):
            if i not in model_index:
                continue

            model_name = repr(model)
            if model.__class__.__name__.lower() in MODEL_FILENAME_DICT:
                model_class_name = model.__class__.__name__.lower()
            elif model.__class__.__base__.__name__.lower() in MODEL_FILENAME_DICT:
                model_class_name = model.__class__.__base__.__name__.lower()
            else:
                raise ValueError(
                    f"Model {model.__class__.__name__} is not supported for saving."
                )
            alias_to_model[model_name] = model_class_name
            count_names[model_name] = count_names.get(model_name, -1) + 1
            filename = f"{model_name}_{count_names[model_name]}.safetensors"
            payloads[filename] = model.serialize()

        if save_dataset and hasattr(self, "dataset"):
            if isinstance(self.dataset, _FilesDataset):
                raise ValueError(
                    "Cannot save distributed dataset.\n"
                    "You can set `save_dataset=False` and use the `df` argument in the predict method after loading "
                    "this model to use it for inference."
                )
            dataset_meta, dataset_tensors = encode_dataset(self.dataset)
            payloads["dataset.safetensors"] = save_tensors(dataset_tensors, {})
            payloads["dataset.json"] = json.dumps(dataset_meta).encode()
        elif save_dataset:
            raise Exception(
                "You need to have a stored dataset to save it, \
                             set `save_dataset=False` to skip saving dataset."
            )

        config_dict = {
            "h": self.h,
            "freq": self.freq,
            "_fitted": self._fitted,
            "local_scaler_type": self.local_scaler_type,
            "local_static_scaler_type": self.local_static_scaler_type,
            "scalers_": self.scalers_,
            "static_scalers_": self.static_scalers_,
            "categorical_vocab_": self.categorical_vocab_,
            "id_col": self.id_col,
            "time_col": self.time_col,
            "target_col": self.target_col,
        }
        for attr in ["prediction_intervals", "_cs_df"]:
            # conformal prediction related attributes was not available < 1.7.6
            config_dict[attr] = getattr(self, attr, None)

        if save_dataset:
            config_dict.update(
                {"uids": self.uids, "last_dates": self.last_dates, "ds": self.ds}
            )

        # Says which class each checkpoint holds; folding it in here removes the
        # file that used to be the first thing `load` read.
        config_dict["alias_to_model"] = alias_to_model
        # Arrays go to a sidecar; `ds` has one entry per training row, and JSON
        # lists of it are both slower and ~2.7x larger.
        encoded, config_tensors = encode_mapping(config_dict)
        payloads["configuration.json"] = json.dumps(
            {"nf_format": "2", "configuration": encoded}
        ).encode()
        if config_tensors:
            payloads["configuration.safetensors"] = save_tensors(config_tensors, {})

        if existing:
            fs.rm(path, recursive=True)
        if not fs.exists(path):
            fs.makedirs(path)
        for filename, blob in payloads.items():
            with fsspec.open(f"{path}/{filename}", "wb") as f:
                f.write(blob)

    @staticmethod
    def load(
        path,
        verbose=False,
        allow_pickle=False,
        trust_remote=False,
        **kwargs,
    ):
        """Load NeuralForecast

        `core.NeuralForecast`'s method to load checkpoint from path.

        Directories saved by this version hold safetensors weights and JSON
        metadata, and are loaded without executing any code they contain. Legacy
        directories hold pickles:

        - with ``allow_pickle=True`` they are read with `pickle.load`, which
          **executes arbitrary code contained in those files**;
        - with ``allow_pickle=False`` the sidecars are read through a restricted
          unpickler, and a legacy ``dataset.pkl`` is refused outright because no
          restricted reader for it can exist.

        Args:
            path (str): Directory with stored artifacts.
            verbose (bool): Defaults to False.
            allow_pickle (bool): Permit the unrestricted legacy read. Defaults to
                False.
            trust_remote (bool): Permit loading from a non-local path. Defaults to
                False.
            **kwargs: Additional keyword arguments to be passed to each model's
                `load`.

        Returns:
            result (NeuralForecast): Instantiated `NeuralForecast` class.
        """
        ensure_trusted_path(path, trust_remote)

        # Standardize path without '/'
        if path[-1] == "/":
            path = path[:-1]

        fs, _, _ = fsspec.get_fs_token_paths(path)
        files = [
            f.split("/")[-1] for f in _fsspec_listdir(fs, path) if fs.isfile(f)
        ]

        # The reader picks the format from which files are present; a stray
        # legacy file never downgrades a v2 directory.
        is_v2 = "configuration.json" in files

        if not is_v2 and not allow_pickle and "dataset.pkl" in files:
            # Fail first: nothing here can be read safely.
            raise _v1_dataset_refusal(f"{path}/dataset.pkl")

        if verbose:
            print(10 * "-" + " Loading models " + 10 * "-")
        if is_v2:
            config_dict = _load_v2_configuration(path, files)
            alias_to_model = config_dict.pop("alias_to_model", {})
            model_files = sorted(f for f in files if f.endswith(".safetensors"))
            model_files = [
                f
                for f in model_files
                if f not in ("dataset.safetensors", "configuration.safetensors")
            ]
        else:
            alias_to_model = _load_v1_alias_to_model(path, allow_pickle)
            model_files = [f for f in files if f.endswith(".ckpt")]

        if not model_files:
            raise Exception("No model found in directory.")

        models = []
        for model_file in model_files:
            model_name = "_".join(model_file.split("_")[:-1])
            model_class_name = alias_to_model.get(model_name, model_name)
            if model_class_name not in MODEL_FILENAME_DICT:
                raise ValueError(
                    f"Cannot load {model_file}: {model_class_name!r} is not a "
                    f"known model."
                )
            loaded_model = MODEL_FILENAME_DICT[model_class_name].load(
                f"{path}/{model_file}",
                allow_pickle=allow_pickle,
                trust_remote=True,  # the directory itself was already checked
                **kwargs,
            )
            loaded_model.alias = model_name
            models.append(loaded_model)
            if verbose:
                print(f"Model {model_name} loaded.")

        if verbose:
            print(10 * "-" + " Loading dataset " + 10 * "-")
        if is_v2:
            dataset = _load_v2_dataset(path, files, trust_remote)
        else:
            dataset = _load_v1_dataset(path, files, allow_pickle)
        if verbose:
            print("Dataset loaded." if dataset is not None else "No dataset found in directory.")

        if not is_v2:
            if verbose:
                print(10 * "-" + " Loading configuration " + 10 * "-")
            config_dict = _load_v1_configuration(path, allow_pickle)
            if verbose:
                print("Configuration loaded.")

        # in 1.6.4, `local_scaler_type` / `scalers_` lived on the dataset.
        # in order to preserve backwards-compatibility, we check to see if these are found on the dataset
        # in case they cannot be found in `config_dict`
        default_scalar_type = getattr(dataset, "local_scaler_type", None)
        default_scalars_ = getattr(dataset, "scalers_", None)

        # Create NeuralForecast object
        neuralforecast = NeuralForecast(
            models=models,
            freq=config_dict["freq"],
            local_scaler_type=config_dict.get("local_scaler_type", default_scalar_type),
            local_static_scaler_type=config_dict.get("local_static_scaler_type", None)
        )

        attr_to_default = {"id_col": "unique_id", "time_col": "ds", "target_col": "y"}
        for attr, default in attr_to_default.items():
            setattr(neuralforecast, attr, config_dict.get(attr, default))
        # only restore attribute if available
        for attr in ["prediction_intervals", "_cs_df"]:
            setattr(neuralforecast, attr, config_dict.get(attr, None))

        # Dataset
        if dataset is not None:
            neuralforecast.dataset = dataset
            restore_attrs = [
                "uids",
                "last_dates",
                "ds",
            ]
            for attr in restore_attrs:
                setattr(neuralforecast, attr, config_dict[attr])

        # Fitted flag
        neuralforecast._fitted = config_dict["_fitted"]

        neuralforecast.scalers_ = config_dict.get("scalers_", default_scalars_)
        neuralforecast.static_scalers_ = config_dict.get("static_scalers_", {})
        neuralforecast.categorical_vocab_ = config_dict.get("categorical_vocab_", {})

        return neuralforecast

    def _conformity_scores(
        self,
        df: DataFrame,
        id_col: str,
        time_col: str,
        target_col: str,
        static_df: Optional[DataFrame],
        val_size: int = 0,
    ) -> DataFrame:
        """Compute conformity scores.

        We need at least two cross validation errors to compute
        quantiles for prediction intervals (`n_windows=2`, specified by self.prediction_intervals).

        The exception is raised by the PredictionIntervals data class.

        Args:
            df (DataFrame): DataFrame with time series data.
            id_col (str): Column that identifies each serie.
            time_col (str): Column that identifies each timestep.
            target_col (str): Column that contains the target.
            static_df (Optional[DataFrame]): DataFrame with static exogenous variables.
            val_size (int): Validation size used to retrain the models during
                calibration, mirroring the validation size of the final fit.
        """
        if self.prediction_intervals is None:
            raise AttributeError(
                "Please rerun the `fit` method passing a valid prediction_interval setting to compute conformity scores"
            )

        min_size = ufp.counts_by_id(df, id_col)["counts"].min()
        step_size = self.prediction_intervals.step_size
        min_samples = (
            self.h + step_size * (self.prediction_intervals.n_windows - 1) + 1 + val_size
        )
        if min_size < min_samples:
            raise ValueError(
                "Minimum required samples in each serie for the prediction intervals "
                f"settings are: {min_samples}, shortest serie has: {min_size}. "
                "Please reduce the number of windows, horizon, validation size or "
                "remove those series."
            )

        self._add_level = True
        cv_results = self.cross_validation(
            df=df,
            static_df=static_df,
            n_windows=self.prediction_intervals.n_windows,
            step_size=step_size,
            val_size=val_size,
            id_col=id_col,
            time_col=time_col,
            target_col=target_col,
        )
        self._add_level = False

        kept = [time_col, id_col, "cutoff"]
        # conformity score for each model
        for model in self._get_model_names(add_level=True):
            kept.append(model)

            # compute absolute error for each model
            abs_err = abs(cv_results[model] - cv_results[target_col])
            cv_results = ufp.assign_columns(cv_results, model, abs_err)
        dropped = list(set(cv_results.columns) - set(kept))
        return ufp.drop_columns(cv_results, dropped)

    def _generate_forecasts(
        self,
        dataset: TimeSeriesDataset,
        uids: Series,
        h: Union[int, None],
        quantiles_: Optional[List[float]] = None,
        level_: Optional[List[Union[int, float]]] = None,
        has_level: Optional[bool] = False,
        **data_kwargs,
    ) -> np.array:
        fcsts_list: List = []
        cols = []
        for model, model_name in self._models_with_names():
            old_test_size = model.get_test_size()
            model.set_test_size(h if h is not None else self.h)
            try:
                model_fcsts, model_cols = self._model_forecasts(
                    model,
                    model_name,
                    quantiles_,
                    level_ if has_level else None,
                    n_series=len(uids),
                    prediction_intervals=getattr(self, "prediction_intervals", None),
                    dataset=dataset,
                    h=h,
                    **data_kwargs,
                )
            finally:
                model.set_test_size(old_test_size)
            fcsts_list.append(model_fcsts)
            cols.extend(model_cols)
        return np.concatenate(fcsts_list, axis=-1), cols

    @staticmethod
    def _prediction_quantiles(level, quantiles):
        if level is not None:
            if quantiles is not None:
                raise ValueError("You can't set both level and quantiles.")
            level = sorted(set(level))
            return level_to_quantiles(level), level
        if quantiles is not None:
            return sorted(set(quantiles)), None
        return None, None

    def _model_forecasts(
        self,
        model,
        model_name,
        quantiles,
        level,
        *,
        n_series,
        prediction_intervals=None,
        **predict_kwargs,
    ):
        has_level = level is not None
        if quantiles is not None and isinstance(model.loss, (IQLoss, HuberIQLoss)):
            # Implicit quantile models predict one level per forward pass.
            forecasts = [
                model.predict(quantiles=[q], **predict_kwargs) for q in quantiles
            ]
            cols = [self._get_column_name(model_name, q, has_level) for q in quantiles]
            forecasts = np.concatenate(forecasts, axis=-1)
            return uncross_quantiles(forecasts, quantiles), cols

        update_quantile = getattr(model.loss, "update_quantile", None)
        if quantiles is not None and callable(update_quantile):
            forecasts = model.predict(quantiles=quantiles, **predict_kwargs)
            cols = [model_name] + [
                self._get_column_name(model_name, q, has_level) for q in quantiles
            ]
            if getattr(model.loss, "return_params", False):
                cols.extend(model_name + name for name in model.loss.param_names)
            return forecasts, cols

        if quantiles is not None and model.loss.outputsize_multiplier == 1:
            if prediction_intervals is None:
                loss_name = type(model.loss).__name__
                raise AttributeError(
                    f"You have trained {model_name} with loss={loss_name}(). \n"
                    " You then must set `prediction_intervals` during fit to use "
                    "level or quantiles during predict."
                )
            forecasts = model.predict(quantiles=quantiles, **predict_kwargs)
            interval_method = get_prediction_interval_method(
                prediction_intervals.method
            )
            forecasts, cols = interval_method(
                forecasts,
                self._cs_df,
                model=model_name,
                level=level if has_level else None,
                cs_n_windows=prediction_intervals.n_windows,
                n_series=n_series,
                horizon=self.h,
                quantiles=quantiles if not has_level else None,
            )
            return forecasts, [model_name] + cols

        return model.predict(**predict_kwargs), [
            model_name + name for name in model.loss.output_names
        ]

    @staticmethod
    def _get_column_name(model_name, quantile, has_level) -> str:
        if not has_level:
            return f"{model_name}_ql{quantile}"
        if quantile == 0.5:
            return f"{model_name}-median"
        level = _format_level(100 - 200 * min(quantile, 1 - quantile))
        side = "lo" if quantile < 0.5 else "hi"
        return f"{model_name}-{side}-{level}"
