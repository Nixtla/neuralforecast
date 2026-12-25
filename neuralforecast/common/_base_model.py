__all__ = ["DistributedConfig", "BaseModel"]


import codecs
import functools
import inspect
import io
import json
import math
import os
import random
import re
import warnings
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import fsspec
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.utilities.model_helpers import is_overridden

import neuralforecast.losses.pytorch as losses
from neuralforecast._serialization import (
    HPARAM_TENSOR_PREFIX,
    decode_mapping,
    ensure_trusted_path,
    encode_mapping,
    load_state_dict_exact,
    load_tensors,
    looks_like_safetensors,
    registered_classes,
    save_tensors,
)
from neuralforecast.common.enums import ADDITIVE_EXPLAINERS
from neuralforecast.tsdataset import (
    BaseTimeSeriesDataset,
    TimeSeriesDataModule,
    _DistributedTimeSeriesDataModule,
    _MultivariateTimeSeriesDataModule,
)

from ..losses.pytorch import BasePointLoss, DistributionLoss
from ..utils import get_indexer_raise_missing

DISTRIBUTION_LOSSES = (
    losses.DistributionLoss,
    losses.PMM,
    losses.GMM,
    losses.NBMM,
)
MULTIQUANTILE_LOSSES = (
    losses.MQLoss,
    losses.HuberMQLoss,
)
from ._scalers import TemporalNorm


@dataclass
class DistributedConfig:
    partitions_path: str
    num_nodes: int
    devices: int


@contextmanager
def _disable_torch_init():
    """Context manager used to disable pytorch's weight initialization.

    This is especially useful when loading saved models, since when initializing
    a model the weights are also initialized following some method
    (e.g. kaiming uniform), and that time is wasted since we'll override them with
    the saved weights."""

    def noop(*args, **kwargs):
        return

    kaiming_uniform = nn.init.kaiming_uniform_
    kaiming_normal = nn.init.kaiming_normal_
    xavier_uniform = nn.init.xavier_uniform_
    xavier_normal = nn.init.xavier_normal_

    nn.init.kaiming_uniform_ = noop
    nn.init.kaiming_normal_ = noop
    nn.init.xavier_uniform_ = noop
    nn.init.xavier_normal_ = noop
    try:
        yield
    finally:
        nn.init.kaiming_uniform_ = kaiming_uniform
        nn.init.kaiming_normal_ = kaiming_normal
        nn.init.xavier_uniform_ = xavier_uniform
        nn.init.xavier_normal_ = xavier_normal


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Convert a tensor to numpy"""
    if tensor.dtype == torch.bfloat16:
        return tensor.float().numpy()

    return tensor.numpy()


def _is_gpu_accelerator(accelerator):
    from pytorch_lightning.accelerators.cuda import CUDAAccelerator

    return (
        accelerator in ("gpu", "cuda")
        or isinstance(accelerator, CUDAAccelerator)
        or (accelerator == "auto" and CUDAAccelerator.is_available())
    )


def _resolve_cat_emb_dim(strategy: Union[str, int], cardinality: int) -> int:
    """Resolve a categorical embedding dimension from a named strategy.

    Args:
        strategy: Either an explicit integer or one of ``"fastai"``, ``"sqrt"``,
            ``"half"``.
        cardinality: Number of distinct categories for the feature.

    Returns:
        The embedding dimension to use for the feature.
    """
    if isinstance(strategy, int):
        return strategy
    if strategy == "fastai":
        return min(50, int(math.ceil(1.6 * cardinality**0.56)))
    if strategy == "sqrt":
        return min(50, int(math.ceil(cardinality**0.5)))
    if strategy == "half":
        return min(50, (cardinality + 1) // 2)
    raise ValueError(
        f"Unknown cat_emb_dim strategy '{strategy}'. "
        "Use one of 'fastai', 'sqrt', 'half', or an integer."
    )


@contextmanager
def _local_rendezvous_addr():
    """Pin the torchrun rendezvous address to loopback for local-mode training.

    ``torchrun`` resolves the rendezvous host with ``socket.getfqdn()``, which on
    some machines (macOS in particular) returns an IPv6 reverse-DNS name that
    cannot be resolved back to an address. The TCPStore client then retries until
    it times out (300s, twice) and training fails. In local mode every process
    runs on this machine, so loopback is always the right address.
    """
    if "PET_LOCAL_ADDR" in os.environ:
        yield
        return
    os.environ["PET_LOCAL_ADDR"] = "127.0.0.1"
    try:
        yield
    finally:
        os.environ.pop("PET_LOCAL_ADDR", None)



# TimeLLM passes its `llm` string to `from_pretrained` inside `__init__`, so an
# artifact could direct that fetch while passing every registry check. Refused at
# both ends: an attacker writes the artifact by hand, so refusing `save` alone
# would close nothing.
_UNSAVEABLE_MODELS = {
    "TimeLLM": (
        "TimeLLM cannot be saved or loaded. It resolves its `llm` argument "
        "through `from_pretrained` while being constructed, so an artifact "
        "could direct that fetch. Train and predict with it in the same "
        "process instead."
    ),
}


def _refuse_unsaveable(model_class):
    reason = _UNSAVEABLE_MODELS.get(model_class)
    if reason is not None:
        raise ValueError(reason)


# Globals the restricted unpickler may reconstruct from a legacy v1 checkpoint.
#
# Adding an entry is a security review, not a bug fix. Never add
# `torch.storage._load_from_bytes` (an unrestricted load on attacker bytes) or
# `getattr` (a general attribute reader defeats any allowlist).
#
# `AttributeDict` is absent because it cannot work: torch restricts SETITEMS to
# dict/OrderedDict/Counter. Checkpoints older than v3.1.6 need `migrate`.
#
# Resolved lazily so a numpy without `np.dtypes` (< 1.25) narrows the allowlist
# instead of breaking the import.
def _numpy_scalar():
    try:
        from numpy._core.multiarray import scalar
    except ImportError:  # numpy < 2
        from numpy.core.multiarray import scalar  # type: ignore[no-redef]
    return scalar


def _v1_extra_safe_globals():
    entries = [_numpy_scalar(), np.dtype, codecs.encode]
    str_dtype = getattr(getattr(np, "dtypes", None), "StrDType", None)
    if str_dtype is not None:
        entries.append(str_dtype)
    return tuple(entries)


# Trainer and DataLoader settings an artifact may restore. What is omitted is the
# host's concern, not the file's: `default_root_dir` chooses where checkpoints
# land, `strategy` and `num_workers` spawn processes. Adding a key is a security
# review; dropped values can be set on the loaded model.
_RESTORABLE_TRAINER_KWARGS = frozenset(
    {
        "accelerator",
        "accumulate_grad_batches",
        "benchmark",
        "check_val_every_n_epoch",
        "deterministic",
        "devices",
        "enable_checkpointing",
        "enable_model_summary",
        "enable_progress_bar",
        "gradient_clip_algorithm",
        "gradient_clip_val",
        "inference_mode",
        "limit_predict_batches",
        "limit_train_batches",
        "limit_val_batches",
        "log_every_n_steps",
        "logger",
        "max_epochs",
        "max_steps",
        "min_epochs",
        "min_steps",
        "num_sanity_val_steps",
        "precision",
        "reload_dataloaders_every_n_epochs",
        "use_distributed_sampler",
        "val_check_interval",
    }
)
_RESTORABLE_DATALOADER_KWARGS = frozenset({"drop_last", "pin_memory", "shuffle"})

# Hyperparameters a caller may re-supply at load time.
_LOAD_OVERRIDES = ("loss", "valid_loss", "optimizer", "lr_scheduler")


def _looks_like_pickle(data):
    """Whether `data` starts like a torch checkpoint: a zip, or a pickle opcode."""
    return data[:2] in (b"PK", b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05")


def _model_parameters(cls):
    """Every argument name in a model's init chain."""
    return {
        name
        for klass in cls.__mro__
        if "__init__" in vars(klass)
        for name in inspect.signature(klass.__init__).parameters
    }


def _droppable_hparams(cls, hparams):
    """Hparams that may be skipped on save: trainer kwargs and `*_kwargs` dicts."""
    model_params = _model_parameters(cls)
    return {
        key
        for key in hparams
        if key not in model_params or key.endswith("_kwargs")
    }


def _ignoring_runtime_settings(path, dropped):
    return (
        f"Ignoring runtime settings stored in {path}: "
        f"{', '.join(sorted(dropped))}. Set them on the loaded model if you want "
        f"them, e.g. `model.trainer_kwargs[...] = ...`."
    )


def _drop_unrestorable_kwargs(cls, hparams):
    """Strip runtime settings an artifact should not choose. Returns dropped keys."""
    model_params = _model_parameters(cls)
    dropped = [
        key
        for key in hparams
        if key not in model_params and key not in _RESTORABLE_TRAINER_KWARGS
    ]
    for key in dropped:
        del hparams[key]

    loader_kwargs = hparams.get("dataloader_kwargs")
    if isinstance(loader_kwargs, dict):
        for key in list(loader_kwargs):
            if key not in _RESTORABLE_DATALOADER_KWARGS:
                del loader_kwargs[key]
                dropped.append(f"dataloader_kwargs.{key}")
    return dropped


def _restricted_torch_load(data, path, kwargs):
    """Read a v1 checkpoint without letting it execute code.

    Raises rather than falling back; the fallback would be the whole bug.
    """
    kwargs = dict(kwargs)
    kwargs["weights_only"] = True
    allowlist = [
        *registered_classes("loss"),
        *registered_classes("optimizer"),
        *registered_classes("lr_scheduler"),
        *_v1_extra_safe_globals(),
    ]
    try:
        with torch.serialization.safe_globals(allowlist):
            return torch.load(io.BytesIO(data), **kwargs)
    except Exception as e:
        raise _restricted_load_error(path, e) from e


def _restricted_load_error(path, error):
    refused = re.search(r"GLOBAL ([\w.]+)", str(error))
    detail = (
        f"It requires `{refused.group(1)}`, which is not on the allowlist."
        if refused
        else f"The restricted reader refused it: {error}"
    )
    return ValueError(
        f"Cannot safely load the legacy checkpoint at {path}. {detail} Convert "
        f"it from a trusted environment with `python -m neuralforecast.migrate "
        f"{path}`, or pass `allow_pickle=True` to read it with pickle, which "
        f"executes any code the file contains."
    )


def _check_model_class(model_class, cls, path):
    """Cross-check the class a v2 checkpoint claims.

    A mismatch guard, not a security control. Lenient for user subclasses.
    """
    if not model_class or model_class == cls.__name__:
        return
    from neuralforecast.core import MODEL_FILENAME_DICT

    registered = MODEL_FILENAME_DICT.get(model_class.lower())
    if registered is not None and not issubclass(cls, registered):
        raise ValueError(
            f"{path} holds a {model_class} checkpoint, but it is being loaded "
            f"as {cls.__name__}."
        )
    warnings.warn(
        f"{path} was saved by {model_class}; loading it as {cls.__name__}.",
        UserWarning,
        stacklevel=4,
    )


@contextmanager
def _preserve_rng_state():
    """Save the process-wide RNG state and restore it on exit.

    Covers Python's ``random``, NumPy's legacy global generator and PyTorch's CPU
    generator, plus the CUDA generators when CUDA has already been initialized
    (asking for their state otherwise would initialize CUDA as a side effect).
    The seeding done inside the block is therefore invisible to the caller.
    """
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = (
        torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    )
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def _restores_rng_state(method):
    """Run ``method`` without leaking its seeding into the caller's RNG state."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with _preserve_rng_state():
            return method(self, *args, **kwargs)

    return wrapper


class _RNGIsolatedMeta(type):
    """Keep model construction from reseeding the caller's global RNGs.

    ``BaseModel.__init__`` seeds Python, NumPy and PyTorch with ``random_seed`` so
    that the weights created by the subclass ``__init__`` are reproducible. That
    seeding used to stay in effect after the constructor returned, so building or
    loading a model silently replaced whatever seed the calling program had set.
    Wrapping the whole instantiation (base and subclass ``__init__``) keeps the
    weights a function of ``random_seed`` and hands the RNG state back untouched.
    """

    def __call__(cls, *args, **kwargs):
        # No zero-argument ``super()`` here: it would add a ``__class__`` cell to
        # this frame, which Lightning's ``save_hyperparameters`` frame walk takes
        # for an ``__init__`` frame.
        with _preserve_rng_state():
            return type.__call__(cls, *args, **kwargs)


class BaseModel(pl.LightningModule, metaclass=_RNGIsolatedMeta):
    EXOGENOUS_FUTR = True  # If the model can handle future exogenous variables
    EXOGENOUS_HIST = True  # If the model can handle historical exogenous variables
    EXOGENOUS_STAT = True  # If the model can handle static exogenous variables
    EXOGENOUS_CAT = False  # If the model can embed categorical exogenous variables
    MULTIVARIATE = False  # If the model produces multivariate forecasts (True) or univariate (False)
    RECURRENT = (
        False  # If the model produces forecasts recursively (True) or direct (False)
    )

    def __init__(
        self,
        h: int,
        input_size: int,
        loss: Union[BasePointLoss, DistributionLoss, nn.Module],
        valid_loss: Union[BasePointLoss, DistributionLoss, nn.Module],
        learning_rate: float,
        max_steps: int,
        val_check_steps: int,
        batch_size: int,
        valid_batch_size: Union[int, None],
        windows_batch_size: int,
        inference_windows_batch_size: Union[int, None],
        start_padding_enabled: bool,
        training_data_availability_threshold: Union[float, List[float]] = 0.0,
        n_series: Union[int, None] = None,
        n_samples: Union[int, None] = 100,
        h_train: int = 1,
        inference_input_size: Union[int, None] = None,
        step_size: int = 1,
        num_lr_decays: int = 0,
        early_stop_patience_steps: int = -1,
        val_monitor: str = "ptl/val_loss",
        scaler_type: str = "identity",
        futr_exog_list: Union[List, None] = None,
        hist_exog_list: Union[List, None] = None,
        stat_exog_list: Union[List, None] = None,
        cat_exog_list: Union[List, None] = None,
        categorical_cardinalities: Union[Dict[str, int], None] = None,
        cat_emb_dim: Union[str, int] = "fastai",
        exclude_insample_y: Union[bool, None] = False,
        drop_last_loader: Union[bool, None] = False,
        random_seed: Union[int, None] = 1,
        alias: Union[str, None] = None,
        optimizer: Union[torch.optim.Optimizer, None] = None,
        optimizer_kwargs: Union[Dict, None] = None,
        lr_scheduler: Union[torch.optim.lr_scheduler.LRScheduler, None] = None,
        lr_scheduler_kwargs: Union[Dict, None] = None,
        dataloader_kwargs=None,
        **trainer_kwargs,
    ):
        super().__init__()

        # Multivarariate checks
        if self.MULTIVARIATE and n_series is None:
            raise Exception(
                f"{type(self).__name__} is a multivariate model. Please set n_series to the number of unique time series in your dataset."
            )
        if not self.MULTIVARIATE:
            n_series = 1
        self.n_series = n_series
        self.n_predicts = 1

        # Protections for previous recurrent models
        if input_size < 1:
            input_size = 3 * h
            warnings.warn(
                f"Input size too small. Automatically setting input size to 3 * horizon = {input_size}"
            )

        if inference_input_size is None:
            inference_input_size = input_size
        elif inference_input_size is not None and inference_input_size < 1:
            inference_input_size = input_size
            warnings.warn(
                f"Inference input size too small. Automatically setting inference input size to input_size = {input_size}"
            )

        # For recurrent models we need one additional input as we need to shift insample_y to use it as input
        if self.RECURRENT:
            input_size += 1
            inference_input_size += 1

        # Attributes needed for recurrent models
        self.horizon_backup = h
        self.input_size_backup = input_size
        self.n_samples = n_samples
        if self.RECURRENT:
            if (
                hasattr(loss, "horizon_weight")
                and loss.horizon_weight is not None
                and h_train != h
            ):
                warnings.warn(
                    f"Setting h_train={h} to match the horizon_weight length."
                )
                h_train = h
            self.h_train = h_train
            self.inference_input_size = inference_input_size
            self.rnn_state = None
            self.maintain_state = False

        with warnings.catch_warnings(record=False):
            warnings.filterwarnings("ignore")
            # the following line issues a warning about the loss attribute being saved
            # but we do want to save it
            self.save_hyperparameters()  # Allows instantiation from a checkpoint from class
        self.random_seed = random_seed
        pl.seed_everything(self.random_seed, workers=True)

        # Loss
        self.loss = loss
        if valid_loss is None:
            self.valid_loss = loss
        else:
            self.valid_loss = valid_loss
        # Window statistics kept for distribution outputs by _keep_window_stats
        self._distribution_output_scale = (None, None)
        self.train_trajectories: List = []
        self.valid_trajectories: List = []

        # Optimization
        if optimizer is not None and not issubclass(optimizer, torch.optim.Optimizer):
            raise TypeError(
                "optimizer is not a valid subclass of torch.optim.Optimizer"
            )
        self.optimizer = optimizer
        self.optimizer_kwargs = optimizer_kwargs if optimizer_kwargs is not None else {}

        # lr scheduler
        if lr_scheduler is not None and not issubclass(
            lr_scheduler, torch.optim.lr_scheduler.LRScheduler
        ):
            raise TypeError(
                "lr_scheduler is not a valid subclass of torch.optim.lr_scheduler.LRScheduler"
            )
        self.lr_scheduler = lr_scheduler
        self.lr_scheduler_kwargs = (
            lr_scheduler_kwargs if lr_scheduler_kwargs is not None else {}
        )

        # Variables
        self.futr_exog_list = list(futr_exog_list) if futr_exog_list is not None else []
        self.hist_exog_list = list(hist_exog_list) if hist_exog_list is not None else []
        self.stat_exog_list = list(stat_exog_list) if stat_exog_list is not None else []

        # Set data sizes
        self.futr_exog_size = len(self.futr_exog_list)
        self.hist_exog_size = len(self.hist_exog_list)
        self.stat_exog_size = len(self.stat_exog_list)

        # Check if model supports exogenous, otherwise raise Exception
        if not self.EXOGENOUS_FUTR and self.futr_exog_size > 0:
            raise Exception(
                f"{type(self).__name__} does not support future exogenous variables."
            )
        if not self.EXOGENOUS_HIST and self.hist_exog_size > 0:
            raise Exception(
                f"{type(self).__name__} does not support historical exogenous variables."
            )
        if not self.EXOGENOUS_STAT and self.stat_exog_size > 0:
            raise Exception(
                f"{type(self).__name__} does not support static exogenous variables."
            )

        # Categorical exogenous features. `cat_exog_list` names the exogenous
        # columns to embed; the historical / future split is resolved by
        # intersecting it with `hist_exog_list` / `futr_exog_list`. They bypass
        # the scalers and are fed to the model through learned embeddings.
        self.cat_exog_list = list(cat_exog_list) if cat_exog_list is not None else []
        self.hist_cat_exog_list = [
            c for c in self.cat_exog_list if c in self.hist_exog_list
        ]
        self.futr_cat_exog_list = [
            c for c in self.cat_exog_list if c in self.futr_exog_list
        ]
        self.stat_cat_exog_list = [
            c for c in self.cat_exog_list if c in self.stat_exog_list
        ]
        self.categorical_cardinalities = (
            dict(categorical_cardinalities)
            if categorical_cardinalities is not None
            else {}
        )
        self.cat_emb_dim = cat_emb_dim
        self._check_categorical_exog()

        # Per-feature embedding tables (held in the base class) and the effective
        # exogenous sizes. Models size their input layers from self.hist_exog_size,
        # self.futr_exog_size and self.stat_exog_size.
        self.hist_cat_embeddings = self._build_cat_embeddings(self.hist_cat_exog_list)
        self.futr_cat_embeddings = self._build_cat_embeddings(self.futr_cat_exog_list)
        self.stat_cat_embeddings = self._build_cat_embeddings(self.stat_cat_exog_list)
        self.hist_exog_size = self._effective_exog_size(
            self.hist_exog_list, self.hist_cat_exog_list
        )
        self.futr_exog_size = self._effective_exog_size(
            self.futr_exog_list, self.futr_cat_exog_list
        )
        self.stat_exog_size = self._effective_exog_size(
            self.stat_exog_list, self.stat_cat_exog_list
        )

        # Protections for loss functions
        if isinstance(self.loss, (losses.IQLoss, losses.HuberIQLoss)):
            loss_type = type(self.loss)
            if not isinstance(self.valid_loss, loss_type):
                raise Exception(
                    f"Please set valid_loss={type(self.loss).__name__}() when training with {type(self.loss).__name__}"
                )
        if isinstance(self.loss, (losses.MQLoss, losses.HuberMQLoss)):
            if not isinstance(self.valid_loss, (losses.MQLoss, losses.HuberMQLoss)):
                raise Exception(
                    f"Please set valid_loss to MQLoss() or HuberMQLoss() when training with {type(self.loss).__name__}"
                )
        if isinstance(self.valid_loss, (losses.IQLoss, losses.HuberIQLoss)):
            valid_loss_type = type(self.valid_loss)
            if not isinstance(self.loss, valid_loss_type):
                raise Exception(
                    f"Please set loss={type(self.valid_loss).__name__}() when validating with {type(self.valid_loss).__name__}"
                )

        # Deny impossible loss / valid_loss combinations
        if (
            isinstance(self.loss, losses.BasePointLoss)
            and self.valid_loss.is_distribution_output
        ):
            raise Exception(
                f"Validation with distribution loss {type(self.valid_loss).__name__} is not possible when using loss={type(self.loss).__name__}. Please use a point valid_loss (MAE, MSE, ...)"
            )
        elif self.valid_loss.is_distribution_output and self.valid_loss is not loss:
            # Maybe we should raise a Warning or an Exception here, but meh for now.
            self.valid_loss = loss

        if isinstance(self.loss, (losses.relMSE, losses.Accuracy, losses.sCRPS)):
            raise Exception(
                f"{type(self.loss).__name__} cannot be used for training. Please use another loss function (MAE, MSE, ...)"
            )

        if isinstance(self.valid_loss, (losses.relMSE)):
            raise Exception(
                f"{type(self.valid_loss).__name__} cannot be used for validation. Please use another valid_loss (MAE, MSE, ...)"
            )

        ## Trainer arguments ##
        # Max steps, validation steps and check_val_every_n_epoch
        trainer_kwargs = {**trainer_kwargs, "max_steps": max_steps}

        if "max_epochs" in trainer_kwargs.keys():
            raise Exception("max_epochs is deprecated, use max_steps instead.")

        # Callbacks
        self._early_stop_kwargs: Optional[dict] = None
        self._early_stop_cb: Optional[EarlyStopping] = None
        if early_stop_patience_steps > 0:
            valid_monitors = ["ptl/val_loss", "valid_loss", "train_loss"]
            if val_monitor not in valid_monitors:
                raise ValueError(
                    f"val_monitor='{val_monitor}' is not supported. "
                    f"Valid options are: {valid_monitors}."
                )
            if "callbacks" not in trainer_kwargs:
                trainer_kwargs["callbacks"] = []
            self._early_stop_kwargs = {
                "monitor": val_monitor,
                "patience": early_stop_patience_steps,
            }
            self._early_stop_cb = EarlyStopping(**self._early_stop_kwargs)
            trainer_kwargs["callbacks"].append(self._early_stop_cb)

        # Add GPU accelerator if available
        if trainer_kwargs.get("accelerator", None) is None:
            if torch.cuda.is_available():
                trainer_kwargs["accelerator"] = "gpu"
        if trainer_kwargs.get("devices", None) is None:
            if torch.cuda.is_available():
                trainer_kwargs["devices"] = -1

        # Multivariate models require every batch to contain all series, so the
        # data-parallel axis must be the time-windows, not the series.
        if self.MULTIVARIATE:
            trainer_kwargs.setdefault("use_distributed_sampler", False)

        # Avoid saturating local memory, disabled fit model checkpoints
        if trainer_kwargs.get("enable_checkpointing", None) is None:
            trainer_kwargs["enable_checkpointing"] = False

        # Set other attributes
        self.trainer_kwargs = trainer_kwargs
        self.h = h
        self.input_size = input_size
        self.windows_batch_size = windows_batch_size
        self.start_padding_enabled = start_padding_enabled
        self.predict_horizon = self.horizon_backup  # Used in recurrent prediction whereby predict h > h_train

        # Padder to complete train windows,
        # example y=[1,2,3,4,5] h=3 -> last y_output = [5,0,0]
        if start_padding_enabled:
            self.padder_train = nn.ConstantPad1d(
                padding=(self.input_size - 1, self.h), value=0.0
            )
        else:
            self.padder_train = nn.ConstantPad1d(padding=(0, self.h), value=0.0)

        # Batch sizes
        if self.MULTIVARIATE and n_series is not None:
            self.batch_size = max(batch_size, n_series)
            if valid_batch_size is not None:
                valid_batch_size = max(valid_batch_size, n_series)
        else:
            self.batch_size = batch_size

        if valid_batch_size is None:
            self.valid_batch_size = self.batch_size
        else:
            self.valid_batch_size = valid_batch_size

        if inference_windows_batch_size is None:
            self.inference_windows_batch_size = windows_batch_size
        else:
            self.inference_windows_batch_size = inference_windows_batch_size

        # Filtering training windows by available sample fractions
        if isinstance(training_data_availability_threshold, int):
            raise ValueError(
                "training_data_availability_threshold cannot be an integer - must be a float"
            )
        elif isinstance(training_data_availability_threshold, float):
            if (
                training_data_availability_threshold < 0.0
                or training_data_availability_threshold > 1.0
            ):
                raise ValueError(
                    f"training_data_availability_threshold must be between 0.0 and 1.0, got {training_data_availability_threshold}"
                )
            self.min_insample_fraction = training_data_availability_threshold
            self.min_outsample_fraction = training_data_availability_threshold
        elif (
            isinstance(training_data_availability_threshold, (list, tuple))
            and len(training_data_availability_threshold) == 2
        ):
            for i, value in enumerate(training_data_availability_threshold):
                if isinstance(value, int):
                    raise ValueError(
                        f"training_data_availability_threshold[{i}] cannot be an integer - must be a float"
                    )
                if not isinstance(value, float):
                    raise ValueError(
                        f"training_data_availability_threshold[{i}] must be a float"
                    )
                if value < 0.0 or value > 1.0:
                    raise ValueError(
                        f"training_data_availability_threshold[{i}] must be between 0.0 and 1.0, got {value}"
                    )

            self.min_insample_fraction = training_data_availability_threshold[0]
            self.min_outsample_fraction = training_data_availability_threshold[1]
        else:
            raise ValueError(
                "training_data_availability_threshold must be a float or a list/tuple of two floats"
            )

        # Optimization
        self.learning_rate = learning_rate
        self.max_steps = max_steps
        self.num_lr_decays = num_lr_decays
        self.lr_decay_steps = (
            max(max_steps // self.num_lr_decays, 1) if self.num_lr_decays > 0 else 10e7
        )
        self.early_stop_patience_steps = early_stop_patience_steps
        self.val_monitor = val_monitor
        self.val_check_steps = val_check_steps
        self.windows_batch_size = windows_batch_size
        self.step_size = step_size

        # If the model does not support exogenous, it can't support exclude_insample_y
        if exclude_insample_y and not (
            self.EXOGENOUS_FUTR or self.EXOGENOUS_HIST or self.EXOGENOUS_STAT
        ):
            raise Exception(
                f"{type(self).__name__} does not support `exclude_insample_y=True`. Please set `exclude_insample_y=False`"
            )

        self.exclude_insample_y = exclude_insample_y

        # Scaler
        self.scaler = TemporalNorm(
            scaler_type=scaler_type,
            dim=1,  # Time dimension is 1.
            # Categorical features bypass the scaler
            num_features=1
            + (len(self.hist_exog_list) - len(self.hist_cat_exog_list))
            + (len(self.futr_exog_list) - len(self.futr_cat_exog_list)),
        )

        # Fit arguments
        self.val_size = 0
        self.test_size = 0

        # Model state
        self.decompose_forecast = False

        # DataModule arguments
        self.dataloader_kwargs = dataloader_kwargs
        self.drop_last_loader = drop_last_loader
        # used by on_validation_epoch_end hook
        self.validation_step_outputs: List = []
        self.alias = alias

    def __repr__(self):
        return type(self).__name__ if self.alias is None else self.alias

    def _check_exog(self, dataset):
        temporal_cols = set(dataset.temporal_cols.tolist())
        static_cols = set(
            dataset.static_cols.tolist() if dataset.static_cols is not None else []
        )

        missing_hist = set(self.hist_exog_list) - temporal_cols
        missing_futr = set(self.futr_exog_list) - temporal_cols
        missing_stat = set(self.stat_exog_list) - static_cols
        if missing_hist:
            raise Exception(
                f"{missing_hist} historical exogenous variables not found in input dataset"
            )
        if missing_futr:
            raise Exception(
                f"{missing_futr} future exogenous variables not found in input dataset"
            )
        if missing_stat:
            raise Exception(
                f"{missing_stat} static exogenous variables not found in input dataset"
            )

    def _check_categorical_exog(self):
        if self.cat_exog_list and not self.EXOGENOUS_CAT:
            raise Exception(
                f"{type(self).__name__} does not support categorical exogenous variables."
            )
        unknown = set(self.cat_exog_list) - set(
            self.hist_exog_list + self.futr_exog_list + self.stat_exog_list
        )
        if unknown:
            raise Exception(
                f"Categorical features {unknown} must also be listed in "
                "`hist_exog_list`, `futr_exog_list` or `stat_exog_list`."
            )
        missing_card = [
            c for c in self.cat_exog_list if c not in self.categorical_cardinalities
        ]
        if missing_card:
            raise Exception(
                f"Missing `categorical_cardinalities` entries for categorical features {missing_card}."
            )

    def _cat_emb_dim(self, col):
        return _resolve_cat_emb_dim(
            self.cat_emb_dim, self.categorical_cardinalities[col]
        )

    def _build_cat_embeddings(self, cat_exog_list):
        # +1 row reserved for OOV / unseen categories (index 0).
        return nn.ModuleList(
            [
                nn.Embedding(
                    self.categorical_cardinalities[col] + 1, self._cat_emb_dim(col)
                )
                for col in cat_exog_list
            ]
        )

    def _effective_exog_size(self, exog_list, cat_exog_list):
        n_continuous = len(exog_list) - len(cat_exog_list)
        emb_total = sum(self._cat_emb_dim(c) for c in cat_exog_list)
        return n_continuous + emb_total

    def _embed_stream(self, x, exog_list, cat_exog_list, embeddings):
        # x: [..., n_raw] with the feature axis last, columns in exog_list order.
        # Returns [..., n_continuous + sum(emb_dim)] with continuous features first,
        # followed by each categorical feature's embedding. Inert (returns x) when
        # there are no categorical features, keeping the default path unchanged.
        if not cat_exog_list:
            return x
        cont_idxs = [i for i, c in enumerate(exog_list) if c not in cat_exog_list]
        pieces = []
        if cont_idxs:
            pieces.append(x[..., cont_idxs])
        for emb, col in zip(embeddings, cat_exog_list):
            pos = exog_list.index(col)
            pieces.append(self._lookup_embedding(emb, x[..., pos].long()))
        return torch.cat(pieces, dim=-1)

    def _lookup_embedding(self, emb, idx):
        # Index 0 is the OOV / unseen slot. Instead of its (untrained) row, map
        # unseen categories to the mean of the learned category embeddings.
        out = emb(idx)
        is_oov = idx == 0
        if not is_oov.any():
            # No unseen categories in this batch: skip the mean.
            return out
        oov = emb.weight[1:].mean(dim=0)
        return torch.where(is_oov.unsqueeze(-1), oov, out)

    def _restart_seed(self, random_seed):
        if random_seed is None:
            random_seed = self.random_seed
        torch.manual_seed(random_seed)

    def _get_temporal_exogenous_cols(self, temporal_cols):
        # Categorical features bypass TemporalNorm.
        cat_cols = set(self.hist_cat_exog_list + self.futr_cat_exog_list)
        return list(
            (set(temporal_cols.tolist()) & set(self.hist_exog_list + self.futr_exog_list))
            - cat_cols
        )

    def _set_quantiles(self, quantiles=None):
        if quantiles is None and isinstance(
            self.loss, (losses.IQLoss, losses.HuberIQLoss)
        ):
            self.loss.update_quantile(q=[0.5])
        elif hasattr(self.loss, "update_quantile") and callable(
            self.loss.update_quantile
        ):
            self.loss.update_quantile(q=quantiles)

    def _fit_trainer_kwargs(self, val_size):
        kwargs = self.trainer_kwargs.copy()
        if val_size == 0:
            callbacks = kwargs.get("callbacks") or []
            if isinstance(callbacks, pl.Callback):
                callbacks = [callbacks]
            # Validation is scheduled by steps, so checkpoints are only saved when it
            # runs. Keep it for checkpointing and for callbacks that monitor a metric.
            monitored = any(getattr(cb, "monitor", None) is not None for cb in callbacks)
            if not monitored and not kwargs.get("enable_checkpointing"):
                kwargs.setdefault("limit_val_batches", 0)
        return kwargs

    def _fit_distributed(
        self,
        distributed_config,
        datamodule,
        val_size,
        test_size,
    ):
        assert distributed_config is not None
        from pyspark.ml.torch.distributor import TorchDistributor

        def train_fn(
            model_cls,
            model_params,
            datamodule,
            trainer_kwargs,
            num_tasks,
            num_proc_per_task,
            val_size,
            test_size,
        ):
            import pytorch_lightning as pl

            # we instantiate here to avoid pickling large tensors (weights)
            model = model_cls(**model_params)
            model.val_size = val_size
            model.test_size = test_size
            for arg in ("devices", "num_nodes"):
                trainer_kwargs.pop(arg, None)
            trainer = pl.Trainer(
                strategy="ddp",
                use_distributed_sampler=False,  # to ensure our dataloaders are used as-is
                num_nodes=num_tasks,
                devices=num_proc_per_task,
                **trainer_kwargs,
            )
            trainer.fit(model=model, datamodule=datamodule)
            model.metrics = trainer.callback_metrics
            model.__dict__.pop("_trainer", None)
            return model

        local_mode = distributed_config.num_nodes == 1
        if local_mode:
            num_tasks = 1
            num_proc_per_task = distributed_config.devices
        else:
            num_tasks = distributed_config.num_nodes * distributed_config.devices
            num_proc_per_task = 1  # number of GPUs per task
        num_proc = num_tasks * num_proc_per_task
        accelerator = self.trainer_kwargs.get("accelerator", "auto")
        use_gpu = _is_gpu_accelerator(accelerator)
        # resolve "auto" once on the driver so the workers use the same accelerator
        # (otherwise Lightning resolves it again on each worker, e.g. to MPS)
        trainer_kwargs = self._fit_trainer_kwargs(val_size)
        if accelerator == "auto":
            trainer_kwargs["accelerator"] = "gpu" if use_gpu else "cpu"
        distributor = TorchDistributor(
            num_processes=num_proc,
            local_mode=local_mode,
            use_gpu=use_gpu,
        )
        with _local_rendezvous_addr() if local_mode else nullcontext():
            model = distributor.run(
                train_fn,
                model_cls=type(self),
                model_params=self.hparams,
                datamodule=datamodule,
                trainer_kwargs=trainer_kwargs,
                num_tasks=num_tasks,
                num_proc_per_task=num_proc_per_task,
                val_size=val_size,
                test_size=test_size,
            )
        return model

    def _fit(
        self,
        dataset,
        batch_size,
        valid_batch_size=1024,
        val_size=0,
        test_size=0,
        random_seed=None,
        shuffle_train=True,
        distributed_config=None,
    ):
        self._check_exog(dataset)
        self._restart_seed(random_seed)

        self.val_size = val_size
        self.test_size = test_size
        is_local = isinstance(dataset, BaseTimeSeriesDataset)
        if (
            is_local
            and self.MULTIVARIATE
            and not self.trainer_kwargs.get("use_distributed_sampler")
            and not is_overridden("on_before_batch_transfer", self)
            and not is_overridden("transfer_batch_to_device", self)
        ):
            datamodule_constructor = _MultivariateTimeSeriesDataModule
        elif is_local:
            datamodule_constructor = TimeSeriesDataModule
        else:
            datamodule_constructor = _DistributedTimeSeriesDataModule

        # Explicit dataloader_kwargs override drop_last_loader and shuffle_train.
        dataloader_kwargs = dict(self.dataloader_kwargs or {})
        drop_last = dataloader_kwargs.pop("drop_last", self.drop_last_loader)
        shuffle_train = dataloader_kwargs.pop("shuffle", shuffle_train)
        datamodule = datamodule_constructor(
            dataset=dataset,
            batch_size=batch_size,
            valid_batch_size=valid_batch_size,
            drop_last=drop_last,
            shuffle_train=shuffle_train,
            **dataloader_kwargs,
        )

        if self.val_check_steps > self.max_steps:
            warnings.warn(
                "val_check_steps is greater than max_steps, "
                "setting val_check_steps to max_steps."
            )
        val_check_interval = min(self.val_check_steps, self.max_steps)
        self.trainer_kwargs["val_check_interval"] = int(val_check_interval)
        self.trainer_kwargs["check_val_every_n_epoch"] = None

        # The EarlyStopping callback we add in __init__ accumulates state across fits.
        # Rebuild it from the stored kwargs.
        # We match by identity, so user-supplied EarlyStopping callbacks are left untouched.
        if self._early_stop_cb is not None and self._early_stop_kwargs is not None:
            callbacks = self.trainer_kwargs.get("callbacks") or []
            for i, cb in enumerate(callbacks):
                if cb is self._early_stop_cb:
                    self._early_stop_cb = EarlyStopping(**self._early_stop_kwargs)
                    callbacks[i] = self._early_stop_cb
                    break

        if is_local:
            model = self
            trainer = pl.Trainer(**self._fit_trainer_kwargs(val_size))
            trainer.fit(model, datamodule=datamodule)
            model.metrics = trainer.callback_metrics
            model.__dict__.pop("_trainer", None)
        else:
            model = self._fit_distributed(
                distributed_config,
                datamodule,
                val_size,
                test_size,
            )
        return model

    def on_fit_start(self):
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)
        random.seed(self.random_seed)

    def configure_optimizers(self):
        if self.optimizer:
            optimizer_signature = inspect.signature(self.optimizer)
            optimizer_kwargs = deepcopy(self.optimizer_kwargs)
            if "lr" in optimizer_signature.parameters:
                if "lr" in optimizer_kwargs:
                    warnings.warn(
                        "ignoring learning rate passed in optimizer_kwargs, using the model's learning rate"
                    )
                optimizer_kwargs["lr"] = self.learning_rate
            optimizer = self.optimizer(params=self.parameters(), **optimizer_kwargs)
        else:
            if self.optimizer_kwargs:
                warnings.warn(
                    "ignoring optimizer_kwargs as the optimizer is not specified"
                )
            optimizer = self._default_optimizer()

        lr_scheduler = {"frequency": 1, "interval": "step"}
        if self.lr_scheduler:
            lr_scheduler_signature = inspect.signature(self.lr_scheduler)
            lr_scheduler_kwargs = deepcopy(self.lr_scheduler_kwargs)
            if "optimizer" in lr_scheduler_signature.parameters:
                if "optimizer" in lr_scheduler_kwargs:
                    warnings.warn(
                        "ignoring optimizer passed in lr_scheduler_kwargs, using the model's optimizer"
                    )
                    del lr_scheduler_kwargs["optimizer"]
            lr_scheduler["scheduler"] = self.lr_scheduler(
                optimizer=optimizer, **lr_scheduler_kwargs
            )
        else:
            if self.lr_scheduler_kwargs:
                warnings.warn(
                    "ignoring lr_scheduler_kwargs as the lr_scheduler is not specified"
                )
            lr_scheduler["scheduler"] = torch.optim.lr_scheduler.StepLR(
                optimizer=optimizer, step_size=self.lr_decay_steps, gamma=0.5
            )
        return {"optimizer": optimizer, "lr_scheduler": lr_scheduler}

    def _default_optimizer(self):
        params = list(self.parameters())
        trainer = self._trainer
        # Lightning refuses gradient clipping under mixed precision when the
        # optimizer unscales gradients itself, as fused Adam does.
        clips_under_amp = (
            trainer is not None
            and bool(trainer.gradient_clip_val)
            and "mixed" in str(trainer.precision)
        )
        # torch only validates `fused=True` at the first step, so check the
        # parameters here.
        fusable = all(
            p.is_floating_point() and p.device.type in ("cpu", "cuda", "mps")
            for p in params
        )
        # One fused kernel for all parameters instead of one per tensor.
        fused = fusable and not clips_under_amp
        return torch.optim.Adam(params, lr=self.learning_rate, fused=fused or None)

    def get_test_size(self):
        return self.test_size

    def set_test_size(self, test_size):
        self.test_size = test_size

    def on_validation_epoch_end(self):
        if self.val_size == 0:
            return
        # Each entry is a (weighted_loss_sum, window_count) pair. Summing both
        # gives a window-count-weighted mean across this rank's validation
        # batches; all_gather then combines the ranks.
        stacked = torch.stack(self.validation_step_outputs)
        totals = self.all_gather(stacked.sum(dim=0)).reshape(-1, 2).sum(dim=0)
        loss_sum, count = totals.tolist()
        avg_loss = loss_sum / count
        if not math.isfinite(avg_loss):
            # `ptl/val_loss` is the metric hyperparameter search ranks trials on.
            # A diverged model must rank worst, so report +inf: nan does not
            # order reliably (`nan < x` is always False), which would let a
            # broken trial win the search.
            warnings.warn(
                f"Validation loss is not finite ({avg_loss}), reporting inf instead. "
                "The model likely diverged; check the learning rate, the scaler "
                "and the input data for extreme values."
            )
            avg_loss = float("inf")
        self.log(
            "ptl/val_loss",
            avg_loss,
            batch_size=int(count),
        )
        if self._trainer is None or not self.trainer.sanity_checking:
            self.valid_trajectories.append((self.global_step, avg_loss))
        self.validation_step_outputs.clear()  # free memory (compute `avg_loss` per epoch)

    def serialize(self) -> bytes:
        """Encode the model as safetensors bytes, hparams in the header.

        Separate from `save` so encoding failures cannot destroy an artifact.
        """
        import copy

        _refuse_unsaveable(type(self).__name__)

        # Runtime objects, not model state; callbacks also break predict() after
        # a load. Re-attach via `model.trainer_kwargs[...]`. A bool `logger` is
        # configuration, so it stays.
        hparams = copy.deepcopy(dict(self.hparams))
        hparams.pop("callbacks", None)
        if not isinstance(hparams.get("logger"), bool):
            hparams.pop("logger", None)

        # Only runtime plumbing may be dropped; losing a model argument would
        # reload as a different model.
        encoded, hparam_tensors, unencodable = encode_mapping(
            hparams, droppable=_droppable_hparams(type(self), hparams)
        )
        if unencodable:
            warnings.warn(
                f"Dropping hyperparameters that cannot be saved without pickle: "
                f"{', '.join(sorted(unencodable))}. Set them on the loaded model "
                f"if you need them, e.g. `model.dataloader_kwargs[...] = ...`.",
                UserWarning,
                stacklevel=3,
            )
        payload = dict(self.state_dict())
        for key, tensor in hparam_tensors.items():
            # Clone so a hparam tensor cannot alias a weight and be dropped as a
            # duplicate, leaving its pointer dangling.
            payload[key] = tensor.clone()

        return save_tensors(
            payload,
            {
                "model_class": type(self).__name__,
                "hyper_parameters": json.dumps(encoded),
            },
        )

    def save(self, path):
        """Save the model to `path`, local or any fsspec-supported URL."""
        with fsspec.open(path, "wb") as f:
            f.write(self.serialize())

    @classmethod
    def _upgrade_hparams(cls, hparams):
        """Update hyperparameters saved by an older version before rebuilding."""

    @classmethod
    def load(cls, path, allow_pickle=False, trust_remote=False, **kwargs):
        """Load a model from a checkpoint.

        v2 checkpoints execute no code. Legacy v1 checkpoints are pickle-based:
        ``allow_pickle=True`` **executes arbitrary code contained in the file**,
        ``allow_pickle=False`` uses the restricted unpickler and never falls back.
        The format comes from the file's bytes, never from what it declares.

        Args:
            path (str): Path to the checkpoint, local or any fsspec-supported URL.
            allow_pickle (bool): Permit the unrestricted legacy read. Defaults to
                False; ignored for v2 checkpoints, which never use pickle.
            trust_remote (bool): Permit loading from a non-local path. Defaults to
                False.
            **kwargs: `map_location`, and `loss`, `valid_loss`, `optimizer` or
                `lr_scheduler` to replace what the artifact stored. On the legacy
                path these are passed to `torch.load`, where `weights_only=True`
                forces the restricted read.

        Returns:
            result (BaseModel): The loaded model.
        """
        _refuse_unsaveable(cls.__name__)
        ensure_trusted_path(path, trust_remote)
        with fsspec.open(path, "rb") as f:
            data = f.read()

        overrides = {k: kwargs.pop(k) for k in _LOAD_OVERRIDES if k in kwargs}
        if looks_like_safetensors(data):
            return cls._load_v2(data, path, overrides, kwargs)
        if not _looks_like_pickle(data):
            raise ValueError(
                f"{path} is not a neuralforecast checkpoint: it is neither "
                f"safetensors nor a legacy pickle. The file is corrupt or "
                f"truncated; re-copy it from the source."
            )
        return cls._load_v1(data, path, allow_pickle, overrides, kwargs)

    @classmethod
    def _load_v2(cls, data, path, overrides, kwargs):
        tensors, metadata = load_tensors(data)
        kwargs = dict(kwargs)
        map_location = kwargs.pop("map_location", None)
        if kwargs:
            raise TypeError(
                f"Unexpected keyword arguments for a v2 checkpoint: "
                f"{', '.join(sorted(kwargs))}. Supported: map_location, "
                f"{', '.join(_LOAD_OVERRIDES)}."
            )

        _refuse_unsaveable(metadata.get("model_class") or "")
        _check_model_class(metadata.get("model_class"), cls, path)

        hparam_tensors = {
            key: tensors.pop(key)
            for key in list(tensors)
            if key.startswith(f"{HPARAM_TENSOR_PREFIX}.")
        }
        stored = json.loads(metadata["hyper_parameters"])
        # Decoding an overridden key would raise before the override could land,
        # which is exactly the case overrides exist for.
        for key in overrides:
            stored.pop(key, None)
        hparams = decode_mapping(stored, hparam_tensors)
        dropped = _drop_unrestorable_kwargs(cls, hparams)
        if dropped:
            warnings.warn(_ignoring_runtime_settings(path, dropped), UserWarning, 4)
        cls._upgrade_hparams(hparams)
        hparams.update(overrides)
        with _disable_torch_init():
            model = cls(**hparams)
        try:
            load_state_dict_exact(model, tensors, metadata)
        except RuntimeError as e:
            if not overrides:
                raise
            raise ValueError(
                f"The weights in {path} do not fit the model built with "
                f"{', '.join(sorted(overrides))}. An override has to match what "
                f"the model was trained with; a loss with a different number of "
                f"outputs changes the architecture. ({e})"
            ) from e
        # `load_state_dict` copies into the parameters the model was built with,
        # so moving the tensors would leave the model itself on the CPU.
        return model.to(map_location) if map_location is not None else model

    @classmethod
    def _load_v1(cls, data, path, allow_pickle, overrides, kwargs):
        restricted = not allow_pickle or kwargs.get("weights_only") is True
        if restricted:
            content = _restricted_torch_load(data, path, kwargs)
        else:
            kwargs.setdefault("weights_only", False)
            warnings.warn(
                f"Loading {path} with `weights_only=False`, which deserializes "
                "the checkpoint with pickle and executes any code it contains. "
                "Only load checkpoints from a trusted source. Convert it with "
                f"`python -m neuralforecast.migrate {path}`.",
                UserWarning,
                stacklevel=3,
            )
            content = torch.load(io.BytesIO(data), **kwargs)

        hparams = dict(content["hyper_parameters"])
        dropped = _drop_unrestorable_kwargs(cls, hparams)
        if dropped:
            warnings.warn(_ignoring_runtime_settings(path, dropped), UserWarning, 3)
        cls._upgrade_hparams(hparams)
        hparams.update(overrides)

        with _disable_torch_init():
            model = cls(**hparams)
        if "assign" in inspect.signature(model.load_state_dict).parameters:
            model.load_state_dict(content["state_dict"], strict=True, assign=True)
        else:  # pytorch<2.1
            model.load_state_dict(content["state_dict"], strict=True)
        return model

    def _create_windows(self, batch, step):
        # Keep univariate series/start axes separate until sampling.
        # Parse common data
        window_size = self.input_size + self.h
        temporal_cols = batch["temporal_cols"]
        temporal = batch["temporal"]

        if step == "train":
            if self.val_size + self.test_size > 0:
                cutoff = -self.val_size - self.test_size
                temporal = temporal[:, :, :cutoff]

            # Batches are only padded to their longest series. Without start
            # padding, a shorter series could still start windows inside the
            # zeros up to the dataset's longest series. Only the last
            # input_size - 1 of those zeros can hold a valid window, so restore
            # that much and keep the same windows as with full-width padding.
            if not self.start_padding_enabled and "max_size" in batch:
                extra = min(
                    batch["max_size"] - batch["temporal"].shape[-1],
                    self.input_size - 1,
                )
                if extra > 0:
                    temporal = torch.nn.functional.pad(temporal, (extra, 0))
            temporal = self.padder_train(temporal)

            if temporal.shape[-1] < window_size:
                raise Exception(
                    "Time series is too short for training, consider setting a smaller input size or set start_padding_enabled=True"
                )

            sample_weight_windows = None
            if not self.MULTIVARIATE and "sample_weight" in temporal_cols:
                sw_idx = temporal_cols.get_loc("sample_weight")
                weight_windows = temporal[:, sw_idx].unfold(
                    -1, window_size, self.step_size
                )
                sample_weight_windows = (
                    weight_windows[:, :, self.input_size :].mean(-1).reshape(-1, 1, 1)
                )
                keep = [i for i in range(temporal.shape[1]) if i != sw_idx]
                temporal = temporal[:, keep]
                temporal_cols = temporal_cols.delete(sw_idx)

            windows = temporal.unfold(
                dimension=-1, size=window_size, step=self.step_size
            )

            if self.MULTIVARIATE:
                # [n_series, C, Ws, L + h] -> [Ws, L + h, C, n_series]
                windows = windows.permute(2, 3, 1, 0)
            else:
                # [n_series, C, Ws, L + h] -> [n_series, Ws, L + h, C, 1]
                windows = windows.permute(0, 2, 3, 1).unsqueeze(-1)

            # Extract sample_weight before availability filtering so it is never
            # seen by the model as a feature
            if "sample_weight" in temporal_cols:
                sw_idx = temporal_cols.get_loc("sample_weight")
                # Aggregate mean over outsample horizon steps → [Ws*n_series, 1, 1]
                sample_weight_windows = windows[
                    :, self.input_size :, sw_idx : sw_idx + 1, :
                ].mean(dim=1, keepdim=False)
                keep = [i for i in range(windows.shape[2]) if i != sw_idx]
                windows = windows[:, :, keep, :]
                temporal_cols = temporal_cols.delete(sw_idx)

            # Calculate minimum required available points based on fractions
            min_insample_points = max(
                1, int(self.input_size * self.min_insample_fraction * self.n_series)
            )
            min_outsample_points = max(
                1, int(self.h * self.min_outsample_fraction * self.n_series)
            )

            # Sample based on available conditions
            available_idx = temporal_cols.get_loc("available_mask")
            if not self.MULTIVARIATE:
                mask = windows[:, :, :, available_idx]
                insample_condition = mask[:, :, : self.input_size].sum((2, 3)).reshape(-1)
            else:
                insample_condition = windows[:, : self.input_size, available_idx]
                insample_condition = torch.sum(insample_condition, axis=(1, -1))
            final_condition = insample_condition >= min_insample_points

            if self.h > 0:
                if not self.MULTIVARIATE:
                    outsample_condition = mask[:, :, self.input_size :].sum((2, 3)).reshape(-1)
                else:
                    outsample_condition = windows[:, self.input_size :, available_idx]
                    outsample_condition = torch.sum(outsample_condition, axis=(1, -1))
                final_condition = (outsample_condition >= min_outsample_points) & (
                    insample_condition >= min_insample_points
                )

            # Parse Static data to match windows
            static = batch.get("static", None)
            static_cols = batch.get("static_cols", None)

            # Protection of empty windows
            if final_condition.sum() == 0:
                raise Exception("No windows available for training")

            final_condition = torch.nonzero(final_condition).squeeze(-1)

            return windows, static, static_cols, final_condition, sample_weight_windows, temporal_cols

        elif step in ["predict", "val"]:

            if step == "predict":
                initial_input = temporal.shape[-1] - self.test_size
                if (
                    initial_input <= self.input_size
                ):  # There is not enough data to predict first timestamp
                    temporal = F.pad(
                        temporal,
                        pad=(self.input_size - initial_input, 0),
                        mode="constant",
                        value=0.0,
                    )
                predict_step_size = self.predict_step_size
                cutoff = -self.input_size - self.test_size
                temporal = temporal[:, :, cutoff:]

            elif step == "val":
                predict_step_size = self.step_size
                cutoff = -self.input_size - self.val_size - self.test_size
                if self.test_size > 0:
                    temporal = batch["temporal"][:, :, cutoff : -self.test_size]
                else:
                    temporal = batch["temporal"][:, :, cutoff:]
                if temporal.shape[-1] < window_size:
                    initial_input = temporal.shape[-1] - self.val_size
                    temporal = F.pad(
                        temporal,
                        pad=(self.input_size - initial_input, 0),
                        mode="constant",
                        value=0.0,
                    )

            if (
                (step == "predict")
                and (self.test_size == 0)
                and (len(self.futr_exog_list) == 0)
            ):
                temporal = F.pad(temporal, pad=(0, self.h), mode="constant", value=0.0)

            windows = temporal.unfold(
                dimension=-1, size=window_size, step=predict_step_size
            )

            static = batch.get("static", None)
            static_cols = batch.get("static_cols", None)

            if self.MULTIVARIATE:
                # [n_series, C, Ws, L + h] -> [Ws, L + h, C, n_series]
                windows = windows.permute(2, 3, 1, 0)
            else:
                # [n_series, C, Ws, L + h] -> [n_series, Ws, L + h, C, 1]
                windows = windows.permute(0, 2, 3, 1).unsqueeze(-1)

            n_windows = (
                windows.shape[0] if self.MULTIVARIATE else windows.shape[0] * windows.shape[1]
            )
            final_condition = torch.arange(n_windows, device=windows.device)

            return windows, static, static_cols, final_condition, None, temporal_cols
        else:
            raise ValueError(f"Unknown step {step}")

    def _normalization(self, windows, y_idx):
        if self.scaler.scaler_type == "identity":
            temporal = windows["temporal"]  # [Ws, L + h, C, n_series]
            temporal_cols = windows["temporal_cols"]
            temporal_data_cols = self._get_temporal_exogenous_cols(
                temporal_cols=temporal_cols
            )
            temporal_idxs = get_indexer_raise_missing(temporal_cols, temporal_data_cols)
            temporal_idxs = np.append(y_idx, temporal_idxs)
            shape = [
                temporal.shape[0],
                temporal.shape[1],
                len(temporal_idxs),
                temporal.shape[3],
            ]
            shape[self.scaler.dim] = 1
            # Match identity_statistics: float32 shift/scale regardless of input dtype.
            self.scaler.x_shift = torch.zeros(shape, device=temporal.device)
            self.scaler.x_scale = torch.ones(shape, device=temporal.device)
            return windows

        # windows are already filtered by train/validation/test
        # from the `create_windows_method` nor leakage risk
        temporal = windows["temporal"]  # [Ws, L + h, C, n_series]
        temporal_cols = windows["temporal_cols"].copy()  # [Ws, L + h, C, n_series]

        # To avoid leakage uses only the lags
        temporal_data_cols = self._get_temporal_exogenous_cols(
            temporal_cols=temporal_cols
        )
        temporal_idxs = get_indexer_raise_missing(temporal_cols, temporal_data_cols)
        temporal_idxs = np.append(y_idx, temporal_idxs)
        temporal_data = temporal[:, :, temporal_idxs]
        temporal_mask = temporal[:, :, temporal_cols.get_loc("available_mask")].clone()
        if self.h > 0:
            temporal_mask[:, -self.h :] = 0.0

        # Normalize. self.scaler stores the shift and scale for inverse transform
        temporal_mask = temporal_mask.unsqueeze(
            2
        )  # Add channel dimension for scaler.transform.
        temporal_data = self.scaler.transform(x=temporal_data, mask=temporal_mask)

        # Replace values in windows dict
        temporal[:, :, temporal_idxs] = temporal_data
        windows["temporal"] = temporal

        return windows

    def _inv_normalization(self, y_hat, y_idx):
        if self.scaler.scaler_type == "identity":
            return y_hat

        # Receives window predictions [Ws, h, output, n_series]
        # Broadcasts scale if necessary and inverts normalization
        add_channel_dim = y_hat.ndim > 3
        y_loc, y_scale = self._get_loc_scale(y_idx, add_channel_dim=add_channel_dim)
        if hasattr(self, "explain") and self.explain and y_hat.shape[0] != y_loc.shape[0]:
            # n_repeats is always a multiple of the batch size
            n_repeats = y_hat.shape[0] // y_loc.shape[0]
            y_loc = y_loc.repeat(n_repeats, *([1] * (y_loc.ndim - 1)))
            y_scale = y_scale.repeat(n_repeats, *([1] * (y_scale.ndim - 1)))
        y_hat = self.scaler.inverse_transform(z=y_hat, x_scale=y_scale, x_shift=y_loc)

        return y_hat

    def _shard_multivariate_windows(self, final_condition):
        """Assign each device a disjoint slice of the valid time-windows.

        Multivariate models keep all series in every batch. Striding the
        valid windows by `global_rank` gives data parallelism over the
        window axis, with DDP averaging the per-device gradients.

        Falls back to no sharding when there are fewer valid windows than
        devices, so no rank is left with an empty batch. All ranks observe the
        same batch.
        """
        if not self.MULTIVARIATE or self._trainer is None:
            return final_condition
        world_size = self.trainer.world_size
        if world_size <= 1 or len(final_condition) < world_size:
            return final_condition
        return final_condition[self.global_rank :: world_size]

    def _sample_windows(
        self,
        windows_temporal,
        static,
        static_cols,
        temporal_cols,
        w_idxs,
        final_condition,
        sample_weight=None,
    ):
        w_idxs_final = final_condition[w_idxs]
        if not self.MULTIVARIATE:
            # Flatten series/start indices only after sampling; the full window
            # tensor remains a view of the original temporal data.
            series_idxs = torch.div(
                w_idxs_final, windows_temporal.shape[1], rounding_mode="floor"
            )
            start_idxs = w_idxs_final % windows_temporal.shape[1]
            windows_sample = windows_temporal[series_idxs, start_idxs]
            if static is not None:
                static = static[series_idxs]
        else:
            windows_sample = windows_temporal[w_idxs_final]

        if sample_weight is not None:
            sample_weight = sample_weight[w_idxs_final]

        windows_batch = dict(
            temporal=windows_sample,
            temporal_cols=temporal_cols,
            static=static,
            static_cols=static_cols,
            sample_weight=sample_weight,
        )
        return windows_batch

    def _group_outputs_by_series(self, y_pred, batch_size):
        # Standard distributions keep parameter-major blocks; quantile and
        # mixture losses group each series' outputs together.
        if not isinstance(self.loss, DistributionLoss):
            y_pred = y_pred.reshape(
                batch_size, self.h, self.loss.outputsize_multiplier, self.n_series
            ).transpose(2, 3)
        return y_pred.reshape(batch_size, self.h, -1)

    def _parse_windows(self, batch, windows):
        # windows: [Ws, L + h, C, n_series]

        # Filter insample lags from outsample horizon
        y_idx = batch["y_idx"]
        # Use windows["temporal_cols"] because _create_windows may have removed
        # sample_weight, shifting column indices relative to batch["temporal_cols"]
        mask_idx = windows["temporal_cols"].get_loc("available_mask")

        insample_y = windows["temporal"][:, : self.input_size, y_idx]
        insample_mask = windows["temporal"][:, : self.input_size, mask_idx]

        # Declare additional information
        outsample_y = None
        outsample_mask = None
        hist_exog = None
        futr_exog = None
        stat_exog = None

        if self.h > 0:
            outsample_y = windows["temporal"][:, self.input_size :, y_idx]
            outsample_mask = windows["temporal"][:, self.input_size :, mask_idx]

        # Recurrent models at t predict t+1, so we shift the input (insample_y) by one
        if self.RECURRENT:
            insample_y = torch.cat((insample_y, outsample_y[:, :-1]), dim=1)
            insample_mask = torch.cat((insample_mask, outsample_mask[:, :-1]), dim=1)
            self.maintain_state = False

        if len(self.hist_exog_list):
            hist_exog_idx = get_indexer_raise_missing(
                windows["temporal_cols"], self.hist_exog_list
            )
            if self.RECURRENT:
                hist_exog = windows["temporal"][:, :, hist_exog_idx]
                hist_exog[:, self.input_size :] = 0.0
                hist_exog = hist_exog[:, 1:]
            else:
                hist_exog = windows["temporal"][:, : self.input_size, hist_exog_idx]
            if not self.MULTIVARIATE:
                hist_exog = hist_exog.squeeze(-1)
                hist_exog = self._embed_stream(
                    hist_exog,
                    self.hist_exog_list,
                    self.hist_cat_exog_list,
                    self.hist_cat_embeddings,
                )
            else:
                # _embed_stream works on the last axis, so transpose the feature
                # axis to last, embed, then transpose back: [Ws, L, C, N] ->
                # [Ws, L, C', N]. The swapaxes below then gives [Ws, C', L, N].
                hist_exog = self._embed_stream(
                    hist_exog.transpose(-1, -2),
                    self.hist_exog_list,
                    self.hist_cat_exog_list,
                    self.hist_cat_embeddings,
                ).transpose(-1, -2)
                hist_exog = hist_exog.swapaxes(1, 2)

        if len(self.futr_exog_list):
            futr_exog_idx = get_indexer_raise_missing(
                windows["temporal_cols"], self.futr_exog_list
            )
            futr_exog = windows["temporal"][:, :, futr_exog_idx]
            if self.RECURRENT:
                futr_exog = futr_exog[:, 1:]
            if not self.MULTIVARIATE:
                futr_exog = futr_exog.squeeze(-1)
                futr_exog = self._embed_stream(
                    futr_exog,
                    self.futr_exog_list,
                    self.futr_cat_exog_list,
                    self.futr_cat_embeddings,
                )
            else:
                # Embed on the feature axis (see hist branch above):
                # [Ws, L + h, C, N] -> [Ws, L + h, C', N]; the swapaxes below
                # then gives [Ws, C', L + h, N].
                futr_exog = self._embed_stream(
                    futr_exog.transpose(-1, -2),
                    self.futr_exog_list,
                    self.futr_cat_exog_list,
                    self.futr_cat_embeddings,
                ).transpose(-1, -2)
                futr_exog = futr_exog.swapaxes(1, 2)

        if len(self.stat_exog_list):
            static_idx = get_indexer_raise_missing(
                windows["static_cols"], self.stat_exog_list
            )
            stat_exog = windows["static"][:, static_idx]
            stat_exog = self._embed_stream(
                stat_exog,
                self.stat_exog_list,
                self.stat_cat_exog_list,
                self.stat_cat_embeddings,
            )

        # TODO: think a better way of removing insample_y features
        if self.exclude_insample_y:
            insample_y = insample_y * 0

        return (
            insample_y,
            insample_mask,
            outsample_y,
            outsample_mask,
            hist_exog,
            futr_exog,
            stat_exog,
        )

    def _get_loc_scale(self, y_idx, add_channel_dim=False):
        # [B, L, C, n_series] -> [B, L, n_series]
        y_scale = self.scaler.x_scale[:, :, y_idx]
        y_loc = self.scaler.x_shift[:, :, y_idx]

        # [B, L, n_series] -> [B, L, n_series, 1]
        if add_channel_dim:
            y_scale = y_scale.unsqueeze(-1)
            y_loc = y_loc.unsqueeze(-1)

        return y_loc, y_scale

    def _keep_window_stats(self, loc, scale):
        """Keep a model's window statistics for distribution heads.

        Called by models that normalize their own input windows. Distribution
        heads emit parameters, not target values, so instead of applying the
        inverse normalization to every output channel, the statistics are kept
        for the loss's parameter-specific links (see `_distribution_args`).
        Learned RevIN affine parameters still transform the inputs; they do not
        transform logits, degrees of freedom or dispersion parameters.

        Returns:
            bool: Whether the model should apply its inverse normalization.
        """
        if self.loss.is_distribution_output:
            self._distribution_output_scale = (loc, scale)
            return False
        return True

    def _distribution_args(self, output, y_idx):
        loc, scale = self._get_loc_scale(y_idx)
        window_loc, window_scale = self._distribution_output_scale
        if window_loc is not None:
            # The window statistics are in the scaler's coordinates. Map them back
            # with its inverse, z -> loc + scale * z, except for minmax1, whose
            # inverse is x_min + x_range * (z + 1) / 2.
            if self.scaler.scaler_type == "minmax1":
                scale = scale / 2
                loc = loc + scale
            loc = loc + scale * window_loc
            scale = scale * window_scale
        return self.loss.scale_decouple(output=output, loc=loc, scale=scale)

    def _compute_valid_loss(
        self, insample_y, outsample_y, output, outsample_mask, y_idx
    ):
        output_from_scaled_distribution = False
        
        if self.loss.is_distribution_output:
            distr_args = self._distribution_args(output, y_idx)
            if isinstance(
                self.valid_loss, (losses.sCRPS, losses.MQLoss, losses.HuberMQLoss)
            ):
                _, _, quants = self.loss.sample(distr_args=distr_args)
                output = quants
                output_from_scaled_distribution = True
            elif isinstance(self.valid_loss, losses.BasePointLoss):
                distr = self.loss.get_distribution(distr_args=distr_args)
                output = distr.mean
                output_from_scaled_distribution = True

        # Validation loss evaluation
        if self.valid_loss.is_distribution_output:
            valid_loss = self.valid_loss(
                y=outsample_y, distr_args=distr_args, mask=outsample_mask
            )
        else:
            if not output_from_scaled_distribution:
                output = self._inv_normalization(y_hat=output, y_idx=y_idx)
            # Inverse normalize insample_y to match the scale of outsample_y and output
            insample_y = self._inv_normalization(y_hat=insample_y, y_idx=y_idx)
            valid_loss = self.valid_loss(
                y=outsample_y, y_hat=output, y_insample=insample_y, mask=outsample_mask
            )
        return valid_loss

    def _validate_step_recurrent_batch(
        self, insample_y, insample_mask, futr_exog, hist_exog, stat_exog, y_idx
    ):
        # Remember state in network and set horizon to 1
        self.rnn_state = None
        self.maintain_state = True
        self.h = 1

        # Initialize results array
        n_outputs = self.loss.outputsize_multiplier
        y_hat = torch.zeros(
            (insample_y.shape[0], self.horizon_backup, self.n_series * n_outputs),
            device=insample_y.device,
            dtype=insample_y.dtype,
        )

        # First step prediction
        tau = 0

        # Set exogenous
        hist_exog_current = None
        if self.hist_exog_size > 0:
            hist_exog_current = hist_exog[:, : self.input_size + tau]

        futr_exog_current = None
        if self.futr_exog_size > 0:
            futr_exog_current = futr_exog[:, : self.input_size + tau]

        # First forecast step
        y_hat[:, tau], insample_y = self._validate_step_recurrent_single(
            insample_y=insample_y[:, : self.input_size + tau],
            insample_mask=insample_mask[:, : self.input_size + tau],
            hist_exog=hist_exog_current,
            futr_exog=futr_exog_current,
            stat_exog=stat_exog,
            y_idx=y_idx,
        )

        # Horizon prediction recursively
        for tau in range(1, self.horizon_backup):
            # Set exogenous
            if self.hist_exog_size > 0:
                hist_exog_current = hist_exog[:, self.input_size + tau - 1].unsqueeze(1)

            if self.futr_exog_size > 0:
                futr_exog_current = futr_exog[:, self.input_size + tau - 1].unsqueeze(1)

            y_hat[:, tau], insample_y = self._validate_step_recurrent_single(
                insample_y=insample_y,
                insample_mask=None,
                hist_exog=hist_exog_current,
                futr_exog=futr_exog_current,
                stat_exog=stat_exog,
                y_idx=y_idx,
            )

        # Reset state and horizon
        self.maintain_state = False
        self.rnn_state = None
        self.h = self.horizon_backup

        return y_hat

    def _validate_step_recurrent_single(
        self, insample_y, insample_mask, hist_exog, futr_exog, stat_exog, y_idx
    ):
        # Input sequence
        windows_batch = dict(
            insample_y=insample_y,  # [Ws, L, n_series]
            insample_mask=insample_mask,  # [Ws, L, n_series]
            futr_exog=futr_exog,  # univariate: [Ws, L, F]; multivariate: [Ws, F, L, n_series]
            hist_exog=hist_exog,  # univariate: [Ws, L, X]; multivariate: [Ws, X, L, n_series]
            stat_exog=stat_exog,
        )  # univariate: [Ws, S]; multivariate: [n_series, S]

        # Model Predictions
        output_batch_unmapped = self(windows_batch)
        output_batch = self.loss.domain_map(output_batch_unmapped)

        # Inverse normalization and sampling
        if self.loss.is_distribution_output:
            # Sample distribution
            y_loc, y_scale = self._get_loc_scale(y_idx)
            distr_args = self._distribution_args(output_batch, y_idx)
            # When validating, the output is the mean of the distribution which is an attribute
            distr = self.loss.get_distribution(distr_args=distr_args)

            # Scale back to feed back as input
            insample_y = self.scaler.scaler(distr.mean, y_loc, y_scale)
        else:
            # Todo: for now, we assume that in case of a BasePointLoss with ndim==4, the last dimension
            # contains a set of predictions for the target (e.g. MQLoss multiple quantiles), for which we use the
            # mean as feedback signal for the recurrent predictions. A more precise way is to increase the
            # insample input size of the recurrent network by the number of outputs so that each output
            # can be fed back to a specific input channel.
            if output_batch.ndim == 4:
                output_batch = output_batch.mean(dim=-1)

            insample_y = output_batch

        # Remove horizon dim: [B, 1, N * n_outputs] -> [B, N * n_outputs]
        y_hat = output_batch_unmapped.squeeze(1)
        return y_hat, insample_y

    def _predict_step_recurrent_batch(
        self, insample_y, insample_mask, futr_exog, hist_exog, stat_exog, y_idx
    ):
        # Remember state in network and set horizon to 1
        self.rnn_state = None
        self.maintain_state = True
        self.h = 1

        # Initialize results array
        n_outputs = len(self.loss.output_names)
        y_hat = torch.zeros(
            (insample_y.shape[0], self.predict_horizon, self.n_series, n_outputs),
            device=insample_y.device,
            dtype=insample_y.dtype,
        )

        # First step prediction
        tau = 0

        # Set exogenous
        hist_exog_current = None
        if self.hist_exog_size > 0:
            hist_exog_current = hist_exog[:, : self.input_size + tau]

        futr_exog_current = None
        if self.futr_exog_size > 0:
            futr_exog_current = futr_exog[:, : self.input_size + tau]

        # First forecast step
        y_hat[:, tau], insample_y = self._predict_step_recurrent_single(
            insample_y=insample_y[:, : self.input_size + tau],
            insample_mask=insample_mask[:, : self.input_size + tau],
            hist_exog=hist_exog_current,
            futr_exog=futr_exog_current,
            stat_exog=stat_exog,
            y_idx=y_idx,
        )

        # Horizon prediction recursively
        for tau in range(1, self.predict_horizon):
            # Set exogenous
            if self.hist_exog_size > 0:
                hist_exog_current = hist_exog[:, self.input_size + tau - 1].unsqueeze(1)

            if self.futr_exog_size > 0:
                futr_exog_current = futr_exog[:, self.input_size + tau - 1].unsqueeze(1)

            y_hat[:, tau], insample_y = self._predict_step_recurrent_single(
                insample_y=insample_y,
                insample_mask=None,
                hist_exog=hist_exog_current,
                futr_exog=futr_exog_current,
                stat_exog=stat_exog,
                y_idx=y_idx,
            )

        # Reset state and horizon
        self.maintain_state = False
        self.rnn_state = None
        self.h = self.predict_horizon

        # Squeeze for univariate case
        if not self.MULTIVARIATE:
            y_hat = y_hat.squeeze(2)

        return y_hat

    def _predict_step_recurrent_single(
        self, insample_y, insample_mask, hist_exog, futr_exog, stat_exog, y_idx
    ):
        # Input sequence
        windows_batch = dict(
            insample_y=insample_y,  # [Ws, L, n_series]
            insample_mask=insample_mask,  # [Ws, L, n_series]
            futr_exog=futr_exog,  # univariate: [Ws, L, F]; multivariate: [Ws, F, L, n_series]
            hist_exog=hist_exog,  # univariate: [Ws, L, X]; multivariate: [Ws, X, L, n_series]
            stat_exog=stat_exog,
        )  # univariate: [Ws, S]; multivariate: [n_series, S]

        # Model Predictions
        output_batch_unmapped = self(windows_batch)
        output_batch = self.loss.domain_map(output_batch_unmapped)

        # Inverse normalization and sampling
        if self.loss.is_distribution_output:
            # Sample distribution
            y_loc, y_scale = self._get_loc_scale(y_idx)
            distr_args = self._distribution_args(output_batch, y_idx)
            # When predicting, we need to sample to get the quantiles. The mean is an attribute.
            _, _, quants = self.loss.sample(
                distr_args=distr_args, num_samples=self.n_samples
            )
            mean = self.loss.distr_mean

            # Scale back to feed back as input
            insample_y = self.scaler.scaler(mean, y_loc, y_scale)

            # Save predictions
            y_hat = torch.concat((mean.unsqueeze(-1), quants), axis=-1)

            if self.loss.return_params:
                distr_args = torch.stack(distr_args, dim=-1)
                if distr_args.ndim > 4:
                    distr_args = distr_args.flatten(-2, -1)
                y_hat = torch.concat((y_hat, distr_args), axis=-1)
        else:
            # Todo: for now, we assume that in case of a BasePointLoss with ndim==4, the last dimension
            # contains a set of predictions for the target (e.g. MQLoss multiple quantiles), for which we use the
            # mean as feedback signal for the recurrent predictions. A more precise way is to increase the
            # insample input size of the recurrent network by the number of outputs so that each output
            # can be fed back to a specific input channel.
            insample_y = output_batch
            if output_batch.ndim == 4:
                insample_y = output_batch.mean(dim=-1)

            y_hat = self._inv_normalization(y_hat=output_batch, y_idx=y_idx)
            if y_hat.ndim == 3:
                y_hat = y_hat.unsqueeze(-1)

        # Remove horizon dim: [B, 1, N, n_outputs] -> [B, N, n_outputs]
        y_hat = y_hat.squeeze(1)
        return y_hat, insample_y

    def _predict_step_direct_batch(
        self, insample_y, insample_mask, hist_exog, futr_exog, stat_exog, y_idx
    ):
        windows_batch = dict(
            insample_y=insample_y,
            insample_mask=insample_mask,
            futr_exog=futr_exog,
            hist_exog=hist_exog,
            stat_exog=stat_exog,
        )

        # Model Predictions
        output_batch = self(windows_batch)
        output_batch = self.loss.domain_map(output_batch)

        # Inverse normalization and sampling
        if self.loss.is_distribution_output:
            # Always compute distribution args (needed for both explain and normal mode)
            distr_args = self._distribution_args(output_batch, y_idx)
            # Normal mode: full distribution processing with sampling
            _, sample_mean, quants = self.loss.sample(distr_args=distr_args)
            y_hat = torch.concat((sample_mean, quants), axis=-1)
            
            if self.loss.return_params:
                distr_args = torch.stack(distr_args, dim=-1)
                if distr_args.ndim > 4:
                    distr_args = distr_args.flatten(-2, -1)
                y_hat = torch.concat((y_hat, distr_args), axis=-1)
        else:
            y_hat = self._inv_normalization(y_hat=output_batch, y_idx=y_idx)

        return y_hat

    def _predict_step_recurrent(self, batch, batch_idx):
        self.input_size = self.inference_input_size
        windows_temporal, static, static_cols, final_condition, _, temporal_cols = self._create_windows(
            batch, step="predict"
        )
        n_windows = len(final_condition)
        y_idx = batch["y_idx"]

        # Number of windows in batch
        windows_batch_size = self.inference_windows_batch_size
        if windows_batch_size < 0:
            windows_batch_size = n_windows
        n_batches = int(np.ceil(n_windows / windows_batch_size))
        y_hats = []

        explain_state = hasattr(self, "explain") and self.explain
        if explain_state:
            insample_explanations = []
            futr_exog_explanations = []
            hist_exog_explanations = []
            stat_exog_explanations = []
            baseline_predictions = []

        for i in range(n_batches):
            # Create and normalize windows [Ws, L+H, C]
            w_idxs = torch.arange(
                i * windows_batch_size, min((i + 1) * windows_batch_size, n_windows), device=windows_temporal.device
            )
            windows = self._sample_windows(
                windows_temporal=windows_temporal,
                static=static,
                static_cols=static_cols,
                temporal_cols=temporal_cols,
                w_idxs=w_idxs,
                final_condition=final_condition,
            )
            windows = self._normalization(windows=windows, y_idx=y_idx)

            # Parse windows
            insample_y, insample_mask, _, _, hist_exog, futr_exog, stat_exog = (
                self._parse_windows(batch, windows)
            )

            y_hat = self._predict_step_recurrent_batch(
                insample_y=insample_y,
                insample_mask=insample_mask,
                futr_exog=futr_exog,
                hist_exog=hist_exog,
                stat_exog=stat_exog,
                y_idx=y_idx,
            )

            if explain_state:
                (
                    insample_explanation,
                    futr_exog_explanation,
                    hist_exog_explanation,
                    stat_exog_explanation,
                    baseline_prediction,
                ) = self._explain_batch(
                    insample_y=insample_y,
                    insample_mask=insample_mask,
                    futr_exog=futr_exog,
                    hist_exog=hist_exog,
                    stat_exog=stat_exog,
                    y_idx=y_idx,
                    y_hat_shape=y_hat.shape,
                )
                insample_explanations.append(insample_explanation)
                if futr_exog_explanation is not None:
                    futr_exog_explanations.append(futr_exog_explanation)
                if hist_exog_explanation is not None:
                    hist_exog_explanations.append(hist_exog_explanation)
                if stat_exog_explanation is not None:
                    stat_exog_explanations.append(stat_exog_explanation)
                baseline_predictions.append(baseline_prediction)

            y_hats.append(y_hat)
        y_hat = torch.cat(y_hats, dim=0)
        self.input_size = self.input_size_backup

        if explain_state:
            insample_explanations = torch.cat(insample_explanations, dim=0)
            if futr_exog_explanations:
                futr_exog_explanations = torch.cat(futr_exog_explanations, dim=0)
            if hist_exog_explanations:
                hist_exog_explanations = torch.cat(hist_exog_explanations, dim=0)
            if stat_exog_explanations:
                stat_exog_explanations = torch.cat(stat_exog_explanations, dim=0)
            if baseline_predictions and baseline_predictions[0] is not None:
                baseline_predictions = torch.cat(baseline_predictions, dim=0)
            else:
                baseline_predictions = None
            return (
                y_hat,
                insample_explanations,
                futr_exog_explanations,
                hist_exog_explanations,
                stat_exog_explanations,
                baseline_predictions,
            )        
        else:
            return y_hat
        
    def _compute_explanations_for_step(
        self,
        batch,
        temporal_cols,
        y_idx,
        recursive_step=0,
        y_hat_shape=None,
    ):
        """Compute explanations for a single prediction step."""
        # Create windows and normalize for explanations
        windows_temporal, static, static_cols, final_condition, _, temporal_cols = self._create_windows(
            batch, step="predict"
        )
        n_windows = len(final_condition)

        # Process windows in batches
        windows_batch_size = self.inference_windows_batch_size
        if windows_batch_size < 0:
            windows_batch_size = n_windows
        n_batches = int(np.ceil(n_windows / windows_batch_size))

        step_insample_explanations = []
        step_futr_exog_explanations = []
        step_hist_exog_explanations = []
        step_stat_exog_explanations = []
        step_baseline_predictions = []

        for j in range(n_batches):
            w_idxs = torch.arange(
                j * windows_batch_size, min((j + 1) * windows_batch_size, n_windows), device=windows_temporal.device
            )
            windows = self._sample_windows(
                windows_temporal=windows_temporal,
                static=static,
                static_cols=static_cols,
                temporal_cols=temporal_cols,
                w_idxs=w_idxs,
                final_condition=final_condition,
            )
            windows = self._normalization(windows=windows, y_idx=y_idx)

            # Parse windows
            insample_y, insample_mask, _, _, hist_exog, futr_exog, stat_exog = (
                self._parse_windows(batch, windows)
            )

            # Compute explanations
            (
                insample_explanation,
                futr_exog_explanation,
                hist_exog_explanation,
                stat_exog_explanation,
                baseline_prediction,
            ) = self._explain_batch(
                insample_y=insample_y,
                insample_mask=insample_mask,
                futr_exog=futr_exog,
                hist_exog=hist_exog,
                stat_exog=stat_exog,
                y_idx=y_idx,
                y_hat_shape=y_hat_shape,
                recursive_step=recursive_step,
            )

            if insample_explanation is not None:
                step_insample_explanations.append(insample_explanation)
                if futr_exog_explanation is not None:
                    step_futr_exog_explanations.append(futr_exog_explanation)
                if hist_exog_explanation is not None:
                    step_hist_exog_explanations.append(hist_exog_explanation)
                if stat_exog_explanation is not None:
                    step_stat_exog_explanations.append(stat_exog_explanation)
                if baseline_prediction is not None:
                    step_baseline_predictions.append(baseline_prediction)

        # Concatenate window batches
        insample = torch.cat(step_insample_explanations, dim=0) if step_insample_explanations else None
        futr_exog = torch.cat(step_futr_exog_explanations, dim=0) if step_futr_exog_explanations else None
        hist_exog = torch.cat(step_hist_exog_explanations, dim=0) if step_hist_exog_explanations else None
        stat_exog = torch.cat(step_stat_exog_explanations, dim=0) if step_stat_exog_explanations else None
        baseline = torch.cat(step_baseline_predictions, dim=0) if step_baseline_predictions else None

        return insample, futr_exog, hist_exog, stat_exog, baseline, y_hat_shape

    def _predict_step_direct(self, batch, batch_idx, recursive=False):
        temporal_cols = batch["temporal_cols"]
        explain_state = hasattr(self, "explain") and self.explain
        if recursive:
            # We need to predict recursively, so we use the median quantile if it exists to feed back as insample_y
            median_idx = self._maybe_get_quantile_idx(quantile=0.5)
            y_idx = batch["y_idx"]
            y_hats = []
            total_test_size = self.test_size
            futr_temporal = batch["temporal"][:, :, -total_test_size + self.h :]
            batch["temporal"] = batch["temporal"][:, :, : -total_test_size + self.h]
            self.test_size = self.h
            
            # Initialize explanation storage if explaining
            if explain_state:
                all_insample_explanations = []
                all_futr_exog_explanations = []
                all_hist_exog_explanations = []
                all_stat_exog_explanations = []
                all_baseline_predictions = []
            
            for i in range(self.n_predicts):
                # Temporarily disable explanations for the recursive call
                if explain_state:
                    self.explain = False
                
                # Make predictions for this step
                y_hat = self._predict_step_direct(batch, batch_idx, recursive=False)
                
                # Restore explanation state
                if explain_state:
                    self.explain = True
                
                y_hats.append(y_hat)
                
                # Generate explanations
                if explain_state:
                    (insample, futr_exog, hist_exog, stat_exog, baseline, _) = \
                        self._compute_explanations_for_step(
                            batch=batch,
                            temporal_cols=temporal_cols,
                            y_idx=y_idx,
                            recursive_step=i,
                            y_hat_shape=y_hat.shape,
                        )
                    if insample is not None:
                        all_insample_explanations.append(insample)
                        if futr_exog is not None:
                            all_futr_exog_explanations.append(futr_exog)
                        if hist_exog is not None:
                            all_hist_exog_explanations.append(hist_exog)
                        if stat_exog is not None:
                            all_stat_exog_explanations.append(stat_exog)
                        if baseline is not None:
                            all_baseline_predictions.append(baseline)
                
                # Update temporal with predictions for next iteration
                if i < self.n_predicts - 1:
                    y_hat_median = y_hat
                    if median_idx is not None:
                        y_hat_median = y_hat[..., median_idx]
                    
                    # Update temporal of the batch with predictions
                    temporal = batch["temporal"]
                    if self.MULTIVARIATE:
                        y_hat_median = y_hat_median.swapaxes(0, 2)
                        y_hat_median = y_hat_median.swapaxes(1, 2)
                        y_hat_median = y_hat_median.squeeze(1)
                    else:
                        y_hat_median = y_hat_median.squeeze(-1)

                    temporal[:, y_idx, -self.h :] = y_hat_median

                    # Concatenate next futr_temporal
                    idx = i * self.h
                    next_futr_temporal = futr_temporal[:, :, idx : idx + self.h]
                    temporal = torch.cat((temporal, next_futr_temporal), dim=-1)

                    # Update batch
                    batch["temporal"] = temporal

            y_hat = torch.cat(y_hats, dim=1)
            self.test_size = total_test_size
            
            # Return with concatenated explanations if explaining
            if explain_state:
                # Concatenate explanations across all recursive steps
                insample_explanations = torch.cat(all_insample_explanations, dim=1) if all_insample_explanations else None
                futr_exog_explanations = torch.cat(all_futr_exog_explanations, dim=1) if all_futr_exog_explanations else None
                hist_exog_explanations = torch.cat(all_hist_exog_explanations, dim=1) if all_hist_exog_explanations else None
                stat_exog_explanations = torch.cat(all_stat_exog_explanations, dim=1) if all_stat_exog_explanations else None
                baseline_predictions = torch.cat(all_baseline_predictions, dim=1) if all_baseline_predictions else None
                return (
                    y_hat,
                    insample_explanations,
                    futr_exog_explanations,
                    hist_exog_explanations,
                    stat_exog_explanations,
                    baseline_predictions,
                )
            else:
                return y_hat
        
        else:
            # Non-recursive case remains unchanged
            windows_temporal, static, static_cols, final_condition, _, temporal_cols = self._create_windows(
                batch,
                step="predict",
            )
            n_windows = len(final_condition)
            y_idx = batch["y_idx"]

            # Number of windows in batch
            windows_batch_size = self.inference_windows_batch_size
            if windows_batch_size < 0:
                windows_batch_size = n_windows
            n_batches = int(np.ceil(n_windows / windows_batch_size))
            y_hats = []

            if explain_state:
                insample_explanations = []
                futr_exog_explanations = []
                hist_exog_explanations = []
                stat_exog_explanations = []
                baseline_predictions = []

            for i in range(n_batches):
                # Create and normalize windows [Ws, L+H, C]
                w_idxs = torch.arange(
                    i * windows_batch_size, min((i + 1) * windows_batch_size, n_windows), device=windows_temporal.device
                )
                windows = self._sample_windows(
                    windows_temporal=windows_temporal,
                    static=static,
                    static_cols=static_cols,
                    temporal_cols=temporal_cols,
                    w_idxs=w_idxs,
                    final_condition=final_condition,
                )
                windows = self._normalization(windows=windows, y_idx=y_idx)

                # Parse windows
                insample_y, insample_mask, _, _, hist_exog, futr_exog, stat_exog = (
                    self._parse_windows(batch, windows)
                )

                y_hat = self._predict_step_direct_batch(
                    insample_y=insample_y,
                    insample_mask=insample_mask,
                    futr_exog=futr_exog,
                    hist_exog=hist_exog,
                    stat_exog=stat_exog,
                    y_idx=y_idx,
                )

                if explain_state:
                    (
                        insample_explanation,
                        futr_exog_explanation,
                        hist_exog_explanation,
                        stat_exog_explanation,
                        baseline_prediction,
                    ) = self._explain_batch(
                        insample_y=insample_y,
                        insample_mask=insample_mask,
                        futr_exog=futr_exog,
                        hist_exog=hist_exog,
                        stat_exog=stat_exog,
                        y_idx=y_idx,
                        y_hat_shape=y_hat.shape,
                        recursive_step=0,  # Non-recursive is always step 0
                    )
                    insample_explanations.append(insample_explanation)
                    if futr_exog_explanation is not None:
                        futr_exog_explanations.append(futr_exog_explanation)
                    if hist_exog_explanation is not None:
                        hist_exog_explanations.append(hist_exog_explanation)
                    if stat_exog_explanation is not None:
                        stat_exog_explanations.append(stat_exog_explanation)
                    baseline_predictions.append(baseline_prediction)

                y_hats.append(y_hat)

            y_hat = torch.cat(y_hats, dim=0)
            
            if explain_state:
                insample_explanations = torch.cat(insample_explanations, dim=0)
                futr_exog_explanations = (
                    torch.cat(futr_exog_explanations, dim=0)
                    if futr_exog_explanations else None
                )
                hist_exog_explanations = (
                    torch.cat(hist_exog_explanations, dim=0)
                    if hist_exog_explanations else None
                )
                stat_exog_explanations = (
                    torch.cat(stat_exog_explanations, dim=0)
                    if stat_exog_explanations else None
                )
                if baseline_predictions and baseline_predictions[0] is not None:
                    baseline_predictions = torch.cat(baseline_predictions, dim=0)
                else:
                    baseline_predictions = None
                return (
                    y_hat,
                    insample_explanations,
                    futr_exog_explanations,
                    hist_exog_explanations,
                    stat_exog_explanations,
                    baseline_predictions,
                )

        return y_hat

    def _maybe_get_quantile_idx(self, quantile: float) -> Union[int, None]:
        if isinstance(self.loss, DISTRIBUTION_LOSSES + MULTIQUANTILE_LOSSES):
            try:
                idx_quantile = (self.loss.quantiles == quantile).nonzero().item()
                offset = 1 if isinstance(self.loss, DISTRIBUTION_LOSSES) else 0
                return idx_quantile + offset
            except:
                raise ValueError("Model was not trained with a median quantile.")
        return None

    def training_step(self, batch, batch_idx):
        # Set horizon to h_train in case of recurrent model to speed up training
        if self.RECURRENT:
            self.h = self.h_train

        # windows: [Ws, L + h, C, n_series] or [Ws, L + h, C]
        y_idx = batch["y_idx"]

        windows_temporal, static, static_cols, final_condition, sample_weight_windows, temporal_cols = (
            self._create_windows(batch, step="train")
        )
        final_condition = self._shard_multivariate_windows(final_condition)
        n_windows = len(final_condition)
        if self.windows_batch_size is not None:
            if n_windows < self.windows_batch_size:
                w_idxs = torch.randint(
                    0,
                    n_windows,
                    size=(self.windows_batch_size,),
                    device=windows_temporal.device,
                )
            else:
                w_idxs = torch.randperm(n_windows, device=windows_temporal.device)[
                    : self.windows_batch_size
                ]
        else:
            w_idxs = torch.arange(n_windows, device=windows_temporal.device)
        windows = self._sample_windows(
            windows_temporal=windows_temporal,
            static=static,
            static_cols=static_cols,
            temporal_cols=temporal_cols,
            w_idxs=w_idxs,
            final_condition=final_condition,
            sample_weight=sample_weight_windows,
        )
        original_outsample_y = torch.clone(
            windows["temporal"][:, self.input_size :, y_idx]
        )
        windows = self._normalization(windows=windows, y_idx=y_idx)

        # Parse windows
        (
            insample_y,
            insample_mask,
            outsample_y,
            outsample_mask,
            hist_exog,
            futr_exog,
            stat_exog,
        ) = self._parse_windows(batch, windows)

        # Scale outsample_mask by per-window sample_weight so that high-weight
        # windows contribute more to the loss via _weighted_mean
        sample_weight = windows.get("sample_weight", None)
        if sample_weight is not None:
            # outsample_mask: [Ws, h, 1], sample_weight: [Ws, 1, 1] → broadcasts
            outsample_mask = outsample_mask * sample_weight

        windows_batch = dict(
            insample_y=insample_y,  # [Ws, L, n_series]
            insample_mask=insample_mask,  # [Ws, L, n_series]
            futr_exog=futr_exog,  # univariate: [Ws, L, F]; multivariate: [Ws, F, L, n_series]
            hist_exog=hist_exog,  # univariate: [Ws, L, X]; multivariate: [Ws, X, L, n_series]
            stat_exog=stat_exog,
        )  # univariate: [Ws, S]; multivariate: [n_series, S]

        # Model Predictions
        output = self(windows_batch)
        output = self.loss.domain_map(output)

        if self.loss.is_distribution_output:
            outsample_y = original_outsample_y
            distr_args = self._distribution_args(output, y_idx)
            loss = self.loss(y=outsample_y, distr_args=distr_args, mask=outsample_mask)
        else:
            loss = self.loss(
                y=outsample_y, y_hat=output, y_insample=insample_y, mask=outsample_mask
            )

        if torch.isnan(loss):
            print("Model Parameters", self.hparams)
            print("insample_y", torch.isnan(insample_y).sum())
            print("outsample_y", torch.isnan(outsample_y).sum())
            raise Exception("Loss is NaN, training stopped.")

        if torch.isinf(loss):
            # Under mixed precision an overflowed loss is
            # expected and GradScaler recovers by skipping the step. Without it
            # the parameters turn to NaN and the check above stops training.
            warnings.warn(
                f"Training loss is infinite ({loss.item()}). The model is "
                "diverging; check the learning rate, the scaler and the input "
                "data for extreme values."
            )

        train_loss_log = loss.detach().item()
        self.log(
            "train_loss",
            train_loss_log,
            batch_size=outsample_y.size(0),
            prog_bar=True,
            on_epoch=True,
        )
        self.train_trajectories.append((self.global_step, train_loss_log))

        self.h = self.horizon_backup

        return loss

    def validation_step(self, batch, batch_idx):
        if self.val_size == 0:
            return np.nan

        windows_temporal, static, static_cols, final_condition, sample_weight_windows, temporal_cols = (
            self._create_windows(batch, step="val")
        )
        final_condition = self._shard_multivariate_windows(final_condition)
        n_windows = len(final_condition)
        y_idx = batch["y_idx"]

        # Number of windows in batch
        windows_batch_size = self.inference_windows_batch_size
        if windows_batch_size < 0:
            windows_batch_size = n_windows
        n_batches = int(np.ceil(n_windows / windows_batch_size))

        valid_losses = []
        batch_sizes = []
        for i in range(n_batches):
            # Create and normalize windows [Ws, L + h, C, n_series]
            w_idxs = torch.arange(
                i * windows_batch_size, min((i + 1) * windows_batch_size, n_windows), device=windows_temporal.device
            )
            windows = self._sample_windows(
                windows_temporal,
                static,
                static_cols,
                temporal_cols,
                w_idxs=w_idxs,
                final_condition=final_condition,
                sample_weight=sample_weight_windows,
            )
            original_outsample_y = torch.clone(
                windows["temporal"][:, self.input_size :, y_idx]
            )

            windows = self._normalization(windows=windows, y_idx=y_idx)

            # Parse windows
            (
                insample_y,
                insample_mask,
                _,
                outsample_mask,
                hist_exog,
                futr_exog,
                stat_exog,
            ) = self._parse_windows(batch, windows)

            sample_weight = windows.get("sample_weight", None)
            if sample_weight is not None:
                outsample_mask = outsample_mask * sample_weight

            if self.RECURRENT:
                output_batch = self._validate_step_recurrent_batch(
                    insample_y=insample_y,
                    insample_mask=insample_mask,
                    futr_exog=futr_exog,
                    hist_exog=hist_exog,
                    stat_exog=stat_exog,
                    y_idx=y_idx,
                )
            else:
                windows_batch = dict(
                    insample_y=insample_y,  # [Ws, L, n_series]
                    insample_mask=insample_mask,  # [Ws, L, n_series]
                    futr_exog=futr_exog,  # univariate: [Ws, L, F]; multivariate: [Ws, F, L, n_series]
                    hist_exog=hist_exog,  # univariate: [Ws, L, X]; multivariate: [Ws, X, L, n_series]
                    stat_exog=stat_exog,
                )  # univariate: [Ws, S]; multivariate: [n_series, S]

                # Model Predictions
                output_batch = self(windows_batch)

            output_batch = self.loss.domain_map(output_batch)
            valid_loss_batch = self._compute_valid_loss(
                insample_y=insample_y,
                outsample_y=original_outsample_y,
                output=output_batch,
                outsample_mask=outsample_mask,
                y_idx=batch["y_idx"],
            )
            valid_losses.append(valid_loss_batch)
            batch_sizes.append(len(output_batch))

        valid_loss = torch.stack(valid_losses)
        batch_sizes = torch.tensor(batch_sizes, device=valid_loss.device)
        batch_size = torch.sum(batch_sizes)
        valid_loss_sum = torch.sum(valid_loss * batch_sizes)
        valid_loss = valid_loss_sum / batch_size

        # `on_validation_epoch_end`reports it as inf so a diverged trial scores worst instead of
        # erroring out the whole hyperparameter search.
        valid_loss_log = valid_loss.detach()
        self.log(
            "valid_loss",
            valid_loss_log.item(),
            batch_size=batch_size,
            prog_bar=True,
            on_epoch=True,
        )
        # Store the weighted loss sum and the window count so the epoch-end hook
        # can combine batches and devices with count-weighting.
        self.validation_step_outputs.append(
            torch.stack([valid_loss_sum.detach().float(), batch_size.float()])
        )
        return valid_loss

    def predict_step(self, batch, batch_idx):
        if self.RECURRENT:
            return self._predict_step_recurrent(batch, batch_idx)
        else:
            return self._predict_step_direct(batch, batch_idx, recursive=self.n_predicts > 1)

    def fit(
        self,
        dataset,
        val_size=0,
        test_size=0,
        random_seed=None,
        distributed_config=None,
    ):
        """Fit.

        The `fit` method, optimizes the neural network's weights using the
        initialization parameters (`learning_rate`, `windows_batch_size`, ...)
        and the `loss` function as defined during the initialization.
        Within `fit` we use a PyTorch Lightning `Trainer` that
        inherits the initialization's `self.trainer_kwargs`, to customize
        its inputs, see [PL's trainer arguments](https://pytorch-lightning.readthedocs.io/en/stable/api/pytorch_lightning.trainer.trainer.Trainer.html?highlight=trainer).

        The method is designed to be compatible with SKLearn-like classes
        and in particular to be compatible with the StatsForecast library.

        By default the `model` is not saving training checkpoints to protect
        disk memory, to get them change `enable_checkpointing=True` in `__init__`.

        Args:
            dataset (TimeSeriesDataset): NeuralForecast's `TimeSeriesDataset`, see [documentation](./tsdataset.html).
            val_size (int): Validation size for temporal cross-validation.
            random_seed (int): Random seed for pytorch initializer and numpy generators, overwrites model.__init__'s.
            test_size (int): Test size for temporal cross-validation.

        Returns:
            None
        """
        return self._fit(
            dataset=dataset,
            batch_size=self.batch_size,
            valid_batch_size=self.valid_batch_size,
            val_size=val_size,
            test_size=test_size,
            random_seed=random_seed,
            distributed_config=distributed_config,
        )

    def _inference_trainer_kwargs(self):
        """Trainer kwargs for predict and decompose.

        Lightning cannot gather predictions across devices, so a multi-GPU
        host runs inference on device 0 with strategy "auto". The dict is a
        copy: training keeps the original devices and strategy.
        """
        pred_trainer_kwargs = self.trainer_kwargs.copy()
        if _is_gpu_accelerator(pred_trainer_kwargs.get("accelerator", None)) and (
            torch.cuda.device_count() > 1
        ):
            pred_trainer_kwargs["devices"] = [0]
            pred_trainer_kwargs["strategy"] = "auto"
        return pred_trainer_kwargs

    @_restores_rng_state
    def predict(
        self,
        dataset,
        test_size=None,
        step_size=1,
        random_seed=None,
        quantiles=None,
        h=None,
        explainer_config=None,
        **data_module_kwargs,
    ):
        """Predict.

        Neural network prediction with PL's `Trainer` execution of `predict_step`.

        Args:
            dataset (TimeSeriesDataset): NeuralForecast's `TimeSeriesDataset`, see [documentation](./tsdataset.html).
            test_size (int): Test size for temporal cross-validation.
            step_size (int): Step size between each window.
            random_seed (int): Random seed for pytorch initializer and numpy generators, overwrites model.__init__'s.
            quantiles (list): Target quantiles to predict.
            h (int): Prediction horizon, if None, uses the model's fitted horizon. Defaults to None.
            explainer_config (dict): configuration for explanations.
            **data_module_kwargs (dict): PL's TimeSeriesDataModule args, see [documentation](https://pytorch-lightning.readthedocs.io/en/1.6.1/extensions/datamodules.html#using-a-datamodule).

        Returns:
            None
        """

        self._check_exog(dataset)
        self._restart_seed(random_seed)
        if "quantile" in data_module_kwargs:
            warnings.warn(
                "The 'quantile' argument will be deprecated, use 'quantiles' instead."
            )
            if quantiles is not None:
                raise ValueError("You can't specify quantile and quantiles.")
            quantiles = [data_module_kwargs.pop("quantile")]
        self._set_quantiles(quantiles)

        self.predict_step_size = step_size
        self.decompose_forecast = False

        pred_trainer_kwargs = self._inference_trainer_kwargs()

        # Determine the number of predictions to make in case h > self.h
        if h is None:
            self.predict_horizon = self.horizon_backup
        else:
            self.predict_horizon = h

        self.n_predicts = 1
        if h is not None and h > self.h:
            if not self.RECURRENT:
                self.n_predicts = math.ceil(h / self.h)
                assert (
                    self.test_size > self.h
                ), f"Test size should be larger than horizon h={self.h} for direct recursive prediction."
            else:
                self.h = h

        datamodule = TimeSeriesDataModule(
            dataset=dataset,
            valid_batch_size=self.valid_batch_size,
            **data_module_kwargs,
        )

        # We need to re-enable grad for explanations
        self.explain = explainer_config is not None
        if self.explain:
            pred_trainer_kwargs["inference_mode"] = False
            self.explainer_config = explainer_config
            trainer = pl.Trainer(**pred_trainer_kwargs)
            out = self._predict_with_trainer(trainer, datamodule)
            fcsts = []
            insample_explanations = []
            futr_exog_explanations = []
            hist_exog_explanations = []
            stat_exog_explanations = []
            baseline_predictions = []
            for tensors in out:
                (
                    fcst,
                    insample_explanation,
                    futr_exog_explanation,
                    hist_exog_explanation,
                    stat_exog_explanation,
                    baseline_prediction
                ) = tensors
                fcsts.append(fcst)
                insample_explanations.append(insample_explanation)
                if self.futr_exog_list:
                    futr_exog_explanations.append(futr_exog_explanation)
                if self.hist_exog_list:
                    hist_exog_explanations.append(hist_exog_explanation)
                if self.stat_exog_list:
                    stat_exog_explanations.append(stat_exog_explanation)
                baseline_predictions.append(baseline_prediction)

            fcsts = torch.vstack(fcsts)
            insample_explanations = torch.vstack(insample_explanations)
            if futr_exog_explanations and futr_exog_explanations[0] is not None:
                futr_exog_explanations = torch.vstack(futr_exog_explanations)
            else:
                futr_exog_explanations = None
            if hist_exog_explanations and hist_exog_explanations[0] is not None:
                hist_exog_explanations = torch.vstack(hist_exog_explanations)
            else:
                hist_exog_explanations = None
            if stat_exog_explanations and stat_exog_explanations[0] is not None:
                stat_exog_explanations = torch.vstack(stat_exog_explanations)
            else:
                stat_exog_explanations = None
            if baseline_predictions and baseline_predictions[0] is not None:
                baseline_predictions = torch.vstack(baseline_predictions)
            else:
                baseline_predictions = None
            self.explanations = {
                'insample_explanations': insample_explanations,
                'futr_exog_explanations': futr_exog_explanations if futr_exog_explanations is not None else None,
                'hist_exog_explanations': hist_exog_explanations if hist_exog_explanations is not None else None,
                'stat_exog_explanations': stat_exog_explanations if stat_exog_explanations is not None else None,
                'baseline_predictions': baseline_predictions
            }
        else:
            if (
                not hasattr(self, "_pred_trainer")
                or self._pred_trainer_kwargs != pred_trainer_kwargs
            ):
                self._pred_trainer = pl.Trainer(**pred_trainer_kwargs)
                self._pred_trainer_kwargs = pred_trainer_kwargs
            trainer = self._pred_trainer
            fcsts = self._predict_with_trainer(trainer, datamodule)
            fcsts = torch.vstack(fcsts)
            self.explanations = None
            if h is not None:
                fcsts = fcsts[:, :h]

        if self.MULTIVARIATE:
            # [B, h, n_series (, Q)] -> [n_series, B, h (, Q)]
            fcsts = fcsts.swapaxes(0, 2)
            fcsts = fcsts.swapaxes(1, 2)

        fcsts = tensor_to_numpy(fcsts).flatten()
        fcsts = fcsts.reshape(-1, len(self.loss.output_names))

        return fcsts

    def _release_predict_data(self, trainer):
        """Detach the prediction data from a trainer the model still references.

        Lightning keeps the model linked to its last trainer, and the trainer keeps
        the datamodule and the cached batches, so the prediction dataset would stay
        in memory until the next call. Uses private attributes, checked against
        pytorch-lightning 2.6.
        """
        # Replacing the list keeps the batches returned to the caller intact.
        trainer.predict_loop._predictions = []
        trainer._data_connector.attach_data(self)
        trainer.datamodule = None

    def _predict_with_trainer(self, trainer, datamodule):
        # Lightning doesn't restore train mode if predict raises, and doesn't force
        # it at the start of the next fit.
        was_training = self.training
        try:
            return trainer.predict(self, datamodule=datamodule)
        finally:
            self.train(was_training)
            self._release_predict_data(trainer)
            self.n_predicts = 1
            self.h = self.horizon_backup
            self.predict_horizon = self.horizon_backup
            if self.RECURRENT:
                self.input_size = self.input_size_backup
                self.maintain_state = False
                self.rnn_state = None

    def simulate(
        self,
        dataset,
        n_paths=500,
        random_seed=None,
        quantiles=None,
        method="gaussian_copula",
        **data_module_kwargs,
    ):
        """Simulate sample paths with temporal correlation.

        Calls ``predict()`` to obtain quantile forecasts, then draws correlated
        sample paths using the specified simulation method.

        Works with any loss that supports quantile output (``DistributionLoss``,
        ``MQLoss``, etc.).

        Args:
            dataset (TimeSeriesDataset): NeuralForecast's ``TimeSeriesDataset``.
            n_paths (int): Number of sample paths to generate.
            random_seed (int, optional): Random seed for reproducibility.
            quantiles (list of float, optional): Quantile grid for marginals.
                Only used for ``DistributionLoss`` and mixture losses.
                Defaults to ``[0.01, 0.02, ..., 0.99]``.
                For ``MQLoss``/``HuberMQLoss``, the model's trained quantiles
                are used automatically.
            method (str): Simulation method, one of ``"gaussian_copula"``
                (parametric AR(1) dependence) or ``"schaake_shuffle"``
                (nonparametric dependence from historical templates, which
                requires at least ``h`` non-NaN historical values per series).
                Default: ``"gaussian_copula"``.
            **data_module_kwargs: Extra arguments for ``TimeSeriesDataModule``.

        Returns:
            samples (np.ndarray): Array of shape ``[n_series, n_paths, H]``.
        """
        from neuralforecast.utils import (
            DEFAULT_QUANTILE_GRID,
            VALID_SIMULATION_METHODS,
        )

        if method not in VALID_SIMULATION_METHODS:
            raise ValueError(
                f"Unknown simulation method '{method}'. "
                f"Valid methods: {sorted(VALID_SIMULATION_METHODS)}"
            )
        if quantiles is None:
            quantiles = DEFAULT_QUANTILE_GRID

        # Determine quantile grid based on loss type
        if self.loss.is_distribution_output:
            # DistributionLoss/mixture: can produce arbitrary quantiles
            predict_quantiles = quantiles
            quantile_positions = np.array(quantiles)
        elif isinstance(self.loss, MULTIQUANTILE_LOSSES):
            # MQLoss/HuberMQLoss: uses its trained quantiles
            predict_quantiles = None  # use model's built-in quantiles
            quantile_positions = self.loss.quantiles.cpu().numpy()
        elif isinstance(self.loss, (losses.IQLoss, losses.HuberIQLoss)):
            # IQLoss: one forward pass per grid level, then interpolate
            predict_quantiles = None  # handled below
            quantile_positions = np.array(quantiles)
        else:
            raise ValueError(
                f"Simulation requires a loss with quantile output "
                f"(DistributionLoss, MQLoss, IQLoss, etc.). "
                f"Model uses {type(self.loss).__name__}."
            )

        # Get quantile forecasts via existing predict infrastructure
        if isinstance(self.loss, (losses.IQLoss, losses.HuberIQLoss)):
            # IQLoss: multiple forward passes, one per quantile in a grid
            iq_grid = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
            iq_fcsts = []
            for q in iq_grid:
                f = self.predict(
                    dataset=dataset,
                    random_seed=random_seed,
                    quantiles=[q],
                    **data_module_kwargs,
                )
                iq_fcsts.append(f)
            # Each f is (n_series * H, 1); stack along last axis and sort each
            # row, since the levels can cross
            iq_all = np.sort(np.concatenate(iq_fcsts, axis=-1), axis=-1)
            # Interpolate every row at the requested quantiles; the grid is the
            # same for all rows, so find the indices and weights once
            grid = np.asarray(iq_grid)
            q = np.asarray(quantiles, dtype=float)
            i = np.clip(np.searchsorted(grid, q, side="right") - 1, 0, len(grid) - 2)
            w = np.clip((q - grid[i]) / (grid[i + 1] - grid[i]), 0, 1)
            quantile_fcsts = iq_all[:, i] * (1 - w) + iq_all[:, i + 1] * w
            n_quantiles = len(quantile_positions)
        else:
            fcsts = self.predict(
                dataset=dataset,
                random_seed=random_seed,
                quantiles=predict_quantiles,
                **data_module_kwargs,
            )
            # fcsts: flattened array, shape (n_series * H, n_outputs)
            n_quantiles = len(quantile_positions)
            if self.loss.is_distribution_output:
                # col 0 = mean, cols 1..Q = quantiles
                quantile_fcsts = fcsts[:, 1 : 1 + n_quantiles]
            else:
                # MQLoss: all columns are quantiles
                quantile_fcsts = fcsts[:, :n_quantiles]

        h = self.horizon_backup
        n_series = quantile_fcsts.shape[0] // h
        quantile_values = quantile_fcsts.reshape(n_series, h, n_quantiles)

        # Generate sample paths using shared helper
        from neuralforecast.utils import sample_from_quantiles

        return sample_from_quantiles(
            quantile_positions=quantile_positions,
            quantile_values=quantile_values,
            dataset=dataset,
            n_paths=n_paths,
            seed=random_seed,
            method=method,
        )  # (n_series, n_paths, H)

    @_restores_rng_state
    def decompose(
        self,
        dataset,
        step_size=1,
        random_seed=None,
        quantiles=None,
        **data_module_kwargs,
    ):
        """Decompose Predictions.

        Decompose the predictions through the network's layers.
        Available methods are `ESRNN`, `NHITS`, `NBEATS`, and `NBEATSx`.

        Args:
            dataset (TimeSeriesDataset): NeuralForecast's `TimeSeriesDataset`, see [documentation here](./tsdataset.html).
            step_size (int): Step size between each window of temporal data.
            random_seed (int): Random seed for pytorch initializer and numpy generators, overwrites model.__init__'s.
            quantiles (list): Target quantiles to predict.
            **data_module_kwargs (dict): PL's TimeSeriesDataModule args, see [documentation](https://pytorch-lightning.readthedocs.io/en/1.6.1/extensions/datamodules.html#using-a-datamodule).

        Returns:
            None
        """
        # Restart random seed
        if random_seed is None:
            random_seed = self.random_seed
        torch.manual_seed(random_seed)
        self._set_quantiles(quantiles)

        self.predict_step_size = step_size
        self.decompose_forecast = True
        was_training = self.training
        try:
            datamodule = TimeSeriesDataModule(
                dataset=dataset,
                valid_batch_size=self.valid_batch_size,
                **data_module_kwargs,
            )
            trainer = pl.Trainer(**self._inference_trainer_kwargs())
            try:
                fcsts = trainer.predict(self, datamodule=datamodule)
            finally:
                self._release_predict_data(trainer)
            fcsts = torch.vstack(fcsts)
            return tensor_to_numpy(fcsts)
        finally:
            # Forecast mode again even when predict raises.
            self.decompose_forecast = False
            self.train(was_training)

    def _predict_step_wrapper(
        self,
        insample_y,
        insample_mask,
        futr_exog,
        hist_exog,
        stat_exog,
        y_idx,
        output_horizon,
        output_series,
        output_index,
    ):
        """Forward pass for tensorized inputs."""

        # Dumb trick to ensure that insample_mask is used to produce the output for calculating explanations.
        insample_y = insample_y - insample_mask
        insample_y = insample_y + insample_mask
        if self.RECURRENT:
            y_hat = self._predict_step_recurrent_batch(
                insample_y=insample_y,
                insample_mask=insample_mask,
                futr_exog=futr_exog,
                hist_exog=hist_exog,
                stat_exog=stat_exog,
                y_idx=y_idx,
            )
        else:
            y_hat = self._predict_step_direct_batch(
                insample_y=insample_y,
                insample_mask=insample_mask,
                futr_exog=futr_exog,
                hist_exog=hist_exog,
                stat_exog=stat_exog,
                y_idx=y_idx,
            )
        if y_hat.ndim == 3:
            y_hat = y_hat.unsqueeze(-1)  # Add output dimension if needed

        return y_hat[:, output_horizon, output_series, output_index]

    def _cat_attr_groups(self, exog_list, cat_exog_list):
        """Embedded-column groups per original feature, in ``exog_list`` order.

        Mirrors the layout produced by ``_embed_stream`` (continuous features
        first, then each categorical feature's embedding block). Returns a list
        of ``(start, length)`` slices into the embedded feature axis, one per
        original feature.
        """
        cont_cols = [c for c in exog_list if c not in cat_exog_list]
        starts = {c: i for i, c in enumerate(cont_cols)}
        offset = len(cont_cols)
        for c in cat_exog_list:
            starts[c] = offset
            offset += self._cat_emb_dim(c)
        return [
            (starts[c], self._cat_emb_dim(c) if c in cat_exog_list else 1)
            for c in exog_list
        ]

    def _reduce_cat_attr(self, attr, exog_list, cat_exog_list, axis):
        """Sum embedding-dim attributions back to one value per original feature.

        ``attr`` has an embedded feature axis (continuous + per-category
        embeddings) at ``axis``; the returned tensor has that axis reduced to
        ``len(exog_list)``. Inert when the stream has no categorical features.
        """
        if not cat_exog_list:
            return attr
        pieces = [
            attr.narrow(axis, start, length).sum(dim=axis, keepdim=True)
            for start, length in self._cat_attr_groups(exog_list, cat_exog_list)
        ]
        return torch.cat(pieces, dim=axis)

    def _explain_batch(
        self,
        insample_y,
        insample_mask,
        futr_exog,
        hist_exog,
        stat_exog,
        y_idx,
        y_hat_shape,
        recursive_step=0,
    ):
        explainer_kwargs = self.explainer_config.get("explainer_kwargs") or {}
        add_dim = False
        if len(y_hat_shape) == 3:
            y_hat_shape = y_hat_shape + (1,)
            add_dim = True
        
        # Determine which horizons to explain in this recursive step
        step_start = recursive_step * self.h
        step_end = min((recursive_step + 1) * self.h, self.predict_horizon)
        
        # Get the horizons to explain
        all_horizons = self.explainer_config.get("horizons", list(range(self.predict_horizon)))
        
        # Filter to only horizons in this recursive step
        horizons_to_explain = [h for h in all_horizons if step_start <= h < step_end]
        
        # Convert to local horizon indices
        local_horizons = [h - step_start for h in horizons_to_explain]
        
        if self.MULTIVARIATE:
            series = self.explainer_config.get("series", list(range(self.n_series)))
        else:
            series = [0]

        if not local_horizons:
            empty_shape = list(y_hat_shape)
            empty_shape[1] = 0  # No horizons
            empty_shape[2] = len(series)
            empty_shape[3] = len(self.explainer_config.get("output_index", list(range(y_hat_shape[-1]))))
            
            # Insample explanations
            if self.MULTIVARIATE:
                insample_explanations = torch.empty(
                    size=(*empty_shape, insample_y.shape[1], insample_y.shape[2], 2),
                    device=insample_y.device,
                    dtype=insample_y.dtype,
                )
            else:
                insample_explanations = torch.empty(
                    size=(*empty_shape, insample_y.shape[1], 2),
                    device=insample_y.device,
                    dtype=insample_y.dtype,
                )
            
            # Future exogenous explanations
            futr_exog_explanations = None
            if futr_exog is not None:
                if futr_exog.ndim == 3:
                    futr_exog_explanations = torch.empty(
                        size=(*empty_shape, futr_exog.shape[1], len(self.futr_exog_list)),
                        device=futr_exog.device,
                        dtype=futr_exog.dtype,
                    )
                else:  # multivariate: [Ws, F, L+h, n_series]
                    futr_exog_explanations = torch.empty(
                        size=(*empty_shape, len(self.futr_exog_list), futr_exog.shape[2], futr_exog.shape[3]),
                        device=futr_exog.device,
                        dtype=futr_exog.dtype,
                    )

            # Historical exogenous explanations
            hist_exog_explanations = None
            if hist_exog is not None:
                if hist_exog.ndim == 3:
                    hist_exog_explanations = torch.empty(
                        size=(*empty_shape, hist_exog.shape[1], len(self.hist_exog_list)),
                        device=hist_exog.device,
                        dtype=hist_exog.dtype,
                    )
                else:  # multivariate: [Ws, X, L, n_series]
                    hist_exog_explanations = torch.empty(
                        size=(*empty_shape, len(self.hist_exog_list), hist_exog.shape[2], hist_exog.shape[3]),
                        device=hist_exog.device,
                        dtype=hist_exog.dtype,
                    )

            stat_exog_explanations = None
            if stat_exog is not None:
                if self.MULTIVARIATE:
                    stat_exog_explanations = torch.empty(
                        size=(*empty_shape, stat_exog.shape[0], len(self.stat_exog_list)),
                        device=stat_exog.device,
                        dtype=stat_exog.dtype,
                    )
                else:
                    stat_exog_explanations = torch.empty(
                        size=(*empty_shape, len(self.stat_exog_list)),
                        device=stat_exog.device,
                        dtype=stat_exog.dtype,
                    )
            
            # Baseline predictions
            baseline_predictions = None
            
            return (
                insample_explanations,
                futr_exog_explanations,
                hist_exog_explanations,
                stat_exog_explanations,
                baseline_predictions
            )
        
        # Attribute the input
        output_index = self.explainer_config.get(
            "output_index", list(range(y_hat_shape[-1]))
        )

        # Start with required inputs
        insample_y.requires_grad_()
        insample_mask.requires_grad_()
        input_batch = (insample_y, insample_mask)
        param_positions = {"insample_y": 0, "insample_mask": 1}

        shape = list(y_hat_shape)
        shape[1] = len(local_horizons)
        shape[2] = len(series)
        shape[3] = len(output_index)
        if self.MULTIVARIATE:
            insample_explanations = torch.empty(
                size=(*shape, insample_y.shape[1], insample_y.shape[2], 2),
                device=insample_y.device,
                dtype=insample_y.dtype,
            )
        else:
            insample_explanations = torch.empty(
                size=(*shape, insample_y.shape[1], 2),
                device=insample_y.device,
                dtype=insample_y.dtype,
            )

        # Keep track of which parameter is at which position in input_batch
        pos = 2  # Starting position after insample_y and insample_mask

        # Add optional parameters and track their positions
        futr_exog_explanations = None
        if futr_exog is not None:
            futr_exog.requires_grad_()
            input_batch = input_batch + (futr_exog,)
            param_positions["futr_exog"] = pos
            pos += 1
            if futr_exog.ndim == 3:
                # Categorical features collapse the embedded axis back to one
                # attribution per original feature.
                futr_exog_explanations = torch.empty(
                    size=(*shape, futr_exog.shape[1], len(self.futr_exog_list)),
                    device=futr_exog.device,
                    dtype=futr_exog.dtype,
                )
            else:  # multivariate: [Ws, F, L+h, n_series]
                futr_exog_explanations = torch.empty(
                    size=(*shape, len(self.futr_exog_list), futr_exog.shape[2], futr_exog.shape[3]),
                    device=futr_exog.device,
                    dtype=futr_exog.dtype,
                )

        hist_exog_explanations = None
        if hist_exog is not None:
            hist_exog.requires_grad_()
            input_batch = input_batch + (hist_exog,)
            param_positions["hist_exog"] = pos
            pos += 1
            if hist_exog.ndim == 3:
                hist_exog_explanations = torch.empty(
                    size=(*shape, hist_exog.shape[1], len(self.hist_exog_list)),
                    device=hist_exog.device,
                    dtype=hist_exog.dtype,
                )
            else:  # multivariate: [Ws, X, L, n_series]
                hist_exog_explanations = torch.empty(
                    size=(*shape, len(self.hist_exog_list), hist_exog.shape[2], hist_exog.shape[3]),
                    device=hist_exog.device,
                    dtype=hist_exog.dtype,
                )

        stat_exog_explanations = None
        if stat_exog is not None:
            if self.MULTIVARIATE:
                # Flatten [n_series, S] -> [1, n_series * S] so captum treats it as a
                # single sample. The forward wrapper unflattens before calling the model.
                stat_exog_flat = stat_exog.reshape(1, -1).requires_grad_()
                input_batch = input_batch + (stat_exog_flat,)
                stat_exog_explanations = torch.empty(
                    size=(*shape, stat_exog.shape[0], len(self.stat_exog_list)),
                    device=stat_exog.device,
                    dtype=stat_exog.dtype,
                )
            else:
                stat_exog.requires_grad_()
                input_batch = input_batch + (stat_exog,)
                stat_exog_explanations = torch.empty(
                    size=(*shape, len(self.stat_exog_list)),
                    device=stat_exog.device,
                    dtype=stat_exog.dtype,
                )
            param_positions["stat_exog"] = pos
            pos += 1

        # Loop over horizons, series and output_indices
        _mv_stat = self.MULTIVARIATE and "stat_exog" in param_positions
        for i, local_horizon in enumerate(local_horizons):
            for j, series_idx in enumerate(series):
                for k, output_idx in enumerate(output_index):
                    if _mv_stat:
                        # Captum batches n_steps interpolation points together, passing
                        # stat_exog_flat as [n_steps, n_series*S]. The model expects
                        # [n_series, S], so we loop when the batch is > 1.
                        def forward_fn(
                            *args,
                            _lh=local_horizon,
                            _si=series_idx,
                            _oi=output_idx,
                        ):
                            stat_arg = args[param_positions["stat_exog"]]
                            n_batch = stat_arg.shape[0]
                            if n_batch == 1:
                                return self._predict_step_wrapper(
                                    insample_y=args[param_positions["insample_y"]],
                                    insample_mask=args[param_positions["insample_mask"]],
                                    futr_exog=args[param_positions["futr_exog"]] if "futr_exog" in param_positions else None,
                                    hist_exog=args[param_positions["hist_exog"]] if "hist_exog" in param_positions else None,
                                    stat_exog=stat_arg.reshape(stat_exog.shape),
                                    y_idx=y_idx,
                                    output_horizon=_lh,
                                    output_series=_si,
                                    output_index=_oi,
                                )
                            else:
                                results = [
                                    self._predict_step_wrapper(
                                        insample_y=args[param_positions["insample_y"]][b:b+1],
                                        insample_mask=args[param_positions["insample_mask"]][b:b+1],
                                        futr_exog=args[param_positions["futr_exog"]][b:b+1] if "futr_exog" in param_positions else None,
                                        hist_exog=args[param_positions["hist_exog"]][b:b+1] if "hist_exog" in param_positions else None,
                                        stat_exog=stat_arg[b].reshape(stat_exog.shape),
                                        y_idx=y_idx,
                                        output_horizon=_lh,
                                        output_series=_si,
                                        output_index=_oi,
                                    )
                                    for b in range(n_batch)
                                ]
                                return torch.cat(results, dim=0)
                    else:
                        forward_fn = lambda *args: self._predict_step_wrapper(
                            insample_y=args[param_positions["insample_y"]],
                            insample_mask=args[param_positions["insample_mask"]],
                            futr_exog=(
                                args[param_positions["futr_exog"]]
                                if "futr_exog" in param_positions
                                else None
                            ),
                            hist_exog=(
                                args[param_positions["hist_exog"]]
                                if "hist_exog" in param_positions
                                else None
                            ),
                            stat_exog=(
                                args[param_positions["stat_exog"]]
                                if "stat_exog" in param_positions
                                else None
                            ),
                            y_idx=y_idx,
                            output_horizon=local_horizon,
                            output_series=series_idx,
                            output_index=output_idx,
                        )
                    attributor = self.explainer_config["explainer"](forward_fn)
                    attributions = attributor.attribute(
                        input_batch, **explainer_kwargs
                    )

                    if self.MULTIVARIATE:
                        insample_explanations[:, i, j, k, :, :, 0] = attributions[0]
                        insample_explanations[:, i, j, k, :, :, 1] = attributions[1]
                    else:
                        insample_explanations[:, i, j, k, :, 0] = attributions[0].squeeze(-1)
                        insample_explanations[:, i, j, k, :, 1] = attributions[1].squeeze(-1)

                    # The embedded feature axis is last for univariate exog
                    # ([.., temporal, features]) and axis 1 for multivariate
                    # ([Ws, features, temporal, n_series]).
                    exog_feat_axis = 1 if self.MULTIVARIATE else -1

                    if "futr_exog" in param_positions:
                        futr_exog_attr = attributions[param_positions["futr_exog"]]
                        futr_exog_attr = self._reduce_cat_attr(
                            futr_exog_attr,
                            self.futr_exog_list,
                            self.futr_cat_exog_list,
                            exog_feat_axis,
                        )
                        futr_exog_explanations[:, i, j, k] = futr_exog_attr

                    if "hist_exog" in param_positions:
                        hist_exog_attr = attributions[param_positions["hist_exog"]]
                        hist_exog_attr = self._reduce_cat_attr(
                            hist_exog_attr,
                            self.hist_exog_list,
                            self.hist_cat_exog_list,
                            exog_feat_axis,
                        )
                        hist_exog_explanations[:, i, j, k] = hist_exog_attr

                    if "stat_exog" in param_positions:
                        stat_exog_attr = attributions[param_positions["stat_exog"]]
                        if self.MULTIVARIATE:
                            # captum returns [1, n_series * S]; reshape to [1, n_series, S]
                            stat_exog_attr = stat_exog_attr.reshape(-1, *stat_exog.shape)
                        stat_exog_attr = self._reduce_cat_attr(
                            stat_exog_attr,
                            self.stat_exog_list,
                            self.stat_cat_exog_list,
                            -1,
                        )
                        stat_exog_explanations[:, i, j, k] = stat_exog_attr

        explainer_class = self.explainer_config["explainer"]
        explainer_name = explainer_class.__name__ if hasattr(explainer_class, '__name__') else str(explainer_class)
        if explainer_name in ADDITIVE_EXPLAINERS:
            baseline_stat_exog = stat_exog * 0 if stat_exog is not None else None
            if self.RECURRENT:
                baseline_predictions = self._predict_step_recurrent_batch(
                    insample_y=insample_y * 0,
                    insample_mask=insample_mask * 0,
                    futr_exog=futr_exog * 0 if futr_exog is not None else None,
                    hist_exog=hist_exog * 0 if hist_exog is not None else None,
                    stat_exog=baseline_stat_exog,
                    y_idx=y_idx,
                )
            else:
                baseline_predictions = self._predict_step_direct_batch(
                    insample_y=insample_y * 0,
                    insample_mask=insample_mask * 0,
                    futr_exog=futr_exog * 0 if futr_exog is not None else None,
                    hist_exog=hist_exog * 0 if hist_exog is not None else None,
                    stat_exog=baseline_stat_exog,
                    y_idx=y_idx,
                )
            if add_dim:
                baseline_predictions = baseline_predictions.unsqueeze(-1)
            
            baseline_predictions = baseline_predictions.index_select(1, torch.tensor(local_horizons, device=baseline_predictions.device))
            baseline_predictions = baseline_predictions.index_select(2, torch.tensor(series, device=baseline_predictions.device))
            baseline_predictions = baseline_predictions.index_select(3, torch.tensor(output_index, device=baseline_predictions.device))
        else:
            baseline_predictions = None

        return (
            insample_explanations,
            futr_exog_explanations,
            hist_exog_explanations,
            stat_exog_explanations,
            baseline_predictions
        )
