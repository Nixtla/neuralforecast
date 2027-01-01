"""Unit tests for the v2 serialization primitives."""

import inspect
import json

import numpy as np
import pandas as pd
import pytest
import torch

from neuralforecast._serialization import (
    registered_classes,
    TAG,
    SerializationError,
    decode_mapping,
    decode_value,
    encode_mapping,
    encode_value,
    load_state_dict_exact,
    load_tensors,
    looks_like_safetensors,
    register_loss,
    register_optimizer,
    save_tensors,
)
from neuralforecast.losses.pytorch import MAE, MQLoss, DistributionLoss
from neuralforecast import NeuralForecast
from neuralforecast.common._modules import MLP
from neuralforecast.models import LSTM, NHITS, TCN
from neuralforecast.utils import AirPassengersDF, AirPassengersPanel

polars = pytest.importorskip("polars", reason="polars parity is optional")


def roundtrip(value):
    tensors = {}
    encoded = encode_value(value, tensors, "v")
    json.dumps(encoded)  # must be JSON-serializable, not merely dict-shaped
    return decode_value(encoded, tensors)


# --------------------------------------------------------------------------
# Registry is the security boundary
# --------------------------------------------------------------------------


def test_unregistered_class_is_refused_not_imported():
    for payload in (
        {TAG: "loss", "cls": "os.system", "args": {}},
        {TAG: "loss", "cls": "builtins.eval", "args": {}},
        {TAG: "torch_cls", "kind": "optimizer", "name": "subprocess.Popen"},
        {TAG: "torch_cls", "kind": "lr_scheduler", "name": "posix.system"},
    ):
        with pytest.raises(SerializationError, match="not registered"):
            decode_value(payload)


@pytest.mark.parametrize("kind", ["loss", "dataset", "builtins"])
def test_torch_cls_only_names_optimizers_and_schedulers(kind):
    """The tag must not be a way to decode a loss or dataset class."""
    with pytest.raises(SerializationError):
        decode_value({TAG: "torch_cls", "kind": kind, "name": "MAE"})


def test_unknown_registry_is_refused():
    """The kind guard fires first; `_resolve` still refuses an unknown registry."""
    from neuralforecast._serialization import _resolve

    with pytest.raises(SerializationError, match="only name an optimizer"):
        decode_value({TAG: "torch_cls", "kind": "builtins", "name": "eval"})
    with pytest.raises(SerializationError, match="Unknown registry"):
        _resolve("eval", "builtins")


def test_unknown_tag_is_an_error_not_a_passthrough():
    with pytest.raises(SerializationError, match="Unknown tag"):
        decode_value({TAG: "callable", "name": "anything"})


def test_unknown_tag_nested_inside_a_dict_is_still_refused():
    with pytest.raises(SerializationError, match="Unknown tag"):
        decode_value({"a": {"b": [{TAG: "callable", "name": "anything"}]}})


def test_registry_holds_no_dynamic_import():
    """A dynamic-import fallback here would undo the whole point of the registry."""
    import ast

    import neuralforecast._serialization as mod

    tree = ast.parse(open(mod.__file__).read())
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "importlib" not in imported

    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert not called & {"eval", "exec", "__import__", "getattr_static"}


# --------------------------------------------------------------------------
# Loss capture and round-trip
# --------------------------------------------------------------------------


def test_loss_roundtrip():
    loss = MQLoss(level=[80, 90])
    decoded = roundtrip(loss)
    assert isinstance(decoded, MQLoss)
    assert torch.equal(decoded.quantiles, loss.quantiles)
    assert decoded.output_names == loss.output_names


def test_distribution_loss_captures_num_pieces_before_it_is_popped():
    """__init__ pops num_pieces, so capture must happen before it runs."""
    loss = DistributionLoss(distribution="ISQF", num_pieces=7)
    assert loss._nf_init_kwargs["num_pieces"] == 7

    default = DistributionLoss(distribution="ISQF")
    assert loss.outputsize_multiplier != default.outputsize_multiplier

    decoded = roundtrip(loss)
    assert isinstance(decoded, DistributionLoss)
    assert decoded.outputsize_multiplier == loss.outputsize_multiplier


def test_var_keyword_is_flattened_not_nested():
    loss = DistributionLoss(distribution="Normal")
    assert "distribution_kwargs" not in loss._nf_init_kwargs
    assert isinstance(roundtrip(loss), DistributionLoss)


def test_tensor_valued_loss_argument_moves_to_the_payload():
    weight = np.array([0.1, 0.9])
    loss = MAE(horizon_weight=weight)
    tensors = {}
    encoded = encode_value(loss, tensors, "loss")
    assert encoded["args"]["horizon_weight"][TAG] == "tensor"
    assert list(tensors) == ["__hparams__.loss.args.horizon_weight"]
    decoded = decode_value(encoded, tensors)
    assert torch.equal(decoded.horizon_weight, loss.horizon_weight)


def test_custom_loss_needs_registration():
    class MyLoss(MAE):
        pass

    with pytest.raises(SerializationError, match="register_loss"):
        encode_value(MyLoss(), {}, "loss")

    register_loss(MyLoss)
    assert isinstance(roundtrip(MyLoss()), MyLoss)


def test_registration_takes_a_class_not_a_name():
    with pytest.raises(TypeError):
        register_loss("neuralforecast.losses.pytorch.MAE")
    with pytest.raises(TypeError):
        register_optimizer(MAE)


def test_registration_rejects_a_conflicting_name():
    class OtherLoss(MAE):
        pass

    register_loss(OtherLoss, name="dup")
    register_loss(OtherLoss, name="dup")  # idempotent
    with pytest.raises(ValueError, match="already registered"):
        register_loss(MAE, name="dup")


# --------------------------------------------------------------------------
# Tagged values
# --------------------------------------------------------------------------


def test_primitives_and_containers_pass_through():
    value = {"a": 1, "b": [1.5, "x", None, True], "c": {"d": []}}
    assert roundtrip(value) == value


def test_optimizer_and_scheduler_classes():
    assert roundtrip(torch.optim.Adam) is torch.optim.Adam
    assert (
        roundtrip(torch.optim.lr_scheduler.StepLR) is torch.optim.lr_scheduler.StepLR
    )


def test_numpy_scalars_become_primitives():
    encoded, _ = encode_mapping(
        {"i": np.int64(3), "f": np.float32(1.5), "b": np.bool_(True), "s": np.str_("q")}
    )
    assert encoded == {"i": 3, "f": 1.5, "b": True, "s": "q"}


def test_numpy_array_roundtrips_with_dtype():
    array = np.arange(6, dtype="float32").reshape(2, 3)
    decoded = roundtrip(array)
    assert decoded.dtype == array.dtype
    np.testing.assert_array_equal(decoded, array)


def test_datetime64_roundtrip_numpy_and_pandas():
    array = np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[ns]")
    np.testing.assert_array_equal(roundtrip(array), array)

    index = pd.DatetimeIndex(array, name="ds")
    decoded = roundtrip(index)
    assert isinstance(decoded, pd.DatetimeIndex)
    assert decoded.name == "ds"
    pd.testing.assert_index_equal(decoded, index)


def test_pandas_index_roundtrip():
    index = pd.Index(["a", "b"], name="unique_id")
    pd.testing.assert_index_equal(roundtrip(index), index)


def test_polars_series_roundtrip():
    series = polars.Series("unique_id", ["a", "b"])
    assert roundtrip(series).to_list() == series.to_list()
    dates = polars.Series("ds", np.array(["2020-01-01"], dtype="datetime64[ns]"))
    assert roundtrip(dates).to_list() == dates.to_list()


def test_unsupported_polars_dtype_fails_at_save_time():
    with pytest.raises(SerializationError, match="no JSON encoding"):
        encode_value(polars.Series("x", [[1, 2]]), {}, "x")


def test_unencodable_value_names_the_key():
    with pytest.raises(SerializationError, match="hp.logger"):
        encode_mapping({"hp": {"logger": object()}})


@pytest.mark.parametrize(
    "vocab",
    [{"city": {0: 0, 1: 1}}, {"city": {1.5: 0}}, {"city": {True: 0}}, {"city": {"a": 0}}],
    ids=["int", "float", "bool", "str"],
)
def test_mappings_with_non_string_keys_roundtrip(vocab):
    """`categorical_vocab_` is {col: {value: index}} and values are often ints."""
    assert roundtrip(vocab) == vocab


@pytest.mark.parametrize("tz", [None, "UTC", "America/New_York", "Asia/Tokyo"])
def test_timezone_aware_datetimes_roundtrip(tz):
    stamps = pd.to_datetime(["2020-01-01", "2020-06-01"])
    if tz:
        stamps = stamps.tz_localize(tz)
    index = pd.DatetimeIndex(stamps, name="ds")
    series = pd.Series(index, name="ds")
    frame = pd.DataFrame(
        {"unique_id": ["a", "b"], "ds": series, "NHITS": np.float32([1, 2])}
    )

    assert roundtrip(index).equals(index)
    assert roundtrip(series).equals(series)
    assert roundtrip(frame).equals(frame)


@pytest.mark.parametrize(
    "tz", [None, "UTC", "America/New_York", "Asia/Tokyo", "Europe/Berlin"]
)
@pytest.mark.parametrize("time_unit", ["ms", "us", "ns"])
def test_polars_timezone_aware_datetimes_roundtrip(tz, time_unit):
    stamps = pd.to_datetime(["2020-01-01", "2020-06-01"])
    series = polars.Series(
        "ds", stamps.to_numpy().astype(f"datetime64[{time_unit}]")
    )
    if tz:
        series = series.dt.replace_time_zone(tz)
    frame = polars.DataFrame(
        {
            "unique_id": ["a", "b"],
            "ds": series,
            "NHITS": polars.Series([1.0, 2.0], dtype=polars.Float32),
        }
    )

    decoded_series = roundtrip(series)
    assert decoded_series.dtype == series.dtype
    assert decoded_series.equals(series)

    decoded_frame = roundtrip(frame)
    assert decoded_frame.schema == frame.schema
    assert decoded_frame.equals(frame)


def test_scaler_types_are_identified_exactly():
    """robust and robust-iqr share a class and differ only by a constructor arg."""
    from neuralforecast._serialization import _scaler_type_name
    from neuralforecast.core import _type2scaler

    for name, factory in _type2scaler.items():
        scaler = factory()
        scaler.stats_ = np.zeros((2, 2), dtype="float32")
        assert _scaler_type_name(scaler) == name
        assert roundtrip(scaler).__class__ is scaler.__class__


def test_updated_quantiles_are_saved_not_just_init_args():
    """`update_quantile` replaces quantiles after __init__; both must survive."""
    loss = DistributionLoss(distribution="Normal")
    loss.update_quantile(q=[0.8])

    decoded = roundtrip(loss)
    assert torch.equal(decoded.quantiles, loss.quantiles)
    assert decoded.output_names == loss.output_names


@pytest.mark.parametrize(
    "loss_kwargs",
    [{"level": [80]}, {"quantiles": [0.2, 0.8]}],
    ids=["level", "quantiles"],
)
def test_predict_without_quantiles_keeps_trained_quantiles(tmp_path, loss_kwargs):
    df = AirPassengersPanel[["unique_id", "ds", "y"]]
    model = NHITS(
        h=12,
        input_size=24,
        loss=DistributionLoss("Normal", **loss_kwargs),
        max_steps=2,
        accelerator="cpu",
        enable_progress_bar=False,
        logger=False,
    )
    nf = NeuralForecast(models=[model], freq="ME")
    nf.fit(df)
    before = nf.predict()
    assert len(before.columns) > 3  # median plus the trained quantiles

    nf.predict(quantiles=[0.1, 0.9])
    pd.testing.assert_frame_equal(nf.predict(), before)

    nf.predict(quantiles=[0.1, 0.9])
    nf.save(str(tmp_path / "ckpt"), overwrite=True)
    loaded = NeuralForecast.load(str(tmp_path / "ckpt"))
    pd.testing.assert_frame_equal(loaded.predict(), before)


def test_tensor_pointer_to_a_missing_payload_is_refused():
    with pytest.raises(SerializationError, match="missing from the payload"):
        decode_value({TAG: "tensor", "key": "__hparams__.gone", "kind": "torch"}, {})


def test_encode_decode_mapping_roundtrip():
    mapping = {"h": 12, "loss": MQLoss(level=[80]), "optimizer": torch.optim.Adam}
    encoded, tensors = encode_mapping(mapping)
    decoded = decode_mapping(json.loads(json.dumps(encoded)), tensors)
    assert decoded["h"] == 12
    assert isinstance(decoded["loss"], MQLoss)
    assert decoded["optimizer"] is torch.optim.Adam


# --------------------------------------------------------------------------
# Tensor payload
# --------------------------------------------------------------------------


def test_shared_tensors_are_dropped_and_recorded():
    model = TCN(h=2, input_size=4, max_steps=1)
    state_dict = model.state_dict()
    blob = save_tensors(state_dict, {"model_class": "TCN"})
    tensors, metadata = load_tensors(blob)

    shared = json.loads(metadata["shared"])
    dropped = {n for names in shared.values() for n in names}
    assert dropped, "TCN is expected to have tied tensors"
    assert set(tensors) == set(state_dict) - dropped
    assert metadata["nf_format"] == "2"


def test_load_state_dict_exact_restores_ties():
    model = TCN(h=2, input_size=4, max_steps=1)
    blob = save_tensors(model.state_dict(), {})
    tensors, metadata = load_tensors(blob)

    fresh = TCN(h=2, input_size=4, max_steps=1)
    load_state_dict_exact(fresh, tensors, metadata)
    for key, value in model.state_dict().items():
        assert torch.equal(fresh.state_dict()[key], value), key


def test_load_state_dict_exact_refuses_a_truncated_payload():
    model = TCN(h=2, input_size=4, max_steps=1)
    blob = save_tensors(model.state_dict(), {})
    tensors, metadata = load_tensors(blob)
    tensors.pop(sorted(tensors)[0])

    with pytest.raises(SerializationError, match="does not match"):
        load_state_dict_exact(TCN(h=2, input_size=4, max_steps=1), tensors, metadata)


def _share_prelus(model):
    """Rebuild the pre-#1700 layout: one PReLU instance for all hidden layers.

    The MLP decoder also kept it as `activation`, so its slope was saved there.
    """
    for module in list(model.modules()):
        layers = getattr(module, "layers", None)
        if not isinstance(layers, torch.nn.Sequential):
            continue
        slots = [i for i, m in enumerate(layers) if isinstance(m, torch.nn.PReLU)]
        for i in slots[1:]:
            layers[i] = layers[slots[0]]
        if isinstance(module, MLP) and slots:
            module.activation = layers[slots[0]]


@pytest.mark.parametrize(
    "model_cls, kwargs",
    [
        (NHITS, {"activation": "PReLU"}),
        (LSTM, {"decoder_activation": "PReLU", "decoder_layers": 3}),
    ],
    ids=["NHITS", "LSTM"],
)
@pytest.mark.parametrize("legacy", [False, True], ids=["safetensors", "legacy"])
def test_checkpoint_with_a_shared_prelu_keeps_its_forecasts(
    model_cls, kwargs, legacy, tmp_path
):
    nf = NeuralForecast(
        models=[
            model_cls(
                h=4,
                input_size=8,
                max_steps=1,
                accelerator="cpu",
                enable_progress_bar=False,
                logger=False,
                **kwargs,
            )
        ],
        freq="ME",
    )
    nf.fit(AirPassengersDF)
    saved = nf.models[0]
    _share_prelus(saved)
    with torch.no_grad():
        for m in saved.modules():
            if isinstance(m, torch.nn.PReLU):
                m.weight.fill_(0.7)
    expected = nf.predict()

    if legacy:
        path = tmp_path / "model.ckpt"
        hparams = {k: v for k, v in dict(saved.hparams).items() if k != "callbacks"}
        torch.save({"hyper_parameters": hparams, "state_dict": saved.state_dict()}, path)
        loaded = model_cls.load(str(path), allow_pickle=True)
    else:
        path = tmp_path / "model.safetensors"
        saved.save(str(path))
        loaded = model_cls.load(str(path))
    loaded.trainer_kwargs.update(accelerator="cpu", devices=1)

    slopes = [m.weight for m in loaded.modules() if isinstance(m, torch.nn.PReLU)]
    assert len({id(w) for w in slopes}) == len(slopes) > 1
    assert len({w.data_ptr() for w in slopes}) == len(slopes)
    nf.models[0] = loaded
    pd.testing.assert_frame_equal(nf.predict(), expected)


def test_complex_dtype_roundtrips():
    blob = save_tensors({"w": torch.randn(4, dtype=torch.complex64)}, {})
    tensors, _ = load_tensors(blob)
    assert tensors["w"].dtype == torch.complex64


def test_format_sniffing():
    blob = save_tensors({"w": torch.zeros(2)}, {})
    assert looks_like_safetensors(blob)
    assert not looks_like_safetensors(b"\x80\x05\x95pickled-bytes")
    assert not looks_like_safetensors(b"")
    assert not looks_like_safetensors(b"\xff" * 8 + b"junk")


def test_upstream_canary():
    """`_remove_duplicate_names` is private; fail here, not at a user's load."""
    from safetensors.torch import _remove_duplicate_names

    shared = _remove_duplicate_names(TCN(h=2, input_size=4, max_steps=1).state_dict())
    assert shared, "upstream no longer reports TCN's tied tensors"
    assert all(isinstance(v, list) for v in shared.values())


# --------------------------------------------------------------------------
# Recovering constructor arguments from an unpickled loss
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "loss",
    [
        MAE(),
        MQLoss(level=[80, 90]),
        DistributionLoss(distribution="Normal"),
        DistributionLoss(distribution="ISQF", num_pieces=7),
    ],
    ids=["MAE", "MQLoss", "Normal", "ISQF"],
)
def test_loss_args_are_recovered_when_init_never_ran(loss):
    """Unpickling restores an object without calling `__init__`."""
    del loss._nf_init_kwargs

    decoded = roundtrip(loss)
    assert type(decoded) is type(loss)
    assert decoded.output_names == loss.output_names
    assert decoded.outputsize_multiplier == loss.outputsize_multiplier


def test_recovery_keeps_num_pieces_out_of_the_default():
    """ISQF's `num_pieces` survives only via the `domain_map` partial."""
    loss = DistributionLoss(distribution="ISQF", num_pieces=7)
    default = DistributionLoss(distribution="ISQF")
    assert loss.outputsize_multiplier != default.outputsize_multiplier

    del loss._nf_init_kwargs
    assert roundtrip(loss).outputsize_multiplier == loss.outputsize_multiplier


def _mqloss_with_renamed_outputs():
    # A rebuild from the recovered arguments can't reproduce these names.
    loss = MQLoss(level=[80, 90])
    loss.output_names = [f"{name}-renamed" for name in loss.output_names]
    return loss


def test_recovery_fails_loudly_when_it_would_change_the_loss(monkeypatch):
    from neuralforecast import _serialization

    loss = _mqloss_with_renamed_outputs()
    del loss._nf_init_kwargs
    monkeypatch.setattr(_serialization, "_LOSS_DERIVED_STATE", ())
    monkeypatch.setattr(
        _serialization, "_LOSS_INVARIANTS", ("output_names", "outputsize_multiplier")
    )
    with pytest.raises(SerializationError, match="changes `output_names`"):
        encode_value(loss, {}, "loss")


def test_decode_refuses_unexpected_loss_state():
    payload = {
        TAG: "loss",
        "cls": "MAE",
        "args": {"horizon_weight": None},
        "state": {"forward": "anything"},
    }
    with pytest.raises(SerializationError, match="unexpected loss attribute"):
        decode_value(payload)


@pytest.mark.parametrize(
    "loss",
    [
        DistributionLoss(distribution="Tweedie", rho=1.7),
        DistributionLoss(distribution="ISQF", num_pieces=7),
    ],
    ids=["Tweedie-rho", "ISQF-num_pieces"],
)
def test_kwargs_kept_only_in_a_partial_are_recovered(loss):
    """__init__ pops these into domain_map/scale_decouple, not an attribute."""
    del loss._nf_init_kwargs

    decoded = roundtrip(loss)
    assert decoded.outputsize_multiplier == loss.outputsize_multiplier
    assert decoded.output_names == loss.output_names


def test_droppable_keys_keep_the_entries_that_do_encode():
    import numpy as np

    mapping = {"dataloader_kwargs": {"drop_last": True, "worker_init_fn": np.random.seed}}
    encoded, _, dropped = encode_mapping(mapping, droppable={"dataloader_kwargs"})
    assert encoded["dataloader_kwargs"] == {"drop_last": True}
    assert dropped == ["dataloader_kwargs.worker_init_fn"]


def test_a_key_outside_droppable_still_raises():
    with pytest.raises(SerializationError):
        encode_mapping({"loss": object()}, droppable={"dataloader_kwargs"})


@pytest.mark.parametrize("tz", [None, "America/New_York"])
def test_datetimes_go_to_the_sidecar_when_one_is_offered(tz):
    stamps = pd.to_datetime(["2020-01-01", "2020-06-01"])
    if tz:
        stamps = stamps.tz_localize(tz)
    index = pd.DatetimeIndex(stamps, name="ds")

    tensors = {}
    encoded = encode_value(index, tensors, "ds")
    assert "values" not in encoded and encoded["data"][TAG] == "tensor"
    assert tensors, "the int64s should be in the tensor payload"
    assert decode_value(encoded, tensors).equals(index)

    inline = encode_value(index, None, "ds")
    assert inline["values"] and "data" not in inline
    assert decode_value(inline).equals(index)


# --------------------------------------------------------------------------
# Every loss and every scaler (PR #1625 review, E22)
# --------------------------------------------------------------------------

REGISTERED_LOSSES = sorted(registered_classes("loss"), key=lambda c: c.__name__)
REQUIRED_ARGS = {"distribution": "Normal", "q": 0.5, "seasonality": 12}


def _build(cls):
    signature = inspect.signature(cls.__init__)
    return cls(
        **{
            name: REQUIRED_ARGS[name]
            for name, parameter in signature.parameters.items()
            if parameter.default is inspect.Parameter.empty and name in REQUIRED_ARGS
        }
    )


@pytest.mark.parametrize("cls", REGISTERED_LOSSES, ids=lambda c: c.__name__)
@pytest.mark.parametrize("legacy", [False, True], ids=["fresh", "legacy"])
def test_every_registered_loss_round_trips(cls, legacy):
    """`legacy` drops the recorded init kwargs, as unpickling an old loss does.

    A fresh-only sweep passes while the recovery path is broken.
    """
    loss = _build(cls)
    if legacy:
        del loss._nf_init_kwargs

    decoded = roundtrip(loss)
    assert type(decoded) is cls
    assert getattr(decoded, "output_names", None) == getattr(loss, "output_names", None)
    assert getattr(decoded, "outputsize_multiplier", None) == getattr(
        loss, "outputsize_multiplier", None
    )


@pytest.mark.parametrize(
    "distribution",
    ["Bernoulli", "Normal", "Poisson", "StudentT", "NegativeBinomial", "Tweedie", "ISQF"],
)
@pytest.mark.parametrize("legacy", [False, True], ids=["fresh", "legacy"])
def test_every_distribution_round_trips(distribution, legacy):
    kwargs = {"rho": 1.5} if distribution == "Tweedie" else {}
    loss = DistributionLoss(distribution=distribution, **kwargs)
    if legacy:
        del loss._nf_init_kwargs

    decoded = roundtrip(loss)
    assert decoded.output_names == loss.output_names
    assert decoded.outputsize_multiplier == loss.outputsize_multiplier


@pytest.mark.parametrize("scaler_type", ["standard", "robust", "robust-iqr", "minmax", "boxcox"])
def test_every_scaler_type_round_trips(scaler_type):
    from neuralforecast._serialization import _scaler_type_name
    from neuralforecast.core import _type2scaler

    scaler = _type2scaler[scaler_type]()
    scaler.stats_ = np.arange(4, dtype="float32").reshape(2, 2)

    assert _scaler_type_name(scaler) == scaler_type
    decoded = roundtrip(scaler)
    assert _scaler_type_name(decoded) == scaler_type
    np.testing.assert_array_equal(decoded.stats_, scaler.stats_)


@pytest.mark.parametrize(
    "make_loss",
    [
        lambda: DistributionLoss(distribution="Normal"),
        _mqloss_with_renamed_outputs,
    ],
    ids=["DistributionLoss", "MQLoss"],
)
def test_save_time_errors_do_not_give_load_time_advice(make_loss, monkeypatch):
    """These fire before any file exists, so `load(path, loss=...)` is useless."""
    from neuralforecast import _serialization

    loss = make_loss()
    del loss._nf_init_kwargs
    monkeypatch.setattr(_serialization, "_LOSS_DERIVED_STATE", ())
    monkeypatch.setattr(
        _serialization, "_LOSS_INVARIANTS", ("output_names", "outputsize_multiplier")
    )

    with pytest.raises(SerializationError) as excinfo:
        encode_value(loss, {}, "loss")
    message = str(excinfo.value)
    assert "load(" not in message
    assert "set it on the model" in message


def test_unregistered_class_error_points_only_at_registration():
    class Custom(MAE):
        pass

    with pytest.raises(SerializationError) as excinfo:
        encode_value(Custom(), {}, "loss")
    message = str(excinfo.value)
    assert "register_loss" in message
    assert "at load time" not in message
