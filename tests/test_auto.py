import inspect
import pickle

import pytest

import neuralforecast.auto as auto
from neuralforecast.auto import AutoDeepAR, AutoMLP, AutoRNN, AutoiTransformer
from neuralforecast.common._base_auto import BaseAuto, MockTrial
from neuralforecast.losses.pytorch import DistributionLoss, MQLoss
from neuralforecast.models.mlp import MLP

AUTO_NAMES = [name for name in auto.__all__ if name.startswith("Auto")]
COMMON_PARAMETERS = [
    "h",
    "loss",
    "valid_loss",
    "config",
    "search_alg",
    "num_samples",
    "time_budget",
    "refit_with_val",
    "cpus",
    "gpus",
    "verbose",
    "alias",
    "backend",
    "callbacks",
    "ray_options",
    "optuna_options",
]


@pytest.mark.parametrize("name", AUTO_NAMES)
def test_auto_class_public_identity_and_pickle(name):
    cls = getattr(auto, name)

    assert cls.__name__ == name
    assert cls.__qualname__ == name
    assert cls.__module__ == "neuralforecast.auto"
    assert cls.__bases__ == (BaseAuto,)
    assert pickle.loads(pickle.dumps(cls)) is cls
    for method_name in ("__init__", "get_default_config"):
        method = cls.__dict__[method_name]
        if isinstance(method, classmethod):
            method = method.__func__
        assert method.__qualname__ == f"{name}.{method_name}"
    assert pickle.loads(pickle.dumps(cls.__init__)) is cls.__init__


def test_multivariate_missing_n_series_names_public_class():
    with pytest.raises(
        TypeError,
        match=r"AutoiTransformer\.__init__\(\) missing.*'n_series'",
    ):
        AutoiTransformer(h=2)


@pytest.mark.parametrize(
    ("cls", "parameters", "config_parameters", "n_series_default"),
    [
        (AutoMLP, COMMON_PARAMETERS, ["h", "backend", "n_series"], None),
        (AutoRNN, COMMON_PARAMETERS, ["h", "backend", "n_series"], None),
        (
            AutoiTransformer,
            ["h", "n_series", *COMMON_PARAMETERS[1:]],
            ["h", "backend", "n_series"],
            inspect.Parameter.empty,
        ),
        (AutoDeepAR, COMMON_PARAMETERS, ["h", "backend", "n_series"], None),
    ],
)
def test_auto_signatures(cls, parameters, config_parameters, n_series_default):
    assert list(inspect.signature(cls).parameters) == parameters
    assert list(inspect.signature(cls.__init__).parameters) == ["self", *parameters]
    config_signature = inspect.signature(cls.get_default_config)
    assert list(config_signature.parameters) == config_parameters
    assert config_signature.parameters["n_series"].default is n_series_default


def test_deepar_loss_defaults():
    parameters = inspect.signature(AutoDeepAR).parameters

    assert isinstance(parameters["loss"].default, DistributionLoss)
    assert isinstance(parameters["valid_loss"].default, MQLoss)


def test_mutable_defaults_are_per_class():
    mlp = inspect.signature(AutoMLP).parameters
    rnn = inspect.signature(AutoRNN).parameters

    assert mlp["loss"].default is not rnn["loss"].default
    assert mlp["search_alg"].default is not rnn["search_alg"].default


def test_user_subclass_can_override_defaults_and_get_default_config():
    class CustomAutoMLP(AutoMLP):
        default_config = {**AutoMLP.default_config, "num_layers": 7}

        @classmethod
        def get_default_config(cls, h, backend, n_series=None):
            config = super().get_default_config(h, backend, n_series)
            config["max_steps"] = 1
            return config

    model = CustomAutoMLP(h=2)

    assert model.config["num_layers"] == 7
    assert model.config["max_steps"] == 1


def test_hparams_keep_generated_and_user_subclass_arguments():
    class CustomAutoMLP(AutoMLP):
        def __init__(self, h, custom_arg="kept", **kwargs):
            super().__init__(h=h, **kwargs)

    assert AutoiTransformer(h=2, n_series=3).hparams["n_series"] == 3
    assert CustomAutoMLP(h=2).hparams["custom_arg"] == "kept"


@pytest.mark.parametrize(
    ("cls", "kind"),
    [
        (AutoMLP, "univariate"),
        (AutoRNN, "recurrent"),
        (AutoiTransformer, "multivariate"),
    ],
)
@pytest.mark.parametrize("backend", ["ray", "optuna"])
def test_get_default_config_for_each_kind(cls, kind, backend):
    kwargs = {"h": 2, "backend": backend}
    if kind == "multivariate":
        kwargs["n_series"] = 3

    config = cls.get_default_config(**kwargs)
    if backend == "optuna":
        config = config(MockTrial())

    assert "input_size" in config
    assert "input_size_multiplier" not in config
    if kind == "recurrent":
        assert "inference_input_size" in config
        assert "inference_input_size_multiplier" not in config
        assert "step_size" not in config
    else:
        assert "step_size" in config
    if kind == "multivariate" and backend == "optuna":
        assert config["n_series"] == 3


def test_multivariate_optuna_config_validates_n_series():
    def config(trial):
        return {"input_size": 2, "n_series": 2}

    with pytest.raises(Exception, match="config needs 'n_series': 3"):
        AutoiTransformer(h=2, n_series=3, config=config, backend="optuna")

    assert AutoiTransformer(h=2, n_series=3).config["n_series"] == 3


def test_make_auto_rejects_unknown_kind():
    with pytest.raises(ValueError, match="Unknown Auto model kind: unknown"):
        auto._make_auto(MLP, {}, kind="unknown")
