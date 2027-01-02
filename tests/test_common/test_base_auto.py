import logging
import os
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import optuna
import pandas as pd
import pytest
import pytorch_lightning as pl
import torch
from ray import tune

from neuralforecast.auto import AutoMLP
from neuralforecast.common._base_auto import (
    BaseAuto,
    OptunaOptions,
    RayOptions,
    _OptunaPruningCallback,
)
from neuralforecast.losses.pytorch import MAE, MSE
from neuralforecast.models.mlp import MLP
from neuralforecast.tsdataset import TimeSeriesDataset
from neuralforecast.utils import AirPassengersDF as Y_df

logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

@pytest.fixture
def setup_module():
    """Setup for the test module."""
    Y_train_df = Y_df[Y_df.ds <= "1959-12-31"]  # 132 train
    Y_test_df = Y_df[Y_df.ds > "1959-12-31"]  # 12 test

    dataset, *_ = TimeSeriesDataset.from_df(Y_train_df)
    return dataset, Y_train_df,Y_test_df


class RayLogLossesCallback(tune.Callback):
    def on_trial_complete(self, iteration, trials, trial, **info):
        result = trial.last_result
        print(40 * "-" + "Trial finished" + 40 * "-")
        print(
            f"Train loss: {result['train_loss']:.2f}. Valid loss: {result['loss']:.2f}"
        )
        print(80 * "-")

def test_ray_tune(setup_module):
    dataset, _, Y_test_df = setup_module
    config = {
        "hidden_size": tune.choice([512]),
        "num_layers": tune.choice([3, 4]),
        "input_size": 12,
        "max_steps": 10,
    "val_check_steps": 5,
    }
    auto = BaseAuto(
        h=12,
        loss=MAE(),
        valid_loss=MSE(),
        cls_model=MLP,
        config=config,
        num_samples=2,
        ray_options=RayOptions(cpus=1, gpus=0),
        callbacks=[RayLogLossesCallback()],
    )
    auto.fit(dataset=dataset)
    y_hat = auto.predict(dataset=dataset)
    assert np.mean(np.abs(Y_test_df["y"].values - y_hat[:, 0])) < 200


def config_f(trial):
    return {
        "hidden_size": trial.suggest_categorical("hidden_size", [512]),
        "num_layers": trial.suggest_categorical("num_layers", [3, 4]),
        "input_size": 12,
        "max_steps": 10,
        "val_check_steps": 5,
    }


class OptunaLogLossesCallback:
    def __call__(self, study, trial):
        metrics = trial.user_attrs["METRICS"]
        print(40 * "-" + "Trial finished" + 40 * "-")
        print(
            f"Train loss: {metrics['train_loss']:.2f}. Valid loss: {metrics['loss']:.2f}"
        )
        print(80 * "-")


def test_optuna_tune(setup_module):
    dataset, Y_train_df, Y_test_df = setup_module
    auto2 = BaseAuto(
        h=12,
        loss=MAE(),
        valid_loss=MSE(),
        cls_model=MLP,
    config=config_f,
    search_alg=optuna.samplers.RandomSampler(),
    num_samples=2,
    backend="optuna",
    callbacks=[OptunaLogLossesCallback()],
)
    auto2.fit(dataset=dataset)
    assert isinstance(auto2.results, optuna.Study)
    y_hat2 = auto2.predict(dataset=dataset)
    assert np.mean(np.abs(Y_test_df["y"].values - y_hat2[:, 0])) < 200
    Y_test_df["AutoMLP"] = y_hat2

    pd.concat([Y_train_df, Y_test_df]).drop("unique_id", axis=1).set_index("ds").plot()

@pytest.fixture
def setup_config():
    return {
        "hidden_size": tune.choice([512]),
        "num_layers": tune.choice([3, 4]),
        "input_size": 12,
        "max_steps": 1,
        "val_check_steps": 1,
    }


def test_instantiation(setup_config):
    config = setup_config

    # Test instantiation
    auto = BaseAuto(
        h=12,
        loss=MAE(),
        valid_loss=MSE(),
        cls_model=MLP,
        config=config,
        num_samples=2,
        ray_options=RayOptions(cpus=1, gpus=0),
    )
    assert str(type(auto.loss)) == "<class 'neuralforecast.losses.pytorch.MAE'>"
    assert str(type(auto.valid_loss)) == "<class 'neuralforecast.losses.pytorch.MSE'>"


def test_ray_gpus_default_is_single_gpu_per_trial(setup_config):
    # Reserving every GPU per trial makes the model launch DDP inside the Ray
    # actor and crash. Default to one GPU per trial; keep the override untouched
    # for fractional reservations (e.g. 0.5 packs two trials onto one GPU).
    with patch(
        "neuralforecast.common._base_auto.torch.cuda.device_count", return_value=4
    ):
        auto = BaseAuto(
            h=12,
            loss=MAE(),
            valid_loss=MSE(),
            cls_model=MLP,
            config=setup_config,
            num_samples=1,
            backend="ray",
        )
        assert auto.gpus == 1  # not 4

        override = BaseAuto(
            h=12,
            loss=MAE(),
            valid_loss=MSE(),
            cls_model=MLP,
            config=setup_config,
            num_samples=1,
            backend="ray",
            ray_options=RayOptions(gpus=0.5),
        )
        assert override.gpus == 0.5  # explicit value untouched

        # gpus > 1 re-enters the DDP-in-actor trap: keep the value but warn.
        with pytest.warns(UserWarning, match="unless the model config pins"):
            multi = BaseAuto(
                h=12,
                loss=MAE(),
                valid_loss=MSE(),
                cls_model=MLP,
                config=setup_config,
                num_samples=1,
                backend="ray",
                ray_options=RayOptions(gpus=2),
            )
        assert multi.gpus == 2


def test_ray_cpus_and_reuse_actors_defaults(setup_config):
    # One cpu per trial lets Ray run trials in parallel, and reusing actors
    # avoids starting a new worker (and importing torch again) for every trial.
    opts = RayOptions(gpus=0)
    auto = BaseAuto(
        h=12,
        loss=MAE(),
        valid_loss=MSE(),
        cls_model=MLP,
        config=setup_config,
        num_samples=1,
        ray_options=opts,
    )
    assert auto.cpus == 1
    assert auto.ray_options.reuse_actors is True
    assert opts.cpus is None and opts.reuse_actors is None

    explicit = BaseAuto(
        h=12,
        loss=MAE(),
        valid_loss=MSE(),
        cls_model=MLP,
        config=setup_config,
        num_samples=1,
        ray_options=RayOptions(cpus=4, gpus=0, reuse_actors=False),
    )
    assert explicit.cpus == 4
    assert explicit.ray_options.reuse_actors is False


def test_optuna_default_ray_options_do_not_warn():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        BaseAuto(
            h=12,
            loss=MAE(),
            valid_loss=MSE(),
            cls_model=MLP,
            config=config_f,
            search_alg=optuna.samplers.RandomSampler(seed=0),
            num_samples=1,
            backend="optuna",
        )
    assert not [w for w in caught if "ray_options" in str(w.message)]


def test_ray_reuse_actors_reaches_tune_config(setup_module):
    dataset, _, _ = setup_module
    with patch.object(tune, "TuneConfig", wraps=tune.TuneConfig) as tune_config:
        auto = BaseAuto(
            h=12,
            loss=MAE(),
            valid_loss=MSE(),
            cls_model=MLP,
            config={"input_size": 12, "max_steps": 1, "val_check_steps": 1},
            num_samples=1,
            ray_options=RayOptions(gpus=0, reuse_actors=False),
        )
        auto.fit(dataset=dataset)
    assert tune_config.call_args.kwargs["reuse_actors"] is False


def test_ray_resource_changing_scheduler_runs_without_actor_reuse(setup_module):
    # Ray raises inside tuner.fit() if this scheduler meets reuse_actors=True.
    from ray.tune.schedulers import ResourceChangingScheduler

    dataset, _, _ = setup_module
    auto = BaseAuto(
        h=12,
        loss=MAE(),
        valid_loss=MSE(),
        cls_model=MLP,
        config={"input_size": 12, "max_steps": 1, "val_check_steps": 1},
        num_samples=1,
        ray_options=RayOptions(scheduler=ResourceChangingScheduler(), gpus=0),
    )
    assert auto.ray_options.reuse_actors is False
    auto.fit(dataset=dataset)


def test_ray_workers_do_not_rerun_uv_run():
    # conftest.py must set the variable before anything imports Ray, because
    # Ray reads it once at import time (#1680). A caller's explicit value wins.
    from ray._private import ray_constants

    key = "RAY_ENABLE_UV_RUN_RUNTIME_ENV"
    assert key in os.environ
    assert ray_constants.RAY_ENABLE_UV_RUN_RUNTIME_ENV is ray_constants.env_bool(
        key, True
    )
    if os.environ[key] == "0":
        assert ray_constants.RAY_ENABLE_UV_RUN_RUNTIME_ENV is False


def test_validation_default(setup_config):
    auto = BaseAuto(
        h=12,
        loss=MSE(),
        valid_loss=None,
        cls_model=MLP,
        config=setup_config,
        num_samples=2,
        ray_options=RayOptions(cpus=1, gpus=0),
    )
    assert str(type(auto.loss)) == "<class 'neuralforecast.losses.pytorch.MSE'>"
    assert str(type(auto.valid_loss)) == "<class 'neuralforecast.losses.pytorch.MSE'>"


def test_config_missing_required_param_raises():
    # A config that omits a required no-default arg of the underlying model used to fail deep
    # inside ray with an opaque "No best trial found" error. Now it must fail fast
    # at construction time with a message naming the missing key.
    with pytest.raises(ValueError, match="input_size"):
        AutoMLP(
            h=4,
            config={
                "max_steps": tune.choice([5]),
                "random_seed": tune.choice([0]),
            },
            backend="ray",
        )

    def config_fn(trial):
        return {
            "max_steps": trial.suggest_categorical("max_steps", [5]),
            "random_seed": trial.suggest_categorical("random_seed", [0]),
        }

    with pytest.raises(ValueError, match="input_size"):
        AutoMLP(h=4, config=config_fn, backend="optuna")


def test_default_config_copy_is_valid_user_config(setup_module):
    # https://github.com/Nixtla/neuralforecast/issues/571
    # The default configs express the input size as `input_size_multiplier`,
    # which used to be translated into `input_size` only when `config=None`,
    # making configs built on top of `default_config` invalid.
    dataset, _, _ = setup_module
    config = AutoMLP.default_config.copy()
    # tweak the search space, keeping it small so the test runs fast
    config["input_size_multiplier"] = [1, 2]
    config["hidden_size"] = tune.choice([8])
    config["num_layers"] = 2
    config["max_steps"] = 1
    config["val_check_steps"] = 1
    auto = AutoMLP(
        h=12,
        config=config,
        num_samples=1,
        ray_options=RayOptions(cpus=1, gpus=0),
    )
    assert "input_size_multiplier" not in auto.config
    assert "input_size" in auto.config
    auto.fit(dataset=dataset)
    y_hat = auto.predict(dataset=dataset)
    assert y_hat.shape[0] > 0


def test_optuna_config_translates_input_size_multiplier(setup_module):
    # https://github.com/Nixtla/neuralforecast/issues/571 (optuna variant)
    dataset, _, _ = setup_module

    def config_multiplier(trial):
        return {
            "input_size_multiplier": trial.suggest_categorical(
                "input_size_multiplier", [1, 2]
            ),
            "hidden_size": trial.suggest_categorical("hidden_size", [8]),
            "num_layers": 2,
            "max_steps": 1,
            "val_check_steps": 1,
        }

    auto = AutoMLP(
        h=12,
        config=config_multiplier,
        backend="optuna",
        search_alg=optuna.samplers.RandomSampler(seed=0),
        num_samples=1,
    )
    auto.fit(dataset=dataset)
    y_hat = auto.predict(dataset=dataset)
    assert y_hat.shape[0] > 0


def test_ray_time_budget(setup_module):
    dataset, _, _ = setup_module
    config = {
        "hidden_size": tune.choice([512]),
        "num_layers": tune.choice([3, 4]),
        "input_size": 12,
        "max_steps": 10,
        "val_check_steps": 5,
    }
    auto = BaseAuto(
        h=12,
        loss=MAE(),
        valid_loss=MSE(),
        cls_model=MLP,
        config=config,
        num_samples=1,
        time_budget=60,
        ray_options=RayOptions(cpus=1, gpus=0),
    )
    auto.fit(dataset=dataset)
    y_hat = auto.predict(dataset=dataset)
    assert y_hat.shape[0] > 0


def test_ray_run_config_storage_path(setup_module, tmp_path):
    dataset, _, _ = setup_module
    from ray import air

    storage_path = tmp_path / "ray_results"
    config = {
        "hidden_size": tune.choice([512]),
        "num_layers": tune.choice([3, 4]),
        "input_size": 12,
        "max_steps": 1,
        "val_check_steps": 1,
    }
    auto = BaseAuto(
        h=12,
        loss=MAE(),
        valid_loss=MSE(),
        cls_model=MLP,
        config=config,
        num_samples=1,
        ray_options=RayOptions(
            run_config=air.RunConfig(storage_path=str(storage_path), name="nf_test"),
            cpus=1,
            gpus=0,
        ),
    )
    auto.fit(dataset=dataset)
    assert (storage_path / "nf_test").is_dir()


def test_optuna_create_study_kwargs_persistence(setup_module, tmp_path):
    dataset, _, _ = setup_module
    db_path = tmp_path / "study.db"
    create_study_kwargs = {
        "study_name": "nf_persist",
        "storage": f"sqlite:///{db_path}",
        "load_if_exists": True,
    }
    auto1 = BaseAuto(
        h=12,
        loss=MAE(),
        valid_loss=MSE(),
        cls_model=MLP,
        config=config_f,
        search_alg=optuna.samplers.RandomSampler(seed=0),
        num_samples=1,
        backend="optuna",
        optuna_options=OptunaOptions(create_study_kwargs=create_study_kwargs),
    )
    auto1.fit(dataset=dataset)
    assert db_path.exists()
    assert len(auto1.results.trials) == 1

    auto2 = BaseAuto(
        h=12,
        loss=MAE(),
        valid_loss=MSE(),
        cls_model=MLP,
        config=config_f,
        search_alg=optuna.samplers.RandomSampler(seed=0),
        num_samples=1,
        backend="optuna",
        optuna_options=OptunaOptions(create_study_kwargs=create_study_kwargs),
    )
    auto2.fit(dataset=dataset)
    # The reloaded study keeps the first run's trial and appends the new one.
    assert len(auto2.results.trials) == 2


def config_with_failure(trial):
    cfg = {
        "hidden_size": trial.suggest_categorical("hidden_size", [512]),
        "num_layers": trial.suggest_categorical("num_layers", [3]),
        "input_size": 12,
        "max_steps": 1,
        "val_check_steps": 1,
    }
    if getattr(trial, "number", -1) == 0:
        raise RuntimeError("simulated failing trial")
    return cfg


def test_optuna_study_kwargs_catch(setup_module):
    dataset, _, _ = setup_module
    auto = BaseAuto(
        h=12,
        loss=MAE(),
        valid_loss=MSE(),
        cls_model=MLP,
        config=config_with_failure,
        search_alg=optuna.samplers.RandomSampler(seed=0),
        num_samples=2,
        backend="optuna",
        optuna_options=OptunaOptions(study_kwargs={"catch": (RuntimeError,)}),
    )
    auto.fit(dataset=dataset)
    assert isinstance(auto.results, optuna.Study)
    states = [t.state for t in auto.results.trials]
    assert optuna.trial.TrialState.FAIL in states
    assert optuna.trial.TrialState.COMPLETE in states
    assert auto.results.best_trial.state == optuna.trial.TrialState.COMPLETE


def test_optuna_options_wrong_backend_warns(setup_config):
    with pytest.warns(UserWarning, match=r"optuna_options.*backend='ray'"):
        BaseAuto(
            h=12,
            loss=MAE(),
            valid_loss=MSE(),
            cls_model=MLP,
            config=setup_config,
            num_samples=1,
            ray_options=RayOptions(cpus=1, gpus=0),
            optuna_options=OptunaOptions(study_kwargs={"catch": (RuntimeError,)}),
        )


def test_ray_options_wrong_backend_warns():
    from ray import air

    with pytest.warns(UserWarning, match=r"ray_options.*backend='optuna'"):
        BaseAuto(
            h=12,
            loss=MAE(),
            valid_loss=MSE(),
            cls_model=MLP,
            config=config_f,
            search_alg=optuna.samplers.RandomSampler(seed=0),
            num_samples=1,
            backend="optuna",
            ray_options=RayOptions(run_config=air.RunConfig(name="nf_test")),
        )


def test_ray_scheduler_passthrough(setup_module):
    dataset, _, _ = setup_module
    from ray.tune.schedulers import ASHAScheduler

    class RecordingASHA(ASHAScheduler):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.added = 0

        def on_trial_add(self, tune_controller, trial):
            self.added += 1
            return super().on_trial_add(tune_controller, trial)

    scheduler = RecordingASHA(grace_period=1)
    config = {
        "hidden_size": tune.choice([512]),
        "num_layers": tune.choice([3, 4]),
        "input_size": 12,
        "max_steps": 1,
        "val_check_steps": 1,
    }
    auto = BaseAuto(
        h=12,
        loss=MAE(),
        valid_loss=MSE(),
        cls_model=MLP,
        config=config,
        num_samples=2,
        ray_options=RayOptions(scheduler=scheduler, cpus=1, gpus=0),
    )
    auto.fit(dataset=dataset)
    assert scheduler.added == 2


def test_create_study_kwargs_wrong_backend_warns(setup_config):
    with pytest.warns(UserWarning, match=r"optuna_options.*backend='ray'"):
        BaseAuto(
            h=12,
            loss=MAE(),
            valid_loss=MSE(),
            cls_model=MLP,
            config=setup_config,
            num_samples=1,
            ray_options=RayOptions(cpus=1, gpus=0),
            optuna_options=OptunaOptions(create_study_kwargs={"study_name": "ignored"}),
        )


def test_optuna_create_study_kwargs_override_warns(setup_module):
    dataset, _, _ = setup_module
    auto = BaseAuto(
        h=12,
        loss=MAE(),
        valid_loss=MSE(),
        cls_model=MLP,
        config=config_f,
        search_alg=optuna.samplers.RandomSampler(seed=0),
        num_samples=1,
        backend="optuna",
        optuna_options=OptunaOptions(create_study_kwargs={"direction": "minimize"}),
    )
    with pytest.warns(UserWarning, match="overrides default values for \\['direction'\\]"):
        auto.fit(dataset=dataset)


def test_optuna_study_kwargs_override_warns(setup_module):
    dataset, _, _ = setup_module
    auto = BaseAuto(
        h=12,
        loss=MAE(),
        valid_loss=MSE(),
        cls_model=MLP,
        config=config_f,
        search_alg=optuna.samplers.RandomSampler(seed=0),
        num_samples=1,
        backend="optuna",
        optuna_options=OptunaOptions(study_kwargs={"n_trials": 1}),
    )
    with pytest.warns(UserWarning, match="overrides default values for \\['n_trials'\\]"):
        auto.fit(dataset=dataset)


def test_optuna_time_budget(setup_module):
    dataset, _, _ = setup_module
    auto = BaseAuto(
        h=12,
        loss=MAE(),
        valid_loss=MSE(),
        cls_model=MLP,
        config=config_f,
        search_alg=optuna.samplers.RandomSampler(),
        num_samples=1,
        time_budget=60,
        backend="optuna",
    )
    auto.fit(dataset=dataset)
    assert isinstance(auto.results, optuna.Study)
    y_hat = auto.predict(dataset=dataset)
    assert y_hat.shape[0] > 0


class PruneSecondTrial(optuna.pruners.BasePruner):
    def prune(self, study, trial):
        return trial.number == 1


def _optuna_auto(config=config_f, **kwargs):
    return BaseAuto(
        h=12,
        loss=MAE(),
        valid_loss=MSE(),
        cls_model=MLP,
        config=config,
        backend="optuna",
        **kwargs,
    )


@pytest.mark.parametrize("as_list", [True, False])
def test_optuna_pruner_stops_trials(setup_module, as_list):
    # https://github.com/Nixtla/neuralforecast/issues/1677
    # The objective never reported intermediate values, so pruners did nothing.
    dataset, _, _ = setup_module
    steps = []

    class RecordSteps(pl.Callback):
        def on_train_batch_end(self, trainer, *args):
            steps.append(trainer.global_step)

    def config(trial):
        # the callbacks set by the user must be kept
        callback = RecordSteps()
        return {**config_f(trial), "callbacks": [callback] if as_list else callback}

    auto = _optuna_auto(
        config=config,
        num_samples=3,
        optuna_options=OptunaOptions(
            create_study_kwargs={"pruner": PruneSecondTrial()}
        ),
    )
    auto.fit(dataset=dataset)
    trials = auto.results.trials
    COMPLETE, PRUNED = optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED
    assert [t.state for t in trials] == [COMPLETE, PRUNED, COMPLETE]
    assert [list(t.intermediate_values) for t in trials] == [[5, 10], [5], [5, 10]]
    # three trials plus the final fit with the best configuration
    full = list(range(1, 11))
    assert steps == full + full[:5] + full + full
    assert trials[0].intermediate_values[10] == trials[0].value
    assert auto.results.best_trial.state == COMPLETE
    assert auto.predict(dataset=dataset).shape[0] > 0


def test_optuna_does_not_prune_by_default(setup_module):
    # optuna uses `MedianPruner` when it doesn't get a pruner.
    dataset, _, _ = setup_module
    auto = _optuna_auto(num_samples=1)
    auto.fit(dataset=dataset)
    assert isinstance(auto.results.pruner, optuna.pruners.NopPruner)


def test_optuna_pruning_follows_first_process():
    # Every process of a multi-device run has its own study. They must all stop
    # when the first one does, whatever their own pruner says.
    trial = optuna.create_study(pruner=optuna.pruners.NopPruner()).ask()
    callback = _OptunaPruningCallback(trial)
    trainer = SimpleNamespace(
        sanity_checking=True,
        global_step=5,
        callback_metrics={"ptl/val_loss": torch.tensor(1.0)},
        strategy=SimpleNamespace(broadcast=lambda should_prune: True),
    )
    callback.on_validation_end(trainer, None)
    assert not trial.study.trials[0].intermediate_values

    trainer.sanity_checking = False
    with pytest.raises(optuna.TrialPruned, match="step 5"):
        callback.on_validation_end(trainer, None)
    assert trial.study.trials[0].intermediate_values == {5: 1.0}


def test_optuna_pruner_warns_with_distributed_config(setup_module):
    dataset, _, _ = setup_module
    auto = _optuna_auto(
        num_samples=1,
        optuna_options=OptunaOptions(
            create_study_kwargs={"pruner": PruneSecondTrial()}
        ),
    )
    fitted = SimpleNamespace(metrics={"ptl/val_loss": 1.0, "train_loss": 1.0})
    for name in ("futr_exog_list", "hist_exog_list", "stat_exog_list"):
        setattr(fitted, name, [])
    with patch.object(auto, "_fit_model", return_value=fitted) as fit_model:
        with pytest.warns(UserWarning, match="`pruner` is ignored"):
            auto.fit(dataset=dataset, distributed_config=object())
    # the trial can't be sent to other machines
    assert "callbacks" not in fit_model.call_args_list[0].kwargs["config"]


def test_optuna_default_search_is_reproducible(setup_module):
    dataset, _, _ = setup_module

    def config(trial):
        return {
            **config_f(trial),
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2),
            "max_steps": 1,
        }

    params = []
    for _ in range(2):
        auto = _optuna_auto(config=config, num_samples=2)
        auto.fit(dataset=dataset)
        params.append([t.params for t in auto.results.trials])
    assert params[0] == params[1]
    assert params[0][0] != params[0][1]


def test_optuna_default_search_does_not_repeat_trials_in_storage(
    setup_module, tmp_path
):
    dataset, _, _ = setup_module

    def config(trial):
        return {
            **config_f(trial),
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2),
            "max_steps": 1,
        }

    create_study_kwargs = {
        "study_name": "nf_resume",
        "storage": f"sqlite:///{tmp_path / 'study.db'}",
        "load_if_exists": True,
    }
    for _ in range(2):
        auto = _optuna_auto(
            config=config,
            num_samples=1,
            optuna_options=OptunaOptions(create_study_kwargs=create_study_kwargs),
        )
        auto.fit(dataset=dataset)
    first, second = (t.params["learning_rate"] for t in auto.results.trials)
    assert first != second


def _translated_distributions(space):
    to_optuna = BaseAuto._ray_config_to_optuna(space)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))

    def objective(trial):
        to_optuna(trial)
        return 0.0

    study.optimize(objective, n_trials=1)
    return study.trials[0].distributions


@pytest.mark.parametrize(
    "domain, expected",
    [
        # randint and lograndint exclude upper, optuna's suggest_int includes high
        (tune.randint(1, 3), optuna.distributions.IntDistribution(1, 2)),
        (
            tune.lograndint(16, 256),
            optuna.distributions.IntDistribution(16, 255, log=True),
        ),
        # qrandint includes upper and only samples multiples of q
        (tune.qrandint(8, 64, 8), optuna.distributions.IntDistribution(8, 64, step=8)),
        (tune.qrandint(1, 30, 8), optuna.distributions.IntDistribution(8, 24, step=8)),
        (tune.qrandint(1, 3), optuna.distributions.IntDistribution(1, 3)),
    ],
)
def test_optuna_config_translates_integer_spaces(domain, expected):
    distributions = _translated_distributions({"param": domain})
    assert distributions["param"] == expected


def test_optuna_config_rejects_quantized_log_integers():
    to_optuna = BaseAuto._ray_config_to_optuna({"param": tune.qlograndint(8, 64, 8)})
    study = optuna.create_study()
    with pytest.raises(ValueError, match="qlograndint"):
        study.optimize(to_optuna, n_trials=1)


def test_optuna_config_rejects_unsupported_quantized_floats():
    to_optuna = BaseAuto._ray_config_to_optuna({"param": tune.qrandn(0, 1, 0.5)})
    study = optuna.create_study()
    with pytest.raises(ValueError, match="quantized _Normal floats"):
        study.optimize(to_optuna, n_trials=1)


def _auto_classes():
    import neuralforecast.auto as auto

    return [
        cls
        for name, cls in vars(auto).items()
        if name.startswith("Auto")
        and isinstance(cls, type)
        and issubclass(cls, BaseAuto)
        and hasattr(cls, "default_config")
    ]


@pytest.mark.parametrize("cls", _auto_classes(), ids=lambda cls: cls.__name__)
def test_optuna_default_configs_sample_integers_within_ray_domain(cls):
    h, n_series = 12, 2
    ray_config = cls.get_default_config(h=h, backend="ray", n_series=n_series)
    to_optuna = cls.get_default_config(h=h, backend="optuna", n_series=n_series)
    integer_domains = {
        k: v for k, v in ray_config.items() if isinstance(v, tune.search.sample.Integer)
    }

    def objective(trial):
        config = to_optuna(trial)
        for k, domain in integer_domains.items():
            value = config[k]
            assert type(value) is int, (k, value)
            if isinstance(domain.get_sampler(), tune.search.sample.Quantized):
                assert domain.lower <= value <= domain.upper, (k, value)
            else:
                assert domain.lower <= value < domain.upper, (k, value)
        return 0.0

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(objective, n_trials=20)


def test_optuna_config_warns_when_dropping_float_log_quantization():
    space = {"param": tune.qloguniform(1e-4, 1e-1, 5e-5)}
    to_optuna = BaseAuto._ray_config_to_optuna(space)
    study = optuna.create_study()
    with pytest.warns(UserWarning, match="quantization"):
        study.optimize(lambda trial: to_optuna(trial)["param"], n_trials=1)
