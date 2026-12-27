import pytest
import torch

from neuralforecast.auto import AutoTFT, RayOptions, TFT
from neuralforecast.common._base_auto import MockTrial
from neuralforecast.common._model_checks import check_model

from .test_helpers import check_args


def test_tft_model(suppress_warnings):
    check_model(TFT, ["airpassengers"])


def test_autotft(setup_dataset):

    # Unit test to test that Auto* model contains all required arguments from BaseAuto
    check_args(AutoTFT, exclude_args=['cls_model'])

    # Unit test for situation: Optuna with updated default config
    my_config = AutoTFT.get_default_config(h=12, backend='optuna')
    def my_config_new(trial):
        config = {**my_config(trial)}
        config.update({'max_steps': 1, 'val_check_steps': 1, 'input_size': 12, 'hidden_size': 8})
        return config

    model = AutoTFT(h=12, config=my_config_new, backend='optuna', num_samples=1)
    assert model.config(MockTrial())['h'] == 12
    model.fit(dataset=setup_dataset)

    # Unit test for situation: Ray with updated default config
    my_config = AutoTFT.get_default_config(h=12, backend='ray')
    my_config['max_steps'] = 1
    my_config['val_check_steps'] = 1
    my_config['input_size'] = 12
    my_config['hidden_size'] = 8
    model = AutoTFT(h=12, config=my_config, backend='ray', num_samples=1, ray_options=RayOptions(cpus=1))
    model.fit(dataset=setup_dataset)


@pytest.mark.parametrize(
    "history, future, targets, weights, expected",
    [
        ([], [], 1, [0.2, 0.8], {"observed_target": 0.8, "repeated_target": 0.2}),
        (
            ["price"],
            [],
            1,
            [0.1, 0.2, 0.7],
            {"price": 0.1, "observed_target": 0.7, "repeated_target": 0.2},
        ),
        (
            [],
            [],
            2,
            [0.1, 0.3, 0.6],
            {
                "observed_target_1": 0.3,
                "observed_target_2": 0.6,
                "repeated_target": 0.1,
            },
        ),
        (
            ["price"],
            ["holiday"],
            1,
            [0.1, 0.2, 0.7],
            {"price": 0.1, "holiday": 0.2, "observed_target": 0.7},
        ),
    ],
)
def test_tft_history_importance_labels(history, future, targets, weights, expected):
    model = TFT(
        h=1,
        input_size=2,
        hidden_size=8,
        hist_exog_list=history,
        futr_exog_list=future,
        tgt_size=targets,
    )
    # Forward concatenates historical, known (or repeated) and observed inputs.
    model.interpretability_params = {
        "history_vsn_wgts": torch.tensor(weights).repeat(2, 2, 1),
        "future_vsn_wgts": torch.ones(2, 1, 1),
    }
    for _ in range(2):
        frame = model.feature_importances()["Past variable importance over time"]
        assert list(frame) == list(expected)
        assert frame.iloc[0].to_dict() == pytest.approx(expected)
