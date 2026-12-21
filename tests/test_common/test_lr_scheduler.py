import pytest

from neuralforecast.models import MLP


@pytest.mark.parametrize(
    "max_steps, num_lr_decays, expected",
    [
        (100, -1, 100_000_000),  # no decay
        (100, 3, 33),
        (100.0, 3, 33),  # e.g. sampled with tune.quniform
    ],
)
def test_default_scheduler_step_size_is_int(max_steps, num_lr_decays, expected):
    # torch>=2.16 raises in StepLR when step_size isn't an int
    model = MLP(h=12, input_size=24, max_steps=max_steps, num_lr_decays=num_lr_decays)
    scheduler = model.configure_optimizers()["lr_scheduler"]["scheduler"]
    assert type(scheduler.step_size) is int
    assert scheduler.step_size == expected
