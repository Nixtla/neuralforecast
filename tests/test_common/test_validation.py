import pandas as pd
import pytest
import torch
from pytorch_lightning import Callback
from pytorch_lightning.callbacks import EarlyStopping

from neuralforecast.losses.pytorch import MAE, MSE
from neuralforecast.models import MLP
from neuralforecast.tsdataset import TimeSeriesDataset


@pytest.mark.parametrize(
    ("options", "expected_steps"),
    [
        ({}, []),
        ({"limit_val_batches": 1}, [0, 1, 2]),
        ({"callbacks": Callback()}, []),
        (
            {"callbacks": [EarlyStopping(monitor="ptl/val_loss", strict=False)]},
            [0, 1, 2],
        ),
        ({"enable_checkpointing": True}, [0, 1, 2]),
    ],
    ids=[
        "default",
        "explicit-limit",
        "unmonitored-callback",
        "early-stopping",
        "checkpointing",
    ],
)
def test_validation_schedule(setup_airplane_data, monkeypatch, options, expected_steps):
    train_df, _ = setup_airplane_data
    dataset = TimeSeriesDataset.from_df(train_df)[0]
    model = MLP(
        h=2,
        input_size=4,
        max_steps=2,
        val_check_steps=1,
        accelerator="cpu",
        logger=False,
        enable_progress_bar=False,
        **options,
    )
    calls = []
    validation_step = MLP.validation_step

    def record_step(self, batch, batch_idx):
        calls.append(self.global_step)
        return validation_step(self, batch, batch_idx)

    monkeypatch.setattr(MLP, "validation_step", record_step)
    model.fit(dataset, val_size=0)
    assert calls == expected_steps

    calls.clear()
    model.fit(dataset, val_size=2)
    assert calls == [0, 1, 2]
    assert [step for step, _ in model.valid_trajectories] == [1, 2]


@pytest.mark.parametrize(
    "valid_loss, expected",
    [
        (MAE(), 11 / 3),
        (MSE(), 17.0),
        (MAE(horizon_weight=torch.tensor([0.125, 0.25])), 4.0),
    ],
)
def test_masked_validation_is_independent_of_window_batch_size(
    monkeypatch, valid_loss, expected
):
    model = MLP(h=2, input_size=2, step_size=2, max_steps=1, valid_loss=valid_loss)
    model.val_size, model.test_size = 4, 0
    for p in model.parameters():
        torch.nn.init.zeros_(p)
    logged = {}
    monkeypatch.setattr(model, "log", lambda name, value, **kw: logged.update({name: value}))
    monkeypatch.setattr(model, "all_gather", lambda x: x)

    # A zero forecast has absolute errors [1, masked] and [5, 5].
    batch = {
        "temporal": torch.tensor(
            [[[2.0, 2.0, 1.0, 0.0, 5.0, 5.0], [1.0, 1.0, 1.0, 0.0, 1.0, 1.0]]]
        ),
        "temporal_cols": pd.Index(["y", "available_mask"]),
        "y_idx": 0,
    }
    for size in (-1, 2, 1):
        model.inference_windows_batch_size = size
        assert model.validation_step(batch, 0).item() == pytest.approx(expected)
        model.on_validation_epoch_end()
        assert logged["valid_loss"] == pytest.approx(expected)
        assert logged["ptl/val_loss"] == pytest.approx(expected)

    # Entirely masked batches carry zero weight, including at epoch end.
    batch["temporal"][:, 1, -4:] = 0
    assert model.validation_step(batch, 0).item() == 0
    model.on_validation_epoch_end()
    assert logged["ptl/val_loss"] == 0
